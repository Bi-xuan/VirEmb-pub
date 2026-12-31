"""Selected projected Euler solver, with a stable step count on decimal stage gaps."""
import math

import torch


class CheckpointFlow(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, state, t, niches):
        from torch.utils.checkpoint import checkpoint

        return checkpoint(lambda x: self.model(x, t, niches), state, use_reentrant=False)


def project(Y, logw):
    w = logw.softmax(0)
    X, Z = Y[:, :-3].clamp_min(0), Y[:, -3:]
    Z = Z - w @ Z
    r = (w @ Z.square().sum(1)).clamp_min(1e-8).sqrt()
    return torch.cat((X, Z / r), -1), logw - torch.logsumexp(logw, 0)


def step_count(start, stop, maximum):
    if stop <= start or maximum <= 0:
        raise ValueError("Forward interval and positive step required")
    return max(1, math.ceil((stop - start) / maximum - 1e-10))


def integrate(flow, Y, t0, t1, assigner, config, training=False):
    steps = step_count(t0, t1, config["max_step"])
    h = (t1 - t0) / steps
    logw = Y.new_zeros(len(Y))
    negative = 0
    niches = assigner(Y)
    fn = CheckpointFlow(flow) if training else flow
    for step in range(steps):
        if step and step % config["refresh"] == 0:
            niches = assigner(Y)
        v, g = fn(Y, t0 + step * h, niches)
        v = torch.cat((v[:, :-3].clamp(-50, 50), v[:, -3:].clamp(-10, 10)), -1)
        g = 2 * torch.tanh(g / 2)
        g = g - logw.softmax(0) @ g
        trial = Y + h * v
        negative += int((trial[:, :-3].detach() < 0).sum())
        Y, logw = project(trial, logw + h * g)
        if not torch.isfinite(Y).all() or not torch.isfinite(logw).all():
            raise FloatingPointError("Nonfinite final rollout")
    return (
        Y,
        logw,
        dict(
            steps=steps,
            step_size=h,
            projected_entries=negative,
            expression_velocity_limit=50,
            spatial_velocity_limit=10,
        ),
    )


def carrier_rollout(flow, Y, t0, t1, assigner, config):
    # The field-only loss used uniform clipping and ceil before the joint solver.
    steps = max(1, math.ceil((t1 - t0) / config["max_step"]))
    dt = (t1 - t0) / steps
    Y = Y.clone()
    logw = Y.new_zeros(len(Y))
    model = CheckpointFlow(flow)
    for i in range(steps):
        if i % config["refresh"] == 0:
            niches = assigner(Y)
        v, g = model(Y, t0 + i * dt, niches)
        v = v.clamp(-config["max_velocity"], config["max_velocity"])
        g = config["max_rate"] * torch.tanh(g / config["max_rate"])
        g = g - logw.softmax(0) @ g
        Y, logw = project(Y + dt * v, logw + dt * g)
    return Y, logw
