"""Bidirectional flow matching and the global latent transport objective."""
import torch

from .coupling import (
    fused_cost,
    ot_loss,
    semi_relaxed_sinkhorn,
    squared_cost,
    topk_pairs,
)
from .model import integrate


def local_flow_loss(model, a, b, ta, tb, plan, k):
    if tb <= ta:
        raise ValueError("Local interval must have positive duration")
    rows, columns, weights, _ = topk_pairs(plan, k)
    start, end = a[rows], b[columns]
    alpha = torch.rand((len(rows), 1), dtype=a.dtype, device=a.device)
    z = (1 - alpha) * start + alpha * end
    t = (1 - alpha) * ta + alpha * tb
    target = (end - start) / (tb - ta)
    divisor = a.shape[1]
    forward = (((model.forward_field(z, t) - target).square().sum(1) / divisor) * weights).sum()
    backward = forward.new_zeros(())
    if model.backward_field is not None:
        # Eq. 14 swaps BOTH the displacement and time difference. The target
        # sign is unchanged; reverse integration uses a negative time step.
        backward = (((model.backward_field(z, t) - target).square().sum(1) / divisor) * weights).sum()

    return forward + backward


def local_objective(model, xa, xb, ta, tb, step):
    ra, za, ma, la = model.vae(xa)
    rb, zb, mb, lb = model.vae(xb)
    va = model.vae.objective(xa, ra, ma, la, 0.001)[0]
    vb = model.vae.objective(xb, rb, mb, lb, 0.001)[0]
    cost = fused_cost(model, za, zb, ta, tb) if step > 500 else squared_cost(za.detach(), zb.detach())
    plan = semi_relaxed_sinkhorn(cost, 0.05, 100, 1e-4, 0.3)
    # Only the local flow term stops gradients at the encoder.
    fm = local_flow_loss(model, za.detach(), zb.detach(), ta, tb, plan, 8)
    return (va + vb) / 2 + 0.01 * fm


def global_objective(model, batches):
    z = model.vae.encode(batches[0])[0]
    latent = z.new_zeros(())
    for i, x in enumerate(batches):
        if i:
            z = integrate(model.forward_field, z, float(i - 1), float(i))
        encoded = model.vae.encode(x)[0]
        latent = latent + ot_loss(encoded, z) / len(batches)
    return 0.001 * latent
