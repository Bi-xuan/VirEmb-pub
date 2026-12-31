"""Generalized observed-stage objectives; four visible knots and all six pairs."""
import math

import torch
from scipy.spatial.transform import Rotation

from .assets import draw_pair
from .dynamics import carrier_rollout
from .dynamics import integrate as decode_integrate
from .losses import combine, components
from .spec import sample_pair
from .surrogates import group_surrogates


def carrier_observed(flow, prepared, config, rng, assigner, device, normalizers):
    i, j = sample_pair(len(prepared["times"]), rng)
    states, times = prepared["states"], prepared["times"]
    A, B = [
        torch.as_tensor(s[rng.choice(len(s), config["particles"], replace=False)].copy(), device=device)
        for s in (states[i], states[j])
    ]
    R = torch.as_tensor(Rotation.random(random_state=rng).as_matrix(), device=device, dtype=A.dtype)
    A[:, -3:], B[:, -3:] = A[:, -3:] @ R, B[:, -3:] @ R
    prediction, logw = carrier_rollout(flow, A, float(times[i]), float(times[j]), assigner, config)
    scale = torch.as_tensor(prepared["scale"], device=device)
    parts = group_surrogates(prediction, B, A, logw, scale, rng)
    key = f"{i}_{j}"
    if key not in normalizers:
        with torch.no_grad():
            floor = group_surrogates(A, B, A, torch.zeros(len(A), device=device), scale, rng)
            normalizers[key] = {k: max(abs(float(v)), 0.01) for k, v in floor.items()}
    loss = sum(0.25 * v / normalizers[key][k] for k, v in parts.items())
    age, branch = flow.input.clock(prediction[:, :-3])
    with torch.no_grad():
        start_age, start_branch = flow.input.clock(A[:, :-3])
        true_age, true_branch = flow.input.clock(B[:, :-3])
        confidence = 1 + (start_branch * start_branch.clamp_min(1e-8).log()).sum(1) / math.log(
            branch.shape[1]
        )
    clock = (confidence * (start_age[:, 0] - age[:, 0] - 0.02).clamp_min(0).square()).mean()
    w = logw.softmax(0)
    clock = (
        clock
        + ((w[:, None] * branch).sum(0) - true_branch.mean(0)).square().mean()
        + ((w * age[:, 0]).sum() - true_age.mean()).square()
    )
    loss = loss + 0.1 * clock + 0.01 * (w * (w * len(w)).clamp_min(1e-8).log()).sum()
    return loss, dict(
        stage_pair=key,
        clock_loss=float(clock.detach()),
        **{k: float(v.detach()) for k, v in parts.items()},
    )


def joint_observed(flow, codec, prepared, assets, config, rng, assigner, device):
    i, j = sample_pair(len(prepared["times"]), rng)
    reference, target = draw_pair(assets, i, j, config["particles"], rng, device)
    R = torch.as_tensor(
        Rotation.random(random_state=rng).as_matrix(), device=device, dtype=reference.dtype
    )
    reference[:, -3:] = reference[:, -3:] @ R
    target["Z"] = target["Z"] @ R
    scale = torch.as_tensor(prepared["scale"], device=device)
    initial = torch.cat((reference[:, :-3] / scale, reference[:, -3:]), -1)
    predicted, logw, _ = decode_integrate(
        flow, initial, float(prepared["times"][i]), float(prepared["times"][j]), assigner, config, True
    )
    X = codec.sample(predicted, float(prepared["times"][j]), flow.input.clock, True)
    observation = torch.cat((X, predicted[:, -3:]), -1)
    parts = components(observation, target, reference, logw, assets, i, j, rng)
    loss, groups = combine(parts, assets["normalizers"][f"{i}_{j}"])
    age, branch = flow.input.clock(X / scale)
    with torch.no_grad():
        initial_age, initial_branch = flow.input.clock(initial[:, :-3])
        real_age, real_branch = flow.input.clock(target["X"] / scale)
        confidence = 1 + (initial_branch * initial_branch.clamp_min(1e-8).log()).sum(1) / math.log(
            branch.shape[1]
        )
    w = logw.softmax(0)
    clock = (confidence * (initial_age[:, 0] - age[:, 0] - 0.02).clamp_min(0).square()).mean()
    clock = (
        clock
        + ((w[:, None] * branch).sum(0) - real_branch.mean(0)).square().mean()
        + ((w * age[:, 0]).sum() - real_age.mean()).square()
    )
    reconstruction, _ = codec.reconstruction_loss(
        torch.cat((target["X"] / scale, target["Z"]), -1), float(prepared["times"][j]), flow.input.clock
    )
    loss = (
        loss + 0.1 * clock + 0.01 * (w * (w * len(w)).clamp_min(1e-8).log()).sum() + 0.1 * reconstruction
    )
    return loss, dict(
        stage_pair=f"{i}_{j}",
        metric_losses={k: float(v.detach()) for k, v in parts.items()},
        normalized_groups={k: float(v.detach()) for k, v in groups.items()},
        clock_loss=float(clock.detach()),
        decoder_reconstruction=float(reconstruction.detach()),
    )
