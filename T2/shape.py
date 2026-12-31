"""Bounded spatial correction with exact radius preservation and no expression path."""

import math

import numpy as np
import torch
from torch import nn


def canonical(Z):
    """Official NumPy-SVD convention, detached axes; differentiable center/radius."""
    A = Z.detach().cpu().numpy().astype(float)
    A = A - A.mean(0)
    _, _, Vt = np.linalg.svd(A - A.mean(0), full_matrices=False)
    axes = torch.as_tensor(Vt.T, device=Z.device, dtype=Z.dtype)
    centered = Z - Z.mean(0)
    radius = centered.square().sum(1).mean().clamp_min(1e-12).sqrt()
    return centered @ axes / radius, axes, radius


class ShapeAdapter(nn.Module):
    def __init__(self, times, width=32, limit=0.2):
        super().__init__()
        self.limit = limit
        self.register_buffer("times", torch.as_tensor(times, dtype=torch.float32))
        self.features = nn.Sequential(nn.Linear(4, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.heads = nn.Parameter(torch.zeros(len(times), width + 1))

    def coefficients(self, t):
        t = float(t)
        times = self.times.detach().cpu().numpy()
        i = int(np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2))
        fraction = float(np.clip((t - times[i]) / (times[i + 1] - times[i]), 0, 1))
        return (1 - fraction) * self.heads[i] + fraction * self.heads[i + 1]

    def forward(self, S, t, source_time=None):
        center = S.mean(0)
        Z, axes, radius = canonical(S)
        lam = Z.square().mean(0).detach()
        r2 = Z.square().sum(1, keepdim=True)
        horizon = 0.5 if source_time is None else max(0.0, float(t) - float(source_time))
        duration = Z.new_full(Z.shape, min(horizon / 0.5, 2.0))
        features = torch.stack((Z.square(), r2.expand_as(Z), lam[None, :].expand_as(Z), duration), -1)
        h = self.features(features)
        coef = self.coefficients(t)
        raw = (h * coef[:-1]).sum(-1) / math.sqrt(h.shape[-1]) + coef[-1]
        corrected = Z * torch.exp(self.limit * min(horizon / 0.5, 2.0) * torch.tanh(raw))
        corrected = corrected - corrected.mean(0)
        corrected = corrected / corrected.square().sum(1).mean().clamp_min(1e-12).sqrt()
        return corrected @ axes.T * radius + center


FLIPS = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))


def occupancy(Z, resolution=16, extent=3.0):
    """Exact official binary voxel forward; trilinear occupancy gradient surrogate."""
    coordinate = (Z.clamp(-extent, extent - 1e-9) + extent) / (2 * extent) * resolution
    voxel = coordinate.floor().long().clamp(0, resolution - 1)
    index = (voxel[:, 0] * resolution + voxel[:, 1]) * resolution + voxel[:, 2]
    hard = Z.new_zeros(resolution**3)
    hard[index] = 1
    position = coordinate - 0.5
    lo = position.floor().detach()
    fraction = position - lo
    soft = Z.new_zeros(resolution**3)
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                offset = Z.new_tensor((a, b, c))
                corners = (lo + offset).long().clamp(0, resolution - 1)
                weight = torch.where(offset[None].bool(), fraction, 1 - fraction).prod(1)
                ix = (corners[:, 0] * resolution + corners[:, 1]) * resolution + corners[:, 2]
                soft.scatter_add_(0, ix, weight)
    soft = -torch.expm1(-3 * soft)
    return hard + (soft - soft.detach())


def dice_loss(A, B, resolution=16):
    # Float64 and the official SVD convention keep binary boundaries scorer-compatible.
    Za, _, _ = canonical(A.double())
    Zb, _, _ = canonical(B.double())
    truth = occupancy(Zb, resolution).detach()
    errors = []
    for flip in FLIPS:
        pred = occupancy(Za * Za.new_tensor(flip), resolution)
        errors.append(1 - 2 * (pred * truth).sum() / (pred.sum() + truth.sum()).clamp_min(1))
    return torch.stack(errors).min()


def objective(original, corrected, target, neighbors, rng):
    A, _, _ = canonical(corrected)
    B, _, _ = canonical(target)
    a = rng.integers(len(A), size=(4096, 2))
    b = rng.integers(len(B), size=(4096, 2))
    da = (A[a[:, 0]] - A[a[:, 1]]).square().sum(1).add(1e-10).sqrt().sort().values
    db = (B[b[:, 0]] - B[b[:, 1]]).square().sum(1).add(1e-10).sqrt().sort().values
    d2 = (da - db).abs().mean()
    directions = torch.as_tensor(rng.normal(size=(24, 3)), device=A.device, dtype=A.dtype)
    directions = directions / directions.norm(dim=1, keepdim=True)
    projections = (B @ directions.T).sort(dim=0).values
    sliced = torch.stack(
        [
            ((A * A.new_tensor(f)) @ directions.T).sort(dim=0).values.sub(projections).abs().mean()
            for f in FLIPS
        ]
    ).min()
    before = (original[:, None, :] - original[neighbors]).square().sum(2).add(1e-8).sqrt()
    after = (corrected[:, None, :] - corrected[neighbors]).square().sum(2).add(1e-8).sqrt()
    local = ((after / before).clamp_min(1e-5).log().square()).mean()
    displacement = (corrected - original).square().mean()
    d16 = dice_loss(corrected, target, 16)
    d8 = dice_loss(corrected, target, 8)
    losses = dict(dice16=d16, dice8=d8, d2=d2, sliced=sliced, local=local, displacement=displacement)
    weights = dict(dice16=0.7, dice8=0.3, d2=0.3, sliced=0.3, local=0.5, displacement=0.05)
    return sum(weights[k] * v for k, v in losses.items()), {
        k: float(v.detach()) for k, v in losses.items()
    }
