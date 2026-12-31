"""Differentiable T2-directed surrogates, not the official scoring implementation."""
from __future__ import annotations

import torch


def weights(logw, n, like):
    return like.new_full((n,), 1 / n) if logw is None else logw.softmax(0)


def mmd(A, B, wa=None, wb=None):
    wa = weights(None, len(A), A) if wa is None else wa
    wb = weights(None, len(B), B) if wb is None else wb
    pooled = torch.cat((A.detach(), B.detach()))
    d = torch.cdist(pooled, pooled).square()
    positive = d[d > 1e-8]
    bandwidth = positive.median().clamp_min(1e-4) if len(positive) else A.new_tensor(1.0)
    aa, bb, ab = torch.cdist(A, A).square(), torch.cdist(B, B).square(), torch.cdist(A, B).square()
    out = A.new_zeros(())
    for scale in (0.25, 0.5, 1.0, 2.0, 4.0):
        out = out + wa @ torch.exp(-aa / (bandwidth * scale)) @ wa
        out = out + wb @ torch.exp(-bb / (bandwidth * scale)) @ wb
        out = out - 2 * wa @ torch.exp(-ab / (bandwidth * scale)) @ wb
    return out / 5


def soft_rank(x):
    temp = x.detach().std().clamp_min(0.05) * 0.2
    return torch.sigmoid((x[:, None] - x[None, :]) / temp).mean(1)


def residual_rank(x, reference):
    x, r = soft_rank(x), soft_rank(reference).detach()
    x, r = x - x.mean(), r - r.mean()
    return x - r * ((x @ r) / r.square().sum().clamp_min(1e-6))


def variogram(X, w, pairs):
    diff = (X[:, pairs[:, 0]] - X[:, pairs[:, 1]]).square().add(1e-6).pow(0.25)
    return w @ diff


def normalized_shape(Z, w):
    Z = Z - w @ Z
    radius = (w @ Z.square().sum(1)).clamp_min(1e-8).sqrt()
    return Z / radius


def shape_cdf(Z, w):
    d = torch.cdist(Z, Z)
    pairweights = w[:, None] * w[None, :]
    pairweights = pairweights * (1 - torch.eye(len(Z), device=Z.device))
    pairweights = pairweights / pairweights.sum().clamp_min(1e-8)
    grid = torch.linspace(0, 6, 32, device=Z.device)
    return (torch.sigmoid((grid[:, None, None] - d[None]) / 0.08) * pairweights[None]).sum((1, 2))


def canonical_shape(Z, w):
    # Stop the gradient through PCA axes; the occupancy surrogate remains piecewise differentiable.
    _, axes = torch.linalg.eigh(((Z * w[:, None]).T @ Z).detach().cpu().double())
    axes = axes.flip(1).to(device=Z.device, dtype=Z.dtype)
    if torch.linalg.det(axes) < 0:
        axes[:, -1] *= -1
    return Z @ axes


def occupancy(Z, w):
    grid = torch.linspace(-3, 3, 8, device=Z.device)
    xyz = torch.cartesian_prod(grid, grid, grid)
    kernel = torch.exp(-torch.cdist(xyz, Z).square() / 0.18)
    return -torch.expm1(-len(Z) * (kernel @ w))


def occupancy_loss(Z, T, w, wt):
    Z, T = canonical_shape(Z, w), canonical_shape(T, wt)
    truth = occupancy(T, wt)
    errors = []
    for signs in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        pred = occupancy(Z * Z.new_tensor(signs), w)
        errors.append(
            1 - (2 * (pred * truth).sum() + 1e-6) / (pred.square().sum() + truth.square().sum() + 1e-6)
        )
    return torch.stack(errors).min()


def scorer_profiles(X, Z):
    """Official T2 kneighbors(coords) includes the query itself among 15 cells."""
    ids = torch.cdist(Z, Z).topk(min(15, len(Z)), largest=False).indices
    return X[ids].mean(1)


def stable_de_loss(X, target, reference, weights):
    """A bounded cosine surrogate avoids a singular gradient at zero predicted change."""
    ref = reference.mean(0)
    pred, truth = weights @ X - ref, target.mean(0) - ref
    a, b = residual_rank(pred, ref), residual_rank(truth, ref)
    denominator = (a.square().sum() + 0.01).sqrt() * (b.square().sum() + 0.01).sqrt()
    direction = 1 - (a @ b) / denominator
    changed = truth.abs() >= 0.25
    signs = (
        torch.nn.functional.softplus(-pred[changed] * truth[changed].sign()).mean()
        if changed.any()
        else pred.sum() * 0
    )
    return torch.nn.functional.smooth_l1_loss(pred, truth) + 0.1 * direction + 0.1 * signs


def group_surrogates(pred, target, reference, logw, scale, rng):
    w = logw.softmax(0)
    X, T = pred[:, :-3] * scale, target[:, :-3] * scale
    Z, Q = normalized_shape(pred[:, -3:], w), normalized_shape(
        target[:, -3:], w.new_full((len(target),), 1 / len(target))
    )
    ia = torch.as_tensor(rng.choice(len(pred), min(512, len(pred)), replace=False), device=pred.device)
    ib = torch.as_tensor(
        rng.choice(len(target), min(512, len(target)), replace=False), device=pred.device
    )
    wa = w[ia] / w[ia].sum()
    wt = w.new_full((len(target),), 1 / len(target))
    pairs = torch.as_tensor(rng.integers(len(scale), size=(1024, 2)), device=pred.device)
    z, q = Z[ia[:256]], Q[ib[:256]]
    wz, wq = w[ia[:256]], wt[ib[:256]]
    wz, wq = wz / wz.sum(), wq / wq.sum()
    # Hard 15-neighbor profiles at full context resolution; scorer convention checked in preflight.
    profiles = scorer_profiles(X, Z)
    truth_profiles = scorer_profiles(T, Q)
    return dict(
        expression_change=stable_de_loss(X, T, reference[:, :-3] * scale, w),
        cell_state_distribution=0.6 * mmd(X[ia] / scale, T[ib] / scale, wa)
        + 0.4 * (variogram(X, w, pairs) - variogram(T, wt, pairs)).square().mean(),
        shape_and_growth=0.5 * (shape_cdf(z, wz) - shape_cdf(q, wq)).square().mean()
        + 0.5 * occupancy_loss(z, q, wz, wq),
        local_organization=mmd(profiles[ia] / scale, truth_profiles[ib] / scale, wa),
    )
