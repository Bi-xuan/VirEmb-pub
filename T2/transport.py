"""Landmark semi-balanced entropic FGW and sequential multi-stage chain sampling.

The target marginal is fixed, the source marginal has a KL penalty. The solver
uses linearized structural costs and a monotone line search, not nearest-neighbor
matching. All transport arithmetic is float64 on bounded landmark sets.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from sklearn.decomposition import PCA


def positive_median(A):
    p = A[A > 1e-10]
    return float(np.median(p)) if len(p) else 1.0


def _kl(p, q):
    return float(np.sum(np.where(p > 0, p * np.log(np.maximum(p, 1e-300) / q), 0) - p + q))


def _sinkhorn(cost, a, b, epsilon, relaxation, iterations):
    kernel = -cost / epsilon + np.log(a)[:, None] + np.log(b)[None, :]
    u, v = np.zeros_like(a), np.zeros_like(b)
    rho = relaxation / (relaxation + epsilon)
    for _ in range(iterations):
        u = rho * (np.log(a) - logsumexp(kernel + v[None, :], axis=1))
        v = np.log(b) - logsumexp(kernel + u[:, None], axis=0)
    return np.exp(kernel + u[:, None] + v[None, :])


def semi_balanced_fgw(
    X0,
    X1,
    Z0,
    Z1,
    alpha=0.6,
    epsilon=0.08,
    relaxation=1.0,
    outer_steps=15,
    sinkhorn_steps=100,
    source_mass=None,
    seed=42,
):
    if not 0 <= alpha <= 1 or epsilon <= 0 or relaxation <= 0 or outer_steps < 1 or sinkhorn_steps < 1:
        raise ValueError("Invalid transport parameters")
    n, m = len(X0), len(X1)
    a = np.full(n, 1 / n) if source_mass is None else np.asarray(source_mass, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all() or (a <= 0).any():
        raise ValueError("Source masses must be positive")
    a = a / a.sum()
    b = np.full(m, 1 / m)
    C = cdist(X0, X1, "sqeuclidean")
    C /= positive_median(C)
    D0, D1 = cdist(Z0, Z0, "sqeuclidean"), cdist(Z1, Z1, "sqeuclidean")
    # Estimate the median four-index structural cost without an n^2*m^2 tensor.
    rng = np.random.default_rng(seed)
    d = (
        D0[rng.integers(n, size=10000), rng.integers(n, size=10000)]
        - D1[rng.integers(m, size=10000), rng.integers(m, size=10000)]
    ) ** 2
    scale = positive_median(d)

    def structural(P):
        return (
            np.maximum(
                ((D0**2) @ P.sum(1))[:, None] + ((D1**2) @ P.sum(0))[None, :] - 2 * D0 @ P @ D1.T, 0
            )
            / scale
        )

    prior = a[:, None] * b[None, :]

    def objective(P):
        return (
            alpha * np.sum(C * P)
            + (1 - alpha) * np.sum(structural(P) * P)
            + epsilon * _kl(P, prior)
            + relaxation * _kl(P.sum(1), a)
        )

    P = _sinkhorn(alpha * C, a, b, epsilon, relaxation, sinkhorn_steps)
    history = [float(objective(P))]
    for _ in range(outer_steps):
        Q = _sinkhorn(
            alpha * C + 2 * (1 - alpha) * structural(P), a, b, epsilon, relaxation, sinkhorn_steps
        )
        accepted = False
        for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
            candidate = (1 - fraction) * P + fraction * Q
            value = float(objective(candidate))
            if value <= history[-1] + 1e-10:
                change = np.max(np.abs(candidate - P))
                P, accepted = candidate, True
                history.append(value)
                break
        if not accepted or change < 1e-9:
            break
    if not np.isfinite(P).all() or (P.sum(1) <= 0).any():
        raise FloatingPointError("Invalid FGW coupling; increase entropic regularization")
    return P, {
        "objective": history,
        "target_marginal_error": float(np.max(np.abs(P.sum(0) - b))),
        "source_marginal_l1": float(np.abs(P.sum(1) - a).sum()),
        "source_prior": "uniform" if source_mass is None else "expression-derived",
    }


def fit_couplings(stages, shapes, config):
    rng = np.random.default_rng(config["seed"])
    rows = [
        np.sort(rng.choice(len(s.X), min(len(s.X), config["landmarks"]), replace=False)) for s in stages
    ]
    training = np.concatenate([s.X[r] for s, r in zip(stages, rows)])
    dims = min(config["matching_dims"], training.shape[1], len(training) - 1)
    pca = PCA(n_components=dims, svd_solver="randomized", random_state=config["seed"]).fit(training)
    features = [pca.transform(s.X[r]) for s, r in zip(stages, rows)]
    couplings, diagnostics = [], []
    for i in range(len(stages) - 1):
        mass = None
        P, info = semi_balanced_fgw(
            features[i],
            features[i + 1],
            shapes[i][rows[i]],
            shapes[i + 1][rows[i + 1]],
            config["transport_alpha"],
            config["transport_epsilon"],
            config["source_relaxation"],
            config["transport_steps"],
            config["sinkhorn_steps"],
            mass,
            config["seed"] + i,
        )
        couplings.append(P)
        diagnostics.append(info)
    return rows, couplings, diagnostics


def sample_chains(rows, couplings, count, rng, start=0, stop=None):
    stop = len(rows) - 1 if stop is None else stop
    if not 0 <= start < stop < len(rows):
        raise ValueError("Invalid chain interval")
    P = couplings[start]
    index = rng.choice(len(rows[start]), count, p=P.sum(1) / P.sum())
    chains = [rows[start][index]]
    for i in range(start, stop):
        P = couplings[i]
        conditional = P[index] / P[index].sum(1, keepdims=True)
        cdf = np.cumsum(conditional, axis=1)
        index = np.minimum((cdf < rng.random((count, 1))).sum(1), P.shape[1] - 1)
        chains.append(rows[i + 1][index])
    return np.stack(chains)
