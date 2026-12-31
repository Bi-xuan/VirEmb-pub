"""Fixed transport plans and a branch-specific developmental clock."""
from __future__ import annotations

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import (
    connected_components,
    minimum_spanning_tree,
    shortest_path,
)
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from sklearn.decomposition import PCA
from torch import nn

from .model import TissueVelocity
from .paths import sample_path
from .transport import positive_median, sample_chains


def project_plan(plan, a, b, iterations=3000, tolerance=1e-10):
    """KL projection onto explicitly shared positive endpoint masses."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a / a.sum(), b / b.sum()
    kernel = np.log(np.maximum(np.asarray(plan, float), 1e-300))
    u, v = np.zeros(len(a)), np.zeros(len(b))
    for step in range(iterations):
        u = np.log(a) - logsumexp(kernel + v[None], axis=1)
        v = np.log(b) - logsumexp(kernel + u[:, None], axis=0)
        if step % 20 == 0:
            q = np.exp(kernel + u[:, None] + v[None])
            if max(abs(q.sum(1) - a).max(), abs(q.sum(0) - b).max()) < tolerance:
                break
    q = np.exp(kernel + u[:, None] + v[None])
    error = max(abs(q.sum(1) - a).max(), abs(q.sum(0) - b).max())
    if not np.isfinite(q).all() or error > 1e-4:
        raise FloatingPointError(f"Marginal projection failed: {error}")
    # Round the approximate Sinkhorn plan onto the exact transport polytope.
    # Only remove excess first; the remaining nonnegative deficits have equal mass.
    q *= np.minimum(a / q.sum(1), 1)[:, None]
    q *= np.minimum(b / q.sum(0), 1)[None, :]
    da, db = np.maximum(a - q.sum(1), 0), np.maximum(b - q.sum(0), 0)
    mass = da.sum()
    if mass > 1e-15:
        q += da[:, None] * db[None, :] / mass
    if max(abs(q.sum(1) - a).max(), abs(q.sum(0) - b).max()) > 1e-10:
        raise FloatingPointError("Transport rounding failed")
    return q


def make_consistent(prepared):
    plans = prepared["couplings"]
    plans[0] = plans[0] / plans[0].sum()
    for i in range(1, len(plans)):
        plans[i] = project_plan(plans[i], plans[i - 1].sum(0), plans[i].sum(0))
    prepared["initial_couplings"] = [p.copy() for p in plans]
    return [float(abs(plans[i - 1].sum(0) - plans[i].sum(1)).max()) for i in range(1, len(plans))]


def graph_geometry(X, dims=32, neighbors=16):
    pca = PCA(
        n_components=min(dims, X.shape[1], len(X) - 1), svd_solver="randomized", random_state=42
    ).fit(X)
    Z = pca.transform(X)
    distances = cdist(Z, Z)
    distances /= positive_median(distances)
    ids = np.argsort(distances, axis=1)[:, 1 : min(neighbors + 1, len(X))]
    rows = np.repeat(np.arange(len(X)), ids.shape[1])
    graph = csr_matrix(
        (np.maximum(distances[rows, ids.ravel()], 1e-8), (rows, ids.ravel())), shape=distances.shape
    )
    graph = graph.maximum(graph.T)
    components = connected_components(graph, directed=False)[0]
    if components > 1:
        mst = minimum_spanning_tree(np.maximum(distances, 1e-8))
        graph = graph.maximum(mst).maximum(mst.T)
    geodesic = shortest_path(graph, directed=False)
    if not np.isfinite(geodesic).all():
        raise FloatingPointError("Disconnected training manifold")
    return geodesic.astype(np.float32), dict(
        pca_mean=pca.mean_.astype(np.float32),
        pca_components=pca.components_.astype(np.float32),
        original_components=int(components),
        mst_bridges_required=bool(components > 1),
    )


def clock_targets(prepared, terminal_labels):
    labels = sorted(set(map(str, terminal_labels)))
    last = np.eye(len(labels), dtype=np.float32)[[labels.index(str(k)) for k in terminal_labels]]
    probabilities = [last]
    for p in reversed(prepared["initial_couplings"]):
        probabilities.insert(0, (p / p.sum(1, keepdims=True)) @ probabilities[0])
    X = np.concatenate([y[r, :-3] for y, r in zip(prepared["states"], prepared["rows"])])
    geometry, metadata = graph_geometry(X)
    B = np.concatenate(probabilities).astype(np.float32)
    n0, nlast = len(probabilities[0]), len(last)
    age = np.zeros(len(X), np.float32)
    for k in range(len(labels)):
        roots = np.argsort(-probabilities[0][:, k], kind="stable")[: min(4, n0)]
        distance = geometry[roots].min(0)
        endpoint = distance[-nlast:][last[:, k] > 0]
        normalizer = max(float(np.quantile(endpoint, 0.9)), 0.1)
        age += B[:, k] * np.clip(distance / normalizer, 0, 1)
    return (
        X,
        B,
        age,
        geometry,
        dict(
            metadata,
            branch_names=labels,
            note="Terminal annotation-derived soft fate proxies and graph pseudotime, not lineage tracing or measured age",
        ),
    )


class Clock(nn.Module):
    def __init__(self, genes, branches, width=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(genes, width), nn.SiLU(), nn.Linear(width, branches + 1))

    def forward(self, X):
        h = self.net(X)
        return h[:, :1].sigmoid(), h[:, 1:].softmax(-1)


def fit_clock(X, B, age, device, steps=500):
    model = Clock(X.shape[1], B.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    X, B, age = [torch.as_tensor(a, device=device) for a in (X, B, age[:, None])]
    history = []
    for step in range(steps):
        ids = torch.randint(len(X), (256,), device=device)
        a, p = model(X[ids])
        loss = torch.nn.functional.smooth_l1_loss(a, age[ids])
        loss = loss + (B[ids] * (B[ids].clamp_min(1e-8).log() - p.clamp_min(1e-8).log())).sum(1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step + 1 == steps:
            history.append(dict(step=step + 1, loss=float(loss.detach())))
    model.eval().requires_grad_(False)
    return model, history


class DevelopmentalInput(nn.Module):
    def __init__(self, genes, width, clock, branches):
        super().__init__()
        self.genes, self.clock = genes, clock
        self.net = nn.Sequential(
            nn.Linear(genes + 3 + branches + 1, width), nn.SiLU(), nn.LayerNorm(width)
        )

    def forward(self, Y):
        age, probabilities = self.clock(Y[:, : self.genes])
        return self.net(torch.cat((Y, age, probabilities), -1))


def build_flow(config, prepared, clock=None):
    model = TissueVelocity(
        len(prepared["genes"]),
        width=config["width"],
        heads=config["heads"],
        repeats=config["repeats"],
        population=config["population"],
    )
    if clock is not None:
        model.input = DevelopmentalInput(
            len(prepared["genes"]), config["width"], clock, prepared["clock_branches"]
        )
    return model


def draw_reference(prepared, config, rng, count=None):
    count = config["particles"] if count is None else count
    chain = sample_chains(prepared["rows"], prepared["couplings"], count, rng)
    knots = np.stack([state[ids] for state, ids in zip(prepared["states"], chain)])
    t = float(rng.uniform(prepared["times"][0], prepared["times"][-1]))
    Y, U = sample_path(prepared["times"], knots, t, rng, config["noise_x"], config["noise_z"])
    return Y, U, t


def teacher_weight(step):
    return 1.0 if step <= 1000 else max(0.1, 1.0 - 0.9 * (step - 1000) / 2000)
