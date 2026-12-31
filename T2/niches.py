"""Masked-neighbor representation learning [direct], 3D refresh/caps [extensions]."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from torch import nn


def neighbor_indices(Z, k):
    if len(Z) < 2:
        raise ValueError("Neighborhoods need at least two particles")
    indices = (
        NearestNeighbors(n_neighbors=min(k + 1, len(Z))).fit(Z).kneighbors(Z, return_distance=False)
    )
    # Remove by identity, not distance: duplicate coordinates are allowed.
    return np.stack([r[r != i][: min(k, len(Z) - 1)] for i, r in enumerate(indices)])


class NeighborhoodEncoder(nn.Module):
    def __init__(self, genes, width, heads, types=1):
        super().__init__()
        self.project = nn.Linear(genes, width)
        self.layers = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, heads, width * 2, dropout=0, batch_first=True),
            num_layers=2,
            enable_nested_tensor=False,
        )
        self.query = nn.Parameter(torch.randn(width) * 0.02)
        self.types = nn.Embedding(types, width)
        self.decode = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, genes * 2))

    def encode(self, neighbors):
        h = self.layers(self.project(neighbors))
        weights = (h @ self.query / h.shape[-1] ** 0.5).softmax(1)
        return (h * weights[..., None]).sum(1)

    def reconstruction_loss(self, neighbors, reference, types):
        z = self.encode(neighbors)
        mean, variance = self.decode(torch.cat((z, self.types(types)), -1)).chunk(2, -1)
        variance = F.softplus(variance) + 1e-4
        return 0.5 * (((reference - mean) ** 2 / variance) + variance.log()).mean()


@torch.no_grad()
def embeddings(encoder, X, Z, k, device, chunk=128):
    encoder.eval()
    neighbors = neighbor_indices(Z, k)
    outputs = []
    for start in range(0, len(X), chunk):
        values = torch.as_tensor(X[neighbors[start : start + chunk]], dtype=torch.float32, device=device)
        outputs.append(encoder.encode(values).cpu().numpy())
    return np.concatenate(outputs)


def fit_niches(stages, shapes, config, device):
    labels = sorted({str(x) for x in np.concatenate([s.labels for s in stages])})
    encoder = NeighborhoodEncoder(len(stages[0].X[0]), config["width"], config["heads"], len(labels)).to(
        device
    )
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=config["learning_rate"])
    graphs = [neighbor_indices(z, config["neighbors"]) for z in shapes]
    label_map = {label: i for i, label in enumerate(labels)}
    rng = np.random.default_rng(config["seed"] + 300)
    history = []
    for step in range(config["niche_steps"]):
        i = int(rng.integers(len(stages)))
        stage = stages[i]
        rows = rng.integers(len(stage.X), size=min(64, config["particles"]))
        encoder.train()
        loss = encoder.reconstruction_loss(
            torch.as_tensor(stage.X[graphs[i][rows]], device=device),
            torch.as_tensor(stage.X[rows], device=device),
            torch.as_tensor([label_map[x] for x in stage.labels[rows]], device=device),
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(encoder.parameters(), config["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        history.append(float(loss.detach().cpu()))
    representations = np.concatenate(
        [embeddings(encoder, s.X, z, config["neighbors"], device) for s, z in zip(stages, shapes)]
    )
    k = min(config["niche_clusters"], len(representations))
    centers = KMeans(k, random_state=config["seed"], n_init=10).fit(representations).cluster_centers_
    encoder.eval()
    encoder.requires_grad_(False)
    return encoder, centers.astype(np.float32), labels, history


class NicheAssigner:
    def __init__(self, encoder, centers, neighbors, max_niche_cells, device):
        self.encoder, self.centers, self.neighbors = encoder, centers, neighbors
        self.max_niche_cells, self.device = max_niche_cells, device

    def __call__(self, Y):
        A = Y.detach().cpu().numpy() if isinstance(Y, torch.Tensor) else np.asarray(Y)
        X, Z = A[:, :-3], A[:, -3:]
        z = embeddings(self.encoder, X, Z, self.neighbors, self.device)
        labels = ((z[:, None] - self.centers[None]) ** 2).sum(-1).argmin(1)
        graph = neighbor_indices(Z, self.neighbors)
        row = np.repeat(np.arange(len(Z)), graph.shape[1])
        col = graph.ravel()
        keep = labels[row] == labels[col]
        adjacency = coo_matrix(
            (np.ones(keep.sum()), (row[keep], col[keep])), shape=(len(Z), len(Z))
        ).tocsr()
        _, labels = connected_components(adjacency, directed=False)
        # Bound quadratic within-niche attention; split large connected niches spatially.
        final, next_id = np.zeros(len(Z), dtype=np.int64), 0
        for label in np.unique(labels):
            ids = np.flatnonzero(labels == label)
            # Recursive spatial bisection guarantees the cap, including degenerate clouds.
            queue = [ids]
            while queue:
                ids = queue.pop()
                if len(ids) > self.max_niche_cells:
                    axis = np.ptp(Z[ids], axis=0).argmax()
                    ids = ids[np.argsort(Z[ids, axis], kind="stable")]
                    queue.extend((ids[: len(ids) // 2], ids[len(ids) // 2 :]))
                else:
                    final[ids] = next_id
                    next_id += 1
        return torch.as_tensor(final, device=self.device)
