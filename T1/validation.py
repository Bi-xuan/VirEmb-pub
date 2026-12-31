"""Held-cell diagnostics in a training-fitted space, never leaderboard scores."""
from __future__ import annotations

import numpy as np
import torch
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import euclidean_distances


def fit_basis(stages, seed):
    # Bounded training-only sample; this SVD is a diagnostic, not the encoder.
    rng = np.random.default_rng(seed + 991)
    blocks = [
        sparse.csr_matrix(s.X[rng.choice(s.train_rows, min(512, len(s.train_rows)), replace=False)])
        for s in stages
    ]
    X = sparse.vstack(blocks, format="csr")
    if X.shape[1] == 1:
        return np.ones((1, 1), np.float32)
    dims = min(30, X.shape[1] - 1, X.shape[0] - 1)
    return TruncatedSVD(dims, random_state=seed).fit(X).components_.astype(np.float32)


def population_metrics(pred, truth, basis, reference):
    A, B, R = pred @ basis.T, truth @ basis.T, reference @ basis.T
    d = euclidean_distances(R, squared=True)
    positive = d[d > 0]
    gamma = 1 / max(float(np.median(positive)) if len(positive) else 1, 1e-8)
    mmds = []
    if min(len(A), len(B)) > 1:
        aa = euclidean_distances(A, squared=True)
        bb = euclidean_distances(B, squared=True)
        ab = euclidean_distances(A, B, squared=True)
        for scale in (0.25, 0.5, 1, 2, 4):
            ka, kb, kab = (
                np.exp(-gamma * scale * aa),
                np.exp(-gamma * scale * bb),
                np.exp(-gamma * scale * ab),
            )
            mmds.append(
                float(
                    (ka.sum() - np.trace(ka)) / (len(A) * (len(A) - 1))
                    + (kb.sum() - np.trace(kb)) / (len(B) * (len(B) - 1))
                    - 2 * kab.mean()
                )
            )

    return float(np.mean(mmds))


@torch.no_grad()
def reconstruction_mmd(model, stages, basis, device):
    rng = np.random.default_rng(12026)
    scores = []
    model.eval()
    for i, stage in enumerate(stages):
        rows = rng.choice(stage.val_rows, min(512, len(stage.val_rows)), replace=False)
        train = rng.choice(stage.train_rows, min(512, len(stage.train_rows)), replace=False)
        if i:
            prev = stages[i - 1].val_rows
            # Preserve the validation sampler's draw order across stages.
            rng.choice(prev, min(512, len(prev)), replace=False)
        truth = stage.batch(rows)
        reference = stage.batch(train)
        pred = np.concatenate(
            [
                model.vae(torch.from_numpy(truth[j : j + 64]).to(device), sample=False)[0].cpu().numpy()
                for j in range(0, len(rows), 64)
            ]
        )
        scores.append(population_metrics(pred, truth, basis, reference))
    model.train()
    return sum(scores) / len(scores)
