"""Read only .X and spatial_3D; select rows before densifying expression."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse


@dataclass
class Stage:
    path: str
    time: float
    X: np.ndarray
    S: np.ndarray
    rows: np.ndarray
    labels: np.ndarray
    total_cells: int


def panel_from_file(path):
    genes = Path(path).read_text().splitlines()
    if not genes or len(set(genes)) != len(genes) or any(not g.strip() for g in genes):
        raise ValueError("Panel must contain unique nonempty gene names")
    return genes


def load_stage(spec, genes, max_cells=None, seed=42):
    a = ad.read_h5ad(spec["path"], backed="r")
    try:
        if not a.var_names.is_unique or a.n_obs < 4:
            raise ValueError("Stages need unique genes and at least four cells")
        idx = a.var_names.get_indexer(genes)
        if (idx < 0).any():
            raise ValueError(f"{spec['path']}: missing panel genes")
        if "spatial_3D" not in a.obsm:
            raise ValueError(f"{spec['path']}: missing spatial_3D")
        n = a.n_obs
        size = n if max_cells is None else min(n, max_cells)
        rows = np.sort(np.random.default_rng(seed).choice(n, size, replace=False))
        # HDF5 sparse slicing supports sorted rows; column reordering happens in memory.
        X = a.X[rows]
        X = X[:, idx]
        X = X.toarray() if sparse.issparse(X) else np.asarray(X)
        S = np.asarray(a.obsm["spatial_3D"][rows, :3], dtype=np.float32)
        X = np.asarray(X, dtype=np.float32)
        if S.shape != (len(rows), 3) or not np.isfinite(S).all():
            raise ValueError("Coordinates must be finite and have three columns")
        if not np.isfinite(X).all() or (X < 0).any():
            raise ValueError(".X must be finite, nonnegative, already log-normalized")
        labels = a.obs["celltype"].astype(str).to_numpy()[rows]
        return Stage(str(Path(spec["path"]).resolve()), float(spec["time"]), X, S, rows, labels, n)
    finally:
        a.file.close()


def load_stages(specs, genes, max_cells=None, seed=42):
    times = np.asarray([s["time"] for s in specs], dtype=float)
    if len(times) < 2 or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError("Need >=2 strictly increasing finite stage times")
    return [load_stage(s, genes, max_cells, seed + i) for i, s in enumerate(specs)], genes
