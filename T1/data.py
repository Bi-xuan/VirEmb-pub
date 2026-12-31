"""Official panel and fixed train/validation splits."""
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse

ROOT = Path(__file__).parent
GENES = (ROOT / "genes.txt").read_text().splitlines()
STAGES = ("E8.5", "E9.5", "E10.5")


def inputs(data):
    paths = [data / f"{name}_RNA.h5ad" for name in STAGES]
    if not paths[2].exists():
        paths[2] = data / "eval/E10.5_RNA.h5ad"
    return paths


class Stage:
    def __init__(self, path, seed, smoke=False):
        data = ad.read_h5ad(path)
        if list(data.var_names) != GENES:
            raise ValueError(f"{path}: expected 32,285 genes in the released order")
        self.labels = data.obs["celltype"].astype(str).to_numpy()
        self.X = sparse.csr_matrix(data.X, dtype=np.float32)
        self.X.eliminate_zeros()
        if (
            not np.isfinite(self.X.data).all()
            or (self.X.data < 0).any()
            or (np.diff(self.X.indptr) == 0).any()
        ):
            raise ValueError(f"{path}: invalid expression or empty row")
        if smoke:
            self.X = self.X[:128]
            self.labels = self.labels[:128]
        order = np.random.default_rng(seed).permutation(self.X.shape[0])
        n = max(1, int(0.1 * len(order)))
        self.train_rows = np.sort(order[n:])
        self.val_rows = np.sort(order[:n])

    def batch(self, rows):
        return self.X[rows].toarray()
