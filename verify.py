"""Validate a prediction and compare its numerical arrays with the submitted result."""
import argparse
import hashlib
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse

# Fingerprints of the submitted float32 arrays, independent of HDF5 compression.
EXPECTED = {
    "T1": {"X": "0c7f05d1effe5735054bca8ff810d6166bc98577c2dacc43f28e6b33836b52e7"},
    "T2": {
        "X": "220a7925cd16893c9f308ec319f5c16a5a5e979bdf802d1aac02902ec2946c71",
        "spatial_3D": "f42176773873bde74f324b01e11f0446a361a3d2052f58509aa56fe82aa3d6ee",
    },
}


def check(task, path, smoke):
    panel = "genes.txt" if task == "T1" else "test.genes.txt"
    genes = (Path(__file__).parent / task / panel).read_text().splitlines()
    n = (638 if smoke else 5118) if task == "T1" else 2000
    a = ad.read_h5ad(path)
    if a.shape != (n, len(genes)) or list(a.var_names) != genes or not a.obs_names.is_unique:
        raise ValueError("Wrong shape, gene order or duplicate observation IDs")
    if a.X.dtype != np.float32 or "celltype" in a.obs:
        raise ValueError("Expected float32 predictions without cell-type labels")
    h = hashlib.sha256()
    detected = 0
    for start in range(0, n, 128):
        x = a.X[start : start + 128]
        if sparse.issparse(x):
            x = x.toarray()
        if not np.isfinite(x).all() or (x < 0).any():
            raise ValueError("Invalid expression values")
        detected += np.count_nonzero(x)
        h.update(np.ascontiguousarray(x, dtype="<f4").tobytes())
    digests = {"X": h.hexdigest()}
    print(f"{task} {a.shape} | nonzero entries {detected:,}")
    if task == "T2":
        s = np.asarray(a.obsm.get("spatial_3D"))
        if s.shape != (n, 3) or s.dtype != np.float32 or not np.isfinite(s).all():
            raise ValueError("Expected finite float32 coordinates, one XYZ row per cell")
        centered = s - s.mean(0, dtype=np.float64)
        print(f"RMS radius {np.sqrt((centered**2).sum(1).mean()):.6f}")
        digests["spatial_3D"] = hashlib.sha256(
            np.ascontiguousarray(s, dtype="<f4").tobytes()
        ).hexdigest()
    print("Format check passed")
    for key, value in digests.items():
        print(key, "SHA-256", value)
    if not smoke:
        print(
            "Exact match to submitted arrays"
            if digests == EXPECTED[task]
            else "Arrays differ from the submission"
        )
    return digests == EXPECTED[task]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=EXPECTED)
    parser.add_argument("path", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--smoke",
        action="store_true",
        help="Check a reduced run without comparing to the full prediction",
    )
    mode.add_argument(
        "--exact", action="store_true", help="Also require identical predictions to exit successfully"
    )
    args = parser.parse_args()
    if not check(args.task, args.path, args.smoke) and args.exact:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
