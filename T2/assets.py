"""Immutable statistics fitted exclusively on the four observed training stages."""
from __future__ import annotations

import fcntl
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from .data import load_stage
from .spec import POLICY, stage_pairs
from .utils import numpy_tree, sha256, tensor_tree, write


def fit_space(X, seed):
    pca = PCA(n_components=min(30, X.shape[1]), random_state=0).fit(X)
    ids = np.random.default_rng(seed).choice(len(X), min(2000, len(X)), replace=False)
    features = pca.transform(X[ids])
    d = cdist(features, features, "sqeuclidean")
    positive = d[d > 0]
    gamma = 1 / (float(np.median(positive)) + 1e-9) if len(positive) else 1.0
    return dict(
        mean=pca.mean_.astype(np.float32), components=pca.components_.astype(np.float32), gamma=gamma
    )


def draw_pair(assets, i, j, count, rng, device):
    def draw(stage):
        bank = assets["stages"][stage]
        ids = rng.choice(len(bank["X"]), count, replace=False)
        return {k: torch.as_tensor(bank[k][ids], device=device) for k in ("X", "Z", "profiles")}

    source, target = draw(i), draw(j)
    reference = torch.cat((source["X"], source["Z"]), -1)
    return reference, target


def build_assets(prepared, config, base_sha, device):
    import score_h5ad

    from .losses import components

    score_h5ad._load_task_metrics("T2")
    from common.core_metrics import de_genes

    root = Path(config["output_dir"]) / "assets"
    root.mkdir(parents=True, exist_ok=True)
    path = root / "training.pt"
    with (root / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data_hashes = {str(s["time"]): sha256(s["path"]) for s in config["stages"]}
        signature = dict(
            base_sha256=base_sha,
            training_hashes=data_hashes,
            policy=POLICY,
            implementation={
                name: sha256(Path(__file__).with_name(name))
                for name in ("assets.py", "losses.py", "decoder.py")
            },
        )
        if path.exists():
            result = numpy_tree(torch.load(path, map_location="cpu", weights_only=True))
            if result["signature"] != signature:
                raise ValueError("Training-statistics cache changed")
            return result, sha256(path)
        if [s["time"] for s in config["stages"]] != [6.75, 7.25, 7.5, 8.0]:
            raise ValueError("Training-only boundary violated")
        rng = np.random.default_rng(20261125)
        g = len(prepared["genes"])
        first = rng.integers(g, size=8192)
        second = rng.integers(g - 1, size=8192)
        second += second >= first
        pairs = np.c_[first, second].astype(np.int64)
        result = dict(
            signature=signature, stages=[], spaces=[], means=[], variograms=[], DE={}, css_pairs=pairs
        )
        for i, spec in enumerate(config["stages"]):
            stage = load_stage(spec, prepared["genes"], 1024 if config["smoke"] else None)
            X = stage.X
            Z = (
                ((stage.S - prepared["centers"][i]) / prepared["radii"][i]) @ prepared["rotations"][i]
            ).astype(np.float32)
            neighbors = NearestNeighbors(n_neighbors=15).fit(Z).kneighbors(Z, return_distance=False)
            profiles = np.empty_like(X)
            for start in range(0, len(X), 512):
                profiles[start : start + 512] = X[neighbors[start : start + 512]].mean(1)
            # Full native-stage neighborhoods mirror the official scorer, before MMD subsampling.
            variogram = np.zeros(len(pairs), np.float64)
            for start in range(0, len(X), 256):
                chunk = X[start : start + 256]
                variogram += np.sqrt(np.abs(chunk[:, pairs[:, 0]] - chunk[:, pairs[:, 1]])).sum(
                    0, dtype=np.float64
                )
            result["stages"].append(dict(X=X, Z=Z, profiles=profiles))
            result["spaces"].append(
                dict(expression=fit_space(X, 42 + i), neighborhood=fit_space(profiles, 142 + i))
            )
            result["means"].append(X.mean(0))
            result["variograms"].append((variogram / len(X)).astype(np.float32))
            print(
                json.dumps(dict(event="training_asset_stage", stage=spec["time"], cells=len(X))),
                flush=True,
            )
        for i, j in stage_pairs(len(config["stages"]))[0]:
            up, down, _ = de_genes(result["stages"][j]["X"], result["stages"][i]["X"])
            result["DE"][f"{i}_{j}"] = dict(up=up.tolist(), down=down.tolist())
        result["normalizers"] = {}
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
            torch.manual_seed(20261125)
            with torch.no_grad():
                for i, j in stage_pairs(len(config["stages"]))[0]:
                    values = []
                    for replicate in range(1 if config["smoke"] else 8):
                        reference, target = draw_pair(result, i, j, config["particles"], rng, device)
                        values.append(
                            {
                                k: float(v)
                                for k, v in components(
                                    reference,
                                    target,
                                    reference,
                                    reference.new_zeros(len(reference)),
                                    result,
                                    i,
                                    j,
                                    rng,
                                ).items()
                            }
                        )
                    result["normalizers"][f"{i}_{j}"] = {
                        k: max(abs(float(np.mean([v[k] for v in values]))), 1e-4) for k in values[0]
                    }
                    print(
                        json.dumps(
                            dict(
                                event="loss_normalizers",
                                pair=f"{i}_{j}",
                                values=result["normalizers"][f"{i}_{j}"],
                            )
                        ),
                        flush=True,
                    )
        result["codec_splits"] = []
        for stage in result["stages"]:
            ids = rng.permutation(len(stage["X"]))
            hold = max(512, int(0.1 * len(ids)))
            result["codec_splits"].append(dict(holdout=ids[:hold], fit=ids[hold:]))
        temporary = path.with_suffix(".tmp")
        torch.save(tensor_tree(result), temporary)
        temporary.replace(path)
        write(
            root / "manifest.json",
            dict(
                signature=signature,
                cells=[len(s["X"]) for s in result["stages"]],
                normalizers=result["normalizers"],
                sha256=sha256(path),
                validation_read=False,
            ),
        )
        return result, sha256(path)
