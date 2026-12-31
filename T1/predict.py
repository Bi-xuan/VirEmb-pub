"""Nine-member extrapolation with within-type depth selection and count rounding."""
import json
import re

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy import sparse

from .counts import Head, _expected
from .data import GENES, ROOT, Stage, inputs
from .model import integrate
from .train import load_flow, members

FILENAME = "e125_tau03_mix9_1.5day_most_cm1.5_tau0_deep70.h5ad"
CLASSES = {
    "CM": ["OFT-CM", "RV-CM", "LV-CM", "SV-CM", "AVC-CM", "IFT-CM"],
    "Endo": ["Endocardium-1", "Endocardium-2"],
}
TECHNICAL = re.compile(
    r"^Hb[abqz]|^mt-|^Rp[ls]|^(Xist|Tsix|Ddx3y|Eif2s3y|Kdm5d|Uty|Gm42418|AY036118|Malat1)$"
)


def choose_rows(labels, scale, n):
    factors = json.loads((ROOT / "label_weights.json").read_text())
    if not set(factors) <= set(labels):
        raise ValueError("Missing E10.5 cell types")
    p = np.array([float(factors.get(label, 1.0)) for label in labels])
    idx = np.sort(np.random.default_rng([11, 0]).choice(len(labels), n, replace=False, p=p / p.sum()))
    depth = 1e4 / scale
    rng = np.random.default_rng([37, 0])
    parts = []
    for label in np.unique(labels[idx]):
        need = int((labels[idx] == label).sum())
        rows = np.flatnonzero(labels == label)
        order = rows[np.argsort(-depth[rows])]
        parts.append(rng.choice(order[: max(need, int(np.ceil(0.7 * len(rows))))], need, replace=False))
    return np.sort(np.concatenate(parts))


def directions():
    index = {gene: i for i, gene in enumerate(GENES)}
    result = {}
    for key in CLASSES:
        frame = pd.read_csv(ROOT / f"direction_{key}.tsv", sep="\t")
        vec = np.zeros(len(GENES), dtype=np.float32)
        vec[[index[g] for g in frame["gene"]]] = frame["feng_E9.5_to_E14.5"].to_numpy()
        result[key] = vec
    return result


@torch.no_grad()
def forecast(run, stage, idx, scale, width, device, smoke):
    names = members(smoke)
    assignment = np.random.default_rng([29, len(names)]).integers(len(names), size=stage.X.shape[0])
    result = np.empty((len(idx), len(GENES)), dtype=np.float32)
    # Retain original inference batch boundaries, keeping only the selected outputs.
    dest = np.full(stage.X.shape[0], -1)
    dest[idx] = np.arange(len(idx))
    for i, name in enumerate(names):
        model = load_flow(run, name, width, device)
        head = Head(50, len(GENES), (width, width)).to(device).eval()
        head.load_state_dict(torch.load(run / f"{name}_head.pt", map_location="cpu", weights_only=True))
        rows = np.flatnonzero(assignment == i)
        if smoke:
            rows = rows[dest[rows] >= 0]
        for start in range(0, len(rows), 512):
            r = rows[start : start + 512]
            x = torch.from_numpy(stage.batch(r)).to(device)
            z0 = model.vae.encode(x, sample=False)[0]
            zt = integrate(model.forward_field, z0, 2.0, 3.5)
            counts = _expected(head, x, z0, zt, tau=0.0, alpha=1.0).float().cpu().numpy()
            keep = dest[r] >= 0
            result[dest[r[keep]]] = np.log1p(counts[keep] * scale[r[keep], None].astype(np.float32))
        del model, head
    return result


def finalize(pred, stage, idx, scale):
    shifts = directions()
    preserve = np.array([bool(TECHNICAL.match(g)) for g in GENES])
    rng = np.random.default_rng([23, 0])
    blocks = []
    for lo in range(0, len(idx), 128):
        rows = idx[lo : lo + 128]
        values = pred[lo : lo + 128].astype(np.float64)
        for key, names in CLASSES.items():
            values[np.isin(stage.labels[rows], names)] += 0.6 * shifts[key][None, :]
        values[:, preserve] = stage.batch(rows)[:, preserve]
        c = np.expm1(np.clip(values, 0, None)) / scale[rows, None]
        k = np.floor(c)
        k += rng.random(c.shape) < (c - k)
        totals = k.sum(1, keepdims=True)
        if (totals <= 0).any() or not np.isfinite(totals).all():
            raise ValueError("Invalid count total")
        blocks.append(sparse.csr_matrix(np.log1p(1e4 * k / totals).astype(np.float32)))
    return sparse.vstack(blocks, format="csr")


def export(data, run, width, device, smoke):
    stage = Stage(inputs(data)[-1], 44)
    scale = np.expm1(np.minimum.reduceat(stage.X.data, stage.X.indptr[:-1])).astype(np.float64)
    idx = choose_rows(stage.labels, scale, 638 if smoke else 5118)
    pred = forecast(run, stage, idx, scale, width, device, smoke)
    matrix = finalize(pred, stage, idx, scale)
    result = ad.AnnData(
        X=matrix,
        obs=pd.DataFrame(index=[f"pred_{i:06d}" for i in range(len(idx))]),
        var=pd.DataFrame(index=pd.Index(GENES)),
    )
    path = run / ("smoke.h5ad" if smoke else FILENAME)
    result.write_h5ad(path, compression="gzip")
    print(f"Wrote {path} {result.shape}", flush=True)
