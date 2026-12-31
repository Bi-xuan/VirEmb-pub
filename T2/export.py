"""Generate and validate the P3 file without loading any target observations."""

import hashlib
import json

import numpy as np
import torch

from .data import load_stage
from .dynamics import integrate
from .geometry import normalize_shape
from .niches import NicheAssigner
from .restore import restore
from .spec import POLICY
from .utils import ROOT, sha256, versions, write


def validate_output(a, genes, min_cells=1, max_cells=None):
    if list(a.var_names) != list(genes) or not a.obs_names.is_unique:
        raise ValueError("Wrong gene order or nonunique generated identifiers")
    if a.n_obs < min_cells or (max_cells is not None and a.n_obs > max_cells):
        raise ValueError("Cell count outside the requested contract")
    if a.X.dtype != np.float32 or not np.isfinite(a.X).all() or (a.X < 0).any():
        raise ValueError("Expression must be finite nonnegative float32")
    S = np.asarray(a.obsm.get("spatial_3D"))
    if S.shape != (a.n_obs, 3) or not np.isfinite(S).all():
        raise ValueError("Expected finite (n,3) coordinates")


def source_index(times, target):
    times = np.asarray(times, float)
    i = int(np.searchsorted(times, target, side="right") - 1)
    if i < 0 or i >= len(times) - 1 or not times[i] < target < times[i + 1]:
        raise ValueError("Target must be strictly inside an observed bracket")
    return i


def generate(ck, device, data, seed=42, count=2000):
    if ck["format_version"] != "model_T2.final.v1" or ck["codec"] is None:
        raise ValueError("Final sparse model required")
    prepared, encoder, flow, codec = restore(ck, device)
    config = ck["config"]
    times = [s["time"] for s in config["stages"]]
    if times != POLICY["training_times"]:
        raise ValueError("Four-stage boundary mismatch")
    i = source_index(times, 7.75)
    spec = config["stages"][i]
    source = data / "E7.5.h5ad"
    if sha256(source) != ck["input_hashes"][spec["path"]]:
        raise ValueError("Observed source changed")
    stage = load_stage({**spec, "path": str(source)}, prepared["genes"], count, seed)
    Z = ((stage.S - prepared["centers"][i]) / prepared["radii"][i]) @ prepared["rotations"][i]
    state = torch.as_tensor(np.c_[stage.X / prepared["scale"], Z].astype(np.float32), device=device)
    assigner = NicheAssigner(
        encoder, prepared["niche_centers"], config["neighbors"], config["max_niche_cells"], device
    )
    t0 = float(prepared["times"][i])
    t1 = (7.75 - config["time_origin"]) / config["time_scale"]
    generator = torch.Generator(device=device).manual_seed(seed + 10000)
    flow.eval()
    codec.eval()
    with torch.no_grad():
        state, logw, info = integrate(flow, state, t0, t1, assigner, config)
        X = codec.sample(state, t1, flow.input.clock, False, generator).cpu().numpy()
    w = logw.softmax(0).cpu().numpy().astype(float)
    w /= w.sum()
    positions = (np.arange(count) + np.random.default_rng(seed).random()) / count
    ids = np.minimum(np.searchsorted(np.cumsum(w), positions), count - 1)
    radius = float(np.exp(np.interp(7.75, times, np.log(prepared["radii"]))))
    S = normalize_shape(state.cpu().numpy()[ids, -3:])[0] * radius
    return (
        X[ids].astype(np.float32),
        S.astype(np.float32),
        dict(
            source_time=times[i],
            source_index=i,
            target_time=7.75,
            source_rows=stage.rows.tolist(),
            prediction_seed=seed,
            context_particles=count,
            radius=radius,
            radius_rule=POLICY["radius"],
            ess=float(1 / (w * w).sum()),
            distinct_particles=int(len(np.unique(ids))),
            integration=info,
        ),
    )


def check_contract(a, contract, genes):
    board = contract["board"]
    if (
        board["key"] != "T2:embryo:test_interp"
        or len(genes) != board["n_genes"]
        or board["n_genes"] != 497
    ):
        raise ValueError("Wrong board contract")
    validate_output(a, genes, board["min_cells"], board["max_cells"])
    if "celltype" in a.obs:
        raise ValueError("Export should not contain training labels")
    return dict(
        status="PASS",
        board=board["key"],
        cells=a.n_obs,
        genes=a.n_vars,
        gene_order_exact=True,
        expression_dtype=str(a.X.dtype),
        expression_finite=True,
        expression_nonnegative=True,
        coordinates=list(a.obsm["spatial_3D"].shape),
        target_truth_read=False,
        scope="Exact public board schema and bounds; no hidden test scoring or portal upload",
    )


def export_checkpoint(path, out, device, smoke, data):
    import anndata as ad
    import pandas as pd

    ck = torch.load(path, map_location="cpu", weights_only=True)
    if smoke != ck["config"]["smoke"]:
        raise ValueError("Check run mode")
    if not smoke and (ck["phase"] != "joint" or ck["step"] != POLICY["joint_updates"]):
        raise ValueError("Export only the preselected final checkpoint")
    out.mkdir(parents=True, exist_ok=True)
    target = out / "T2_embryo_E7.75.h5ad"
    if target.exists() and (out / "manifest.json").exists():
        manifest = json.loads((out / "manifest.json").read_text())
        if manifest["checkpoint_sha256"] != sha256(path) or manifest["output_sha256"] != sha256(target):
            raise ValueError("Existing export differs")
        return manifest
    contract = json.loads((ROOT / "submission_contract.json").read_text())
    panel_bytes = (ROOT / "test.genes.txt").read_bytes()
    if not hashlib.sha256(panel_bytes).hexdigest().startswith(contract["board"]["genes_sha256"]):
        raise ValueError("Public panel hash mismatch")
    genes = panel_bytes.decode().splitlines()
    training = list(ck["prepared"]["genes"])
    index = [training.index(g) for g in genes]
    X, S, metadata = generate(ck, device, data)
    a = ad.AnnData(
        X=X[:, index],
        var=pd.DataFrame(index=genes),
        obs=pd.DataFrame(index=[f"pred_{i:07d}" for i in range(len(X))]),
    )
    a.obsm["spatial_3D"] = S
    validation = check_contract(a, contract, genes)
    temp = out / "prediction.tmp.h5ad"
    a.write_h5ad(temp, compression="gzip")
    temp.replace(target)
    loaded = ad.read_h5ad(target)
    check_contract(loaded, contract, genes)
    manifest = dict(
        task="T2",
        setting="embryo",
        board="T2:embryo:test_interp",
        training_times=POLICY["training_times"],
        training_input_hashes=ck["input_hashes"],
        training_panel_genes=len(training),
        export_panel_genes=len(genes),
        excluded_training_only_genes=[g for g in training if g not in genes],
        expression_scale="Released log-normalized units; no second normalization",
        checkpoint=str(path),
        checkpoint_sha256=sha256(path),
        output=str(target),
        output_sha256=sha256(target),
        policy=POLICY,
        versions=versions(),
        validation=validation,
        smoke_only=smoke,
        **metadata,
    )
    write(out / "validation.json", validation)
    write(out / "manifest.json", manifest)
    return manifest
