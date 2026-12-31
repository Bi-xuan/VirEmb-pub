"""Fit only the coordinate adapter on the frozen four-stage model."""
import json
import time

import anndata as ad
import numpy as np
import torch

from .data import load_stage
from .dynamics import integrate
from .export import check_contract
from .geometry import normalize_shape
from .niches import NicheAssigner
from .restore import restore
from .shape import ShapeAdapter, objective
from .utils import ROOT, sha256, source_hashes, versions, write

POLICY = dict(
    cache_seeds=[42, 43],
    final_times=[6.75, 7.25, 7.5, 8.0],
    matched_counts=[512, 1024, 2000],
    updates=400,
    artifact="T2_embryo_E7.75_shape_v2.h5ad",
)


def build_cache(run, device):
    path = run / "shape" / "cache.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    base_path = run / "base/joint_complete.pt"
    digest = sha256(base_path)
    if path.exists():
        cache = torch.load(path, map_location="cpu", weights_only=True)
        if cache["base_sha256"] != digest:
            raise ValueError("Base cache mismatch")
        return cache
    ck = torch.load(base_path, map_location="cpu", weights_only=True)
    prepared, encoder, flow, _ = restore(ck, device)
    flow.eval().requires_grad_(False)
    config = ck["config"]
    times = [s["time"] for s in config["stages"]]
    expected = POLICY["final_times"]
    if times != expected:
        raise ValueError("Training time boundary mismatch")
    native = []
    for spec in config["stages"]:
        if sha256(spec["path"]) != ck["input_hashes"][spec["path"]]:
            raise ValueError("Base training input changed")
        stage = load_stage(spec, prepared["genes"])
        native.append(torch.from_numpy(stage.S.copy()))
    assigner = NicheAssigner(
        encoder, prepared["niche_centers"], config["neighbors"], config["max_niche_cells"], device
    )
    count = ck["config"]["particles"]
    examples = []
    with torch.no_grad():
        for i in range(len(times) - 1):
            for j in range(i + 1, len(times)):
                for seed in POLICY["cache_seeds"]:
                    stage = load_stage(config["stages"][i], prepared["genes"], count, seed)
                    Z = ((stage.S - prepared["centers"][i]) / prepared["radii"][i]) @ prepared[
                        "rotations"
                    ][i]
                    state = torch.as_tensor(
                        np.c_[stage.X / prepared["scale"], Z].astype(np.float32), device=device
                    )
                    state, logw, _ = integrate(
                        flow,
                        state,
                        float(prepared["times"][i]),
                        float(prepared["times"][j]),
                        assigner,
                        config,
                    )
                    w = logw.softmax(0).cpu().numpy().astype(float)
                    w /= w.sum()
                    ids = np.minimum(
                        np.searchsorted(
                            np.cumsum(w),
                            (np.arange(count) + np.random.default_rng(seed).random()) / count,
                        ),
                        count - 1,
                    )
                    pred = torch.from_numpy(normalize_shape(state.cpu().numpy()[ids, -3:])[0])
                    examples.append(dict(i=i, j=j, time=times[j], seed=seed, coordinates=pred))
                    print(
                        json.dumps(dict(event="cache", pair=[times[i], times[j]], seed=seed)), flush=True
                    )
    cache = dict(
        base_sha256=digest, times=times, native=native, examples=examples, target_truth_read=False
    )
    torch.save(cache, path)
    return cache


def train_adapter(run, device, smoke):
    steps = 2 if smoke else POLICY["updates"]
    folder = run / "shape"
    folder.mkdir(parents=True, exist_ok=True)
    cache = build_cache(run, device)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = ShapeAdapter(cache["times"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
    history = []
    start = 0
    latest = folder / "latest.pt"
    sources = source_hashes()
    if latest.exists():
        previous = torch.load(latest, map_location="cpu", weights_only=True)
        if previous["source_hashes"] != sources or previous["base_sha256"] != cache["base_sha256"]:
            raise ValueError("Strict resume mismatch")
        model.load_state_dict(previous["adapter"])
        optimizer.load_state_dict(previous["optimizer"])
        start = previous["step"]
        history = previous["history"]
        rng.bit_generator.state = previous["numpy_rng"]
        torch.set_rng_state(previous["torch_rng"])
        torch.cuda.set_rng_state_all(previous["cuda_rng"])
    prepared_native = [a.to(device) for a in cache["native"]]
    examples = cache["examples"]
    probability = np.ones(len(examples))
    last = [
        k
        for k, e in enumerate(examples)
        if (e["i"], e["j"]) == (len(cache["times"]) - 2, len(cache["times"]) - 1)
    ]
    probability[:] = 0.5 / (len(examples) - len(last))
    probability[last] = 0.5 / len(last)
    started = time.monotonic()
    write(
        folder / "launch.json",
        dict(
            steps=steps,
            trainable_parameters=sum(p.numel() for p in model.parameters()),
            policy=POLICY,
            base_sha256=cache["base_sha256"],
            source_hashes=sources,
            device=str(device),
        ),
    )

    def save(step, path):
        state = dict(
            format_version="model_T2.shape_adapter.v1",
            step=step,
            times=cache["times"],
            adapter=model.state_dict(),
            optimizer=optimizer.state_dict(),
            history=history,
            source_hashes=sources,
            base_sha256=cache["base_sha256"],
            policy=POLICY,
            numpy_rng=rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all(),
        )
        temp = path.with_suffix(".tmp")
        torch.save(state, temp)
        temp.replace(path)

    for step in range(start + 1, steps + 1):
        e = examples[int(rng.choice(len(examples), p=probability))]
        n = 64 if smoke else int(rng.choice(POLICY["matched_counts"]))
        source = e["coordinates"][rng.choice(len(e["coordinates"]), n, replace=False)].to(device)
        native = prepared_native[e["j"]]
        target = native[rng.choice(len(native), n, replace=False)]
        corrected = model(source, e["time"], cache["times"][e["i"]])
        with torch.no_grad():
            neighbors = torch.cdist(source, source).topk(9, largest=False).indices[:, 1:]
        loss, parts = objective(source, corrected, target, neighbors, rng)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite spatial adapter loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        record = dict(
            step=step,
            pair=[cache["times"][e["i"]], cache["times"][e["j"]]],
            cells=n,
            loss=float(loss.detach()),
            gradient_norm=float(gradient),
            **parts,
        )
        history.append(record)
        if step % 25 == 0 or smoke:
            print(json.dumps(record), flush=True)
            write(folder / "progress.json", dict(**record, elapsed_seconds=time.monotonic() - started))
        if step % 50 == 0 or step == steps:
            save(step, latest)
    return latest


def apply_adapter(path, coordinates, t, device, source_time):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = ShapeAdapter(ck["times"]).to(device)
    model.load_state_dict(ck["adapter"])
    model.eval()
    with torch.no_grad():
        output = (
            model(torch.as_tensor(coordinates, dtype=torch.float32, device=device), t, source_time)
            .cpu()
            .numpy()
        )
    center = coordinates.mean(0, dtype=np.float64)
    radius = float(np.sqrt(((coordinates - center) ** 2).sum(1).mean()))
    normalized, _, _ = normalize_shape(output)
    output = (normalized * radius + center).astype(np.float32)
    return output


def export_prediction(run, adapter_path, device, smoke):
    out = run / "submission"
    out.mkdir(exist_ok=True)
    ck = torch.load(adapter_path, map_location="cpu", weights_only=True)
    if ck["step"] != (2 if smoke else POLICY["updates"]) or ck["base_sha256"] != sha256(
        run / "base/joint_complete.pt"
    ):
        raise ValueError("Adapter does not match this run")
    baseline = run / "base/T2_embryo_E7.75.h5ad"
    a = ad.read_h5ad(baseline)
    old_X = a.X.copy()
    old_S = a.obsm["spatial_3D"].copy()
    a.obsm["spatial_3D"] = apply_adapter(adapter_path, old_S, 7.75, device, 7.5)
    assert np.array_equal(a.X, old_X)
    genes = (ROOT / "test.genes.txt").read_text().splitlines()
    contract = json.loads((ROOT / "submission_contract.json").read_text())
    validation = check_contract(a, contract, genes)
    path = out / POLICY["artifact"]
    a.write_h5ad(path, compression="gzip")
    loaded = ad.read_h5ad(path)
    check_contract(loaded, contract, genes)
    if not np.array_equal(loaded.X, old_X):
        raise ValueError("Export altered expression")

    def radius(S):
        return float(np.sqrt(((S - S.mean(0, dtype=np.float64)) ** 2).sum(1).mean()))

    old_radius, new_radius = radius(old_S), radius(a.obsm["spatial_3D"])
    if abs(new_radius / old_radius - 1) > 1e-6:
        raise ValueError("Radius preservation failed")
    from sklearn.neighbors import NearestNeighbors

    def nn(S):
        return float(np.median(NearestNeighbors(n_neighbors=2).fit(S).kneighbors(S)[0][:, 1]))

    manifest = dict(
        status="complete",
        policy=POLICY,
        smoke_only=smoke,
        source_prediction_sha256=sha256(baseline),
        base_checkpoint_sha256=sha256(run / "base/joint_complete.pt"),
        output_sha256=sha256(path),
        output=str(path),
        adapter_checkpoint=str(adapter_path),
        adapter_sha256=sha256(adapter_path),
        validation=validation,
        versions=versions(),
        expression_bitwise_unchanged=True,
        old_radius=old_radius,
        new_radius=new_radius,
        old_median_nn=nn(old_S),
        new_median_nn=nn(a.obsm["spatial_3D"]),
        coordinate_displacement_rms=float(np.sqrt(((a.obsm["spatial_3D"] - old_S) ** 2).sum(1).mean())),
        target_truth_read=False,
        test_feedback_used=True,
        independent_final_test_claim=False,
    )
    write(out / "manifest.json", manifest)
    write(out / "validation.json", validation)
    print(json.dumps(dict(event="prediction_ready", output=str(path), sha256=sha256(path))), flush=True)
