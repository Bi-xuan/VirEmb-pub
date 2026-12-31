"""Fit the four-stage velocity field and sparse decoder."""
import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .assets import build_assets
from .clock import (
    build_flow,
    clock_targets,
    draw_reference,
    fit_clock,
    make_consistent,
    teacher_weight,
)
from .decoder import SparseObservation
from .niches import NicheAssigner
from .objectives import carrier_observed, joint_observed
from .prepare import prepare
from .restore import restore
from .spec import POLICY
from .utils import sha256, source_hashes, tensor_tree, versions, write


def codec_batch(assets, prepared, count, rng, device, holdout=False, stage=None):
    stage = int(rng.integers(len(assets["stages"]))) if stage is None else stage
    bank = assets["stages"][stage]
    split = assets["codec_splits"][stage]
    if holdout:
        held = rng.choice(split["holdout"], min(512, len(split["holdout"]), count // 2), replace=False)
        ids = np.r_[held, rng.choice(split["fit"], count - len(held), replace=False)]
        selected = torch.arange(len(held), device=device)
    else:
        ids = rng.choice(split["fit"], count, replace=False)
        selected = None
    state = torch.as_tensor(np.c_[bank["X"][ids] / prepared["scale"], bank["Z"][ids]], device=device)
    return state, float(prepared["times"][stage]), selected


def train(config, device):
    smoke = config["smoke"]
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    out = Path(config["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    inputs = {s["path"]: sha256(s["path"]) for s in config["stages"]}
    inputs[config["genes"]] = sha256(config["genes"])
    sources = source_hashes()
    latest = out / "latest.pt"
    ck = torch.load(latest, map_location="cpu", weights_only=True) if latest.exists() else None
    if ck:
        if ck["config"] != config or ck["input_hashes"] != inputs or ck["source_hashes"] != sources:
            raise ValueError("Resume provenance mismatch")
        prepared, encoder, flow, codec = restore(ck, device)
        history = ck["history"]
        normalizers = ck["carrier_normalizers"]
        old_phase = ck["phase"]
        old_step = ck["step"]
        elapsed = ck["elapsed_seconds"]
    else:
        prepared, encoder = prepare(config, device)
        consistency = make_consistent(prepared)
        a = ad.read_h5ad(config["stages"][-1]["path"], backed="r")
        labels = (
            a.obs["celltype"].astype(str).to_numpy()[prepared["selected_rows"][-1]][prepared["rows"][-1]]
        )
        a.file.close()
        X, B, age, _, metadata = clock_targets(prepared, labels)
        prepared["clock_branches"] = B.shape[1]
        prepared["clock_metadata"] = metadata
        clock, prepared["clock_history"] = fit_clock(X, B, age, device, steps=2 if smoke else 500)
        flow = build_flow(config, prepared, clock).to(device)
        codec = None
        moments = []
        for _ in range(4 if smoke else 32):
            _, v, _ = draw_reference(prepared, config, rng, count=32)
            moments.append([np.mean(v[:, :-3] ** 2), np.mean(v[:, -3:] ** 2)])
        prepared["velocity_scales"] = np.maximum(np.mean(moments, 0), 1e-4).astype(np.float32)
        history = []
        normalizers = {}
        old_phase = "prepared"
        old_step = 0
        elapsed = 0.0
        write(
            out / "preparation.json",
            dict(
                training_times=POLICY["training_times"],
                selected_rows=prepared["selected_rows"],
                total_cells=prepared["total_cells"],
                radii=prepared["radii"],
                marginal_errors=consistency,
                clock_metadata=metadata,
                training_panel_genes=len(prepared["genes"]),
                target_truth_read=False,
            ),
        )
    optimizer = None
    best_codec = float(ck.get("best_codec_loss", float("inf"))) if ck else float("inf")
    codec_history = ck.get("codec_history", []) if ck else []
    started = time.monotonic()
    write(
        out / "launch.json",
        dict(
            policy=POLICY,
            config=config,
            input_hashes=inputs,
            source_hashes=sources,
            versions=versions(),
            device=str(device),
            target_truth_read=False,
        ),
    )

    def save(phase, step, path):
        record = dict(
            format_version="model_T2.final.v1",
            phase=phase,
            step=step,
            config=config,
            prepared=tensor_tree(prepared),
            encoder=encoder.state_dict(),
            flow=flow.state_dict(),
            codec=codec.state_dict() if codec else None,
            codec_max_expression=codec.max_expression if codec else None,
            optimizer=optimizer.state_dict() if optimizer else None,
            history=history,
            carrier_normalizers=normalizers,
            codec_history=codec_history,
            best_codec_loss=best_codec,
            input_hashes=inputs,
            source_hashes=sources,
            policy=POLICY,
            numpy_rng=rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all(),
            elapsed_seconds=elapsed + time.monotonic() - started,
        )
        temp = path.with_suffix(".tmp")
        torch.save(record, temp)
        temp.replace(path)

    if not ck:
        save("prepared", 0, latest)
    elif old_phase == "prepared":
        rng.bit_generator.state = ck["numpy_rng"]
        torch.set_rng_state(ck["torch_rng"])
        torch.cuda.set_rng_state_all(ck["cuda_rng"])
    assigner = NicheAssigner(
        encoder, prepared["niche_centers"], config["neighbors"], config["max_niche_cells"], device
    )
    scales = torch.as_tensor(prepared["velocity_scales"], device=device)
    phases = ["carrier", "codec", "joint"]
    resume_index = -1 if old_phase == "prepared" else phases.index(old_phase)
    assets = None
    asset_sha = None
    for index, phase in enumerate(phases):
        if index < resume_index:
            continue
        steps = 4 if smoke else {"carrier": 4500, "codec": 3000, "joint": 4500}[phase]
        if phase != "carrier":
            if assets is None:
                assets, asset_sha = build_assets(
                    prepared, config, sha256(out / "carrier_complete.pt"), device
                )
            if codec is None:
                maximum = max(20.0, 2 * max(float(s["X"].max()) for s in assets["stages"]))
                codec = SparseObservation(
                    len(prepared["genes"]), prepared["clock_branches"], prepared["scale"], 64, maximum
                ).to(device)
                initial = np.concatenate(
                    [
                        s["X"][rng.choice(split["fit"], config["particles"], replace=False)]
                        for s, split in zip(assets["stages"], assets["codec_splits"])
                    ]
                )
                codec.initialize_marginals(torch.as_tensor(initial, device=device))
        if phase == "joint" and index > resume_index:
            codec.load_state_dict(
                torch.load(out / "codec_best.pt", map_location="cpu", weights_only=True)["codec"]
            )
        if phase == "carrier":
            groups = [dict(params=[p for p in flow.parameters() if p.requires_grad], lr=1e-4)]
        elif phase == "codec":
            groups = [dict(params=codec.parameters(), lr=3e-4)]
        else:
            groups = [
                dict(params=[p for p in flow.parameters() if p.requires_grad], lr=1e-4),
                dict(params=codec.parameters(), lr=3e-5),
            ]
        optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
        first = old_step if index == resume_index else 0
        if ck and index == resume_index:
            optimizer.load_state_dict(ck["optimizer"])
            rng.bit_generator.state = ck["numpy_rng"]
            torch.set_rng_state(ck["torch_rng"])
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        for step in range(first + 1, steps + 1):
            flow.train(phase != "codec")
            flow.input.clock.eval()
            if codec is not None:
                codec.train()
            record = dict(phase=phase, step=step)
            if phase == "codec":
                Y, t, _ = codec_batch(assets, prepared, config["particles"], rng, device)
                loss, detail = codec.reconstruction_loss(Y, t, flow.input.clock)
                record.update(detail)
            else:
                Y, U, t = draw_reference(prepared, config, rng)
                R = Rotation.random(random_state=rng).as_matrix().astype(np.float32)
                Y[:, -3:], U[:, -3:] = Y[:, -3:] @ R, U[:, -3:] @ R
                Y, U = torch.as_tensor(Y, device=device), torch.as_tensor(U, device=device)
                v, rate = flow(Y, t, assigner(Y))
                teacher = (
                    (v[:, :-3] - U[:, :-3]).square().mean() / scales[0]
                    + (v[:, -3:] - U[:, -3:]).square().mean() / scales[1]
                    + 0.001 * rate.square().mean()
                )
                weight = teacher_weight(step) if phase == "carrier" else 0.1
                loss = weight * teacher
                record.update(teacher_loss=float(teacher.detach()), teacher_weight=weight)
                if phase == "carrier" and ((step > 1000 and step % 8 == 0) or smoke):
                    observed, detail = carrier_observed(
                        flow, prepared, config, rng, assigner, device, normalizers
                    )
                    loss = loss + observed
                    record.update(detail, observed_loss=float(observed.detach()))
                if phase == "joint" and (step % 4 == 0 or smoke):
                    observed, detail = joint_observed(
                        flow, codec, prepared, assets, config, rng, assigner, device
                    )
                    loss = loss + observed
                    record.update(detail, observed_loss=float(observed.detach()))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite final training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            parameters = [p for group in optimizer.param_groups for p in group["params"]]
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            record.update(loss=float(loss.detach()), gradient_norm=float(norm))
            history.append(record)
            if phase == "codec" and (step % 250 == 0 or step == steps):
                codec.eval()
                values = []
                with torch.no_grad():
                    for stage in range(4):
                        Y, t, selected = codec_batch(
                            assets, prepared, config["particles"], rng, device, True, stage
                        )
                        value, _ = codec.reconstruction_loss(Y, t, flow.input.clock, False, selected)
                        values.append(float(value))
                mean = float(np.mean(values))
                codec_history.append(dict(step=step, holdout_loss=mean, stage_losses=values))
                if mean < best_codec:
                    best_codec = mean
                    save(phase, step, out / "codec_best.pt")
            if step % 50 == 0 or smoke:
                print(json.dumps(record), flush=True)
                write(
                    out / "progress.json",
                    dict(**record, elapsed_seconds=elapsed + time.monotonic() - started),
                )
            if step % 250 == 0 or step == steps:
                save(phase, step, latest)

        if phase != "codec" and not (out / (phase + "_complete.pt")).exists():
            save(phase, steps, out / (phase + "_complete.pt"))
        save(phase, steps, latest)
