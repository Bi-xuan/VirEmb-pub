"""Three-stage MSE pretraining, flow training, then frozen-encoder count heads."""
import hashlib
import json

import numpy as np
import torch

from .counts import Head, nb_ll, to_counts
from .data import GENES, ROOT, Stage, inputs
from .losses import global_objective, local_objective
from .model import ScFM, vae_loss
from .validation import fit_basis, reconstruction_mmd

SEEDS = (42, 43, 44)


def steps(smoke):
    return (1, 2, 3) if smoke else (1250, 1750, 2500)


def members(smoke):
    return [f"seed{seed}_step{step}" for seed in SEEDS for step in steps(smoke)]


def save(path, value):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def start(seed, width, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ScFM(len(GENES), width).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.vae.encoder.parameters()},
            {"params": model.vae.decoder.parameters()},
            {"params": list(model.forward_field.parameters()) + list(model.backward_field.parameters())},
        ],
        lr=1e-4,
        weight_decay=1e-5,
    )
    return model, optimizer, rng


def update(loss, model, optimizer):
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()


def sample(stage, rng, device, size=64):
    rows = rng.choice(stage.train_rows, size, replace=False)
    return torch.from_numpy(stage.batch(rows)).to(device)


def pretrain(model, optimizer, stages, rng, device, smoke, initial=0, monitor=False):
    # A flow run completes any outstanding VAE updates before the first flow step.
    budget = 2 if smoke else 30000
    if initial >= budget:
        return initial
    basis = fit_basis(stages, 2026) if monitor and not smoke else None
    best, bad = None, 0
    for step in range(initial + 1, budget + 1):
        x = sample(stages[int(rng.integers(3))], rng, device)
        decoded, _, mean, logvar = model.vae(x)
        loss = vae_loss(x, decoded, mean, logvar, 0.001)[0]
        update(loss, model, optimizer)
        if step % 500 == 0 and basis is not None:
            score = reconstruction_mmd(model, stages, basis, device)
            print(f"VAE {step}: reconstruction MMD {score:.6f}", flush=True)
            if step >= 8000:
                if best is None or score < best - max(abs(best), 1e-6) * 0.002:
                    best, bad = score, 0
                else:
                    bad += 1
                    if bad >= 8:
                        break
    return step


def train_vae(run, stages, width, device, smoke):
    model, optimizer, rng = start(42, width, device)
    step = pretrain(model, optimizer, stages, rng, device, smoke, monitor=True)
    save(run / "vae.pt", dict(vae=model.vae.state_dict(), step=step))


def train_flow(run, stages, seed, width, device, smoke):
    model, optimizer, rng = start(seed, width, device)
    state = torch.load(run / "vae.pt", map_location="cpu", weights_only=True)
    model.vae.load_state_dict(state["vae"])
    initial = state["step"]
    del state
    pretrain(model, optimizer, stages, rng, device, smoke, initial)
    for step in range(1, steps(smoke)[-1] + 1):
        i = int(rng.integers(2))
        a, b = [sample(stages[j], rng, device) for j in (i, i + 1)]
        loss = local_objective(model, a, b, float(i), float(i + 1), step)
        if step % 10 == 0 or smoke:
            loss = loss + global_objective(model, [sample(s, rng, device, 32) for s in stages])
        update(loss, model, optimizer)
        if step % 125 == 0 or smoke:
            print(f"Flow {seed} step {step}: {loss.item():.6f}", flush=True)
        if step in steps(smoke):
            save(run / f"seed{seed}_step{step}.pt", model.state_dict())


def load_flow(run, name, width, device):
    model = ScFM(len(GENES), width).to(device)
    model.load_state_dict(torch.load(run / f"{name}.pt", map_location="cpu", weights_only=True))
    return model.eval().requires_grad_(False)


@torch.no_grad()
def encode(stage, model, device):
    # Bound transient host memory while preserving the archived 512-row encode batches.
    post, counts, log_depth = [], [], []
    for start in range(0, stage.X.shape[0], 512):
        x = stage.batch(slice(start, start + 512))
        c, s = to_counts(x)
        _, mean, logvar = model.vae.encode(torch.from_numpy(x).to(device), sample=False)
        post.append(torch.stack([mean, logvar]))
        counts.append(torch.from_numpy(c))
        log_depth.append(torch.from_numpy(np.log(1e4 / s)).float())
    return torch.cat(post, 1), torch.cat(counts).to(device), torch.cat(log_depth).to(device)


def train_head(run, stages, name, width, device, smoke):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = load_flow(run, name, width, device)
    data = [encode(stage, model, device) for stage in stages]
    del model
    head = Head(50, len(GENES), (width, width)).to(device)
    with torch.no_grad():
        total = sum((c / c.sum(1, keepdim=True)).sum(0).double() for _, c, _ in data)
        head.out.bias.copy_(torch.log(total / sum(len(c) for _, c, _ in data) + 1e-9).float())
    opt = torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=1e-5)
    for step in range(1, (2 if smoke else 30000) + 1):
        post, c, depth = data[int(rng.integers(3))]
        rows = torch.from_numpy(rng.choice(len(c), 64, replace=False)).to(device)
        mean, logvar = post[0][rows], post[1][rows]
        z = mean + torch.randn_like(mean) * (0.5 * logvar).exp()
        loss = -nb_ll(c[rows], depth[rows, None] + head(z), head.log_theta).sum(1).mean()
        update(loss, head, opt)
        if step % 2500 == 0 or smoke:
            print(f"Count head {name} step {step}: {loss.item():.2f}", flush=True)
    save(run / f"{name}_head.pt", head.state_dict())


def train(data, run, width, device, smoke):
    run.mkdir(parents=True, exist_ok=True)
    paths = inputs(data)
    files = (
        paths
        + sorted(ROOT.glob("*.py"))
        + sorted(ROOT.glob("*.tsv"))
        + [ROOT / "genes.txt", ROOT / "label_weights.json"]
    )
    hashes = {}
    for path in files:
        with path.open("rb") as f:
            hashes[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
    manifest = run / "inputs.json"
    if manifest.exists() and json.loads(manifest.read_text()) != hashes:
        raise ValueError("Training inputs or sources changed. Use a new --out directory.")
    manifest.write_text(json.dumps(hashes, indent=2))
    stages = [Stage(path, 42 + i, smoke) for i, path in enumerate(paths)]
    torch.set_num_threads(2)
    if not (run / "vae.pt").exists():
        train_vae(run, stages, width, device, smoke)
    for seed in SEEDS:
        if not all((run / f"seed{seed}_step{s}.pt").exists() for s in steps(smoke)):
            train_flow(run, stages, seed, width, device, smoke)
    torch.set_num_threads(4)
    for name in members(smoke):
        if not (run / f"{name}_head.pt").exists():
            train_head(run, stages, name, width, device, smoke)
