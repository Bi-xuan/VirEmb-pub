"""Reproduce the E7.75 embryo prediction from four observed stages."""
import argparse
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from .correct import export_prediction, train_adapter
from .export import export_checkpoint
from .spec import config_for
from .train import train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data", type=Path, default=Path("data/T2"), help="Directory containing the four H5AD inputs"
    )
    p.add_argument("--out", type=Path, default=Path("runs/T2"))
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Short CPU-compatible integration check in a separate directory",
    )
    p.add_argument(
        "--export-only", action="store_true", help="Use trained joint and adapter checkpoints"
    )
    a = p.parse_args()
    run = a.out.resolve() / ("smoke" if a.smoke else "final")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not a.smoke and not a.export_only:
        p.error("Full training requires CUDA. Use --smoke for a CPU check.")
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        base = run / "base"
        if not a.export_only:
            import score_h5ad

            score_h5ad._load_task_metrics("T2")
            train(config_for(a.data.resolve(), base, device, a.smoke), device)
        export_checkpoint(base / "joint_complete.pt", base, device, a.smoke, a.data.resolve())
        if a.export_only:
            adapter = run / "shape/latest.pt"
        else:
            adapter = train_adapter(run, device, a.smoke)
        export_prediction(run, adapter, device, a.smoke)


if __name__ == "__main__":
    main()
