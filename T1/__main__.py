"""Reproduce the E12.5 heart prediction from E8.5, E9.5 and E10.5."""
import argparse
from pathlib import Path

import torch

from .predict import export
from .train import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/T1"))
    parser.add_argument("--out", type=Path, default=Path("runs/T1"))
    parser.add_argument(
        "--smoke", action="store_true", help="Run a small integration check on the released files"
    )
    parser.add_argument(
        "--export-only", action="store_true", help="Reuse the nine flow and count-head checkpoints"
    )
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not args.smoke and not args.export_only:
        parser.error("Full training requires CUDA. Use --smoke for a CPU check.")
    run = args.out / ("smoke" if args.smoke else "final")
    width = 32 if args.smoke else 1024
    if not args.export_only:
        train(args.data, run, width, device, args.smoke)
    torch.set_num_threads(6)
    export(args.data, run, width, device, args.smoke)


if __name__ == "__main__":
    main()
