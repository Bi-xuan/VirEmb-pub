# Virtual Embryo Challenge 2026

Reproduction code for our two final predictions. The [project website](https://bi-xuan.github.io/VirEmb-web/) presents the data timeline, interactive results and methods for both tasks.

**Team** [Bixuan Liu](https://bi-xuan.github.io/) · [Yuheng Li](https://yuhengli01.github.io/)

| Task | Prediction | Official test score | Instructions |
| --- | --- | ---: | --- |
| [T1 – Heart expression extrapolation](https://bi-xuan.github.io/VirEmb-web/t1-problem.html) | E12.5 gene expression in 5,118 mouse heart nuclei | **75.5** | [Train, export and verify T1](T1/README.md) |
| [T2 – Embryo interpolation](https://bi-xuan.github.io/VirEmb-web/problem.html) | E7.75 expression and 3D positions for 2,000 cells | **69.57** | [Train, export and verify T2](T2/README.md) |

## Setup

Run commands from the repository root. Use Python 3.11 and Linux with a CUDA GPU for full training. For a short integration check, both tasks also run on CPU with the released files.

```bash
git clone https://github.com/Bi-xuan/VirEmb-pub.git
cd VirEmb-pub
python3.11 -m venv .venv
source .venv/bin/activate
# For GPU training, install a CUDA build of PyTorch compatible with your system first.
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

For a full run the last command should print `True` for CUDA. See the [PyTorch installer](https://pytorch.org/get-started/locally/) for platform-specific installation commands.

Download the released training and validation stages from the [challenge data page](https://virtualembryo.ai/challenge/data). Keep the original H5AD files and row order. Each task README lists its inputs. You can also point `--data` directly at an existing task directory.

```bash
python -m T1 --data data/T1 --out runs/T1
python -m T2 --data data/T2 --out runs/T2
```

Each command fits the final model from scratch in a fresh output directory and exports a prediction. Add `--smoke` for a reduced check or `--export-only` to reuse trained checkpoints. The repository contains code, gene lists and the fixed T1 priors. It excludes challenge observations, checkpoints, predictions, model searches and earlier submissions.

## Interpreting the results

The scores above come from the official hidden-test leaderboard. The target measurements are unavailable locally. Neither command contacts the competition server. [verify.py](verify.py) checks the output schema and compares the predicted arrays with fingerprints of the actual submissions. Identical arrays establish numerical reproduction of the submitted predictions. Differences in hardware, precision, library versions or training randomness can change the results.

See the [T1 results](https://bi-xuan.github.io/VirEmb-web/t1-experiments.html#test), [T2 results](https://bi-xuan.github.io/VirEmb-web/experiments.html#test) and [data and method references](https://bi-xuan.github.io/VirEmb-web/references.html).

## Verification scope

Both reduced pipelines were exercised with the released files on CPU, including repeat export from checkpoints. The array checks were also run against the original submissions. Full CUDA retraining has not been verified in this standalone repository.
