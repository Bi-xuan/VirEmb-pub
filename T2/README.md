# T2 – Embryo interpolation

[Training and inference](https://bi-xuan.github.io/VirEmb-web/method.html) · [Results](https://bi-xuan.github.io/VirEmb-web/experiments.html#test)

Predict expression and 3D cell positions jointly at E7.75. The final method fits a developmental velocity field and sparse decoder, then corrects the geometry at fixed tissue radius.

## 1. Prepare the data

Follow the [environment setup](../README.md#setup). Run all commands from the repository root. Place the four released [whole-embryo MERFISH files](https://virtualembryo.ai/challenge/data) in one directory.

```text
data/T2/
├── E6.75.h5ad
├── E7.25.h5ad
├── E7.5.h5ad
└── E8.0.h5ad
```

Use the original log-normalized `.X`, `.obs["celltype"]` and `.obsm["spatial_3D"]`. The final fit includes the released E7.5 validation stage. The [training panel](train.genes.txt) contains 498 shared genes. Export drops `AI646519` and follows the [497-gene test panel](test.genes.txt).

Training uses [veckit](https://github.com/aristoteleo/veckit) 0.1.2 for differential gene selection between observed stages. It never loads E7.75 observations. The implementation builds on [ChronoTILE](https://openreview.net/forum?id=enjO6tMfue). The [diagram](https://bi-xuan.github.io/VirEmb-web/method.html#pipeline) identifies the components we retained, adapted and added.

## 2. Check the installation

```bash
python -m T2 --smoke --data data/T2 --out runs/T2
python verify.py T2 runs/T2/smoke/submission/T2_embryo_E7.75_shape_v2.h5ad --smoke
```

This reduces the training sample, landmarks, rollout size and number of updates. It runs through spatial correction and writes a full-size matrix to check the interface. Use these outputs only for testing.

## 3. Train and export the final prediction

```bash
python -m T2 --data data/T2 --out runs/T2
```

The command uses seed 42. It runs the following stages in order.

| Stage | Final procedure |
| --- | --- |
| [Preparation](prepare.py) | Sample 4,096 cells per stage, scale expression and normalize 3D coordinates. Match 512 landmarks per stage with semi-balanced fused Gromov–Wasserstein transport. |
| [Neighborhoods](niches.py) and [clock](clock.py) | Fit each for 500 updates. Freeze both networks and the cross-stage transport plans. |
| [Velocity field](train.py) | Train for 4,500 updates with smooth reference paths and observed population targets. |
| [Observation decoder](decoder.py) | Train for 3,000 updates on measured cells. Retain the checkpoint with the lowest mean holdout reconstruction loss. |
| [Joint training](objectives.py) | Train both branches for 4,500 updates using the six observed forward pairs. |
| [Inference](export.py) | Integrate 2,000 E7.5 cells to E7.75, decode, resample paired rows and restore the interpolated radius. |
| [Spatial correction](correct.py) | Freeze the joint model. Cache observed-stage forecasts with seeds 42 and 43. Fit the [coordinate adapter](shape.py) for 400 updates and apply it to the E7.75 forecast. |

The initial forecast under `runs/T2/final/base/` is an intermediate input for the adapter. Use the corrected file under `submission/` for the final result. The 400-update budget was chosen during development and is fixed here. The archived four-stage run used PyTorch 2.14.1. Library versions and GPU kernels can affect the result.

Repeat the training command with unchanged code, data and paths to resume from saved checkpoints. Use a new `--out` directory for a fresh fit. To export again using the saved joint and adapter checkpoints, run

```bash
python -m T2 --export-only --data data/T2 --out runs/T2
```

This command reuses the intermediate forecast if its checkpoint and file hashes match. If absent, it reconstructs the forecast from the E7.5 input and joint checkpoint.

## 4. Verify the result

```bash
prediction=runs/T2/final/submission/T2_embryo_E7.75_shape_v2.h5ad
python verify.py T2 "$prediction"
```

Expected arrays are **2,000 × 497** for expression and **2,000 × 3** for coordinates, both float32. The submitted prediction had 102,131 nonzero expression entries and an RMS radius of approximately 255.16. Export checks that the correction preserves expression exactly and changes the radius by at most one part per million. See `submission/manifest.json` for the measurements. Add `--exact` to the verification command to require both array fingerprints to match.

The official hidden-test score was **69.57**. First-submission feedback informed the spatial correction. The test target remains hidden, so the local check cannot recompute the leaderboard skills.

| Skill | Score | Skill | Score |
| --- | ---: | --- | ---: |
| Differential gene recovery | 64.2 | Pairwise distances | 98.8 |
| Direction of change | 70.9 | Voxel occupancy | 5.7 |
| Expression distribution | 77.0 | Tissue radius | 93.5 |
| Gene-pair variation | 59.1 | Neighborhood distribution | 74.9 |

The source follows the four-stage fit and fixed-radius correction from `VirEmb` at `1ddd5ff`. Both matched the archived training source packages. This reproduction connects those steps directly, without the original cluster scheduling or checkpoint transfers.
