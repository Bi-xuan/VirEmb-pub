# T1 – Heart expression extrapolation

[Method](https://bi-xuan.github.io/VirEmb-web/t1-method.html) · [Results](https://bi-xuan.github.io/VirEmb-web/t1-experiments.html#test)

Predict E12.5 heart expression from three measured stages. The final submission used nine flow checkpoints, one negative-binomial (NB) head per checkpoint, a zero detection threshold and within-type depth selection.

## 1. Prepare the data

Follow the [environment setup](../README.md#setup). Run all commands from the repository root. Place the released [challenge files](https://virtualembryo.ai/challenge/data) in one directory.

```text
data/T1/
├── E8.5_RNA.h5ad
├── E9.5_RNA.h5ad
└── E10.5_RNA.h5ad
```

The loader also accepts `eval/E10.5_RNA.h5ad` under the same directory. E10.5 is the released validation stage and enters the final fit. Keep the original log-normalized `.X`, the 32,285 genes in [panel order](genes.txt) and `.obs["celltype"]`. Row order affects seeded sampling.

The two direction tables retain only the nonzero coefficients used for cardiomyocytes and endocardium. They come from the E9.5 to E14.5 change in Feng et al. ([GSE193346](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE193346)). [Sampling weights](label_weights.json) incorporate tissue composition assumptions informed by Feng and Feulner et al. ([GSE150817](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE150817)). The fixed values are included, so reproducing the prediction requires no atlas download. See [source selection and corrections](https://bi-xuan.github.io/VirEmb-web/t1-method.html#priors).

## 2. Check the installation

```bash
python -m T1 --smoke --data data/T1 --out runs/T1
python verify.py T1 runs/T1/smoke/smoke.h5ad --smoke
```

The short run trains on 128 rows per stage with narrower networks and a few updates. It exercises all nine members and exports 638 rows. Use it to check the pipeline only.

## 3. Train and export the final prediction

```bash
python -m T1 --data data/T1 --out runs/T1
```

1. [Training](train.py) reserves 10% of each stage with fixed splits. It pretrains the 50-dimensional VAE with a 30,000-update budget, KL weight 0.001 and the archived reconstruction monitor. Each flow run completes any remaining pretraining updates.
2. Seeds 42, 43 and 44 each train a bidirectional, time-independent velocity model for 2,500 steps. Local flow matching uses a semi-relaxed transport plan with source penalty 0.3 and eight matches per row. The local flow term detaches encoder outputs. The VAE continues to receive reconstruction, KL and global latent transport gradients.
3. At steps 1,250, 1,750 and 2,500 of each run, freeze the encoder and fit a separate [NB head](counts.py) for 30,000 updates using all cells from all three stages.
4. [Prediction](predict.py) samples 5,118 E10.5 cells, redraws within the deepest 70% of each type and assigns each cell to one member. It integrates for 1.5 model days, applies the learned changes to the cell's counts, adjusts the two atlas directions, restores technical genes and rounds counts stochastically.

The command runs members sequentially. The archived head training used about 15 GB of GPU memory per head. Allow additional space for the host matrices and checkpoints. Repeating the command with the same inputs and sources reuses completed stages and restarts incomplete training units. Use a new `--out` directory for an independent fit.

To regenerate only the prediction from the saved flow and head files, run

```bash
python -m T1 --export-only --data data/T1 --out runs/T1
```

## 4. Verify the result

```bash
prediction=runs/T1/final/e125_tau03_mix9_1.5day_most_cm1.5_tau0_deep70.h5ad
python verify.py T1 "$prediction"
```

Expected output is a sparse float32 expression matrix of **5,118 × 32,285**. The submitted matrix had 18,177,711 nonzero entries. Add `--exact` to require a matching array fingerprint for a successful exit. CPU sorting differences at tied UMI depths can change which source cells are drawn.

| Official test score | DES | DCS | MMD | CSS |
| ---: | ---: | ---: | ---: | ---: |
| **75.5** | 66.4 | 79.0 | 82.7 | 71.8 |

These are recorded leaderboard skills. The E12.5 target is hidden, so the local check cannot recompute them.

The implementation follows the `VirEmb` T1 archive at `0cc83ad`, the resolved final training configurations and the selected `tau0_deep70` export settings. The original cluster checkpoints and VAE launch script were absent from the archive. This package reconstructs the training entry point from those configurations.
