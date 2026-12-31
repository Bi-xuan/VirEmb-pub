from itertools import combinations
from pathlib import Path

import numpy as np

POLICY = dict(
    algorithm="developmental flow plus sparse observation decoder",
    training_times=[6.75, 7.25, 7.5, 8.0],
    target_time=7.75,
    source_time=7.5,
    initialization="Fresh four-stage fitting; no inherited three-stage weights or statistics",
    seed=42,
    landmarks=512,
    transport_alpha=0.75,
    context_particles=2000,
    niche_updates=500,
    clock_updates=500,
    carrier_updates=4500,
    codec_updates=3000,
    joint_updates=4500,
    carrier_teacher="Four-knot PCHIP; teacher weight 1 until 1000, decay to 0.1 at 3000",
    carrier_observed_every=8,
    joint_observed_every=4,
    joint_teacher_weight=0.1,
    carrier_lr=1e-4,
    joint_flow_lr=1e-4,
    joint_codec_lr=3e-5,
    observed_pairs="All six ordered forward pairs; probability 0.5 on E7.5-E8.0 and 0.1 on each remaining pair",
    decoder_dim=64,
    decoder_pretrain_selection="Lowest equally averaged four-stage codec holdout reconstruction loss",
    final_checkpoint="Fixed joint update 4500, selected before final fitting; no test scoring or selection",
    solver="euler",
    max_step=0.05,
    expression_velocity_limit=50.0,
    spatial_velocity_limit=10.0,
    radius="Bracket-linear interpolation of log radius on four observed knots",
    training_panel_genes=498,
    export_panel_genes=497,
    prediction_seed=42,
    prediction_cells=2000,
    export="Official T2:embryo:test_interp panel order, .X and spatial_3D only; no labels",
    target_truth_read=False,
    portal_submission=False,
)


def stage_pairs(n):
    if n < 3:
        raise ValueError("Expected at least three observed stages")
    pairs = list(combinations(range(n), 2))
    p = np.full(len(pairs), 0.5 / (len(pairs) - 1))
    p[pairs.index((n - 2, n - 1))] = 0.5
    return pairs, p


def sample_pair(n, rng):
    pairs, p = stage_pairs(n)
    return pairs[int(rng.choice(len(pairs), p=p))]


def config_for(data, out, device, smoke):
    return dict(
        stages=[dict(path=str(data / f"E{t}.h5ad"), time=t) for t in POLICY["training_times"]],
        genes=str(Path(__file__).with_name("train.genes.txt")),
        output_dir=str(out),
        seed=42,
        device=str(device),
        time_origin=6.75,
        time_scale=1.25,
        max_train_cells=256 if smoke else 4096,
        landmarks=64 if smoke else 512,
        matching_dims=32,
        transport_alpha=0.75,
        transport_epsilon=0.08,
        source_relaxation=1.0,
        transport_steps=15,
        sinkhorn_steps=100,
        width=128,
        heads=4,
        repeats=2,
        neighbors=30,
        niche_clusters=8,
        max_niche_cells=128,
        population=True,
        particles=96 if smoke else 2000,
        niche_steps=2 if smoke else 500,
        learning_rate=1e-4,
        gradient_clip=1.0,
        noise_x=0.05,
        noise_z=0.02,
        max_step=0.05,
        refresh=4,
        max_velocity=10.0,
        max_rate=2.0,
        smoke=smoke,
    )
