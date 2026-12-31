import json

import numpy as np

from .data import load_stages, panel_from_file
from .geometry import normalize_shape, transport_rotation
from .niches import fit_niches
from .transport import fit_couplings


def prepare(config, device):
    stages, genes = load_stages(
        config["stages"],
        panel_from_file(config["genes"]) if config["genes"] else None,
        config["max_train_cells"],
        config["seed"],
    )
    print(
        json.dumps(
            {"event": "loaded", "genes": len(genes), "training_cells": [len(s.X) for s in stages]}
        ),
        flush=True,
    )
    # Equal contribution per stage; rare zero genes never receive extreme amplification.
    scale = np.maximum(
        np.sqrt(np.mean([np.mean(s.X**2, axis=0) for s in stages], axis=0)), 0.5
    ).astype(np.float32)
    shapes, centers, radii = [], [], []
    for stage in stages:
        stage.X /= scale
        z, center, r = normalize_shape(stage.S)
        shapes.append(z)
        centers.append(center)
        radii.append(r)
    rows, couplings, diagnostics = fit_couplings(stages, shapes, config)
    rotations = [np.eye(3, dtype=np.float32)]
    for i, P in enumerate(couplings):
        R = transport_rotation(shapes[i][rows[i]], shapes[i + 1][rows[i + 1]], P)
        shapes[i + 1] = shapes[i + 1] @ R
        rotations.append(R)
    print(json.dumps({"event": "coupled", "diagnostics": diagnostics}), flush=True)
    encoder, niche_centers, types, niche_history = fit_niches(stages, shapes, config, device)
    times = (np.asarray([s.time for s in stages]) - config["time_origin"]) / config["time_scale"]
    prepared = {
        "genes": genes,
        "scale": scale,
        "times": times,
        "rows": rows,
        "couplings": couplings,
        "centers": centers,
        "radii": radii,
        "rotations": rotations,
        "states": [np.c_[s.X, z].astype(np.float32) for s, z in zip(stages, shapes)],
        "selected_rows": [s.rows for s in stages],
        "total_cells": [s.total_cells for s in stages],
        "niche_centers": niche_centers,
        "types": types,
        "niche_history": niche_history,
        "transport_diagnostics": diagnostics,
    }
    return prepared, encoder
