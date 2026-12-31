"""ChronoTILE PCHIP reference paths, using actual (possibly nonunit) time gaps."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator


def sample_path(times, knots, time, rng, noise_x=0.05, noise_z=0.02, n_genes=None):
    times = np.asarray(times, dtype=float)
    if len(times) < 2 or (np.diff(times) <= 0).any() or not times[0] <= time <= times[-1]:
        raise ValueError("Path query must lie inside strictly increasing observed times")
    if knots.shape[0] != len(times) or knots.ndim != 3:
        raise ValueError("Expected knots[stage, cell, feature]")
    n_genes = knots.shape[-1] - 3 if n_genes is None else n_genes
    spline = PchipInterpolator(times, knots, axis=0)
    mean = spline(time)
    derivative = spline.derivative()(time)
    interval = min(np.searchsorted(times, time, side="right") - 1, len(times) - 2)
    a, b = times[interval : interval + 2]
    widths = np.r_[np.full(n_genes, noise_x), np.full(3, noise_z)]
    tau = widths * (time - a) * (b - time) / (b - a)
    dtau = widths * (a + b - 2 * time) / (b - a)
    eps = rng.normal(size=mean.shape)
    # Stable reparameterization of mu' + (tau'/tau)*(Y-mu), including zero-noise knots.
    Y = mean + tau * eps
    velocity = derivative + dtau * eps
    # Derivative of centering/RMS normalization: shape carries no global size.
    z = Y[:, -3:] - Y[:, -3:].mean(0)
    vz = velocity[:, -3:] - velocity[:, -3:].mean(0)
    r = max(float(np.sqrt(np.mean(np.sum(z * z, axis=1)))), 1e-6)
    radial_rate = np.mean(np.sum(z * vz, axis=1)) / (r * r)
    Y[:, -3:] = z / r
    velocity[:, -3:] = (vz - z * radial_rate) / r
    return Y.astype(np.float32), velocity.astype(np.float32)
