"""Proper rigid alignment and explicit size modeling [extensions to ChronoTILE]."""
from __future__ import annotations

import numpy as np


def normalize_shape(S):
    center = np.mean(S, axis=0, dtype=np.float64)
    centered = S - center
    radius = float(np.sqrt(np.mean(np.sum(centered**2, axis=1))))
    if not np.isfinite(radius) or radius <= 1e-8:
        raise ValueError("Degenerate tissue radius")
    return (centered / radius).astype(np.float32), center, radius


def transport_rotation(source, target, coupling):
    """Return R so target @ R is aligned to source under a soft coupling."""
    P = np.asarray(coupling, dtype=np.float64)
    if (
        P.shape != (len(source), len(target))
        or not np.isfinite(P).all()
        or (P < 0).any()
        or P.sum() <= 0
    ):
        raise ValueError("Invalid rigid-alignment coupling")
    P = P / P.sum()
    A = source - (P.sum(1) @ source)
    B = target - (P.sum(0) @ target)
    u, _, vt = np.linalg.svd(B.T @ P.T @ A)
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vt)
    return (u @ correction @ vt).astype(np.float32)
