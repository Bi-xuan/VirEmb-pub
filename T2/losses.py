"""Metric-aligned differentiable objectives; official scoring is unchanged."""

import torch

from .decoder import local_profiles
from .surrogates import canonical_shape, normalized_shape, residual_rank


def target_mmd(A, B, space, w=None):
    mean = torch.as_tensor(space["mean"], device=A.device)
    components = torch.as_tensor(space["components"], device=A.device)
    A, B = (A - mean) @ components.T, (B - mean) @ components.T
    wa = A.new_full((len(A),), 1 / len(A)) if w is None else w / w.sum()
    aa, bb, ab = torch.cdist(A, A).square(), torch.cdist(B, B).square(), torch.cdist(A, B).square()
    diagonal_mass = wa.square().sum()
    total = A.new_zeros(())
    for s in (0.25, 0.5, 1.0, 2.0, 4.0):
        gamma = float(space["gamma"]) * s
        ka, kb, kc = torch.exp(-gamma * aa), torch.exp(-gamma * bb), torch.exp(-gamma * ab)
        total = total + ((wa @ ka @ wa) - diagonal_mass) / (1 - diagonal_mass).clamp_min(1e-6)
        total = total + (kb.sum() - len(B)) / (len(B) * (len(B) - 1)) - 2 * (wa @ kc).mean()
    return total / 5


def expression_change(X, reference_mean, target_mean, de, w):
    dp, dt = w @ X - reference_mean, target_mean - reference_mean
    terms = []
    for kind, sign in (("up", 1.0), ("down", -1.0)):
        selected = torch.as_tensor(de[kind], dtype=torch.long, device=X.device)
        if len(selected):
            mask = torch.ones(X.shape[1], dtype=torch.bool, device=X.device)
            mask[selected] = False
            if mask.any():
                difference = sign * (dp[selected, None] - dp[mask][None, :])
                terms.append(0.1 * torch.nn.functional.softplus(-difference / 0.1).mean())
    changed = torch.as_tensor(de["up"] + de["down"], dtype=torch.long, device=X.device)
    amplitude = (
        torch.nn.functional.smooth_l1_loss(
            dp[changed] / (dt[changed].abs() + 0.25), dt[changed] / (dt[changed].abs() + 0.25)
        )
        if len(changed)
        else dp.sum() * 0
    )
    des = (sum(terms) / len(terms) if terms else dp.sum() * 0) + 0.5 * amplitude
    a, b = residual_rank(dp, reference_mean), residual_rank(dt, reference_mean)
    dcs = 1 - (a @ b) / ((a.square().sum() + 0.01).sqrt() * (b.square().sum() + 0.01).sqrt())
    return des, dcs


def css(X, w, pairs, truth):
    differences = (X[:, pairs[:, 0]] - X[:, pairs[:, 1]]).abs()
    hard = differences.detach().sqrt()
    soft = (differences + 1e-4).sqrt()
    values = hard + (soft - soft.detach())
    return ((w @ values) - truth).square().mean()


def pair_distance_w1(Z, Q, w, pairs=16384):
    def draw(Y, weight):
        a = torch.multinomial(weight.detach(), pairs, replacement=True)
        b = torch.multinomial(weight.detach(), pairs, replacement=True)
        equal = a == b
        while equal.any():
            b[equal] = torch.multinomial(weight.detach(), int(equal.sum()), replacement=True)
            equal = a == b
        return (Y[a] - Y[b]).square().sum(1).clamp_min(1e-12).sqrt().sort().values

    return (draw(Z, w) - draw(Q, Q.new_full((len(Q),), 1 / len(Q)))).abs().mean()


def occupancy(Z, w, resolution):
    grid = torch.linspace(-3, 3, resolution, device=Z.device)
    centers = torch.cartesian_prod(grid, grid, grid)
    bandwidth = (6 / (resolution - 1)) ** 2 * 0.25
    kernel = torch.exp(-torch.cdist(centers, Z).square() / bandwidth)
    return -torch.expm1(-len(Z) * (kernel @ w))


def multi_occupancy(Z, Q, w, wt):
    Z, Q = canonical_shape(Z, w), canonical_shape(Q, wt)
    errors = []
    for resolution in (8, 16):
        target = occupancy(Q, wt, resolution)
        candidates = []
        for signs in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
            pred = occupancy(Z * Z.new_tensor(signs), w, resolution)
            candidates.append(
                1
                - (2 * (pred * target).sum() + 1e-6)
                / (pred.square().sum() + target.square().sum() + 1e-6)
            )
        errors.append(torch.stack(candidates).min())
    return sum(errors) / len(errors)


def components(pred, truth, reference, logw, assets, i, j, rng):
    """pred/truth are observations in original log-expression units plus normalized XYZ."""
    X, Z = pred[:, :-3], pred[:, -3:]
    T, Q = truth["X"], truth["Z"]
    w = logw.softmax(0)
    wt = Q.new_full((len(Q),), 1 / len(Q))
    Z, Q = normalized_shape(Z, w), normalized_shape(Q, wt)
    ref = torch.as_tensor(assets["means"][i], device=X.device)
    target = torch.as_tensor(assets["means"][j], device=X.device)
    des, dcs = expression_change(X, ref, target, assets["DE"][f"{i}_{j}"], w)
    ids = rng.choice(len(assets["css_pairs"]), min(4096, len(assets["css_pairs"])), replace=False)
    pairs = torch.as_tensor(assets["css_pairs"][ids], device=X.device)
    target_variogram = torch.as_tensor(assets["variograms"][j][ids], device=X.device)
    sdd = pair_distance_w1(Z, Q, w, 16384)
    covariance = (Z * w[:, None]).T @ Z
    target_covariance = (Q * wt[:, None]).T @ Q
    moment = (
        (torch.linalg.eigvalsh(covariance) - torch.linalg.eigvalsh(target_covariance))
        .square()
        .mean()
        .add(1e-10)
        .sqrt()
    )
    local = local_profiles(X, Z)
    return dict(
        DES=des,
        DCS=dcs,
        MMD=target_mmd(X, T, assets["spaces"][j]["expression"], w),
        CSS=css(X, w, pairs, target_variogram),
        SDD=sdd + 0.1 * moment,
        ODS=multi_occupancy(Z, Q, w, wt),
        NFS=target_mmd(local, truth["profiles"], assets["spaces"][j]["neighborhood"], w),
    )


def combine(parts, normalizers):
    p = {k: v / normalizers[k] for k, v in parts.items()}
    groups = dict(
        expression=0.5 * p["DES"] + 0.5 * p["DCS"],
        distribution=0.6 * p["MMD"] + 0.4 * p["CSS"],
        shape=(p["SDD"] + p["ODS"]) / 3,
        local=p["NFS"],
    )
    return 0.25 * sum(groups.values()), groups
