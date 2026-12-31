"""Balanced and semi-relaxed log-domain Sinkhorn and mass-preserving top-K loss weights."""
from __future__ import annotations

import math

import torch


def squared_cost(a, b, reduction="mean"):
    """Squared distance with bounded [batch, batch] allocation."""
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or not a.shape[1]:
        raise ValueError("Cost inputs must be matrices with matching feature dimensions")
    cost = (a.square().sum(1, keepdim=True) + b.square().sum(1)[None, :] - 2 * a @ b.T).clamp_min(0)
    if reduction == "sum":
        return cost
    if reduction == "mean":
        return cost / a.shape[1]
    raise ValueError("Feature reduction must be mean/sum")


@torch.no_grad()
def sinkhorn(cost, epsilon=0.05, iterations=100, tolerance=1e-4, relaxation=None):
    """Detached optimal plan. Global OT gradients use the envelope derivative.

    relaxation=tau gives the semi-relaxed plan (VGFM Eq. 11): exact target marginal, KL(source) weighted by tau.
    """
    if cost.ndim != 2 or min(cost.shape) < 1 or not torch.isfinite(cost).all():
        raise ValueError("OT cost must be a nonempty finite matrix")
    if not math.isfinite(epsilon) or epsilon <= 0 or iterations < 1 or tolerance < 0:
        raise ValueError("Invalid Sinkhorn settings")
    if relaxation is not None:
        return semi_relaxed_sinkhorn(cost, epsilon, iterations, tolerance, relaxation)
    n, m = cost.shape
    # Promote low-precision inputs, retaining float64 when explicitly supplied.
    cost = cost.detach().to(torch.float64 if cost.dtype == torch.float64 else torch.float32)
    log_kernel = -cost / epsilon
    log_a = cost.new_full((n,), -math.log(n))
    log_b = cost.new_full((m,), -math.log(m))
    f, g = torch.zeros_like(log_a), torch.zeros_like(log_b)
    error = float("inf")
    for iteration in range(iterations):
        f = log_a - torch.logsumexp(log_kernel + g[None, :], dim=1)
        g = log_b - torch.logsumexp(log_kernel + f[:, None], dim=0)
        if (iteration + 1) % 10 == 0 or iteration + 1 == iterations:
            plan = (log_kernel + f[:, None] + g[None, :]).exp()
            error = max(
                float((plan.sum(1) - log_a.exp()).abs().max()),
                float((plan.sum(0) - log_b.exp()).abs().max()),
            )
            if error <= tolerance:
                break
    if not torch.isfinite(plan).all() or plan.sum() <= 0:
        raise FloatingPointError("Sinkhorn produced a nonfinite or empty plan")
    return plan


@torch.no_grad()
def semi_relaxed_sinkhorn(cost, epsilon, iterations, tolerance, relaxation):
    if not math.isfinite(relaxation) or relaxation <= 0:
        raise ValueError("Relaxation must be positive and finite")
    n, m = cost.shape
    cost = cost.detach().to(torch.float64 if cost.dtype == torch.float64 else torch.float32)
    log_kernel = -cost / epsilon
    log_a = cost.new_full((n,), -math.log(n))
    log_b = cost.new_full((m,), -math.log(m))
    lam = relaxation / (relaxation + epsilon)
    f, g = torch.zeros_like(log_a), torch.zeros_like(log_b)
    change = float("inf")
    # Contraction slows as lam -> 1; keep the shared balanced/global iteration budget unchanged.
    for iteration in range(max(iterations, 500)):
        f_new = lam * (log_a - torch.logsumexp(log_kernel + g[None, :], dim=1))
        g = log_b - torch.logsumexp(log_kernel + f_new[:, None], dim=0)
        change = float((f_new - f).abs().max())
        f = f_new
        if change <= tolerance:
            break
    plan = (log_kernel + f[:, None] + g[None, :]).exp()
    if not torch.isfinite(plan).all() or plan.sum() <= 0:
        raise FloatingPointError("Semi-relaxed Sinkhorn produced a nonfinite or empty plan")
    return plan


def topk_pairs(plan, k):
    if not 1 <= k <= plan.shape[1]:
        raise ValueError("top_k must be within the target minibatch size")
    weights, columns = plan.topk(k, dim=1)
    rows = torch.arange(len(plan), device=plan.device)[:, None].expand_as(columns)
    mass = weights.sum()
    if not torch.isfinite(mass) or mass <= 0:
        raise FloatingPointError("Top-K retained no coupling mass")
    return rows.flatten(), columns.flatten(), (weights / mass).flatten(), float(mass)


def ot_loss(a, b, epsilon=0.05, iterations=100, tolerance=1e-4, reduction="mean"):
    cost = squared_cost(a, b, reduction)
    plan = sinkhorn(cost, epsilon, iterations, tolerance)
    # At the optimum, the envelope theorem gives dL/dC = plan. Do not backprop
    # through finite Sinkhorn iterations or discard the ODE/decoder cost graph.
    entropy = (plan * (plan.clamp_min(torch.finfo(plan.dtype).tiny).log() - 1)).sum()
    return (plan * cost).sum() + epsilon * entropy


def fused_cost(model, a, b, ta, tb, reduction="mean"):
    if model.backward_field is None:
        raise ValueError("Fused cost requires a backward field")
    with torch.no_grad():
        predicted_b = a + (tb - ta) * model.forward_field(a, ta)
        predicted_a = b + (ta - tb) * model.backward_field(b, tb)
        return (squared_cost(predicted_b, b, reduction) + squared_cost(a, predicted_a, reduction)) / 2
