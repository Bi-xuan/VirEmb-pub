import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model import mlp

SCALE = 1e4


class Head(nn.Module):
    def __init__(self, latent, n_genes, hidden=(1024, 1024)):
        super().__init__()
        self.trunk = mlp([latent, *hidden])
        self.out = nn.Linear(hidden[-1], n_genes)
        self.log_theta = nn.Parameter(torch.zeros(n_genes))

    def forward(self, z):
        return F.log_softmax(self.out(F.silu(self.trunk(z))), -1)


def counts_from_lognorm(x):
    smallest = torch.where(x > 0, x, torch.full_like(x, float("inf"))).min(-1, keepdim=True).values
    s = torch.where(torch.isfinite(smallest), torch.expm1(smallest), torch.ones_like(smallest))
    return torch.round(torch.expm1(x) / s), SCALE / s


def _expected(head, x_src, z0, zt, tau, alpha):
    counts, library = counts_from_lognorm(x_src)
    log_rho0, log_rhot = head(z0), head(zt)
    increment = alpha * library * (log_rhot.exp() - log_rho0.exp())
    opened = torch.where(increment >= tau, increment, torch.zeros_like(increment))
    return torch.where(counts > 0, counts * torch.exp(alpha * (log_rhot - log_rho0)), opened)


def size_factor(X):
    """s_c = expm1(min nonzero); assumes the smallest nonzero entry of each cell is a count of 1."""
    m = np.where(X > 0, X, np.inf).min(1)
    if not np.isfinite(m).all():
        raise ValueError("cell without any nonzero entry")
    return np.expm1(m.astype(np.float64))


def to_counts(X, s=None, tol=0.05):
    """Exact integer counts from log-normalized X; raises if X is not on the count lattice."""
    s = size_factor(X) if s is None else s
    C = np.expm1(X.astype(np.float64)) / s[:, None]
    nz = X > 0
    err = np.abs(C[nz] - np.round(C[nz])).max()
    if err > tol:
        raise ValueError(f"not on the count lattice (max deviation {err:.4f})")
    return np.round(C).astype(np.float32), s


def nb_ll(c, log_mu, log_theta):
    theta = log_theta.exp()
    log_tm = torch.logaddexp(log_theta, log_mu)
    return (
        theta * (log_theta - log_tm)
        + c * (log_mu - log_tm)
        + torch.lgamma(c + theta)
        - torch.lgamma(theta)
        - torch.lgamma(c + 1)
    )
