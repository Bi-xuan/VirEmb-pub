"""Shared VAE operating directly on released log-normalized expression."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def mlp(dims):
    layers = []
    for i, (left, right) in enumerate(zip(dims, dims[1:])):
        layers.append(nn.Linear(left, right))
        if i < len(dims) - 2:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class ExpressionVAE(nn.Module):
    def __init__(self, n_genes, latent_dim=50, hidden_dims=(1024, 1024)):
        super().__init__()
        self.encoder = mlp([n_genes, *hidden_dims, 2 * latent_dim])
        self.decoder = mlp([latent_dim, *reversed(hidden_dims), n_genes])

    def encode(self, x, sample=True):
        mean, logvar = self.encoder(x).chunk(2, dim=-1)
        logvar = logvar.clamp(-10, 6)
        z = mean + torch.randn_like(mean) * torch.exp(0.5 * logvar) if sample else mean
        return z, mean, logvar

    def decode(self, z):
        output = self.decoder(z)
        return F.softplus(output)

    def forward(self, x, sample=True):
        z, mean, logvar = self.encode(x, sample)
        return self.decode(z), z, mean, logvar

    def objective(self, x, decoded, mean, logvar, kl_weight):
        return vae_loss(x, decoded, mean, logvar, kl_weight)


def vae_loss(x, decoded, mean, logvar, kl_weight):
    reconstruction = (x - decoded).square()
    kl = 0.5 * (mean.square() + logvar.exp() - 1 - logvar)
    reconstruction, kl = reconstruction.mean(), kl.mean()
    return reconstruction + kl_weight * kl, reconstruction, kl


class LatentVelocity(nn.Module):
    def __init__(self, latent_dim, width, blocks=2):
        super().__init__()
        self.input = nn.Linear(latent_dim, width)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
                for _ in range(blocks)
            ]
        )
        self.output = nn.Linear(width, latent_dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, z, t):
        h = self.input(z)
        for block in self.blocks:
            h = h + block(h)
        return self.output(torch.nn.functional.silu(h))


class ScFM(nn.Module):
    def __init__(self, genes, width):
        super().__init__()
        self.vae = ExpressionVAE(genes, 50, [width, width])
        self.forward_field = LatentVelocity(50, width, 2)
        self.backward_field = LatentVelocity(50, width, 2)


def integrate(field, z, t0, t1):
    # Fixed-step RK4 in model days.
    steps = math.ceil(abs(t1 - t0) / 0.1)
    dt = (t1 - t0) / steps
    for i in range(steps):
        t = t0 + i * dt
        k1 = field(z, t)
        k2 = field(z + dt * k1 / 2, t + dt / 2)
        k3 = field(z + dt * k2 / 2, t + dt / 2)
        k4 = field(z + dt * k3, t + dt)
        z = z + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    if not torch.isfinite(z).all():
        raise FloatingPointError("Nonfinite latent rollout")
    return z
