"""A continuous state carrier plus an explicit sparse observation distribution."""
import math

import torch
from torch import nn


def local_profiles(X, Z, support=32, temperature=0.15):
    """Exact hard/self-included 15-neighbor forward; local coordinate gradient surrogate."""
    distance = torch.cdist(Z, Z).square()
    values, ids = distance.topk(min(support, len(Z)), largest=False)
    k = min(15, len(Z))
    hard = X[ids[:, :k]].mean(1)
    radius = values[:, k - 1 : k].detach().clamp_min(1e-5)
    attention = torch.sigmoid((radius - values) / (temperature * radius))
    attention = attention / attention.sum(1, keepdim=True).clamp_min(1e-8)
    soft = (attention[:, :, None] * X.detach()[ids]).sum(1)
    return hard + (soft - soft.detach())


class SparseObservation(nn.Module):
    """The 64-D bottleneck shares biological signal across genes, space, and time.

    The velocity field remains the continuous carrier. Its endpoint is
    encoded, then decoded as an observation, so output expression is not bounded
    by the carrier's per-gene zero-to-positive displacement. This is an observation
    bottleneck extension, not a claim of replacing the ODE with a latent ODE.
    """

    def __init__(self, genes, branches, scale, dim=64, max_expression=30.0):
        super().__init__()
        self.genes, self.branches, self.dim = genes, branches, dim
        self.max_expression = float(max_expression)
        self.register_buffer("scale", torch.as_tensor(scale).float())
        self.encoder = nn.Sequential(nn.Linear(genes, 256), nn.SiLU(), nn.Linear(256, dim))
        self.decoder = nn.Sequential(
            nn.Linear(2 * dim + 17 + 1 + branches, 256), nn.SiLU(), nn.Linear(256, 3 * genes)
        )
        nn.init.normal_(self.decoder[-1].weight, std=0.005)
        nn.init.zeros_(self.decoder[-1].bias)

    def initialize_marginals(self, X):
        with torch.no_grad():
            positive = (X > 0).float()
            rate = positive.mean(0).clamp(0.001, 0.999)
            logs = X.clamp_min(1e-6).log()
            location = (logs * positive).sum(0) / positive.sum(0).clamp_min(1)
            bias = self.decoder[-1].bias
            bias[: self.genes] = torch.logit(rate)
            bias[self.genes : 2 * self.genes] = location
            bias[2 * self.genes :] = math.log((0.3 - 0.05) / (0.5 - 0.3))

    def distribution(self, Y, t, clock):
        X, Z = Y[:, :-3], Y[:, -3:]
        z = self.encoder(X)
        local = local_profiles(z, Z)
        age, branch = clock(X)
        t = torch.as_tensor(t, device=Y.device, dtype=Y.dtype).reshape(())
        f = torch.arange(1, 9, device=Y.device, dtype=Y.dtype)
        phi = torch.cat((t[None], torch.sin(t * f), torch.cos(t * f))).expand(len(Y), -1)
        h = self.decoder(torch.cat((z, local, phi, age, branch), -1))
        detection, location, raw_std = h.chunk(3, -1)
        location = location.clamp(-4, math.log(self.max_expression))
        std = 0.05 + 0.45 * raw_std.sigmoid()
        return detection, location, std

    def sample(self, Y, t, clock, straight_through=True, generator=None):
        logits, location, std = self.distribution(Y, t, clock)
        u = torch.rand(logits.shape, device=Y.device, dtype=Y.dtype, generator=generator).clamp(
            1e-6, 1 - 1e-6
        )
        hard = (u < logits.sigmoid()).to(Y.dtype)
        if straight_through:
            soft = torch.sigmoid((logits - torch.logit(u)) / 0.5)
            gate = hard + (soft - soft.detach())
        else:
            gate = hard
        eps = torch.randn(location.shape, device=Y.device, dtype=Y.dtype, generator=generator)
        intensity = torch.exp(location + std * eps).clamp_max(self.max_expression)
        return gate * intensity

    def reconstruction_loss(self, Y, t, clock, corrupt=True, selected=None):
        target = Y[:, :-3] * self.scale
        observed = (target > 0).to(Y.dtype)
        if corrupt:
            input_X = Y[:, :-3] * (torch.rand_like(observed) > 0.15)
            input_X = (input_X + 0.02 * torch.randn_like(input_X)).clamp_min(0)
            input_Y = torch.cat((input_X, Y[:, -3:]), -1)
        else:
            input_Y = Y
        logits, location, std = self.distribution(input_Y, t, clock)
        if selected is not None:
            logits, location, std, target, observed = [
                v[selected] for v in (logits, location, std, target, observed)
            ]
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, observed)
        log_target = target.clamp_min(1e-6).log()
        nll = (((log_target - location) / std).square() * 0.5 + std.log()) * observed
        nll = nll.sum() / observed.sum().clamp_min(1)
        return bce + 0.2 * nll, dict(detection_bce=float(bce.detach()), positive_nll=float(nll.detach()))
