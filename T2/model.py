"""Cell/niche/tissue hierarchy [direct]; 3D geometry and mass head [extensions]."""
from __future__ import annotations

import torch
from torch import nn


class TissueVelocity(nn.Module):
    def __init__(self, genes, width=128, heads=4, repeats=2, conditioned=True, population=True):
        super().__init__()
        self.genes, self.width = genes, width
        self.conditioned, self.population = conditioned, population
        self.input = nn.Sequential(nn.Linear(genes + 3, width), nn.SiLU(), nn.LayerNorm(width))
        self.time = nn.Sequential(nn.Linear(17, width), nn.SiLU(), nn.Linear(width, width))
        self.modulation = nn.ModuleList([nn.Linear(width * 2, width * 2) for _ in range(repeats)])
        self.cell = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(width, heads, width * 2, dropout=0, batch_first=True)
                for _ in range(repeats)
            ]
        )
        self.tissue = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(width, heads, width * 2, dropout=0, batch_first=True)
                for _ in range(repeats)
            ]
        )
        self.pool_query = nn.Parameter(torch.randn(width) * 0.02)
        self.output = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, genes + 4)
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, Y, time, niches):
        h = self.input(Y)
        t = torch.as_tensor(time, dtype=Y.dtype, device=Y.device).reshape(())
        if not self.conditioned:
            t = t * 0
        frequencies = torch.arange(1, 9, dtype=Y.dtype, device=Y.device)
        phi = torch.cat((t[None], torch.sin(t * frequencies), torch.cos(t * frequencies)))
        t_emb = self.time(phi)
        groups = [torch.where(niches == k)[0] for k in torch.unique(niches, sorted=True)]
        context = torch.zeros_like(h)
        for modulation, cell, tissue in zip(self.modulation, self.cell, self.tissue):
            scale, shift = modulation(torch.cat((context, t_emb.expand_as(h)), -1)).chunk(2, -1)
            values = h * (1 + 0.1 * torch.tanh(scale)) + shift
            next_h = torch.zeros_like(h)
            tokens = []
            for ids in groups:
                local = cell(values[ids][None])[0]
                next_h = next_h.index_copy(0, ids, local)
                weights = (local @ self.pool_query / self.width**0.5).softmax(0)
                tokens.append((local * weights[:, None]).sum(0))
            pooled = tissue(torch.stack(tokens)[None])[0]
            context = torch.zeros_like(h)
            for i, ids in enumerate(groups):
                context = context.index_copy(0, ids, pooled[i].expand(len(ids), -1))
            h = next_h + 0.1 * context
        result = self.output(h)
        velocity = result[:, :-1]
        rate = result[:, -1] if self.population else result[:, -1] * 0
        return velocity, rate
