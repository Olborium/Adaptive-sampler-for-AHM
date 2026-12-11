"""Gauge-equivariant crossing predictor; no physical GD is differentiated here.

Coordinates: (..., Nx, 3) = scalar real, scalar imaginary, continuous gauge A.
The native exporter uses paired real weights to make the C++ contract explicit.
"""

from __future__ import annotations
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn

DTYPE = torch.float64
OFFSETS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def gram_features(z):
    """8 diagonals, then Re/Im of upper triangle in lexicographic order."""
    i, j = torch.triu_indices(8, 8, offset=1, device=z.device)
    products = z[..., i].conj() * z[..., j]
    return torch.cat(
        (z.real.square() + z.imag.square(), torch.view_as_real(products).flatten(-2)), dim=-1
    )


def transporters(x, a, offsets=OFFSETS):
    """Keep the path length, even at r=Nx; a full loop is not the identity."""
    n = x.shape[-2]
    angles = a * x[..., 2]
    repeats = 2 + max(offsets) // n
    repeated = angles.repeat(*([1] * (angles.ndim - 1)), repeats)
    prefix = torch.cat((torch.zeros_like(repeated[..., :1]), repeated.cumsum(-1)), -1)
    j = torch.arange(n, device=x.device)
    plus, minus = [], []
    for r in offsets:
        forward = prefix[..., j + r] - prefix[..., j]
        # Start at j-r modulo n and traverse r forward links to j.
        left_start = (j - r) % n
        backward = prefix[..., left_start + r] - prefix[..., left_start]
        plus.append(torch.polar(torch.ones_like(forward), -forward))
        minus.append(torch.polar(torch.ones_like(backward), backward))
    holonomy = torch.polar(torch.ones_like(angles.sum(-1)), angles.sum(-1))
    return plus, minus, holonomy


class ChargedBlock(nn.Module):
    def __init__(self, radius):
        super().__init__()
        self.radius = radius
        # Output channel, branch (centre,+r,-r), input channel, Re/Im.
        self.mix = nn.Parameter(torch.empty(8, 3, 8, 2, dtype=DTYPE))
        self.gate1 = nn.Linear(64, 16, dtype=DTYPE)
        self.gate2 = nn.Linear(16, 8, dtype=DTYPE)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.uniform_(self.mix, -math.sqrt(3 / 32), math.sqrt(3 / 32))
        for layer in (self.gate1, self.gate2):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, h, plus, minus):
        local = torch.cat(
            (
                h,
                plus[..., None] * torch.roll(h, -self.radius, -2),
                minus[..., None] * torch.roll(h, self.radius, -2),
            ),
            -1,
        )
        weights = torch.view_as_complex(self.mix).reshape(8, 24)
        z = local @ weights.T
        gate = 2 * torch.sigmoid(self.gate2(torch.nn.functional.silu(self.gate1(gram_features(z)))))
        return h + gate * z / 3


class CrossingNet(nn.Module):
    def __init__(self, nx=256, length=12.5, rms=1.0):
        super().__init__()
        self.nx, self.length, self.rms = int(nx), float(length), float(rms)
        self.embedding = nn.Parameter(torch.empty(8, 2, dtype=DTYPE))
        nn.init.uniform_(self.embedding, -math.sqrt(3 / 9), math.sqrt(3 / 9))
        self.blocks = nn.ModuleList(ChargedBlock(r) for r in OFFSETS)
        self.head1 = nn.Linear(130, 16, dtype=DTYPE)
        self.head2 = nn.Linear(16, 1, dtype=DTYPE)
        nn.init.xavier_uniform_(self.head1.weight)
        nn.init.zeros_(self.head1.bias)
        nn.init.normal_(self.head2.weight, std=0.01)
        nn.init.zeros_(self.head2.bias)

    def forward(self, x):
        if x.shape[-2:] != (self.nx, 3):
            raise ValueError(f"Expected (...,{self.nx},3), got {tuple(x.shape)}")
        if not self.rms > 0:
            raise ValueError("Nonpositive scalar RMS")
        scalar = torch.complex(x[..., 0], x[..., 1]) / self.rms
        h = scalar[..., None] * torch.view_as_complex(self.embedding)
        plus, minus, holonomy = transporters(x, self.length / self.nx)
        for block, p, m in zip(self.blocks, plus, minus):
            h = block(h, p, m)
        q = gram_features(h)
        pooled = torch.cat(
            (q.mean(-2), q.amax(-2), torch.stack((holonomy.real, holonomy.imag), -1)), -1
        )
        return self.head2(torch.nn.functional.silu(self.head1(pooled))).squeeze(-1)

    def export_native(self, path):
        """Round-trip-safe text weights; only ~0.4 MB, loaded once by C++."""
        arrays = [self.embedding]
        for b in self.blocks:
            arrays.extend((b.mix, b.gate1.weight, b.gate1.bias, b.gate2.weight, b.gate2.bias))
        arrays.extend((self.head1.weight, self.head1.bias, self.head2.weight, self.head2.bias))
        count = sum(a.numel() for a in arrays)
        expected = 16169
        if count != expected:
            raise ValueError(f"Wrong architecture: {count}")
        path = Path(path)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w") as f:
            f.write(f"AHM_NN_V1 {self.nx} {self.length:.17g} {self.rms:.17g} {count}\n")
            for arr in arrays:
                np.savetxt(f, arr.detach().cpu().numpy().reshape(-1), fmt="%.17g")
        tmp.replace(path)
