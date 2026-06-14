import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Optional


class MaskedLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, mask: torch.Tensor, bias: bool = True):
        super().__init__(in_features, out_features, bias=bias)
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight * self.mask, self.bias)


class MADE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        num_masks: int = 1,
        natural_ordering: bool = True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.num_masks = num_masks
        self.natural_ordering = natural_ordering
        self.layers = nn.ModuleList()
        self.masks = []
        self._build()
        self.reset_masks()

    def _build(self):
        dims = [self.input_dim] + self.hidden_dims + [self.input_dim]
        self.layer_dims = dims

    def _create_mask(self) -> List[torch.Tensor]:
        L = len(self.layer_dims) - 1
        if self.natural_ordering:
            ordering = torch.arange(1, self.input_dim + 1)
        else:
            ordering = torch.randperm(self.input_dim) + 1

        masks = []
        prev_degrees = ordering
        for l in range(L):
            n_in, n_out = self.layer_dims[l], self.layer_dims[l + 1]
            if l == L - 1:
                curr_degrees = prev_degrees
            else:
                if self.num_masks > 0:
                    min_prev = prev_degrees.min().item()
                    max_prev = prev_degrees.max().item()
                    curr_degrees = torch.randint(min_prev, max_prev + 1, (n_out,), dtype=torch.long)
                else:
                    curr_degrees = torch.randint(
                        int(prev_degrees.min().item()),
                        int(prev_degrees.max().item()) + 1,
                        (n_out,),
                        dtype=torch.long,
                    )
            mask = (curr_degrees[:, None] >= prev_degrees[None, :]).float()
            masks.append(mask)
            prev_degrees = curr_degrees
        return masks

    def reset_masks(self):
        self.masks = self._create_mask()
        self.layers = nn.ModuleList()
        dims = self.layer_dims
        for i, (mask) in enumerate(self.masks):
            layer = MaskedLinear(dims[i], dims[i + 1], mask)
            self.layers.append(layer)
            if i < len(self.masks) - 1:
                self.layers.append(nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h)
        return h

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        params = self(x)
        mu = params[:, :self.input_dim]
        log_std = params[:, self.input_dim:]
        dist = torch.distributions.Normal(mu, torch.exp(log_std) + 1e-6)
        return dist.log_prob(x).sum(dim=1)

    def sample(self, n: int) -> torch.Tensor:
        self.eval()
        device = next(self.parameters()).device
        samples = torch.zeros(n, self.input_dim, device=device)
        with torch.no_grad():
            for i in range(self.input_dim):
                params = self(samples)
                mu = params[:, :self.input_dim]
                log_std = params[:, self.input_dim:]
                std = torch.exp(log_std) + 1e-6
                samples[:, i] = mu[:, i] + std[:, i] * torch.randn(n, device=device)
        return samples
