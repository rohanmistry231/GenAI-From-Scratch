import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class MaskedConv2d(nn.Conv2d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        mask_type: str = "A",
        **kwargs,
    ):
        super().__init__(in_channels, out_channels, kernel_size, padding=kernel_size // 2, **kwargs)
        self.register_buffer("mask", torch.ones_like(self.weight))
        self.mask_type = mask_type
        self._build_mask()

    def _build_mask(self):
        h, w = self.kernel_size
        mid_h, mid_w = h // 2, w // 2
        with torch.no_grad():
            if h % 2 == 0 and w % 2 == 0:
                self.mask[:, :, mid_h, :mid_w] = 0
                self.mask[:, :, mid_h + 1:, :] = 0
            else:
                self.mask[:, :, mid_h, mid_w + 1:] = 0
                self.mask[:, :, mid_h + 1:, :] = 0
            if self.mask_type == "A":
                self.mask[:, :, mid_h, mid_w] = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.weight.data *= self.mask
        return super().forward(x)


class PixelCNN(nn.Module):
    def __init__(
        self,
        input_channels: int = 1,
        hidden_channels: int = 64,
        n_layers: int = 8,
        kernel_size: int = 7,
    ):
        super().__init__()
        self.input_channels = input_channels
        layers = []
        for i in range(n_layers):
            mask_type = "A" if i == 0 else "B"
            in_ch = input_channels if i == 0 else hidden_channels
            out_ch = hidden_channels if i < n_layers - 1 else input_channels
            layers.append(
                MaskedConv2d(in_ch, out_ch, kernel_size, mask_type=mask_type, padding=kernel_size // 2)
            )
            if i < n_layers - 1:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def generate(self, shape: Tuple[int, int, int, int], n_channels: int = 1) -> torch.Tensor:
        self.eval()
        batch, _, h, w = shape
        device = next(self.parameters()).device
        x = torch.zeros(batch, n_channels, h, w, device=device)
        with torch.no_grad():
            for i in range(h):
                for j in range(w):
                    logits = self(x)
                    probs = torch.softmax(logits[:, :, i, j], dim=1)
                    x[:, :, i, j] = torch.bernoulli(probs)
        return x

    def loss_fn(self, x: torch.Tensor) -> torch.Tensor:
        logits = self(x)
        return F.binary_cross_entropy_with_logits(logits, x)
