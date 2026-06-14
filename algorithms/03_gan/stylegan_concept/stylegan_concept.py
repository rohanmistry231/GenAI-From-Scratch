import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from typing import List, Optional, Tuple
from utils.distributions import StandardNormal


class MappingNetwork:
    def __init__(self, latent_dim: int, w_dim: int = 64, n_layers: int = 3):
        self.latent_dim = latent_dim
        self.w_dim = w_dim

        dims = [latent_dim] * (n_layers + 1)
        dims[-1] = w_dim
        self.weights = []
        self.biases = []
        for i in range(len(dims) - 1):
            scale = np.sqrt(2.0 / dims[i])
            self.weights.append(np.random.randn(dims[i], dims[i + 1]).astype(np.float64) * scale)
            self.biases.append(np.zeros(dims[i + 1], dtype=np.float64))

    def _leaky_relu(self, x: np.ndarray, alpha: float = 0.2) -> np.ndarray:
        return np.where(x > 0, x, alpha * x)

    def forward(self, z: np.ndarray) -> np.ndarray:
        h = z
        for i in range(len(self.weights) - 1):
            h = h @ self.weights[i] + self.biases[i]
            h = self._leaky_relu(h)
        w = h @ self.weights[-1] + self.biases[-1]
        return w


class AdaIN:
    def __init__(self, channels: int):
        self.channels = channels
        self.affine_w = np.random.randn(channels, channels).astype(np.float64) * 0.1
        self.affine_b = np.random.randn(channels, channels).astype(np.float64) * 0.1

    def forward(self, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        """Adaptive Instance Normalization.

        Parameters
        ----------
        x : np.ndarray of shape (N, C, H, W)
        w : np.ndarray of shape (N, W_dim)

        Returns
        -------
        out : np.ndarray of shape (N, C, H, W)
        """
        N, C, H, W = x.shape
        mu = x.mean(axis=(2, 3), keepdims=True)
        std = x.std(axis=(2, 3), keepdims=True) + 1e-8
        x_norm = (x - mu) / std

        style_scale = w @ self.affine_w.T
        style_bias = w @ self.affine_b.T
        style_scale = style_scale[:, :, np.newaxis, np.newaxis]
        style_bias = style_bias[:, :, np.newaxis, np.newaxis]

        out = style_scale * x_norm + style_bias
        return out


class SynthesisBlock:
    def __init__(self, in_channels: int, out_channels: int, w_dim: int = 64):
        self.in_channels = in_channels
        self.out_channels = out_channels

        if in_channels > 0:
            self.conv_w = np.random.randn(out_channels, in_channels, 3, 3).astype(np.float64) * 0.1
            self.conv_b = np.zeros(out_channels, dtype=np.float64)
        self.adain1 = AdaIN(out_channels)
        self.adain2 = AdaIN(out_channels)
        self.noise_scale = np.ones(out_channels, dtype=np.float64) * 0.1

    def forward(self, x: Optional[np.ndarray], w: np.ndarray) -> np.ndarray:
        N = w.shape[0]
        if x is None:
            h = np.zeros((N, self.out_channels, 4, 4), dtype=np.float64)
        else:
            h = np.repeat(np.repeat(x, 2, axis=2), 2, axis=3)
            if self.in_channels != self.out_channels:
                pad = np.zeros((N, self.out_channels, h.shape[2], h.shape[3]), dtype=np.float64)
                pad[:, :self.in_channels] = h
                h = pad

        if x is not None:
            h = self._conv2d(h, self.conv_w) + self.conv_b.reshape(1, -1, 1, 1)
        noise = np.random.randn(N, self.out_channels, h.shape[2], h.shape[3]).astype(np.float64) * self.noise_scale.reshape(1, -1, 1, 1)
        h = h + noise
        h = self.adain1.forward(h, w)
        h = np.maximum(h, 0)

        h = self._conv2d(h, self.conv_w) + self.conv_b.reshape(1, -1, 1, 1)
        noise2 = np.random.randn(N, self.out_channels, h.shape[2], h.shape[3]).astype(np.float64) * self.noise_scale.reshape(1, -1, 1, 1)
        h = h + noise2
        h = self.adain2.forward(h, w)
        h = np.maximum(h, 0)

        return h

    def _conv2d(self, x: np.ndarray, w: np.ndarray, stride: int = 1, pad: int = 1) -> np.ndarray:
        N, C, H, W = x.shape
        F, _, KH, KW = w.shape
        H_out = (H + 2 * pad - KH) // stride + 1
        W_out = (W + 2 * pad - KW) // stride + 1
        x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant")
        out = np.zeros((N, F, H_out, W_out), dtype=x.dtype)
        for i in range(H_out):
            for j in range(W_out):
                out[:, :, i, j] = np.tensordot(x_pad[:, :, i * stride:i * stride + KH, j * stride:j * stride + KW],
                                                w, axes=([1, 2, 3], [1, 2, 3]))
        return out


class SynthesisNetwork:
    def __init__(self, w_dim: int = 64, img_size: int = 32):
        self.w_dim = w_dim
        self.img_size = img_size
        self.blocks = [
            SynthesisBlock(0, 32, w_dim),
            SynthesisBlock(32, 16, w_dim),
        ]

    def forward(self, w: np.ndarray) -> np.ndarray:
        x = None
        for block in self.blocks:
            x = block.forward(x, w)
        out = np.tanh(x)
        return out


class StyleGAN:
    def __init__(self, mapping_network: MappingNetwork, synthesis_network: SynthesisNetwork, latent_dim: int):
        self.mapping_network = mapping_network
        self.synthesis_network = synthesis_network
        self.latent_dim = latent_dim
        self.latent_dist = StandardNormal()

    def generate(self, n_samples: int) -> np.ndarray:
        z = self.latent_dist.sample((n_samples, self.latent_dim))
        w = self.mapping_network.forward(z)
        return self.synthesis_network.forward(w)

    def style_mixing(self, n_samples: int, mix_layer: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        z1 = self.latent_dist.sample((n_samples, self.latent_dim))
        z2 = self.latent_dist.sample((n_samples, self.latent_dim))
        w1 = self.mapping_network.forward(z1)
        w2 = self.mapping_network.forward(z2)

        img1 = self.synthesis_network.forward(w1)
        img2 = self.synthesis_network.forward(w2)

        w_mixed = w2.copy()
        w_mixed[:, :self.synthesis_network.blocks[mix_layer].out_channels] = \
            w1[:, :self.synthesis_network.blocks[mix_layer].out_channels]
        img_mixed = self.synthesis_network.forward(w_mixed)

        return img1, img2, img_mixed
