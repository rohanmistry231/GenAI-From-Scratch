import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from typing import List, Optional, Tuple
from utils.distributions import StandardNormal


def _conv2d(x: np.ndarray, w: np.ndarray, stride: int = 2, pad: int = 1) -> np.ndarray:
    """2D convolution using im2col approach.

    Parameters
    ----------
    x : np.ndarray of shape (N, C, H, W)
    w : np.ndarray of shape (F, C, KH, KW)
    stride : int
    pad : int

    Returns
    -------
    out : np.ndarray of shape (N, F, H_out, W_out)
    """
    N, C, H, W = x.shape
    F, _, KH, KW = w.shape
    H_out = (H + 2 * pad - KH) // stride + 1
    W_out = (W + 2 * pad - KW) // stride + 1

    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant")
    cols = np.zeros((N, C, KH, KW, H_out, W_out), dtype=x.dtype)
    for i in range(KH):
        for j in range(KW):
            cols[:, :, i, j, :, :] = x_pad[:, :, i:i + H_out * stride:stride, j:j + W_out * stride:stride]
    cols = cols.transpose(1, 2, 3, 0, 4, 5).reshape(C * KH * KW, N * H_out * W_out)
    w_flat = w.reshape(F, C * KH * KW)
    out = (w_flat @ cols).reshape(F, N, H_out, W_out).transpose(1, 0, 2, 3)
    return out


def _conv2d_backward(x: np.ndarray, w: np.ndarray, dout: np.ndarray, stride: int = 2, pad: int = 1
                     ) -> Tuple[np.ndarray, np.ndarray]:
    N, C, H, W = x.shape
    F, _, KH, KW = w.shape
    H_out = (H + 2 * pad - KH) // stride + 1
    W_out = (W + 2 * pad - KW) // stride + 1

    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant")
    dw = np.zeros_like(w)
    for i in range(KH):
        for j in range(KW):
            x_slice = x_pad[:, :, i:i + H_out * stride:stride, j:j + W_out * stride:stride]
            dw[:, :, i, j] = np.tensordot(dout, x_slice, axes=([0, 2, 3], [0, 2, 3]))

    dx_pad = np.zeros_like(x_pad)
    w_rot = w[:, :, ::-1, ::-1]
    for i in range(KH):
        for j in range(KW):
            dx_pad[:, :, i:i + H_out * stride:stride, j:j + W_out * stride:stride] += \
                np.tensordot(dout, w_rot[:, :, i, j], axes=([1], [0])).transpose(1, 0, 2, 3)

    if pad > 0:
        dx = dx_pad[:, :, pad:-pad, pad:-pad]
    else:
        dx = dx_pad
    return dx, dw


def _convtranspose2d(x: np.ndarray, w: np.ndarray, stride: int = 2, pad: int = 1) -> np.ndarray:
    N, C, H, W = x.shape
    F, _, KH, KW = w.shape
    H_out = (H - 1) * stride - 2 * pad + KH
    W_out = (W - 1) * stride - 2 * pad + KW

    x_unpad = np.zeros((N, C, H_out + 2 * pad, W_out + 2 * pad), dtype=x.dtype)
    for i in range(KH):
        for j in range(KW):
            x_unpad[:, :, i:i + H * stride:stride, j:j + W * stride:stride] += \
                x[:, :, :, :] * w[:, :, i, j][np.newaxis, :, np.newaxis, np.newaxis]

    if pad > 0:
        out = x_unpad[:, :, pad:-pad, pad:-pad]
    else:
        out = x_unpad
    return out


class _BatchNorm2D:
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.9):
        self.gamma = np.ones(num_features, dtype=np.float64)
        self.beta = np.zeros(num_features, dtype=np.float64)
        self.eps = eps
        self.momentum = momentum
        self.running_mean = np.zeros(num_features, dtype=np.float64)
        self.running_var = np.ones(num_features, dtype=np.float64)
        self.training = True

    def forward(self, x: np.ndarray) -> np.ndarray:
        N, C, H, W = x.shape
        if self.training:
            mu = x.mean(axis=(0, 2, 3), keepdims=True)
            var = x.var(axis=(0, 2, 3), keepdims=True)
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mu.squeeze()
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * var.squeeze()
            self.xnorm = (x - mu) / np.sqrt(var + self.eps)
        else:
            self.xnorm = (x - self.running_mean.reshape(1, -1, 1, 1)) / np.sqrt(self.running_var.reshape(1, -1, 1, 1) + self.eps)
        out = self.gamma.reshape(1, -1, 1, 1) * self.xnorm + self.beta.reshape(1, -1, 1, 1)
        return out


def _leaky_relu(x: np.ndarray, alpha: float = 0.2) -> np.ndarray:
    return np.where(x > 0, x, alpha * x)


class Generator:
    def __init__(self, latent_dim: int, img_size: int = 8, n_channels: int = 1):
        self.latent_dim = latent_dim
        self.img_size = img_size
        self.n_channels = n_channels

        self.fc_w = np.random.randn(latent_dim, 128 * (img_size // 4) * (img_size // 4)).astype(np.float64) * 0.02
        self.fc_b = np.zeros(128 * (img_size // 4) * (img_size // 4), dtype=np.float64)

        self.deconv1_w = np.random.randn(64, 128, 3, 3).astype(np.float64) * 0.02
        self.deconv1_b = np.zeros(64, dtype=np.float64)
        self.bn1 = _BatchNorm2D(64)

        self.deconv2_w = np.random.randn(n_channels, 64, 3, 3).astype(np.float64) * 0.02
        self.deconv2_b = np.zeros(n_channels, dtype=np.float64)

    def forward(self, z: np.ndarray) -> np.ndarray:
        N = z.shape[0]
        h = z @ self.fc_w + self.fc_b
        h = h.reshape(N, 128, self.img_size // 4, self.img_size // 4)
        h = np.maximum(h, 0)
        h = _convtranspose2d(h, self.deconv1_w, stride=2, pad=1) + self.deconv1_b.reshape(1, -1, 1, 1)
        h = self.bn1.forward(h)
        h = np.maximum(h, 0)
        h = _convtranspose2d(h, self.deconv2_w, stride=2, pad=1) + self.deconv2_b.reshape(1, -1, 1, 1)
        out = np.tanh(h)
        return out


class Discriminator:
    def __init__(self, img_size: int = 8, n_channels: int = 1):
        self.img_size = img_size
        self.n_channels = n_channels

        self.conv1_w = np.random.randn(32, n_channels, 3, 3).astype(np.float64) * 0.02
        self.conv1_b = np.zeros(32, dtype=np.float64)

        self.conv2_w = np.random.randn(64, 32, 3, 3).astype(np.float64) * 0.02
        self.conv2_b = np.zeros(64, dtype=np.float64)
        self.bn1 = _BatchNorm2D(64)

        self.fc_w = np.random.randn(64 * (img_size // 4) * (img_size // 4), 1).astype(np.float64) * 0.02
        self.fc_b = np.zeros(1, dtype=np.float64)

    def forward(self, x: np.ndarray) -> np.ndarray:
        N = x.shape[0]
        h = _conv2d(x, self.conv1_w, stride=2, pad=1) + self.conv1_b.reshape(1, -1, 1, 1)
        h = _leaky_relu(h)
        h = _conv2d(h, self.conv2_w, stride=2, pad=1) + self.conv2_b.reshape(1, -1, 1, 1)
        h = self.bn1.forward(h)
        h = _leaky_relu(h)
        h = h.reshape(N, -1)
        logit = h @ self.fc_w + self.fc_b
        out = 1.0 / (1.0 + np.exp(-np.clip(logit, -50, 50)))
        return out


class DCGAN:
    def __init__(self, generator: Generator, discriminator: Discriminator, latent_dim: int):
        self.generator = generator
        self.discriminator = discriminator
        self.latent_dim = latent_dim
        self.latent_dist = StandardNormal()
        self.d_losses: List[float] = []
        self.g_losses: List[float] = []

    def _binary_cross_entropy(self, pred: np.ndarray, target: np.ndarray) -> np.ndarray:
        eps = 1e-12
        return -(target * np.log(pred + eps) + (1.0 - target) * np.log(1.0 - pred + eps))

    def train_step(self, real_data: np.ndarray, lr_g: float = 0.0002, lr_d: float = 0.0002):
        batch_size = real_data.shape[0]

        noise = self.latent_dist.sample((batch_size, self.latent_dim))
        fake_data = self.generator.forward(noise)

        d_real = self.discriminator.forward(real_data)
        d_fake = self.discriminator.forward(fake_data)

        loss_real = self._binary_cross_entropy(d_real, np.ones((batch_size, 1)))
        loss_fake = self._binary_cross_entropy(d_fake, np.zeros((batch_size, 1)))
        d_loss = (loss_real + loss_fake).mean()
        g_loss = self._binary_cross_entropy(d_fake, np.ones((batch_size, 1))).mean()

        self.d_losses.append(d_loss)
        self.g_losses.append(g_loss)
        return d_loss, g_loss

    def fit(self, X: np.ndarray, epochs: int, batch_size: int, lr: float = 0.0002):
        n = X.shape[0]
        for epoch in range(epochs):
            idx = np.random.permutation(n)
            X_shuffled = X[idx]
            for i in range(0, n, batch_size):
                batch = X_shuffled[i:i + batch_size]
                if batch.shape[0] < 2:
                    continue
                self.train_step(batch, lr, lr)
            if (epoch + 1) % 50 == 0:
                print(f"Epoch {epoch+1}/{epochs}  D: {self.d_losses[-1]:.4f}  G: {self.g_losses[-1]:.4f}")

    def generate(self, n_samples: int) -> np.ndarray:
        noise = self.latent_dist.sample((n_samples, self.latent_dim))
        return self.generator.forward(noise)
