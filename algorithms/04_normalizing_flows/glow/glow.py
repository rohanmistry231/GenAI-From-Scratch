import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from typing import List, Optional, Tuple


class ActNorm:
    def __init__(self, dim: int):
        self.dim = dim
        self.scale = np.ones(dim, dtype=np.float64)
        self.bias = np.zeros(dim, dtype=np.float64)
        self.initialized = False

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Activation normalization forward.

        Parameters
        ----------
        x : np.ndarray of shape (batch, dim)

        Returns
        -------
        y : np.ndarray of shape (batch, dim)
        log_det : np.ndarray of shape (batch,)
        """
        if not self.initialized:
            self.bias = -x.mean(axis=0)
            self.scale = 1.0 / (x.std(axis=0) + 1e-6)
            self.initialized = True

        y = (x + self.bias) * self.scale
        log_det = np.full(x.shape[0], np.log(np.abs(self.scale)).sum())
        return y, log_det

    def inverse(self, y: np.ndarray) -> np.ndarray:
        return y / self.scale - self.bias


class InvConv1x1:
    def __init__(self, dim: int, num_channels: int = 1):
        self.dim = dim
        self.num_channels = num_channels
        self.W = np.random.randn(dim, dim).astype(np.float64)
        self.W = self.W / np.linalg.norm(self.W, axis=0, keepdims=True)
        self._log_det_W = np.log(np.abs(np.linalg.det(self.W)) + 1e-8)

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Invertible 1x1 convolution.

        Parameters
        ----------
        x : np.ndarray of shape (batch, dim)

        Returns
        -------
        y : np.ndarray of shape (batch, dim)
        log_det : np.ndarray of shape (batch,)
        """
        y = x @ self.W
        log_det = np.full(x.shape[0], self._log_det_W)
        return y, log_det

    def inverse(self, y: np.ndarray) -> np.ndarray:
        W_inv = np.linalg.inv(self.W)
        return y @ W_inv


class AffineCouplingLayer:
    def __init__(self, dim: int, mask: np.ndarray, hidden_dim: int = 32):
        self.dim = dim
        self.mask = mask.astype(np.float64)
        self.mask_inv = 1.0 - self.mask
        n_masked = int(self.mask.sum())

        self.s_w1 = np.random.randn(n_masked, hidden_dim).astype(np.float64) * 0.05
        self.s_b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.s_w2 = np.random.randn(hidden_dim, dim - n_masked).astype(np.float64) * 0.05
        self.s_b2 = np.zeros(dim - n_masked, dtype=np.float64)

        self.t_w1 = np.random.randn(n_masked, hidden_dim).astype(np.float64) * 0.05
        self.t_b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.t_w2 = np.random.randn(hidden_dim, dim - n_masked).astype(np.float64) * 0.05
        self.t_b2 = np.zeros(dim - n_masked, dtype=np.float64)

    def _net(self, x_masked, w1, b1, w2, b2):
        h = np.tanh(x_masked @ w1 + b1)
        return h @ w2 + b2

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x1 = x * self.mask
        s = self._net(x1[:, self.mask.astype(bool)], self.s_w1, self.s_b1, self.s_w2, self.s_b2)
        t = self._net(x1[:, self.mask.astype(bool)], self.t_w1, self.t_b1, self.t_w2, self.t_b2)
        s = np.clip(s, -5, 5)
        z2 = x[:, self.mask_inv.astype(bool)] * np.exp(s) + t
        z = x1.copy()
        z[:, self.mask_inv.astype(bool)] = z2
        log_det = s.sum(axis=1)
        return z, log_det

    def inverse(self, z: np.ndarray) -> np.ndarray:
        z1 = z * self.mask
        s = self._net(z1[:, self.mask.astype(bool)], self.s_w1, self.s_b1, self.s_w2, self.s_b2)
        t = self._net(z1[:, self.mask.astype(bool)], self.t_w1, self.t_b1, self.t_w2, self.t_b2)
        s = np.clip(s, -5, 5)
        x2 = (z[:, self.mask_inv.astype(bool)] - t) * np.exp(-s)
        x = z1.copy()
        x[:, self.mask_inv.astype(bool)] = x2
        return x


class FlowStep:
    def __init__(self, dim: int, hidden_dim: int = 32):
        self.actnorm = ActNorm(dim)
        self.invconv = InvConv1x1(dim)
        mask = np.ones(dim, dtype=np.float64)
        mask[dim // 2:] = 0.0
        self.affine = AffineCouplingLayer(dim, mask, hidden_dim)

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        z, ld1 = self.actnorm.forward(x)
        z, ld2 = self.invconv.forward(z)
        z, ld3 = self.affine.forward(z)
        return z, ld1 + ld2 + ld3

    def inverse(self, z: np.ndarray) -> np.ndarray:
        x = self.affine.inverse(z)
        x = self.invconv.inverse(x)
        x = self.actnorm.inverse(x)
        return x


class Glow:
    def __init__(self, dim: int, num_steps: int, hidden_dim: int = 32):
        self.dim = dim
        self.num_steps = num_steps
        self.steps = [FlowStep(dim, hidden_dim) for _ in range(num_steps)]

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply all flow steps forward.

        Parameters
        ----------
        x : np.ndarray of shape (batch, dim)

        Returns
        -------
        z : np.ndarray of shape (batch, dim)
        total_log_det : np.ndarray of shape (batch,)
        """
        z = x.copy()
        total_log_det = np.zeros(x.shape[0], dtype=np.float64)
        for step in self.steps:
            z, ld = step.forward(z)
            total_log_det += ld
        return z, total_log_det

    def inverse(self, z: np.ndarray) -> np.ndarray:
        x = z.copy()
        for step in reversed(self.steps):
            x = step.inverse(x)
        return x

    def sample(self, n_samples: int) -> np.ndarray:
        z = np.random.randn(n_samples, self.dim).astype(np.float64)
        return self.inverse(z)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        z, log_det = self.forward(x)
        log_prob_z = -0.5 * (z ** 2 + np.log(2.0 * np.pi)).sum(axis=1)
        return log_prob_z + log_det
