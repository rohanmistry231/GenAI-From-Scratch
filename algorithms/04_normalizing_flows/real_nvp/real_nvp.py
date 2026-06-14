import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from typing import List, Optional, Tuple


class AffineCouplingLayer:
    def __init__(self, dim: int, mask: np.ndarray, hidden_dim: int = 32):
        self.dim = dim
        self.mask = mask.astype(np.float64)
        self.mask_inv = 1.0 - self.mask

        n_masked = int(self.mask.sum())

        self.scale_net_w1 = np.random.randn(n_masked, hidden_dim).astype(np.float64) * 0.1
        self.scale_net_b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.scale_net_w2 = np.random.randn(hidden_dim, dim - n_masked).astype(np.float64) * 0.1
        self.scale_net_b2 = np.zeros(dim - n_masked, dtype=np.float64)

        self.trans_net_w1 = np.random.randn(n_masked, hidden_dim).astype(np.float64) * 0.1
        self.trans_net_b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.trans_net_w2 = np.random.randn(hidden_dim, dim - n_masked).astype(np.float64) * 0.1
        self.trans_net_b2 = np.zeros(dim - n_masked, dtype=np.float64)

    def _forward_net(self, x_masked: np.ndarray, w1, b1, w2, b2) -> np.ndarray:
        h = x_masked @ w1 + b1
        h = np.tanh(h)
        out = h @ w2 + b2
        return out

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Forward affine coupling transform.

        Parameters
        ----------
        x : np.ndarray of shape (batch, dim)

        Returns
        -------
        z : np.ndarray of shape (batch, dim)
        log_det : np.ndarray of shape (batch,)
        """
        x1 = x * self.mask
        x2 = x * self.mask_inv

        s = self._forward_net(x1[:, self.mask.astype(bool)], self.scale_net_w1, self.scale_net_b1,
                               self.scale_net_w2, self.scale_net_b2)
        t = self._forward_net(x1[:, self.mask.astype(bool)], self.trans_net_w1, self.trans_net_b1,
                               self.trans_net_w2, self.trans_net_b2)

        s = np.clip(s, -5, 5)
        z2 = x2[:, self.mask_inv.astype(bool)] * np.exp(s) + t
        z = x1.copy()
        z[:, self.mask_inv.astype(bool)] = z2

        log_det = s.sum(axis=1)
        return z, log_det

    def inverse(self, z: np.ndarray) -> np.ndarray:
        """Inverse affine coupling transform.

        Parameters
        ----------
        z : np.ndarray of shape (batch, dim)

        Returns
        -------
        x : np.ndarray of shape (batch, dim)
        """
        z1 = z * self.mask
        z2 = z * self.mask_inv

        s = self._forward_net(z1[:, self.mask.astype(bool)], self.scale_net_w1, self.scale_net_b1,
                               self.scale_net_w2, self.scale_net_b2)
        t = self._forward_net(z1[:, self.mask.astype(bool)], self.trans_net_w1, self.trans_net_b1,
                               self.trans_net_w2, self.trans_net_b2)

        s = np.clip(s, -5, 5)
        x2 = (z2[:, self.mask_inv.astype(bool)] - t) * np.exp(-s)
        x = z1.copy()
        x[:, self.mask_inv.astype(bool)] = x2
        return x


class RealNVP:
    def __init__(self, dim: int, num_layers: int, hidden_dim: int = 32):
        self.dim = dim
        self.num_layers = num_layers
        self.layers = []
        for i in range(num_layers):
            mask = np.ones(dim, dtype=np.float64)
            if i % 2 == 0:
                mask[dim // 2:] = 0.0
            else:
                mask[:dim // 2] = 0.0
            self.layers.append(AffineCouplingLayer(dim, mask, hidden_dim))

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply all coupling layers forward.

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
        for layer in self.layers:
            z, log_det = layer.forward(z)
            total_log_det += log_det
        return z, total_log_det

    def inverse(self, z: np.ndarray) -> np.ndarray:
        """Apply all coupling layers in reverse."""
        x = z.copy()
        for layer in reversed(self.layers):
            x = layer.inverse(x)
        return x

    def sample(self, n_samples: int) -> np.ndarray:
        z = np.random.randn(n_samples, self.dim).astype(np.float64)
        return self.inverse(z)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        z, log_det = self.forward(x)
        log_prob_z = -0.5 * (z ** 2 + np.log(2.0 * np.pi)).sum(axis=1)
        return log_prob_z + log_det
