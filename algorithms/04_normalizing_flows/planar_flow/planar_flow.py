import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from typing import List, Optional, Tuple


class PlanarFlow:
    def __init__(self, hidden_dim: int):
        self.hidden_dim = hidden_dim
        self.u = np.random.randn(hidden_dim).astype(np.float64) * 0.1
        self.w = np.random.randn(hidden_dim).astype(np.float64) * 0.1
        self.b = np.zeros(1, dtype=np.float64)

    def forward(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Transform z and compute log determinant of Jacobian.

        Parameters
        ----------
        z : np.ndarray of shape (batch, hidden_dim)

        Returns
        -------
        z_next : np.ndarray of shape (batch, hidden_dim)
        log_det : np.ndarray of shape (batch,)
        """
        inner = z @ self.w + self.b
        h = np.tanh(inner)
        h_deriv = 1.0 - h ** 2
        z_next = z + self.u * h[:, np.newaxis]

        psi = h_deriv[:, np.newaxis] * self.w[np.newaxis, :]
        det_term = 1.0 + psi @ self.u
        log_det = np.log(np.abs(det_term) + 1e-8)
        return z_next, log_det

    def inverse(self, z: np.ndarray, n_steps: int = 100, lr: float = 0.01) -> np.ndarray:
        """Numerical inverse via fixed-point iteration."""
        z_est = z.copy()
        for _ in range(n_steps):
            inner = z_est @ self.w + self.b
            h = np.tanh(inner)
            residual = z_est + self.u * h[:, np.newaxis] - z
            z_est = z_est - lr * residual
        return z_est


class PlanarFlowK:
    def __init__(self, num_flows: int, hidden_dim: int):
        self.num_flows = num_flows
        self.flows = [PlanarFlow(hidden_dim) for _ in range(num_flows)]

    def forward(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply K planar flows sequentially.

        Parameters
        ----------
        z : np.ndarray of shape (batch, hidden_dim)

        Returns
        -------
        z_k : np.ndarray of shape (batch, hidden_dim)
        total_log_det : np.ndarray of shape (batch,)
        """
        total_log_det = np.zeros(z.shape[0], dtype=np.float64)
        z_k = z.copy()
        for flow in self.flows:
            z_k, log_det = flow.forward(z_k)
            total_log_det += log_det
        return z_k, total_log_det

    def inverse(self, z: np.ndarray) -> np.ndarray:
        """Apply inverse of K flows sequentially (backwards)."""
        z_k = z.copy()
        for flow in reversed(self.flows):
            z_k = flow.inverse(z_k)
        return z_k

    def sample_and_log_prob(self, base_samples: np.ndarray, base_log_prob: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        z, log_det = self.forward(base_samples)
        log_prob = base_log_prob - log_det
        return z, log_prob
