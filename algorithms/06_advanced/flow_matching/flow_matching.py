"""
Flow Matching (Lipman et al., 2022) / Rectified Flow — From Scratch
====================================================================
Constructs a probability path from a simple base distribution (N(0,1))
to the data distribution via a learned velocity field.  The conditional
flow matching objective regresses v_theta(x_t, t) against the closed-form
target velocity v = x_1 - x_0 for the straight-line interpolant
x_t = (1 - t) * x_0 + t * x_1.

Pure Python + NumPy implementation.  No ML libraries.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np


class CFM:
    """Conditional Flow Matching.

    Learns a velocity field v_theta(x_t, t) that pushes a standard-normal
    sample x_0 ~ N(0, I) toward a data sample x_1 along the straight-line
    path  x_t = (1 - t) * x_0 + t * x_1.

    Parameters
    ----------
    t_start : float, default=0.0
        Initial time.
    t_end : float, default=1.0
        Terminal time.
    """

    def __init__(self, t_start: float = 0.0, t_end: float = 1.0) -> None:
        self.t_start = t_start
        self.t_end = t_end

    def compute_velocity(self, x_0: np.ndarray, x_1: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Compute the target velocity for the straight-line path.

        The interpolant is  x_t = (1 - t) * x_0 + t * x_1, so the
        time-derivative is  v = d/dt x_t = x_1 - x_0 (constant).

        Parameters
        ----------
        x_0 : np.ndarray of shape (batch, dim)
            Source samples (from base distribution).
        x_1 : np.ndarray of shape (batch, dim)
            Target samples (from data distribution).
        t : np.ndarray of shape (batch,) or scalar
            Time values in [0, 1].

        Returns
        -------
        v : np.ndarray of shape (batch, dim)
            Target velocity = x_1 - x_0.
        """
        return x_1 - x_0

    def compute_loss(
        self,
        velocity_net: Callable[[np.ndarray, np.ndarray], np.ndarray],
        x_0: np.ndarray,
        x_1: np.ndarray,
    ) -> np.ndarray:
        """Compute the conditional flow matching MSE loss.

        Parameters
        ----------
        velocity_net : Callable[[x_t, t], v_pred]
            Neural network that predicts velocity given (x_t, t).
        x_0 : np.ndarray of shape (batch, dim)
            Source samples.
        x_1 : np.ndarray of shape (batch, dim)
            Target samples.

        Returns
        -------
        loss : float
            MSE(v_theta(x_t, t), x_1 - x_0).
        """
        batch = x_0.shape[0]
        t = np.random.uniform(self.t_start, self.t_end, size=(batch,))
        x_t = (1.0 - t[:, None]) * x_0 + t[:, None] * x_1
        v_target = self.compute_velocity(x_0, x_1, t)
        v_pred = velocity_net(x_t, t)
        return np.mean((v_pred - v_target) ** 2)

    def sample(
        self,
        velocity_net: Callable[[np.ndarray, np.ndarray], np.ndarray],
        n_samples: int,
        dim: int,
        n_steps: int = 100,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Generate samples by solving the ODE with Euler integration.

        dx/dt = v_theta(x_t, t),  x_0 ~ N(0, I).

        Parameters
        ----------
        velocity_net : Callable[[x_t, t], v_pred]
            Learned velocity field.
        n_samples : int
            Number of samples to generate.
        dim : int
            Dimensionality of each sample.
        n_steps : int, default=100
            Number of Euler steps.
        rng : np.random.Generator, optional

        Returns
        -------
        samples : np.ndarray of shape (n_samples, dim)
            Generated samples at t = 1.
        """
        if rng is None:
            rng = np.random.default_rng()
        dt = (self.t_end - self.t_start) / n_steps
        x_t = rng.standard_normal(size=(n_samples, dim))
        for step in range(n_steps):
            t = np.full((n_samples,), self.t_start + step * dt)
            v = velocity_net(x_t, t)
            x_t = x_t + v * dt
        return x_t
