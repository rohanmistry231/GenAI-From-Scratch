"""
Consistency Models (Song et al., 2023) — From Scratch
========================================================
A consistency model learns a function f(x_t, t) that maps any noisy
sample x_t directly back to the clean data x_0.  The self-consistency
property ensures f(x_t, t) = f(x_{t'}, t') for any t, t' on the same
ODE trajectory, enabling single-step generation.

Pure Python + NumPy implementation.  No ML libraries.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np


def _default_schedule(T: int) -> np.ndarray:
    """Cosine noise schedule (simplified)."""
    betas = np.linspace(1e-4, 0.02, T)
    alphas = 1.0 - betas
    alpha_bars = np.cumprod(alphas)
    return alpha_bars


class ConsistencyModel:
    """Consistency Model for single-step or few-step generation.

    Learns a mapping f(x_t, t) -> x_0 that satisfies self-consistency:
    for any t, s on the same ODE trajectory,  f(x_t, t) ≈ f(x_s, s).

    Parameters
    ----------
    unet : Callable[[np.ndarray, np.ndarray], np.ndarray]
        A noise-prediction network with signature (x_t, t) -> epsilon_pred.
        Used to compute the target x_0 during distillation.
    scheduler : Callable[[int], np.ndarray], optional
        Function that returns alpha_bar(t) for t in [0, T-1].
        Defaults to a cosine schedule with T=1000.
    T : int, default=1000
        Number of discretisation steps.
    """

    def __init__(
        self,
        unet: Callable[[np.ndarray, np.ndarray], np.ndarray],
        scheduler: Optional[Callable[[int], np.ndarray]] = None,
        T: int = 1000,
    ) -> None:
        self.unet = unet
        self.T = T
        self.alpha_bars = scheduler(T) if scheduler is not None else _default_schedule(T)

    def consistency_loss(
        self,
        f: Callable[[np.ndarray, np.ndarray], np.ndarray],
        x_0: np.ndarray,
    ) -> np.ndarray:
        """Self-consistency loss for direct training.

        ||f(x_t, t) - f(x_{t-1}, t-1)||^2  where  x_t = sqrt(alpha_bar(t)) * x_0
        + sqrt(1 - alpha_bar(t)) * eps.

        Parameters
        ----------
        f : Callable[[x_t, t], x_0_pred]
            The consistency function being learned.
        x_0 : np.ndarray of shape (batch, *img_dims)
            Clean data samples.

        Returns
        -------
        loss : float
            Mean squared consistency error.
        """
        batch = x_0.shape[0]
        t = np.random.randint(1, self.T, size=(batch,))
        eps = np.random.randn(*x_0.shape)

        sqrt_ab = np.sqrt(self.alpha_bars[t].reshape(-1, *([1] * (x_0.ndim - 1))))
        sqrt_1m_ab = np.sqrt(1.0 - self.alpha_bars[t].reshape(-1, *([1] * (x_0.ndim - 1))))
        x_t = sqrt_ab * x_0 + sqrt_1m_ab * eps

        # Compute target from previous timestep
        t_prev = np.maximum(t - 1, 0)
        sqrt_ab_prev = np.sqrt(self.alpha_bars[t_prev].reshape(-1, *([1] * (x_0.ndim - 1))))
        sqrt_1m_ab_prev = np.sqrt(1.0 - self.alpha_bars[t_prev].reshape(-1, *([1] * (x_0.ndim - 1))))
        x_t_prev = sqrt_ab_prev * x_0 + sqrt_1m_ab_prev * eps

        f_t = f(x_t, t.astype(np.float64))
        f_t_prev = f(x_t_prev, t_prev.astype(np.float64))

        return np.mean((f_t - f_t_prev) ** 2)

    def distill_loss(
        self,
        f: Callable[[np.ndarray, np.ndarray], np.ndarray],
        x_0: np.ndarray,
    ) -> np.ndarray:
        """Distillation loss: force f(x_t, t) to match the clean prediction
        from the teacher DDPM (by solving the ODE step).

        Here we use a simplified one-step denoising target:
        x_0_pred = (x_t - sqrt(1 - alpha_bar(t)) * eps_theta(x_t, t)) / sqrt(alpha_bar(t))

        Parameters
        ----------
        f : Callable[[x_t, t], x_0_pred]
            Student consistency function.
        x_0 : np.ndarray of shape (batch, *img_dims)
            Clean data samples.

        Returns
        -------
        loss : float
            Mean squared distillation error.
        """
        batch = x_0.shape[0]
        t = np.random.randint(1, self.T, size=(batch,))
        eps = np.random.randn(*x_0.shape)

        sqrt_ab = np.sqrt(self.alpha_bars[t].reshape(-1, *([1] * (x_0.ndim - 1))))
        sqrt_1m_ab = np.sqrt(1.0 - self.alpha_bars[t].reshape(-1, *([1] * (x_0.ndim - 1))))
        x_t = sqrt_ab * x_0 + sqrt_1m_ab * eps

        # Teacher prediction (x_0 from DDPM denoising)
        eps_pred = self.unet(x_t, t.astype(np.float64))
        x_0_teacher = (x_t - sqrt_1m_ab * eps_pred) / sqrt_ab

        # Student prediction
        x_0_student = f(x_t, t.astype(np.float64))

        return np.mean((x_0_student - x_0_teacher) ** 2)

    def sample(
        self,
        f: Callable[[np.ndarray, np.ndarray], np.ndarray],
        n_samples: int,
        img_size: int,
        channels: int,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Single-step generation via the consistency function.

        x_0 = f(x_T, T)  where  x_T ~ N(0, I).

        Parameters
        ----------
        f : Callable[[x_t, t], x_0_pred]
            Trained consistency function.
        n_samples : int
            Number of samples to generate.
        img_size : int
            Spatial size (height, width).
        channels : int
            Number of image channels.
        rng : np.random.Generator, optional

        Returns
        -------
        samples : np.ndarray of shape (n_samples, channels, img_size, img_size)
        """
        if rng is None:
            rng = np.random.default_rng()
        x_T = rng.standard_normal(size=(n_samples, channels, img_size, img_size))
        samples = f(x_T, np.full((n_samples,), float(self.T - 1)))
        return samples
