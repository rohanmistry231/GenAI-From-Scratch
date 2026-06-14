"""
Sampling utilities for diffusion, score-based, and flow-matching models.
"""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np


def ancestral_sampling(
    x_t: np.ndarray,
    noise_pred: np.ndarray,
    timestep: int,
    scheduler: Dict[str, np.ndarray],
) -> np.ndarray:
    """Single DDPM ancestral sampling step.

    x_{t-1} = 1/sqrt(alpha_t) * (x_t - beta_t / sqrt(1 - alpha_bar_t) * noise_pred)
              + sigma_t * z

    Parameters
    ----------
    x_t : np.ndarray
        Noisy sample at timestep t.
    noise_pred : np.ndarray
        Predicted noise (same shape as x_t).
    timestep : int
        Current timestep index (0-indexed).
    scheduler : dict
        Must contain keys "alpha", "alpha_bar", "beta", "sigma" as 1D arrays
        indexed by timestep.

    Returns
    -------
    x_{t-1} : np.ndarray
        Denoised sample at previous timestep.
    """
    alpha = scheduler["alpha"][timestep]
    alpha_bar = scheduler["alpha_bar"][timestep]
    beta = scheduler["beta"][timestep]
    sigma = scheduler.get("sigma", np.sqrt(beta))[timestep]

    coeff1 = 1.0 / np.sqrt(alpha)
    coeff2 = beta / np.sqrt(1.0 - alpha_bar)

    x_prev = coeff1 * (x_t - coeff2 * noise_pred)

    if timestep > 0:
        z = np.random.randn(*x_t.shape)
        x_prev = x_prev + sigma * z

    return x_prev


def ddim_step(
    x_t: np.ndarray,
    noise_pred: np.ndarray,
    timestep: int,
    next_timestep: int,
    scheduler: Dict[str, np.ndarray],
    eta: float = 0.0,
) -> np.ndarray:
    """Single DDIM deterministic sampling step.

    Parameters
    ----------
    x_t : np.ndarray
        Noisy sample at timestep t.
    noise_pred : np.ndarray
        Predicted noise (same shape as x_t).
    timestep : int
        Current timestep index.
    next_timestep : int
        Target timestep (t - stride).
    scheduler : dict
        Must contain "alpha_bar" as 1D array indexed by timestep.
    eta : float, default=0.0
        Stochasticity parameter (0 = deterministic DDIM).

    Returns
    -------
    x_{t-1} : np.ndarray
    """
    alpha_bar_t = scheduler["alpha_bar"][timestep]
    alpha_bar_s = scheduler["alpha_bar"][next_timestep]

    x0_pred = (x_t - np.sqrt(1.0 - alpha_bar_t) * noise_pred) / np.sqrt(alpha_bar_t)
    eps = noise_pred

    sigma = eta * np.sqrt((1.0 - alpha_bar_s) / (1.0 - alpha_bar_t)) * np.sqrt(1.0 - alpha_bar_t / alpha_bar_s)
    c1 = np.sqrt(alpha_bar_s)
    c2 = np.sqrt(1.0 - alpha_bar_s - sigma ** 2)

    noise = np.random.randn(*x_t.shape) if sigma > 0 else 0.0
    x_next = c1 * x0_pred + c2 * eps + sigma * noise
    return x_next


def langevin_dynamics(
    x: np.ndarray,
    score_fn: Callable[[np.ndarray], np.ndarray],
    step_size: float,
    n_steps: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Langevin dynamics sampling for score-based models.

    x_{t+1} = x_t + 0.5 * step_size * score_fn(x_t) + sqrt(step_size) * z_t

    Parameters
    ----------
    x : np.ndarray
        Initial sample (usually random noise).
    score_fn : callable
        Function estimating the score: (x) -> predicted score.
    step_size : float
        Langevin step size (epsilon).
    n_steps : int
        Number of Langevin steps.
    rng : np.random.Generator, optional

    Returns
    -------
    x : np.ndarray
        Sampled point after n_steps of Langevin dynamics.
    """
    if rng is None:
        rng = np.random.default_rng()

    for _ in range(n_steps):
        score = score_fn(x)
        noise = rng.standard_normal(size=x.shape)
        x = x + 0.5 * step_size * score + np.sqrt(step_size) * noise

    return x


def euler_ode(
    x: np.ndarray,
    drift_fn: Callable[[np.ndarray, float], np.ndarray],
    t_start: float,
    t_end: float,
    n_steps: int,
) -> np.ndarray:
    """Euler ODE solver for flow matching / probability flow.

    dx/dt = drift_fn(x, t)

    Parameters
    ----------
    x : np.ndarray
        Initial point (usually random noise at t_start).
    drift_fn : callable
        Vector field: (x, t) -> drift.
    t_start : float
        Start time (e.g., 1.0 for diffusion).
    t_end : float
        End time (e.g., 0.0 for data).
    n_steps : int
        Number of Euler steps.
        dt = (t_end - t_start) / n_steps.

    Returns
    -------
    x : np.ndarray
        Solution at t_end.
    """
    dt = (t_end - t_start) / n_steps
    t = t_start
    for _ in range(n_steps):
        drift = drift_fn(x, t)
        x = x + dt * drift
        t = t + dt
    return x
