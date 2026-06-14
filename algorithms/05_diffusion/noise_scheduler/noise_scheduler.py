import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> np.ndarray:
    return np.linspace(beta_start, beta_end, timesteps)


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> np.ndarray:
    steps = np.arange(timesteps + 1)
    f_t = np.cos((steps / timesteps + s) / (1 + s) * np.pi / 2) ** 2
    alphas_bar = f_t / f_t[0]
    betas = np.clip(1 - alphas_bar[1:] / alphas_bar[:-1], 0, 0.999)
    return betas


def scaled_linear_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> np.ndarray:
    return np.linspace(beta_start ** 0.5, beta_end ** 0.5, timesteps) ** 2


class NoiseScheduler:
    def __init__(self, timesteps: int = 1000, schedule_type: str = "linear",
                 beta_start: float = 1e-4, beta_end: float = 0.02):
        self.timesteps = timesteps
        self.schedule_type = schedule_type
        if schedule_type == "linear":
            self.betas = linear_beta_schedule(timesteps, beta_start, beta_end)
        elif schedule_type == "cosine":
            self.betas = cosine_beta_schedule(timesteps)
        elif schedule_type == "scaled_linear":
            self.betas = scaled_linear_schedule(timesteps, beta_start, beta_end)
        else:
            raise ValueError(f"Unknown schedule_type: {schedule_type}")
        self.alphas = 1.0 - self.betas
        self.alpha_bars = np.cumprod(self.alphas)
        self.sqrt_alpha_bar = np.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bar = np.sqrt(1.0 - self.alpha_bars)

    def add_noise(self, x_0: np.ndarray, noise: np.ndarray, timestep: np.ndarray) -> np.ndarray:
        sqrt_alpha_bar = self.sqrt_alpha_bar[timestep]
        sqrt_one_minus_alpha_bar = self.sqrt_one_minus_alpha_bar[timestep]
        for _ in range(x_0.ndim - 1):
            sqrt_alpha_bar = sqrt_alpha_bar[..., None]
            sqrt_one_minus_alpha_bar = sqrt_one_minus_alpha_bar[..., None]
        return sqrt_alpha_bar * x_0 + sqrt_one_minus_alpha_bar * noise

    def remove_noise(self, x_t: np.ndarray, noise_pred: np.ndarray, timestep: np.ndarray) -> np.ndarray:
        alpha_bar = self.alpha_bars[timestep]
        alpha = self.alphas[timestep]
        beta = self.betas[timestep]
        for _ in range(x_t.ndim - 1):
            alpha_bar = alpha_bar[..., None]
            alpha = alpha[..., None]
            beta = beta[..., None]
        x_0_pred = (x_t - np.sqrt(1.0 - alpha_bar) * noise_pred) / np.sqrt(alpha_bar)
        mean = (1.0 / np.sqrt(alpha)) * (x_t - (beta / np.sqrt(1.0 - alpha_bar)) * noise_pred)
        return mean, x_0_pred

    def plot_schedule(self) -> plt.Figure:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        t = np.arange(self.timesteps)
        axes[0, 0].plot(t, self.betas)
        axes[0, 0].set_title("Betas")
        axes[0, 1].plot(t, self.alphas)
        axes[0, 1].set_title("Alphas")
        axes[1, 0].plot(t, self.alpha_bars)
        axes[1, 0].set_title("Alpha Bars")
        axes[1, 1].plot(t, self.sqrt_alpha_bar, label="sqrt(alpha_bar)")
        axes[1, 1].plot(t, self.sqrt_one_minus_alpha_bar, label="sqrt(1-alpha_bar)")
        axes[1, 1].set_title("Noise Levels")
        axes[1, 1].legend()
        plt.tight_layout()
        return fig
