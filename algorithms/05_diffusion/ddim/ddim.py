import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from typing import Optional, List
from algorithms._05_diffusion.noise_scheduler.noise_scheduler import NoiseScheduler


class DDIM:
    def __init__(self, unet, scheduler: NoiseScheduler):
        self.unet = unet
        self.scheduler = scheduler

    def sample_ddim(self, x_t: np.ndarray, noise_pred: np.ndarray,
                    t: int, t_prev: int, eta: float = 0.0) -> np.ndarray:
        alpha_bar_t = self.scheduler.alpha_bars[t]
        alpha_bar_prev = self.scheduler.alpha_bars[t_prev] if t_prev >= 0 else 1.0

        x_0_pred = (x_t - np.sqrt(1.0 - alpha_bar_t) * noise_pred) / np.sqrt(alpha_bar_t)

        sigma = eta * np.sqrt((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t) * (1.0 - alpha_bar_t / alpha_bar_prev))

        c1 = np.sqrt(alpha_bar_prev)
        c2 = np.sqrt(1.0 - alpha_bar_prev - sigma ** 2)
        noise = np.random.randn(*x_t.shape).astype(np.float32) if eta > 0 else 0.0
        return c1 * x_0_pred + c2 * noise_pred + sigma * noise

    def sample(self, n_samples: int, img_size: int, channels: int,
               eta: float = 0.0, sampling_steps: int = 50) -> np.ndarray:
        step_indices = np.linspace(0, self.scheduler.timesteps - 1, sampling_steps, dtype=int)[::-1]
        x_t = np.random.randn(n_samples, channels, img_size, img_size).astype(np.float32)
        for i, t in enumerate(step_indices):
            t_prev = step_indices[i + 1] if i + 1 < len(step_indices) else -1
            t_batch = np.full((n_samples,), t)
            noise_pred = self.unet.forward(x_t, t_batch)
            x_t = self.sample_ddim(x_t, noise_pred, t, t_prev, eta)
        return x_t
