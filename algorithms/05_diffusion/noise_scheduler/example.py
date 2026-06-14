import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt
from algorithms._05_diffusion.noise_scheduler.noise_scheduler import (
    NoiseScheduler, linear_beta_schedule, cosine_beta_schedule, scaled_linear_schedule
)

if __name__ == "__main__":
    timesteps = 1000

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, name in zip(axes[0], ["linear", "cosine", "scaled_linear"]):
        scheduler = NoiseScheduler(timesteps, schedule_type=name)
        ax.plot(np.arange(timesteps), scheduler.betas)
        ax.set_title(f"{name} betas")
    for ax, name in zip(axes[1], ["linear", "cosine", "scaled_linear"]):
        scheduler = NoiseScheduler(timesteps, schedule_type=name)
        ax.plot(np.arange(timesteps), scheduler.alpha_bars)
        ax.set_title(f"{name} alpha_bars")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "schedules.png"))
    plt.show()

    scheduler = NoiseScheduler(timesteps, schedule_type="linear")
    x_0 = np.random.randn(4, 3, 32, 32)
    noise = np.random.randn(4, 3, 32, 32)
    t = np.full((4,), 500)
    x_t = scheduler.add_noise(x_0, noise, t)
    print(f"x_0 shape: {x_0.shape}, x_t shape: {x_t.shape}")
    print(f"x_0 norm: {np.linalg.norm(x_0):.4f}, x_t norm: {np.linalg.norm(x_t):.4f}")
    print(f"Noise level at t=500: sqrt(1-alpha_bar)={scheduler.sqrt_one_minus_alpha_bar[500]:.4f}")
    print(f"Signal level at t=500: sqrt(alpha_bar)={scheduler.sqrt_alpha_bar[500]:.4f}")

    fig = scheduler.plot_schedule()
    plt.savefig(os.path.join(os.path.dirname(__file__), "schedule_detail.png"))
    plt.show()
