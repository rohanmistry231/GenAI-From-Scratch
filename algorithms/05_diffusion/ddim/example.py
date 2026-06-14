import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt
from algorithms._05_diffusion.noise_scheduler.noise_scheduler import NoiseScheduler
from algorithms._05_diffusion.ddpm.ddpm import DDPM, UNet
from algorithms._05_diffusion.ddim.ddim import DDIM

if __name__ == "__main__":
    img_size = 16
    channels = 1

    scheduler = NoiseScheduler(timesteps=100, schedule_type="linear")
    unet = UNet(input_channels=channels, hidden_channels=32, time_embed_dim=64)
    ddpm = DDPM(unet, scheduler, input_channels=channels)
    ddim = DDIM(unet, scheduler)

    n_samples = 4
    img_size = 16

    ddpm_samples = ddpm.sample(n_samples, img_size, channels)
    ddim_samples = ddim.sample(n_samples, img_size, channels, eta=0.0, sampling_steps=50)
    ddim_samples_stochastic = ddim.sample(n_samples, img_size, channels, eta=1.0, sampling_steps=50)

    fig, axes = plt.subplots(3, n_samples, figsize=(4 * n_samples, 12))
    for i in range(n_samples):
        axes[0, i].imshow(ddpm_samples[i, 0], cmap="gray")
        axes[0, i].axis("off")
        axes[0, i].set_title(f"DDPM (100 steps)")
        axes[1, i].imshow(ddim_samples[i, 0], cmap="gray")
        axes[1, i].axis("off")
        axes[1, i].set_title(f"DDIM eta=0 (50 steps)")
        axes[2, i].imshow(ddim_samples_stochastic[i, 0], cmap="gray")
        axes[2, i].axis("off")
        axes[2, i].set_title(f"DDIM eta=1 (50 steps)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "ddpm_vs_ddim.png"))
    plt.show()

    step_counts = [10, 20, 50, 100]
    fig, axes = plt.subplots(1, len(step_counts), figsize=(4 * len(step_counts), 4))
    for i, steps in enumerate(step_counts):
        samples = ddim.sample(1, img_size, channels, eta=0.0, sampling_steps=steps)
        axes[i].imshow(samples[0, 0], cmap="gray")
        axes[i].axis("off")
        axes[i].set_title(f"{steps} steps")
    plt.suptitle("DDIM with Different Step Counts")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "ddim_step_counts.png"))
    plt.show()
