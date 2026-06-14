import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt
from algorithms._05_diffusion.noise_scheduler.noise_scheduler import NoiseScheduler
from algorithms._05_diffusion.ddpm.ddpm import DDPM, UNet

if __name__ == "__main__":
    img_size = 16
    channels = 1
    n_samples = 4

    scheduler = NoiseScheduler(timesteps=100, schedule_type="linear")
    unet = UNet(input_channels=channels, hidden_channels=32, time_embed_dim=64)
    ddpm = DDPM(unet, scheduler, input_channels=channels)

    X_dummy = np.random.randn(16, channels, img_size, img_size).astype(np.float32)
    loss = ddpm.forward(X_dummy)
    print(f"Initial loss: {loss:.4f}")

    samples = ddpm.sample(n_samples, img_size, channels)
    print(f"Samples shape: {samples.shape}, mean: {samples.mean():.4f}, std: {samples.std():.4f}")

    fig, axes = plt.subplots(1, n_samples, figsize=(4 * n_samples, 4))
    for i in range(n_samples):
        axes[i].imshow(samples[i, 0], cmap="gray")
        axes[i].axis("off")
        axes[i].set_title(f"Sample {i + 1}")
    plt.suptitle("DDPM Samples")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "ddpm_samples.png"))
    plt.show()

    intermediates = ddpm.sample_with_progress(1, img_size, channels, save_every=20)
    n_inter = len(intermediates)
    fig, axes = plt.subplots(1, n_inter, figsize=(4 * n_inter, 4))
    for i, img in enumerate(intermediates):
        axes[i].imshow(img[0, 0], cmap="gray")
        axes[i].axis("off")
        axes[i].set_title(f"t={i * 20}")
    plt.suptitle("DDPM Sampling Progress")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "ddpm_progress.png"))
    plt.show()
