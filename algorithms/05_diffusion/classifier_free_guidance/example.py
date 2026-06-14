import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt
from algorithms._05_diffusion.noise_scheduler.noise_scheduler import NoiseScheduler
from algorithms._05_diffusion.classifier_free_guidance.classifier_free_guidance import (
    ConditionalUNet, DDPMWithCFG
)

if __name__ == "__main__":
    img_size = 16
    channels = 1
    n_classes = 10

    scheduler = NoiseScheduler(timesteps=100, schedule_type="linear")
    unet = ConditionalUNet(input_channels=channels, hidden_channels=32,
                           n_classes=n_classes, time_embed_dim=64)
    ddpm_cfg = DDPMWithCFG(unet, scheduler)

    X_dummy = np.random.randn(16, channels, img_size, img_size).astype(np.float32)
    y_dummy = np.random.randint(0, n_classes, size=(16,))
    loss = ddpm_cfg.forward(X_dummy, y_dummy, dropout_prob=0.1)
    print(f"Initial loss: {loss:.4f}")

    guidance_scales = [0.0, 1.0, 3.0, 7.0]
    n_samples = 4

    fig, axes = plt.subplots(len(guidance_scales), n_samples, figsize=(4 * n_samples, 4 * len(guidance_scales)))
    for row, scale in enumerate(guidance_scales):
        samples = ddpm_cfg.sample(n_samples, img_size, channels,
                                  guidance_scale=scale, class_idx=3)
        for col in range(n_samples):
            axes[row, col].imshow(samples[col, 0], cmap="gray")
            axes[row, col].axis("off")
            axes[row, col].set_title(f"scale={scale}")
    plt.suptitle("CFG Sampling at Different Guidance Scales")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "cfg_scales.png"))
    plt.show()
