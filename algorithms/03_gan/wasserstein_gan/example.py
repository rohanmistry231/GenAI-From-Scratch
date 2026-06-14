import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt
from algorithms._03_gan.wasserstein_gan.wasserstein_gan import WGenerator, Critic, WGAN

if __name__ == "__main__":
    latent_dim = 8
    data_dim = 2
    hidden_dims = [16, 16]

    gen = WGenerator(latent_dim, data_dim, hidden_dims)
    critic = Critic(data_dim, hidden_dims)
    wgan = WGAN(gen, critic, latent_dim, n_critic=3, clip_value=0.01)

    n_samples = 2000
    real_data = np.random.randn(n_samples, 2).astype(np.float64) * 1.5
    real_data[:, 0] += 2.0
    real_data[:, 1] += 2.0

    wgan.fit(real_data, epochs=500, batch_size=64, lr=0.0005)

    generated = wgan.generate(500)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].scatter(real_data[:, 0], real_data[:, 1], alpha=0.5, s=10, label="Real")
    axes[0].set_title("Real Data")
    axes[0].legend()

    axes[1].scatter(generated[:, 0], generated[:, 1], alpha=0.5, s=10, c="orange", label="WGAN")
    axes[1].set_title("WGAN Generated")
    axes[1].legend()

    axes[2].plot(wgan.c_losses, label="Critic Loss", alpha=0.7)
    axes[2].plot(wgan.g_losses, label="Generator Loss", alpha=0.7)
    axes[2].set_title("WGAN Training Losses")
    axes[2].set_xlabel("Step")
    axes[2].set_ylabel("Loss")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "wgan_demo.png"))
    plt.show()
