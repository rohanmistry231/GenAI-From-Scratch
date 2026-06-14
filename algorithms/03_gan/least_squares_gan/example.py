import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt
from algorithms._03_gan.least_squares_gan.least_squares_gan import LSGenerator, LSDiscriminator, LSGAN

if __name__ == "__main__":
    latent_dim = 8
    data_dim = 2
    hidden_dims = [16, 16]

    gen = LSGenerator(latent_dim, data_dim, hidden_dims)
    disc = LSDiscriminator(data_dim, hidden_dims)
    lsgan = LSGAN(gen, disc, latent_dim)

    n_samples = 2000
    mean = np.array([2.0, 2.0])
    cov = np.array([[1.0, 0.6], [0.6, 1.0]])
    real_data = np.random.multivariate_normal(mean, cov, size=n_samples).astype(np.float64)

    lsgan.fit(real_data, epochs=500, batch_size=64, lr=0.01)

    generated = lsgan.generate(500)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].scatter(real_data[:, 0], real_data[:, 1], alpha=0.5, s=10, label="Real")
    axes[0].set_title("Real Data")
    axes[0].legend()

    axes[1].scatter(generated[:, 0], generated[:, 1], alpha=0.5, s=10, c="orange", label="LSGAN")
    axes[1].set_title("LSGAN Generated")
    axes[1].legend()

    axes[2].plot(lsgan.d_losses, label="D Loss", alpha=0.7)
    axes[2].plot(lsgan.g_losses, label="G Loss", alpha=0.7)
    axes[2].set_title("LSGAN Training Losses")
    axes[2].set_xlabel("Step")
    axes[2].set_ylabel("Loss")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "lsgan_demo.png"))
    plt.show()
