import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt
from algorithms._03_gan.vanilla_gan.vanilla_gan import Generator, Discriminator, GAN

if __name__ == "__main__":
    latent_dim = 8
    data_dim = 2
    hidden_dims = [16, 16]

    gen = Generator(latent_dim, data_dim, hidden_dims)
    disc = Discriminator(data_dim, hidden_dims)
    gan = GAN(gen, disc, latent_dim)

    n_samples = 2000
    mean = np.array([2.0, 3.0])
    cov = np.array([[1.5, 0.8], [0.8, 1.5]])
    real_data = np.random.multivariate_normal(mean, cov, size=n_samples).astype(np.float64)

    gan.fit(real_data, epochs=500, batch_size=64, lr=0.01)

    generated = gan.generate(500)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].scatter(real_data[:, 0], real_data[:, 1], alpha=0.5, s=10, label="Real")
    axes[0].set_title("Real Data")
    axes[0].legend()

    axes[1].scatter(generated[:, 0], generated[:, 1], alpha=0.5, s=10, c="orange", label="Generated")
    axes[1].set_title("Generated Data")
    axes[1].legend()

    axes[2].plot(gan.d_losses, label="Discriminator Loss", alpha=0.7)
    axes[2].plot(gan.g_losses, label="Generator Loss", alpha=0.7)
    axes[2].set_title("Training Losses")
    axes[2].set_xlabel("Step")
    axes[2].set_ylabel("Loss")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "vanilla_gan_demo.png"))
    plt.show()
