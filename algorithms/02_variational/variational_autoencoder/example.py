import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt
from algorithms._02_variational.variational_autoencoder.variational_autoencoder import (
    VAE, Encoder, Decoder,
)


def generate_2d_data(n: int = 2000) -> np.ndarray:
    np.random.seed(42)
    t = np.random.uniform(0, 2 * np.pi, n)
    x1 = np.cos(t) + 0.1 * np.random.randn(n)
    x2 = np.sin(t) + 0.1 * np.random.randn(n)
    return np.stack([x1, x2], axis=1).astype(np.float32)


if __name__ == "__main__":
    X = generate_2d_data(2000)

    encoder = Encoder(input_dim=2, latent_dim=2, hidden_dims=[32, 32])
    decoder = Decoder(latent_dim=2, output_dim=2, hidden_dims=[32, 32])
    vae = VAE(encoder, decoder, beta=1.0)

    vae.fit(X, epochs=100, batch_size=64, lr=1e-3, verbose=True)

    generated = vae.generate(500)
    encoded = vae.encode(X)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].scatter(X[:, 0], X[:, 1], s=2, alpha=0.5)
    axes[0].set_title("Original Data")
    axes[0].set_xlim(-2, 2)
    axes[0].set_ylim(-2, 2)

    axes[1].scatter(generated[:, 0], generated[:, 1], s=2, alpha=0.5, color="orange")
    axes[1].set_title("VAE Generated")
    axes[1].set_xlim(-2, 2)
    axes[1].set_ylim(-2, 2)

    axes[2].scatter(encoded[:, 0], encoded[:, 1], s=5, alpha=0.5, color="green")
    axes[2].set_title("Latent Space (2D)")
    axes[2].set_xlim(-3, 3)
    axes[2].set_ylim(-3, 3)

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "vae_results.png"))
    plt.show()
    print("VAE training complete.")
