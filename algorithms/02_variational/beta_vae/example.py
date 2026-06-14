import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt
from algorithms._02_variational.variational_autoencoder.variational_autoencoder import (
    VAE, Encoder, Decoder,
)
from algorithms._02_variational.beta_vae.beta_vae import BetaVAE


def generate_2d_data(n: int = 2000) -> np.ndarray:
    np.random.seed(42)
    t = np.random.uniform(0, 2 * np.pi, n)
    x1 = np.cos(t) + 0.1 * np.random.randn(n)
    x2 = np.sin(t) + 0.1 * np.random.randn(n)
    return np.stack([x1, x2], axis=1).astype(np.float32)


def compute_disentanglement_score(latent_codes: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import cross_val_score
    scaler = StandardScaler()
    codes_scaled = scaler.fit_transform(latent_codes)
    clf = LogisticRegression(max_iter=1000, random_state=42)
    scores = cross_val_score(clf, codes_scaled, labels, cv=3, scoring="accuracy")
    return float(scores.mean())


if __name__ == "__main__":
    X = generate_2d_data(2000)

    encoder = Encoder(input_dim=2, latent_dim=2, hidden_dims=[32, 32])
    decoder = Decoder(latent_dim=2, output_dim=2, hidden_dims=[32, 32])
    vae = VAE(encoder, decoder, beta=1.0)

    betavae = BetaVAE(input_dim=2, latent_dim=2, beta=4.0, hidden_dims=[32, 32])

    print("Training VAE (beta=1.0)...")
    vae.fit(X, epochs=80, batch_size=64, lr=1e-3, verbose=True)
    print("\nTraining Beta-VAE (beta=4.0)...")
    betavae.fit(X, epochs=80, batch_size=64, lr=1e-3, verbose=True)

    generated_vae = vae.generate(500)
    generated_betavae = betavae.generate(500)
    latent_vae = vae.encode(X)
    latent_beta = betavae.encode(X)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes[0, 0].scatter(X[:, 0], X[:, 1], s=2, alpha=0.5)
    axes[0, 0].set_title("Original Data")

    axes[0, 1].scatter(generated_vae[:, 0], generated_vae[:, 1], s=2, alpha=0.5, color="orange")
    axes[0, 1].set_title("VAE Generated (beta=1)")

    axes[0, 2].scatter(generated_betavae[:, 0], generated_betavae[:, 1], s=2, alpha=0.5, color="red")
    axes[0, 2].set_title("Beta-VAE Generated (beta=4)")

    axes[1, 0].scatter(latent_vae[:, 0], latent_vae[:, 1], s=5, alpha=0.5, color="green")
    axes[1, 0].set_title("VAE Latent Space")

    axes[1, 1].scatter(latent_beta[:, 0], latent_beta[:, 1], s=5, alpha=0.5, color="purple")
    axes[1, 1].set_title("Beta-VAE Latent Space")

    axes[1, 2].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "beta_vae_comparison.png"))
    plt.show()
    print("Beta-VAE comparison complete.")
