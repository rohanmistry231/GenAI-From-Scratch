import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt
from algorithms._04_normalizing_flows.real_nvp.real_nvp import RealNVP

if __name__ == "__main__":
    realnvp = RealNVP(dim=2, num_layers=4, hidden_dim=32)

    n_data = 2000
    data = np.random.randn(n_data, 2).astype(np.float64) @ np.array([[2.0, 0.8], [0.8, 0.5]])

    z, log_det = realnvp.forward(data)
    z_base = np.random.randn(n_data, 2).astype(np.float64)
    samples = realnvp.inverse(z_base)

    log_probs = realnvp.log_prob(data)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes[0, 0].scatter(data[:, 0], data[:, 1], alpha=0.5, s=8)
    axes[0, 0].set_title("Original Data")
    axes[0, 0].set_xlim(-6, 6)
    axes[0, 0].set_ylim(-6, 6)

    axes[0, 1].scatter(z[:, 0], z[:, 1], alpha=0.5, s=8, c="orange")
    axes[0, 1].set_title("Latent (after forward)")
    axes[0, 1].set_xlim(-6, 6)
    axes[0, 1].set_ylim(-6, 6)

    axes[0, 2].scatter(samples[:, 0], samples[:, 1], alpha=0.5, s=8, c="green")
    axes[0, 2].set_title("Samples (inverse from N(0,I))")
    axes[0, 2].set_xlim(-6, 6)
    axes[0, 2].set_ylim(-6, 6)

    axes[1, 0].hist(log_det, bins=30, alpha=0.7)
    axes[1, 0].set_title("Log Det Distribution")

    axes[1, 1].hist(log_probs, bins=30, alpha=0.7, color="purple")
    axes[1, 1].set_title("Log Prob of Data")

    axes[1, 2].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "realnvp_demo.png"))
    plt.show()
