import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt
from algorithms._04_normalizing_flows.glow.glow import Glow

if __name__ == "__main__":
    glow = Glow(dim=2, num_steps=4, hidden_dim=32)

    n_data = 2000
    t = np.random.uniform(0, 2 * np.pi, n_data)
    r = 2.0 + np.random.randn(n_data) * 0.3
    data = np.column_stack([r * np.cos(t), r * np.sin(t)]).astype(np.float64)

    z, log_det = glow.forward(data)

    samples = glow.sample(1000)
    log_probs = glow.log_prob(data)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes[0, 0].scatter(data[:, 0], data[:, 1], alpha=0.5, s=8)
    axes[0, 0].set_title("Original Data (Ring)")
    axes[0, 0].set_xlim(-4, 4)
    axes[0, 0].set_ylim(-4, 4)

    axes[0, 1].scatter(z[:, 0], z[:, 1], alpha=0.5, s=8, c="orange")
    axes[0, 1].set_title("Latent (after GLOW)")
    axes[0, 1].set_xlim(-4, 4)
    axes[0, 1].set_ylim(-4, 4)

    axes[0, 2].scatter(samples[:, 0], samples[:, 1], alpha=0.5, s=8, c="green")
    axes[0, 2].set_title("GLOW Samples")
    axes[0, 2].set_xlim(-4, 4)
    axes[0, 2].set_ylim(-4, 4)

    axes[1, 0].hist(log_det, bins=30, alpha=0.7)
    axes[1, 0].set_title("Log Det Distribution")

    axes[1, 1].hist(log_probs, bins=30, alpha=0.7, color="purple")
    axes[1, 1].set_title("Log Probability of Data")

    axes[1, 2].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "glow_demo.png"))
    plt.show()
