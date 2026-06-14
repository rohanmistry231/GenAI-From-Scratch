import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt
from algorithms._04_normalizing_flows.planar_flow.planar_flow import PlanarFlow, PlanarFlowK

if __name__ == "__main__":
    latent_dim = 2
    base_dist = np.random.randn(2000, latent_dim).astype(np.float64)

    flow_k = PlanarFlowK(num_flows=4, hidden_dim=latent_dim)
    z_transformed, log_det = flow_k.forward(base_dist)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].scatter(base_dist[:, 0], base_dist[:, 1], alpha=0.5, s=10)
    axes[0].set_title("Base Distribution N(0, I)")
    axes[0].set_xlim(-5, 5)
    axes[0].set_ylim(-5, 5)

    axes[1].scatter(z_transformed[:, 0], z_transformed[:, 1], alpha=0.5, s=10, c="orange")
    axes[1].set_title("After 4 Planar Flows")
    axes[1].set_xlim(-5, 5)
    axes[1].set_ylim(-5, 5)

    axes[2].hist(log_det, bins=30, alpha=0.7)
    axes[2].set_title("Log Determinant Distribution")

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "planar_flow_demo.png"))
    plt.show()
