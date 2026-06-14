import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt
from algorithms._05_diffusion.score_matching.score_matching import (
    ScoreNetwork, ScoreMatching
)

if __name__ == "__main__":
    np.random.seed(42)

    n_samples = 500
    theta = np.random.rand(n_samples) * 2 * np.pi
    r = np.random.randn(n_samples) * 0.3 + 1.0
    swiss_roll = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1).astype(np.float32)

    sigmas = np.exp(np.linspace(np.log(0.01), np.log(1.0), 10))
    score_net = ScoreNetwork(input_dim=2, hidden_dims=[64, 64])
    score_matching = ScoreMatching(score_net, sigmas)

    loss = score_matching.forward(swiss_roll)
    print(f"Initial score matching loss: {loss:.4f}")

    samples = score_matching.sample(n_samples=200, n_steps=50, step_size=5e-3)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].scatter(swiss_roll[:, 0], swiss_roll[:, 1], s=5, alpha=0.6)
    axes[0].set_title("Training Data (Swiss Roll)")
    axes[0].set_aspect("equal")

    ax_field = score_matching.plot_score_field(x_range=(-3, 3), y_range=(-3, 3), grid_size=15)
    axes[1] = ax_field

    axes[2].scatter(samples[:, 0], samples[:, 1], s=5, alpha=0.6)
    axes[2].set_title("Langevin Samples")
    axes[2].set_aspect("equal")
    axes[2].set_xlim(-3, 3)
    axes[2].set_ylim(-3, 3)

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "score_matching_demo.png"))
    plt.show()

    traj = score_matching.sample(n_samples=1, n_steps=100, step_size=5e-3, return_trajectory=True)
    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.plot(traj[:, 0, 0], traj[:, 0, 1], "b-", alpha=0.7)
    ax.scatter(traj[0, 0, 0], traj[0, 0, 1], c="r", s=50, label="Start")
    ax.scatter(traj[-1, 0, 0], traj[-1, 0, 1], c="g", s=50, label="End")
    ax.scatter(swiss_roll[:, 0], swiss_roll[:, 1], s=2, alpha=0.3, c="gray")
    ax.set_title("Langevin Dynamics Trajectory")
    ax.legend()
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "langevin_trajectory.png"))
    plt.show()
