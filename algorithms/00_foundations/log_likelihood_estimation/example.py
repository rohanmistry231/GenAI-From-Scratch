import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt
from algorithms._00_foundations.log_likelihood_estimation.log_likelihood_estimation import (
    elbo,
    importance_weighted_elbo,
    compute_iwae_bound,
)


if __name__ == "__main__":
    np.random.seed(42)

    true_mu = 2.0
    true_sigma = 1.0
    q_mu = 1.5
    q_sigma = 1.2

    def log_p_x_z(z):
        return -0.5 * np.log(2 * np.pi) - 0.5 * (z - true_mu) ** 2

    def log_p_z(z):
        return -0.5 * np.log(2 * np.pi) - 0.5 * z ** 2

    def log_q_z_x(z):
        return -0.5 * np.log(2 * np.pi) - np.log(q_sigma) - 0.5 * ((z - q_mu) / q_sigma) ** 2

    def sample_q(k):
        return np.random.randn(k) * q_sigma + q_mu

    k_values = [1, 5, 10, 50, 100, 500]
    bounds = []
    for k in k_values:
        bound = compute_iwae_bound(log_p_x_z, log_p_z, log_q_z_x, sample_q, x=None, k=k, n_mc=20)
        bounds.append(bound)
        print(f"k={k:4d}  IWAE lower bound: {bound:.4f}")

    plt.figure(figsize=(8, 5))
    plt.plot(k_values, bounds, "bo-")
    plt.xscale("log")
    plt.xlabel("Number of importance samples (k)")
    plt.ylabel("IWAE Lower Bound")
    plt.title("IWAE Bound Tightness vs Number of Samples")
    plt.grid(True)
    plt.savefig(os.path.join(os.path.dirname(__file__), "iwae_bound.png"))
    plt.show()

    print("\nELBO (k=1) ≈ IWAE lower bound with k=1 sample")
    print(f"Difference (k=1 vs k=500): {bounds[-1] - bounds[0]:.4f}")
