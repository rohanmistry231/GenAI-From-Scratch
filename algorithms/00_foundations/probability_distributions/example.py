import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt
from algorithms._00_foundations.probability_distributions.probability_distributions import (
    Gaussian, Bernoulli, Categorical, GaussianMixture,
)

if __name__ == "__main__":
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))

    mean = np.array([0.0, 0.0])
    cov = np.array([[1.0, 0.5], [0.5, 2.0]])
    gauss = Gaussian(mean, cov)
    gauss.plot_distribution(ax=axes[0, 0])
    samples = gauss.sample(5)
    print("Gaussian samples:\n", samples)
    print("Gaussian log_prob:", gauss.log_prob(samples).round(4))

    p = np.array([0.3, 0.7])
    bern = Bernoulli(p)
    bern.plot_distribution(ax=axes[0, 1])
    print("Bernoulli log_prob:", bern.log_prob(np.array([[1, 0], [0, 1]])).round(4))

    probs = np.array([0.1, 0.3, 0.6])
    cat = Categorical(probs)
    cat.plot_distribution(ax=axes[0, 2])
    print("Categorical samples:", cat.sample(10))

    gauss2 = Gaussian(np.array([1.0, 1.0]), np.array([[1.0, 0.0], [0.0, 1.0]]))
    print("KL (Gauss1 || Gauss2):", gauss.kl_divergence(gauss2).round(4))

    bern2 = Bernoulli(np.array([0.5, 0.5]))
    print("KL (Bern1 || Bern2):", bern.kl_divergence(bern2).round(4))

    gmm = GaussianMixture(
        means=[np.array([-2, -2]), np.array([2, 2])],
        covs=[np.array([[0.5, 0], [0, 0.5]]), np.array([[0.5, 0], [0, 0.5]])],
        weights=np.array([0.4, 0.6]),
    )
    gmm.plot_distribution(ax=axes[0, 3])
    print("GMM samples shape:", gmm.sample(100).shape)
    print("GMM log_prob:", gmm.log_prob(np.array([[0, 0], [-2, -2]])).round(4))

    for ax in axes[1, :]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "distributions.png"))
    plt.show()
