import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt
from algorithms._03_gan.cyclegan_concept.cyclegan_concept import CycleGenerator, CycleDiscriminator, CycleGAN

if __name__ == "__main__":
    data_dim = 2
    hidden_dims = [16, 16]

    G = CycleGenerator(data_dim, data_dim, hidden_dims)
    F = CycleGenerator(data_dim, data_dim, hidden_dims)
    D_X = CycleDiscriminator(data_dim, hidden_dims)
    D_Y = CycleDiscriminator(data_dim, hidden_dims)
    cyclegan = CycleGAN(G, F, D_X, D_Y, data_dim, lambda_cycle=10.0, lambda_identity=5.0)

    n_per_domain = 500
    domain_X = np.random.randn(n_per_domain, 2).astype(np.float64) * 0.5 + np.array([-1.0, 0.0])
    domain_Y = np.random.randn(n_per_domain, 2).astype(np.float64) * 0.5 + np.array([1.0, 0.0])

    cyclegan.fit(domain_X, domain_Y, epochs=500, batch_size=32, lr=0.01)

    test_X = np.random.randn(100, 2).astype(np.float64) * 0.5 + np.array([-1.0, 0.0])
    translated_Y = cyclegan.translate_X_to_Y(test_X)
    recovered_X = cyclegan.translate_Y_to_X(translated_Y)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].scatter(domain_X[:, 0], domain_X[:, 1], alpha=0.5, s=10, label="Domain X")
    axes[0].set_title("Domain X (Real)")
    axes[0].legend()

    axes[1].scatter(domain_Y[:, 0], domain_Y[:, 1], alpha=0.5, s=10, c="orange", label="Domain Y")
    axes[1].set_title("Domain Y (Real)")
    axes[1].legend()

    axes[2].scatter(test_X[:, 0], test_X[:, 1], alpha=0.4, s=10, c="green", label="Original X")
    axes[2].scatter(translated_Y[:, 0], translated_Y[:, 1], alpha=0.4, s=10, c="red", label="X→Y")
    axes[2].set_title("Translation X → Y")
    axes[2].legend()

    axes[3].scatter(test_X[:, 0], test_X[:, 1], alpha=0.4, s=10, c="green", label="Original X")
    axes[3].scatter(recovered_X[:, 0], recovered_X[:, 1], alpha=0.4, s=10, c="blue", label="X→Y→X")
    axes[3].set_title("Cycle Consistency")
    axes[3].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "cyclegan_demo.png"))
    plt.show()
