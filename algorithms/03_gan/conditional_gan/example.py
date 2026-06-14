import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt
from algorithms._03_gan.conditional_gan.conditional_gan import Generator, Discriminator, ConditionalGAN

if __name__ == "__main__":
    latent_dim = 8
    data_dim = 2
    n_classes = 3
    hidden_dims = [16, 16]

    gen = Generator(latent_dim, data_dim, hidden_dims, n_classes)
    disc = Discriminator(data_dim, hidden_dims, n_classes)
    cgan = ConditionalGAN(gen, disc, latent_dim, n_classes)

    n_per_class = 500
    centers = [np.array([-3, -3]), np.array([0, 3]), np.array([3, -3])]
    X_list, y_list = [], []
    for c in range(n_classes):
        samples = np.random.randn(n_per_class, 2) * 0.5 + centers[c]
        X_list.append(samples)
        y_list.append(np.full(n_per_class, c, dtype=np.int64))
    X = np.vstack(X_list).astype(np.float64)
    y = np.concatenate(y_list)

    cgan.fit(X, y, epochs=500, batch_size=64, lr=0.01)

    labels_gen = np.concatenate([np.full(200, c) for c in range(n_classes)])
    generated = cgan.generate(200 * n_classes, labels_gen)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colors = ["red", "blue", "green"]
    for c in range(n_classes):
        idx = y == c
        axes[0].scatter(X[idx, 0], X[idx, 1], alpha=0.4, s=8, c=colors[c], label=f"Class {c}")
    axes[0].set_title("Real Data by Class")
    axes[0].legend()

    for c in range(n_classes):
        idx = labels_gen == c
        axes[1].scatter(generated[idx, 0], generated[idx, 1], alpha=0.4, s=8, c=colors[c], label=f"Class {c}")
    axes[1].set_title("Generated Data by Class")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "conditional_gan_demo.png"))
    plt.show()
