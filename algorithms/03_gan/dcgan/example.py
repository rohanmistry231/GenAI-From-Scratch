import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt
from algorithms._03_gan.dcgan.dcgan import Generator, Discriminator, DCGAN

if __name__ == "__main__":
    img_size = 8
    n_channels = 1
    latent_dim = 16

    gen = Generator(latent_dim, img_size, n_channels)
    disc = Discriminator(img_size, n_channels)
    dcgan = DCGAN(gen, disc, latent_dim)

    n_samples = 500
    patterns = np.zeros((n_samples, n_channels, img_size, img_size), dtype=np.float64)
    for i in range(n_samples):
        r = np.random.randint(2, 5)
        cx, cy = np.random.randint(2, 6, size=2)
        y, x = np.ogrid[:img_size, :img_size]
        mask = (x - cx) ** 2 + (y - cy) ** 2 < r ** 2
        patterns[i, 0, mask] = 1.0

    patterns = patterns * 2.0 - 1.0

    dcgan.fit(patterns, epochs=200, batch_size=32, lr=0.0005)

    generated = dcgan.generate(16)
    generated = (generated + 1.0) / 2.0

    fig, axes = plt.subplots(4, 8, figsize=(12, 6))
    for i in range(16):
        ax = axes[i // 8, i % 8]
        ax.imshow(generated[i, 0], cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
    plt.suptitle("DCGAN Generated 8x8 Patterns")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "dcgan_demo.png"))
    plt.show()
