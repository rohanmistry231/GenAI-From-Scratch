import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt
from algorithms._03_gan.stylegan_concept.stylegan_concept import MappingNetwork, SynthesisNetwork, StyleGAN

if __name__ == "__main__":
    latent_dim = 32
    w_dim = 64

    mapping = MappingNetwork(latent_dim, w_dim, n_layers=3)
    synthesis = SynthesisNetwork(w_dim, img_size=32)
    stylegan = StyleGAN(mapping, synthesis, latent_dim)

    samples = stylegan.generate(8)

    img1, img2, img_mixed = stylegan.style_mixing(4, mix_layer=0)

    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for i in range(4):
        axes[0, i].imshow((samples[i].transpose(1, 2, 0) + 1.0) / 2.0, cmap="gray")
        axes[0, i].set_title(f"Sample {i+1}")
        axes[0, i].axis("off")

    for i in range(4):
        axes[1, i].imshow((img1[i].transpose(1, 2, 0) + 1.0) / 2.0, cmap="gray")
        axes[1, i].set_title(f"Style A {i+1}")
        axes[1, i].axis("off")

    for i in range(4):
        axes[2, i].imshow((img_mixed[i].transpose(1, 2, 0) + 1.0) / 2.0, cmap="gray")
        axes[2, i].set_title(f"Mixed {i+1}")
        axes[2, i].axis("off")

    plt.suptitle("StyleGAN: Style Mixing (row 1=style A, row 2=style B, row 3=mixed)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "stylegan_demo.png"))
    plt.show()
