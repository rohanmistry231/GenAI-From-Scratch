import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from algorithms._02_variational.vq_vae.vq_vae import VQVAE, VQVAEEncoder, VQVAEDecoder, VectorQuantizer


def generate_simple_images(n: int = 500, size: int = 8) -> torch.Tensor:
    images = []
    for _ in range(n):
        img = np.zeros((size, size), dtype=np.float32)
        if np.random.rand() > 0.5:
            img[:, :size // 2] = 1.0
        else:
            img[:size // 2, :] = 1.0
        if np.random.rand() > 0.7:
            img = 1.0 - img
        images.append(img)
    return torch.tensor(np.array(images), dtype=torch.float32).unsqueeze(1)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    input_channels = 1
    hidden_channels = 16
    latent_dim = 4
    num_embeddings = 16
    commitment_cost = 0.25

    encoder = VQVAEEncoder(input_channels, hidden_channels, latent_dim)
    decoder = VQVAEDecoder(latent_dim, hidden_channels, input_channels)
    quantizer = VectorQuantizer(num_embeddings, latent_dim, commitment_cost)
    model = VQVAE(encoder, decoder, quantizer).to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    images = generate_simple_images(500, size=8).to(device)

    n_epochs = 60
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        recon, vq_loss, indices, perplexity = model(images)
        loss = model.loss_fn(images, recon, vq_loss)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1:3d}/{n_epochs}, Loss: {loss.item():.4f}, "
                  f"Perplexity: {perplexity.item():.2f}")

    model.eval()
    with torch.no_grad():
        recon, _, indices, _ = model(images)
        codebook_usage = indices.view(-1).bincount(minlength=num_embeddings).cpu().numpy()

    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for i in range(4):
        axes[0, i].imshow(images[i, 0].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title("Original")
        axes[0, i].axis("off")
        axes[1, i].imshow(recon[i, 0].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        axes[1, i].set_title("Reconstructed")
        axes[1, i].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "vqvae_reconstructions.png"))
    plt.show()

    plt.figure()
    plt.bar(range(num_embeddings), codebook_usage)
    plt.xlabel("Codebook index")
    plt.ylabel("Usage count")
    plt.title("VQ-VAE Codebook Usage")
    plt.savefig(os.path.join(os.path.dirname(__file__), "vqvae_codebook.png"))
    plt.show()
    print("VQ-VAE training complete.")
