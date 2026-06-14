import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from algorithms._01_autoregressive.pixel_cnn.pixel_cnn import PixelCNN


def generate_checkerboard_patterns(n: int, size: int = 8) -> torch.Tensor:
    patterns = []
    for _ in range(n):
        pattern = np.zeros((size, size), dtype=np.float32)
        for i in range(size):
            for j in range(size):
                pattern[i, j] = (i + j) % 2
        if np.random.rand() > 0.5:
            pattern = 1.0 - pattern
        patterns.append(pattern)
    return torch.tensor(np.array(patterns)).unsqueeze(1)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = PixelCNN(input_channels=1, hidden_channels=32, n_layers=4, kernel_size=3).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    x_train = generate_checkerboard_patterns(500, size=8).to(device)

    n_epochs = 50
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        loss = model.loss_fn(x_train)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:3d}/{n_epochs}, Loss: {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        generated = model.generate((4, 1, 8, 8), n_channels=1)

    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for i in range(4):
        axes[0, i].imshow(x_train[i, 0].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title("Real")
        axes[0, i].axis("off")
        axes[1, i].imshow(generated[i, 0].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        axes[1, i].set_title("Generated")
        axes[1, i].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "pixelcnn_samples.png"))
    plt.show()
    print("PixelCNN training and generation complete.")
