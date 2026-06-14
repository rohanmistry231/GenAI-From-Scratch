import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from algorithms._01_autoregressive.made.made import MADE


def generate_2d_data(n: int = 2000) -> torch.Tensor:
    np.random.seed(42)
    t = np.random.uniform(0, 2 * np.pi, n)
    x1 = np.cos(t) + 0.1 * np.random.randn(n)
    x2 = np.sin(t) + 0.1 * np.random.randn(n)
    return torch.tensor(np.stack([x1, x2], axis=1), dtype=torch.float32)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = MADE(input_dim=2, hidden_dims=[64, 64], num_masks=1).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    X = generate_2d_data(2000).to(device)

    n_epochs = 200
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        loss = -model.log_prob(X).mean()
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch+1:3d}/{n_epochs}, NLL: {loss.item():.4f}")

    with torch.no_grad():
        samples = model.sample(1000).cpu().numpy()
        log_probs = model.log_prob(X).cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].scatter(X[:, 0].cpu(), X[:, 1].cpu(), s=2, alpha=0.5)
    axes[0].set_title("Real Data (circle)")
    axes[0].set_xlim(-2, 2)
    axes[0].set_ylim(-2, 2)

    axes[1].scatter(samples[:, 0], samples[:, 1], s=2, alpha=0.5, color="orange")
    axes[1].set_title("MADE Samples")
    axes[1].set_xlim(-2, 2)
    axes[1].set_ylim(-2, 2)

    xg, yg = np.meshgrid(np.linspace(-2, 2, 50), np.linspace(-2, 2, 50))
    grid = torch.tensor(np.stack([xg.ravel(), yg.ravel()], axis=1), dtype=torch.float32, device=device)
    log_p_grid = model.log_prob(grid).cpu().numpy().reshape(50, 50)
    axes[2].contourf(xg, yg, np.exp(log_p_grid), levels=20, cmap="viridis")
    axes[2].set_title("Learned Density")
    axes[2].set_xlim(-2, 2)
    axes[2].set_ylim(-2, 2)

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "made_density.png"))
    plt.show()
    print("MADE training and sampling complete.")
