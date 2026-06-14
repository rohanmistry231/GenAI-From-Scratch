import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Optional, Tuple


class BetaVAEEncoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int, hidden_dims: List[int]):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        self.net = nn.Sequential(*layers)
        self.mu_head = nn.Linear(prev, latent_dim)
        self.log_var_head = nn.Linear(prev, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.mu_head(h), self.log_var_head(h)


class BetaVAEDecoder(nn.Module):
    def __init__(self, latent_dim: int, output_dim: int, hidden_dims: List[int]):
        super().__init__()
        layers = []
        prev = latent_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class BetaVAE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        beta: float = 4.0,
        hidden_dims: List[int] = None,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [32, 32]
        self.beta = beta
        self.latent_dim = latent_dim
        self.encoder = BetaVAEEncoder(input_dim, latent_dim, hidden_dims)
        self.decoder = BetaVAEDecoder(latent_dim, input_dim, hidden_dims)

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + std * eps

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_var = self.encoder(x)
        z = self.reparameterize(mu, log_var)
        recon = self.decoder(z)
        return recon, mu, log_var

    def loss_fn(self, x: torch.Tensor, recon: torch.Tensor, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        recon_loss = F.mse_loss(recon, x, reduction="sum") / x.shape[0]
        kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=1).mean()
        return recon_loss + self.beta * kl_loss

    def fit(
        self,
        X: np.ndarray,
        epochs: int = 100,
        batch_size: int = 32,
        lr: float = 1e-3,
        verbose: bool = True,
    ):
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        dataset = torch.tensor(X, dtype=torch.float32)
        n = len(dataset)
        for epoch in range(epochs):
            perm = torch.randperm(n)
            total_loss = 0.0
            for i in range(0, n, batch_size):
                idx = perm[i:i + batch_size]
                batch = dataset[idx]
                optimizer.zero_grad()
                recon, mu, log_var = self(batch)
                loss = self.loss_fn(batch, recon, mu, log_var)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            if verbose and (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch+1:3d}/{epochs}, Loss: {total_loss / (n // batch_size):.4f}")

    def generate(self, n_samples: int) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            z = torch.randn(n_samples, self.latent_dim)
            samples = self.decoder(z)
        return samples.numpy()

    def encode(self, X: np.ndarray) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            x = torch.tensor(X, dtype=torch.float32)
            mu, _ = self.encoder(x)
        return mu.numpy()
