import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from typing import List, Optional
from utils.distributions import StandardNormal


class LSGenerator:
    def __init__(self, latent_dim: int, output_dim: int, hidden_dims: List[int]):
        self.latent_dim = latent_dim
        self.output_dim = output_dim
        self.hidden_dims = hidden_dims

        dims = [latent_dim] + hidden_dims + [output_dim]
        self.weights = []
        self.biases = []
        for i in range(len(dims) - 1):
            scale = np.sqrt(2.0 / dims[i])
            self.weights.append(np.random.randn(dims[i], dims[i + 1]).astype(np.float64) * scale)
            self.biases.append(np.zeros(dims[i + 1], dtype=np.float64))

    def _leaky_relu(self, x: np.ndarray, alpha: float = 0.2) -> np.ndarray:
        return np.where(x > 0, x, alpha * x)

    def forward(self, z: np.ndarray) -> np.ndarray:
        h = z
        for i in range(len(self.weights) - 1):
            h = h @ self.weights[i] + self.biases[i]
            h = self._leaky_relu(h)
        out = h @ self.weights[-1] + self.biases[-1]
        return out

    def parameters(self):
        return list(zip(self.weights, self.biases))


class LSDiscriminator:
    def __init__(self, input_dim: int, hidden_dims: List[int]):
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims

        dims = [input_dim] + hidden_dims + [1]
        self.weights = []
        self.biases = []
        for i in range(len(dims) - 1):
            scale = np.sqrt(2.0 / dims[i])
            self.weights.append(np.random.randn(dims[i], dims[i + 1]).astype(np.float64) * scale)
            self.biases.append(np.zeros(dims[i + 1], dtype=np.float64))

    def _leaky_relu(self, x: np.ndarray, alpha: float = 0.2) -> np.ndarray:
        return np.where(x > 0, x, alpha * x)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass; output is a real-valued score (no sigmoid)."""
        h = x
        for i in range(len(self.weights) - 1):
            h = h @ self.weights[i] + self.biases[i]
            h = self._leaky_relu(h)
        out = h @ self.weights[-1] + self.biases[-1]
        return out

    def parameters(self):
        return list(zip(self.weights, self.biases))


class LSGAN:
    def __init__(self, generator: LSGenerator, discriminator: LSDiscriminator, latent_dim: int):
        self.generator = generator
        self.discriminator = discriminator
        self.latent_dim = latent_dim
        self.latent_dist = StandardNormal()
        self.d_losses: List[float] = []
        self.g_losses: List[float] = []

    def train_step(self, real_data: np.ndarray, lr_g: float = 0.001, lr_d: float = 0.001):
        batch_size = real_data.shape[0]

        noise = self.latent_dist.sample((batch_size, self.latent_dim))
        fake_data = self.generator.forward(noise)

        d_real = self.discriminator.forward(real_data)
        d_fake = self.discriminator.forward(fake_data)

        d_loss = 0.5 * np.mean((d_real - 1.0) ** 2) + 0.5 * np.mean(d_fake ** 2)
        g_loss = 0.5 * np.mean((d_fake - 1.0) ** 2)

        self.d_losses.append(d_loss)
        self.g_losses.append(g_loss)
        return d_loss, g_loss

    def fit(self, X: np.ndarray, epochs: int, batch_size: int, lr: float = 0.001):
        n = X.shape[0]
        for epoch in range(epochs):
            idx = np.random.permutation(n)
            X_shuffled = X[idx]
            for i in range(0, n, batch_size):
                batch = X_shuffled[i:i + batch_size]
                if batch.shape[0] < 2:
                    continue
                self.train_step(batch, lr, lr)
            if (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch+1}/{epochs}  D Loss: {self.d_losses[-1]:.4f}  G Loss: {self.g_losses[-1]:.4f}")

    def generate(self, n_samples: int) -> np.ndarray:
        noise = self.latent_dist.sample((n_samples, self.latent_dim))
        return self.generator.forward(noise)
