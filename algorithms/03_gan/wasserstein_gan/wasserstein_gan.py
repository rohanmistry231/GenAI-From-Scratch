import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from typing import List, Optional
from utils.distributions import StandardNormal


class Critic:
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
        h = x
        for i in range(len(self.weights) - 1):
            h = h @ self.weights[i] + self.biases[i]
            h = self._leaky_relu(h)
        out = h @ self.weights[-1] + self.biases[-1]
        return out

    def parameters(self):
        return list(zip(self.weights, self.biases))

    def clip_weights(self, clip_value: float = 0.01):
        for w, _ in self.parameters():
            np.clip(w, -clip_value, clip_value, out=w)


class WGenerator:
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


class WGAN:
    def __init__(self, generator: WGenerator, critic: Critic, latent_dim: int, n_critic: int = 5, clip_value: float = 0.01):
        self.generator = generator
        self.critic = critic
        self.latent_dim = latent_dim
        self.n_critic = n_critic
        self.clip_value = clip_value
        self.latent_dist = StandardNormal()
        self.c_losses: List[float] = []
        self.g_losses: List[float] = []

    def _critic_loss(self, real_score: np.ndarray, fake_score: np.ndarray) -> np.ndarray:
        return fake_score.mean() - real_score.mean()

    def train_step(self, real_data: np.ndarray, lr_g: float = 0.0001, lr_c: float = 0.0001):
        batch_size = real_data.shape[0]

        for _ in range(self.n_critic):
            noise = self.latent_dist.sample((batch_size, self.latent_dim))
            fake_data = self.generator.forward(noise)

            real_score = self.critic.forward(real_data)
            fake_score = self.critic.forward(fake_data)

            c_loss = self._critic_loss(real_score, fake_score)
            self.critic.clip_weights(self.clip_value)

        self.c_losses.append(c_loss)

        noise = self.latent_dist.sample((batch_size, self.latent_dim))
        fake_data = self.generator.forward(noise)
        fake_score = self.critic.forward(fake_data)
        g_loss = -fake_score.mean()
        self.g_losses.append(g_loss)

        return c_loss, g_loss

    def fit(self, X: np.ndarray, epochs: int, batch_size: int, lr: float = 0.0001):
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
                print(f"Epoch {epoch+1}/{epochs}  C Loss: {self.c_losses[-1]:.4f}  G Loss: {self.g_losses[-1]:.4f}")

    def generate(self, n_samples: int) -> np.ndarray:
        noise = self.latent_dist.sample((n_samples, self.latent_dim))
        return self.generator.forward(noise)
