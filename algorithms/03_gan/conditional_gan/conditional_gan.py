import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from typing import List, Optional
from utils.distributions import StandardNormal


class Generator:
    def __init__(self, latent_dim: int, output_dim: int, hidden_dims: List[int], n_classes: int, embed_dim: int = 4):
        self.latent_dim = latent_dim
        self.output_dim = output_dim
        self.n_classes = n_classes
        self.embed_dim = embed_dim

        self.embed = np.random.randn(n_classes, embed_dim).astype(np.float64) * 0.1
        total_input_dim = latent_dim + embed_dim
        dims = [total_input_dim] + hidden_dims + [output_dim]
        self.weights = []
        self.biases = []
        for i in range(len(dims) - 1):
            scale = np.sqrt(2.0 / dims[i])
            self.weights.append(np.random.randn(dims[i], dims[i + 1]).astype(np.float64) * scale)
            self.biases.append(np.zeros(dims[i + 1], dtype=np.float64))

    def _leaky_relu(self, x: np.ndarray, alpha: float = 0.2) -> np.ndarray:
        return np.where(x > 0, x, alpha * x)

    def forward(self, z: np.ndarray, labels: np.ndarray) -> np.ndarray:
        label_embeds = self.embed[labels]
        h = np.concatenate([z, label_embeds], axis=1)
        for i in range(len(self.weights) - 1):
            h = h @ self.weights[i] + self.biases[i]
            h = self._leaky_relu(h)
        out = h @ self.weights[-1] + self.biases[-1]
        return out


class Discriminator:
    def __init__(self, input_dim: int, hidden_dims: List[int], n_classes: int, embed_dim: int = 4):
        self.input_dim = input_dim
        self.n_classes = n_classes
        self.embed_dim = embed_dim

        self.embed = np.random.randn(n_classes, embed_dim).astype(np.float64) * 0.1
        total_input_dim = input_dim + embed_dim
        dims = [total_input_dim] + hidden_dims + [1]
        self.weights = []
        self.biases = []
        for i in range(len(dims) - 1):
            scale = np.sqrt(2.0 / dims[i])
            self.weights.append(np.random.randn(dims[i], dims[i + 1]).astype(np.float64) * scale)
            self.biases.append(np.zeros(dims[i + 1], dtype=np.float64))

    def _leaky_relu(self, x: np.ndarray, alpha: float = 0.2) -> np.ndarray:
        return np.where(x > 0, x, alpha * x)

    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        x = np.clip(x, -50, 50)
        return 1.0 / (1.0 + np.exp(-x))

    def forward(self, x: np.ndarray, labels: np.ndarray) -> np.ndarray:
        label_embeds = self.embed[labels]
        h = np.concatenate([x, label_embeds], axis=1)
        for i in range(len(self.weights) - 1):
            h = h @ self.weights[i] + self.biases[i]
            h = self._leaky_relu(h)
        logit = h @ self.weights[-1] + self.biases[-1]
        out = self._sigmoid(logit)
        return out


class ConditionalGAN:
    def __init__(self, generator: Generator, discriminator: Discriminator, latent_dim: int, n_classes: int):
        self.generator = generator
        self.discriminator = discriminator
        self.latent_dim = latent_dim
        self.n_classes = n_classes
        self.latent_dist = StandardNormal()
        self.d_losses: List[float] = []
        self.g_losses: List[float] = []

    def _binary_cross_entropy(self, pred: np.ndarray, target: np.ndarray) -> np.ndarray:
        eps = 1e-12
        return -(target * np.log(pred + eps) + (1.0 - target) * np.log(1.0 - pred + eps))

    def train_step(self, real_data: np.ndarray, labels: np.ndarray, lr_g: float = 0.001, lr_d: float = 0.001):
        batch_size = real_data.shape[0]

        noise = self.latent_dist.sample((batch_size, self.latent_dim))
        fake_data = self.generator.forward(noise, labels)

        d_real = self.discriminator.forward(real_data, labels)
        d_fake = self.discriminator.forward(fake_data, labels)

        d_loss = (self._binary_cross_entropy(d_real, np.ones((batch_size, 1))) +
                  self._binary_cross_entropy(d_fake, np.zeros((batch_size, 1)))).mean()
        g_loss = self._binary_cross_entropy(d_fake, np.ones((batch_size, 1))).mean()

        self.d_losses.append(d_loss)
        self.g_losses.append(g_loss)
        return d_loss, g_loss

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int, batch_size: int, lr: float = 0.001):
        n = X.shape[0]
        for epoch in range(epochs):
            idx = np.random.permutation(n)
            X_shuffled, y_shuffled = X[idx], y[idx]
            for i in range(0, n, batch_size):
                batch_x = X_shuffled[i:i + batch_size]
                batch_y = y_shuffled[i:i + batch_size]
                if batch_x.shape[0] < 2:
                    continue
                self.train_step(batch_x, batch_y, lr, lr)
            if (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch+1}/{epochs}  D: {self.d_losses[-1]:.4f}  G: {self.g_losses[-1]:.4f}")

    def generate(self, n_samples: int, labels: np.ndarray) -> np.ndarray:
        noise = self.latent_dist.sample((n_samples, self.latent_dim))
        return self.generator.forward(noise, labels)
