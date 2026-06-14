import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from typing import List, Optional, Tuple
from utils.distributions import StandardNormal


class MLP:
    def __init__(self, dims: List[int]):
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


class CycleGenerator:
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: List[int]):
        self.mlp = MLP([input_dim] + hidden_dims + [output_dim])

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self.mlp.forward(x)

    def parameters(self):
        return self.mlp.parameters()


class CycleDiscriminator:
    def __init__(self, input_dim: int, hidden_dims: List[int]):
        self.mlp = MLP([input_dim] + hidden_dims + [1])

    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        x = np.clip(x, -50, 50)
        return 1.0 / (1.0 + np.exp(-x))

    def forward(self, x: np.ndarray) -> np.ndarray:
        logit = self.mlp.forward(x)
        return self._sigmoid(logit)

    def parameters(self):
        return self.mlp.parameters()


class CycleGAN:
    def __init__(self, G: CycleGenerator, F: CycleGenerator, D_X: CycleDiscriminator, D_Y: CycleDiscriminator,
                 input_dim: int, lambda_cycle: float = 10.0, lambda_identity: float = 5.0):
        self.G = G
        self.F = F
        self.D_X = D_X
        self.D_Y = D_Y
        self.input_dim = input_dim
        self.lambda_cycle = lambda_cycle
        self.lambda_identity = lambda_identity

        self.d_losses: List[float] = []
        self.g_losses: List[float] = []

    def _binary_cross_entropy(self, pred: np.ndarray, target: np.ndarray) -> np.ndarray:
        eps = 1e-12
        return -(target * np.log(pred + eps) + (1.0 - target) * np.log(1.0 - pred + eps))

    def train_step(self, real_X: np.ndarray, real_Y: np.ndarray, lr: float = 0.001):
        batch_size = real_X.shape[0]

        fake_Y = self.G.forward(real_X)
        fake_X = self.F.forward(real_Y)

        d_X_real = self.D_X.forward(real_X)
        d_X_fake = self.D_X.forward(fake_X)
        d_Y_real = self.D_Y.forward(real_Y)
        d_Y_fake = self.D_Y.forward(fake_Y)

        d_loss_X = (self._binary_cross_entropy(d_X_real, np.ones((batch_size, 1))) +
                    self._binary_cross_entropy(d_X_fake, np.zeros((batch_size, 1)))).mean()
        d_loss_Y = (self._binary_cross_entropy(d_Y_real, np.ones((batch_size, 1))) +
                    self._binary_cross_entropy(d_Y_fake, np.zeros((batch_size, 1)))).mean()
        d_loss = d_loss_X + d_loss_Y

        d_fake_Y = self.D_Y.forward(fake_Y)
        d_fake_X = self.D_X.forward(fake_X)
        g_adv_loss = (self._binary_cross_entropy(d_fake_Y, np.ones((batch_size, 1))).mean() +
                      self._binary_cross_entropy(d_fake_X, np.ones((batch_size, 1))).mean())

        cycle_X = self.F.forward(fake_Y)
        cycle_Y = self.G.forward(fake_X)
        cycle_loss = np.mean(np.abs(cycle_X - real_X)) + np.mean(np.abs(cycle_Y - real_Y))

        identity_X = self.F.forward(real_X)
        identity_Y = self.G.forward(real_Y)
        identity_loss = np.mean(np.abs(identity_X - real_X)) + np.mean(np.abs(identity_Y - real_Y))

        g_loss = g_adv_loss + self.lambda_cycle * cycle_loss + self.lambda_identity * identity_loss

        self.d_losses.append(d_loss)
        self.g_losses.append(g_loss)

        return d_loss, g_loss, cycle_loss

    def fit(self, X: np.ndarray, Y: np.ndarray, epochs: int, batch_size: int, lr: float = 0.001):
        n = min(X.shape[0], Y.shape[0])
        for epoch in range(epochs):
            idx = np.random.permutation(n)
            for i in range(0, n, batch_size):
                idx_batch = idx[i:i + batch_size]
                batch_X = X[idx_batch]
                batch_Y = Y[idx_batch]
                if batch_X.shape[0] < 2:
                    continue
                self.train_step(batch_X, batch_Y, lr)
            if (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch+1}/{epochs}  D: {self.d_losses[-1]:.4f}  G: {self.g_losses[-1]:.4f}  Cycle: {self.g_losses[-1] - self.d_losses[-1]:.4f}")

    def translate_X_to_Y(self, X: np.ndarray) -> np.ndarray:
        return self.G.forward(X)

    def translate_Y_to_X(self, Y: np.ndarray) -> np.ndarray:
        return self.F.forward(Y)
