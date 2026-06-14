import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, List, Tuple


class ScoreNetwork:
    def __init__(self, input_dim: int = 2, hidden_dims: List[int] = None):
        if hidden_dims is None:
            hidden_dims = [128, 128]
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims

        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(self._linear(prev, h))
            prev = h
        layers.append(self._linear(prev, input_dim))
        self.layers = layers
        self._init_params()

    def _linear(self, in_dim: int, out_dim: int):
        scale = np.sqrt(2.0 / in_dim)
        return {"w": np.random.randn(out_dim, in_dim).astype(np.float32) * scale,
                "b": np.zeros(out_dim, dtype=np.float32)}

    def _init_params(self):
        self.params = {}
        for i, layer in enumerate(self.layers):
            self.params[f"layer{i}.w"] = layer["w"]
            self.params[f"layer{i}.b"] = layer["b"]

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = np.asarray(x, dtype=np.float32)
        if h.ndim == 1:
            h = h[np.newaxis, :]
        for i in range(len(self.layers) - 1):
            h = h @ self.params[f"layer{i}.w"].T + self.params[f"layer{i}.b"]
            h = np.maximum(h, 0)
        h = h @ self.params[f"layer{len(self.layers) - 1}.w"].T + self.params[f"layer{len(self.layers) - 1}.b"]
        return h

    def compute_grads(self, x: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        h = np.asarray(x, dtype=np.float32)
        if h.ndim == 1:
            h = h[np.newaxis, :]
        activations = [h]
        for i in range(len(self.layers) - 1):
            h = h @ self.params[f"layer{i}.w"].T + self.params[f"layer{i}.b"]
            h = np.maximum(h, 0)
            activations.append(h)
        h = h @ self.params[f"layer{len(self.layers) - 1}.w"].T + self.params[f"layer{len(self.layers) - 1}.b"]
        activations.append(h)

        dout = np.ones_like(h)
        grads = []
        for i in reversed(range(len(self.layers))):
            w = self.params[f"layer{i}.w"]
            grad_w = activations[i].T @ dout
            grad_b = dout.sum(axis=0)
            grads.append((w, grad_w.T, grad_b))
            if i > 0:
                dout = dout @ w
                dout[activations[i] <= 0] = 0
        grads.reverse()
        return h, grads


class ScoreMatching:
    def __init__(self, score_net: ScoreNetwork, sigmas: np.ndarray):
        self.score_net = score_net
        self.sigmas = np.asarray(sigmas, dtype=np.float32)
        self.n_levels = len(sigmas)

    def forward(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 1:
            x = x[np.newaxis, :]
        n = x.shape[0]

        sigma_idx = np.random.randint(0, self.n_levels, size=(n,))
        sigmas_batch = self.sigmas[sigma_idx]
        noise = np.random.randn(n, x.shape[1]).astype(np.float32)
        x_perturbed = x + sigmas_batch[:, None] * noise

        score_pred = self.score_net.forward(x_perturbed)
        target = -noise / sigmas_batch[:, None]
        weights = sigmas_batch[:, None] ** 2
        loss = np.mean(weights * (score_pred - target) ** 2)
        return float(loss)

    def sample(self, n_samples: int, n_steps: int = 100,
               step_size: float = 1e-3, return_trajectory: bool = False) -> np.ndarray:
        x = np.random.randn(n_samples, self.score_net.input_dim).astype(np.float32) * self.sigmas[-1]
        trajectory = [x.copy()]
        for step in range(n_steps):
            sigma = self.sigmas[-1] * (1.0 - step / n_steps) + self.sigmas[0] * (step / n_steps)
            score = self.score_net.forward(x)
            noise = np.random.randn(*x.shape).astype(np.float32)
            x = x + 0.5 * step_size * sigma ** 2 * score + step_size * sigma * noise
            if return_trajectory and step % max(1, n_steps // 10) == 0:
                trajectory.append(x.copy())
        if return_trajectory:
            return np.array(trajectory)
        return x

    def plot_score_field(self, x_range: Tuple[float, float] = (-3, 3),
                         y_range: Tuple[float, float] = (-3, 3),
                         grid_size: int = 20) -> plt.Figure:
        xx, yy = np.meshgrid(
            np.linspace(x_range[0], x_range[1], grid_size),
            np.linspace(y_range[0], y_range[1], grid_size),
        )
        points = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)
        scores = self.score_net.forward(points)
        sx = scores[:, 0].reshape(grid_size, grid_size)
        sy = scores[:, 1].reshape(grid_size, grid_size)

        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        ax.quiver(xx, yy, sx, sy, angles="xy", scale_units="xy", scale=0.5, alpha=0.8)
        ax.set_title("Learned Score Field")
        ax.set_xlim(x_range)
        ax.set_ylim(y_range)
        ax.set_aspect("equal")
        plt.tight_layout()
        return fig
