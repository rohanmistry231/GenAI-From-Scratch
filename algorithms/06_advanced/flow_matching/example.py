"""
Example — Flow Matching on 2D Data
====================================
Train a simple velocity network on 2D data (swiss roll / mixture of Gaussians),
visualise the learned flow field, and generate samples.

Usage:
    python algorithms/06_advanced/flow_matching/example.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt

from flow_matching import CFM


class VelocityNet:
    """Simple 2-layer MLP that predicts velocity v(x_t, t)."""

    def __init__(self, dim: int = 2, hidden: int = 64, lr: float = 1e-2) -> None:
        self.lr = lr
        self.w1 = np.random.randn(dim + 1, hidden) * 0.1
        self.b1 = np.zeros((hidden,))
        self.w2 = np.random.randn(hidden, dim) * 0.1
        self.b2 = np.zeros((dim,))

    def __call__(self, x_t: np.ndarray, t: np.ndarray) -> np.ndarray:
        t = np.atleast_1d(t)
        if t.ndim == 0:
            t = np.array([t])
        t_reshaped = t.reshape(-1, 1)
        inp = np.concatenate([x_t, t_reshaped], axis=1)
        h = inp @ self.w1 + self.b1
        h = np.maximum(h, 0.0)
        v = h @ self.w2 + self.b2
        return v

    def parameters(self):
        return [self.w1, self.b1, self.w2, self.b2]

    def gradients(self, v_pred, v_target, x_t, t):
        batch = x_t.shape[0]
        t_reshaped = t.reshape(-1, 1)
        inp = np.concatenate([x_t, t_reshaped], axis=1)
        h = inp @ self.w1 + self.b1
        h_act = np.maximum(h, 0.0)
        mask = (h > 0).astype(np.float64)

        dv = 2.0 * (v_pred - v_target) / batch
        dh2 = dv @ self.w2.T
        dh1 = dh2 * mask
        dw2 = h_act.T @ dv
        db2 = dv.sum(axis=0)
        dw1 = inp.T @ dh1
        db1 = dh1.sum(axis=0)
        return [dw1, db1, dw2, db2]


def make_data(n: int = 500) -> np.ndarray:
    np.random.seed(42)
    t = np.linspace(0, 4 * np.pi, n)
    x = t * np.cos(t) / (4 * np.pi)
    y = t * np.sin(t) / (4 * np.pi)
    data = np.column_stack([x, y])
    data += np.random.randn(n, 2) * 0.02
    return data


def main():
    print("=" * 55)
    print("  Flow Matching — From Scratch")
    print("=" * 55)

    data = make_data(1000)
    net = VelocityNet(dim=2, hidden=64, lr=1e-2)
    cfm = CFM()

    n_epochs = 500
    batch_size = 256
    for epoch in range(n_epochs):
        idx = np.random.choice(len(data), batch_size, replace=True)
        x_1 = data[idx]
        x_0 = np.random.randn(batch_size, 2)

        v_pred = net(x_1, np.zeros(batch_size))
        v_target = cfm.compute_velocity(x_0, x_1, np.zeros(batch_size))
        grads = net.gradients(v_pred, v_target, x_1, np.zeros(batch_size))

        for param, grad in zip(net.parameters(), grads):
            param -= net.lr * grad

        if (epoch + 1) % 100 == 0:
            loss = cfm.compute_loss(net, x_0, x_1)
            print(f"  Epoch {epoch+1:4d} | Loss: {loss:.6f}")

    samples = cfm.sample(net, n_samples=500, dim=2, n_steps=50)
    print(f"\n  Generated {len(samples)} samples.")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].scatter(data[:, 0], data[:, 1], s=10, alpha=0.6)
    axes[0].set_title("Real Data")

    axes[1].scatter(samples[:, 0], samples[:, 1], s=10, alpha=0.6)
    axes[1].set_title("Generated Samples")

    gx, gy = np.meshgrid(np.linspace(-1.5, 1.5, 12), np.linspace(-1.5, 1.5, 12))
    grid_pts = np.column_stack([gx.ravel(), gy.ravel()])
    t_grid = np.full(grid_pts.shape[0], 0.5)
    v_grid = net(grid_pts, t_grid)
    axes[2].quiver(grid_pts[:, 0], grid_pts[:, 1], v_grid[:, 0], v_grid[:, 1], alpha=0.7)
    axes[2].set_title("Learned Flow Field (t=0.5)")
    plt.tight_layout()
    plt.savefig("flow_matching_demo.png", dpi=150)
    print("  Saved flow_matching_demo.png")
    plt.close()


if __name__ == "__main__":
    main()
