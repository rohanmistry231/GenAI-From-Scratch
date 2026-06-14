"""
Example — Consistency Model Distillation on 2D Data
=====================================================
Distill a pretrained DDPM-style denoiser into a consistency model,
then compare single-step vs multi-step generation quality.

Usage:
    python algorithms/06_advanced/consistency_models/example.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt

from consistency_models import ConsistencyModel


class SimpleDenoiser:
    """A simple denoising network simulating a DDPM epsilon-predictor."""

    def __init__(self, dim: int = 2, hidden: int = 64) -> None:
        self.w1 = np.random.randn(dim + 1, hidden) * 0.1
        self.b1 = np.zeros((hidden,))
        self.w2 = np.random.randn(hidden, dim) * 0.1
        self.b2 = np.zeros((dim,))

    def __call__(self, x_t: np.ndarray, t: np.ndarray) -> np.ndarray:
        t = np.atleast_1d(t).reshape(-1, 1)
        inp = np.concatenate([x_t, t], axis=1)
        h = inp @ self.w1 + self.b1
        h = np.maximum(h, 0.0)
        eps = h @ self.w2 + self.b2
        return eps

    def parameters(self):
        return [self.w1, self.b1, self.w2, self.b2]

    def gradients(self, eps_pred, eps_true, x_t, t):
        batch = x_t.shape[0]
        t_r = t.reshape(-1, 1)
        inp = np.concatenate([x_t, t_r], axis=1)
        h = inp @ self.w1 + self.b1
        mask = (h > 0).astype(np.float64)
        h_act = np.maximum(h, 0.0)

        d = 2.0 * (eps_pred - eps_true) / batch
        dh2 = d @ self.w2.T
        dh1 = dh2 * mask
        dw2 = h_act.T @ d
        db2 = d.sum(axis=0)
        dw1 = inp.T @ dh1
        db1 = dh1.sum(axis=0)
        return [dw1, db1, dw2, db2]


class ConsistencyFn:
    """Learned consistency mapping: f(x_t, t) -> x_0."""

    def __init__(self, dim: int = 2, hidden: int = 64) -> None:
        self.w1 = np.random.randn(dim + 1, hidden) * 0.1
        self.b1 = np.zeros((hidden,))
        self.w2 = np.random.randn(hidden, dim) * 0.1
        self.b2 = np.zeros((dim,))

    def __call__(self, x_t: np.ndarray, t: np.ndarray) -> np.ndarray:
        t = np.atleast_1d(t).reshape(-1, 1)
        inp = np.concatenate([x_t, t], axis=1)
        h = inp @ self.w1 + self.b1
        h = np.maximum(h, 0.0)
        x0 = h @ self.w2 + self.b2
        return x0

    def parameters(self):
        return [self.w1, self.b1, self.w2, self.b2]

    def gradients(self, pred, target, x_t, t):
        batch = x_t.shape[0]
        t_r = t.reshape(-1, 1)
        inp = np.concatenate([x_t, t_r], axis=1)
        h = inp @ self.w1 + self.b1
        mask = (h > 0).astype(np.float64)
        h_act = np.maximum(h, 0.0)

        d = 2.0 * (pred - target) / batch
        dh2 = d @ self.w2.T
        dh1 = dh2 * mask
        dw2 = h_act.T @ d
        db2 = d.sum(axis=0)
        dw1 = inp.T @ dh1
        db1 = dh1.sum(axis=0)
        return [dw1, db1, dw2, db2]


def make_data(n: int = 1000) -> np.ndarray:
    np.random.seed(42)
    t = np.linspace(0, 4 * np.pi, n)
    x = t * np.cos(t) / (4 * np.pi)
    y = t * np.sin(t) / (4 * np.pi)
    data = np.column_stack([x, y])
    data += np.random.randn(n, 2) * 0.02
    return data


def main():
    print("=" * 55)
    print("  Consistency Models — From Scratch")
    print("=" * 55)

    data = make_data(2000)
    dim = 2

    # Step 1: Train a simple DDPM-like denoiser (teacher)
    print("\n  Step 1: Training teacher denoiser...")
    denoiser = SimpleDenoiser(dim=dim, hidden=64)
    lr = 1e-2
    T = 100

    for epoch in range(300):
        idx = np.random.randint(0, len(data), size=256)
        x_0 = data[idx]
        t = np.random.randint(1, T, size=(x_0.shape[0],))
        eps = np.random.randn(*x_0.shape)

        alpha_bars = np.linspace(0.999, 0.01, T)
        sqrt_ab = np.sqrt(alpha_bars[t]).reshape(-1, 1)
        sqrt_1m_ab = np.sqrt(1.0 - alpha_bars[t]).reshape(-1, 1)
        x_t = sqrt_ab * x_0 + sqrt_1m_ab * eps

        eps_pred = denoiser(x_t, t.astype(np.float64))
        grad = denoiser.gradients(eps_pred, eps, x_t, t.astype(np.float64))
        for p, g in zip(denoiser.parameters(), grad):
            p -= lr * g

        if (epoch + 1) % 100 == 0:
            loss = np.mean((eps_pred - eps) ** 2)
            print(f"    Epoch {epoch+1:4d} | Denoiser loss: {loss:.6f}")

    # Step 2: Distill into consistency model
    print("\n  Step 2: Distilling into consistency model...")
    cm = ConsistencyModel(unet=denoiser, T=T)
    cf = ConsistencyFn(dim=dim, hidden=64)
    lr_c = 1e-2

    for epoch in range(300):
        idx = np.random.randint(0, len(data), size=256)
        x_0 = data[idx]
        loss = cm.distill_loss(cf, x_0)

        t_samp = np.random.randint(1, T, size=(x_0.shape[0],))
        eps = np.random.randn(*x_0.shape)
        alpha_bars = np.linspace(0.999, 0.01, T)
        sqrt_ab = np.sqrt(alpha_bars[t_samp]).reshape(-1, 1)
        sqrt_1m_ab = np.sqrt(1.0 - alpha_bars[t_samp]).reshape(-1, 1)
        x_t = sqrt_ab * x_0 + sqrt_1m_ab * eps

        eps_pred = denoiser(x_t, t_samp.astype(np.float64))
        x_0_teacher = (x_t - sqrt_1m_ab * eps_pred) / sqrt_ab
        x_0_student = cf(x_t, t_samp.astype(np.float64))

        grads = cf.gradients(x_0_student, x_0_teacher, x_t, t_samp.astype(np.float64))
        for p, g in zip(cf.parameters(), grads):
            p -= lr_c * g

        if (epoch + 1) % 100 == 0:
            print(f"    Epoch {epoch+1:4d} | Distill loss: {loss:.6f}")

    # Step 3: Generate samples — single step (consistency) vs multi-step (DDPM)
    print("\n  Step 3: Generating samples...")
    x_T = np.random.randn(500, dim)
    x_T_c = x_T.copy()

    cm_samples = cf(x_T, np.full((x_T.shape[0],), float(T - 1)))

    def ddpm_sample(n_steps: int = 50) -> np.ndarray:
        x = np.random.randn(500, dim)
        alpha_bars = np.linspace(0.999, 0.01, T)
        dt = T / n_steps
        for step in range(n_steps, 0, -1):
            t_arr = np.full((x.shape[0],), float(step * dt))
            eps_pred = denoiser(x, t_arr)
            ab = alpha_bars[max(0, int(step * dt) - 1)]
            x = (x - sqrt_1m_ab_helper(alpha_bars, step * dt) * eps_pred) / sqrt_ab_helper(alpha_bars, step * dt)
        return x

    def sqrt_ab_helper(bars, t_idx):
        return np.sqrt(bars[max(0, min(T - 1, int(t_idx) - 1))])

    def sqrt_1m_ab_helper(bars, t_idx):
        return np.sqrt(1.0 - bars[max(0, min(T - 1, int(t_idx) - 1))])

    ddpm_step_1 = cf(x_T_c, np.full((x_T_c.shape[0],), float(T - 1)))

    # Visualise
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].scatter(data[:, 0], data[:, 1], s=5, alpha=0.5)
    axes[0].set_title("Real Data")

    axes[1].scatter(cm_samples[:, 0], cm_samples[:, 1], s=5, alpha=0.5)
    axes[1].set_title("Consistency (1 step)")

    axes[2].scatter(ddpm_step_1[:, 0], ddpm_step_1[:, 1], s=5, alpha=0.5)
    axes[2].set_title("DDPM 1 step")

    # Compute a 50-step sample via simple DDPM
    x_50 = np.random.randn(500, dim)
    alpha_bars = np.linspace(0.999, 0.01, T)
    for s in range(50, 0, -1):
        t_arr = np.full((x_50.shape[0],), float(int(s * T / 50)))
        eps_pred = denoiser(x_50, t_arr)
        ab = alpha_bars[max(0, int(s * T / 50) - 1)]
        sab = np.sqrt(ab)
        s1ab = np.sqrt(1.0 - ab)
        x_50 = (x_50 - s1ab * eps_pred) / sab
    axes[3].scatter(x_50[:, 0], x_50[:, 1], s=5, alpha=0.5)
    axes[3].set_title("DDPM 50 steps")

    plt.tight_layout()
    plt.savefig("consistency_demo.png", dpi=150)
    print("  Saved consistency_demo.png")
    plt.close()


if __name__ == "__main__":
    main()
