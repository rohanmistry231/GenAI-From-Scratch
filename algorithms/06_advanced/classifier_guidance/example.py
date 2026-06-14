"""
Example — Classifier-Guided Diffusion on 2D Data
==================================================
Train a simple denoiser (DDPM) and a classifier on 2D data with 4 classes.
Compare guided vs unguided sampling across different guidance scales.

Usage:
    python algorithms/06_advanced/classifier_guidance/example.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt

from classifier_guidance import Classifier, ClassifierGuidance


class SimpleDenoiser:
    """Simple noise-prediction network."""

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
        return h @ self.w2 + self.b2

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


def make_data(n_per_class: int = 500) -> tuple:
    np.random.seed(42)
    X, y = [], []
    centers = [(1.5, 0), (-1.5, 0), (0, 1.5), (0, -1.5)]
    for cls, (cx, cy) in enumerate(centers):
        ang = np.random.uniform(0, 2 * np.pi, n_per_class)
        r = np.random.uniform(0, 0.5, n_per_class)
        x = cx + r * np.cos(ang)
        y_cls = cy + r * np.sin(ang)
        X.append(np.column_stack([x, y_cls]))
        y.append(np.full(n_per_class, cls))
    return np.vstack(X), np.concatenate(y)


def train_denoiser(data, labels, T=100, epochs=500, lr=1e-2):
    denoiser = SimpleDenoiser(dim=2, hidden=64)
    alphas = 1.0 - np.linspace(1e-4, 0.02, T)
    alpha_bars = np.cumprod(alphas)

    for epoch in range(epochs):
        idx = np.random.randint(0, len(data), size=256)
        x_0 = data[idx]
        t = np.random.randint(1, T, size=(x_0.shape[0],))
        eps = np.random.randn(*x_0.shape)

        sqrt_ab = np.sqrt(alpha_bars[t]).reshape(-1, 1)
        sqrt_1m_ab = np.sqrt(1.0 - alpha_bars[t]).reshape(-1, 1)
        x_t = sqrt_ab * x_0 + sqrt_1m_ab * eps

        eps_pred = denoiser(x_t, t.astype(np.float64))
        grads = denoiser.gradients(eps_pred, eps, x_t, t.astype(np.float64))
        for p, g in zip(denoiser.parameters(), grads):
            p -= lr * g

        if (epoch + 1) % 100 == 0:
            loss = np.mean((eps_pred - eps) ** 2)
            print(f"    Denoiser Epoch {epoch+1:4d} | Loss: {loss:.6f}")
    return denoiser


def train_classifier(data, labels, epochs=500, lr=1e-2):
    classifier = Classifier(input_dim=2, n_classes=4, hidden_dims=[32, 16])
    for epoch in range(epochs):
        idx = np.random.randint(0, len(data), size=256)
        batch_x = data[idx]
        batch_y = labels[idx]
        # Add noise to make classifier robust at intermediate timesteps
        noise = np.random.randn(*batch_x.shape) * 0.1
        loss = classifier.train_step(batch_x + noise, batch_y, lr)
        if (epoch + 1) % 100 == 0:
            print(f"    Classifier Epoch {epoch+1:4d} | Loss: {loss:.6f}")
    return classifier


def main():
    print("=" * 55)
    print("  Classifier-Guided Diffusion — From Scratch")
    print("=" * 55)

    data, labels = make_data(500)
    T = 100

    # Step 1: Train denoiser
    print("\n  Step 1: Training denoiser (DDPM)...")
    denoiser = train_denoiser(data, labels, T=T)

    # Step 2: Train classifier
    print("\n  Step 2: Training classifier...")
    classifier = train_classifier(data, labels)

    # Step 3: Guided sampling
    print("\n  Step 3: Guided sampling...")
    guidance = ClassifierGuidance(denoiser, classifier, T=T)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    scales = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]
    colors = ["red", "blue", "green", "orange"]

    for idx, scale in enumerate(scales):
        ax = axes[idx // 3][idx % 3]
        n_per_class = 125
        all_samples = []
        all_labels = []
        for cls in range(4):
            y_batch = np.full(n_per_class, cls)
            samples = guidance.guided_sample(
                n_per_class, dim=2, y=y_batch, guidance_scale=scale
            )
            all_samples.append(samples)
            all_labels.append(np.full(n_per_class, cls))
        all_samples = np.vstack(all_samples)
        all_labels = np.concatenate(all_labels)

        for cls in range(4):
            mask = all_labels == cls
            ax.scatter(all_samples[mask, 0], all_samples[mask, 1],
                       s=5, alpha=0.6, color=colors[cls], label=f"Class {cls}")
        ax.set_title(f"Guidance scale = {scale}")
        ax.set_xlim(-4, 4)
        ax.set_ylim(-4, 4)
        ax.legend(fontsize=6)
        ax.set_aspect("equal")

    plt.tight_layout()
    plt.savefig("classifier_guidance_demo.png", dpi=150)
    print("  Saved classifier_guidance_demo.png")
    plt.close()

    # Print accuracy stats
    print("\n  Classifier accuracy check on clean data:")
    probs = classifier.predict_probs(data)
    preds = probs.argmax(axis=1)
    acc = (preds == labels).mean()
    print(f"    Accuracy: {acc:.3f}")


if __name__ == "__main__":
    main()
