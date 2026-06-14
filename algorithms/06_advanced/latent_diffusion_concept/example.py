"""
Example — Latent Diffusion Concept on 2D Data
===============================================
Compress 2D swiss-roll data to 1D latent space via VAE, then perform
diffusion in the latent space.  Decode latents back to 2D.

Usage:
    python algorithms/06_advanced/latent_diffusion_concept/example.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import matplotlib.pyplot as plt

from latent_diffusion_concept import AutoencoderKL, LatentDiffusion


class LatentDenoiser:
    """Simple denoiser operating in latent space (1D)."""

    def __init__(self, latent_dim: int = 1, hidden: int = 32) -> None:
        self.w1 = np.random.randn(latent_dim + 1, hidden) * 0.1
        self.b1 = np.zeros((hidden,))
        self.w2 = np.random.randn(hidden, latent_dim) * 0.1
        self.b2 = np.zeros((latent_dim,))

    def __call__(self, z_t: np.ndarray, t: np.ndarray) -> np.ndarray:
        t = np.atleast_1d(t).reshape(-1, 1)
        inp = np.concatenate([z_t, t], axis=1)
        h = inp @ self.w1 + self.b1
        h = np.maximum(h, 0.0)
        eps = h @ self.w2 + self.b2
        return eps

    def parameters(self):
        return [self.w1, self.b1, self.w2, self.b2]

    def gradients(self, eps_pred, eps_true, z_t, t):
        batch = z_t.shape[0]
        t_r = t.reshape(-1, 1)
        inp = np.concatenate([z_t, t_r], axis=1)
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


class SimpleOptimizer:
    """Simple gradient descent optimiser for VAE parameters."""

    def __init__(self, params, lr: float = 1e-2):
        self.params = params
        self.lr = lr

    def step(self):
        for p in self.params:
            pass  # placeholder — gradients are applied manually in this example.

    def zero_grad(self):
        pass


def make_data(n: int = 2000) -> np.ndarray:
    np.random.seed(42)
    t = np.linspace(0, 3 * np.pi, n)
    x = t * np.cos(t) / (3 * np.pi)
    y = t * np.sin(t) / (3 * np.pi)
    data = np.column_stack([x, y])
    data += np.random.randn(n, 2) * 0.05
    return data


def vae_gradients(vae: AutoencoderKL, x: np.ndarray, lr: float):
    """Compute and apply gradients for VAE manually."""
    mean, logvar, z = vae.encode(x)
    x_recon = vae.decode(z)
    batch, input_dim = x.shape

    # Reconstruction loss gradient (MSE)
    d_recon = 2.0 * (x_recon - x) / batch

    # Decoder gradients
    h_dec = z @ vae.dec_w1 + vae.dec_b1
    h_dec_act = np.maximum(h_dec, 0.0)
    mask_dec = (h_dec > 0).astype(np.float64)

    d_dec_w2 = h_dec_act.T @ d_recon
    d_dec_b2 = d_recon.sum(axis=0)
    d_h_dec = d_recon @ vae.dec_w2.T * mask_dec
    d_dec_w1 = z.T @ d_h_dec
    d_dec_b1 = d_h_dec.sum(axis=0)

    # Encoder gradients (through reparameterization)
    std = np.exp(0.5 * logvar)
    eps = (z - mean) / (std + 1e-8)
    d_mean = -mean / (batch * batch)  # from KL
    d_logvar = -0.5 * (1.0 - np.exp(logvar)) / (batch * batch)

    # Gradient through decoder into z
    dz = d_h_dec @ vae.dec_w1.T
    d_mean += dz
    d_logvar += dz * std * 0.5 * eps

    h_enc = x @ vae.enc_w1 + vae.enc_b1
    mask_enc = (h_enc > 0).astype(np.float64)
    dh_enc_mu = d_mean @ vae.enc_w_mu.T * mask_enc
    dh_enc_lv = d_logvar @ vae.enc_w_logvar.T * mask_enc
    dh_enc = dh_enc_mu + dh_enc_lv

    d_enc_w1 = x.T @ dh_enc
    d_enc_b1 = dh_enc.sum(axis=0)
    d_enc_w_mu = (h_enc * mask_enc).T @ d_mean
    d_enc_b_mu = d_mean.sum(axis=0)
    d_enc_w_logvar = (h_enc * mask_enc).T @ d_logvar
    d_enc_b_logvar = d_logvar.sum(axis=0)

    vae.enc_w1 -= lr * d_enc_w1
    vae.enc_b1 -= lr * d_enc_b1
    vae.enc_w_mu -= lr * d_enc_w_mu
    vae.enc_b_mu -= lr * d_enc_b_mu
    vae.enc_w_logvar -= lr * d_enc_w_logvar
    vae.enc_b_logvar -= lr * d_enc_b_logvar
    vae.dec_w1 -= lr * d_dec_w1
    vae.dec_b1 -= lr * d_dec_b1
    vae.dec_w2 -= lr * d_dec_w2
    vae.dec_b2 -= lr * d_dec_b2


def main():
    print("=" * 55)
    print("  Latent Diffusion Concept — From Scratch")
    print("=" * 55)

    data = make_data(2000)

    # Step 1: Train VAE (compression: 2D -> 1D)
    print("\n  Step 1: Training VAE (2D -> 1D)...")
    vae = AutoencoderKL(input_dim=2, latent_dim=1, hidden_dim=32)
    lr = 1e-3

    for epoch in range(1000):
        idx = np.random.randint(0, len(data), size=256)
        batch = data[idx]
        recon, kl, total = vae.loss(batch)
        vae_gradients(vae, batch, lr)
        if (epoch + 1) % 200 == 0:
            print(f"    Epoch {epoch+1:4d} | Recon: {recon:.6f} | KL: {kl:.6f} | Total: {total:.6f}")

    # Show compression quality
    mean, logvar, z = vae.encode(data[:10])
    decoded = vae.decode(z)
    print(f"\n    Original vs compressed dimensions: {data.shape[1]} -> {z.shape[1]}")
    print(f"    Reconstruction error: {np.mean((decoded - data[:10])**2):.6f}")

    # Step 2: Train diffusion in latent space
    print("\n  Step 2: Training diffusion in 1D latent space...")
    latent_denoiser = LatentDenoiser(latent_dim=1, hidden=32)
    ld = LatentDiffusion(vae, latent_denoiser, T=50)

    for epoch in range(500):
        idx = np.random.randint(0, len(data), size=256)
        batch = data[idx]
        loss = ld.train_step(batch)

        # Manual gradient step for denoiser
        _, _, z = vae.encode(batch)
        t = np.random.randint(1, ld.T, size=(z.shape[0],))
        eps = np.random.randn(*z.shape)
        sqrt_ab = np.sqrt(ld.alpha_bars[t]).reshape(-1, 1)
        sqrt_1m_ab = np.sqrt(1.0 - ld.alpha_bars[t]).reshape(-1, 1)
        z_t = sqrt_ab * z + sqrt_1m_ab * eps
        eps_pred = latent_denoiser(z_t, t.astype(np.float64))
        grads = latent_denoiser.gradients(eps_pred, eps, z_t, t.astype(np.float64))
        for p, g in zip(latent_denoiser.parameters(), grads):
            p -= 1e-2 * g

        if (epoch + 1) % 100 == 0:
            print(f"    Epoch {epoch+1:4d} | Latent diffusion loss: {loss:.6f}")

    # Step 3: Generate samples
    print("\n  Step 3: Generating samples...")
    samples = ld.sample(500)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].scatter(data[:, 0], data[:, 1], s=5, alpha=0.5)
    axes[0].set_title("Real Data (2D)")

    axes[1].scatter(z[:, 0], np.zeros_like(z[:, 0]) + 0.01 * np.random.randn(*z[:, 0].shape),
                    s=5, alpha=0.5)
    axes[1].set_title(f"Latents (1D)")

    axes[2].scatter(samples[:, 0], samples[:, 1], s=5, alpha=0.5)
    axes[2].set_title("Generated (decode after latent diffusion)")
    plt.tight_layout()
    plt.savefig("latent_diffusion_demo.png", dpi=150)
    print("  Saved latent_diffusion_demo.png")
    plt.close()


if __name__ == "__main__":
    main()
