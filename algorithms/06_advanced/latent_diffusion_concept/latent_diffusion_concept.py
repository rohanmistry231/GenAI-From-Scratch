"""
Latent Diffusion Model (LDM) Concept (Rombach et al., 2022) — From Scratch
============================================================================
A latent diffusion model first compresses high-dimensional data into a
lower-dimensional latent space using a VAE (perceptual compression), then
performs diffusion in that compressed latent space.  This makes diffusion
much more efficient than in pixel space.

Pure Python + NumPy implementation.  No ML libraries.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np


class AutoencoderKL:
    """Simple VAE for perceptual compression.

    Encodes data to a lower-dimensional latent representation and decodes
    back.  Uses a diagonal Gaussian posterior with KL regularisation.

    Parameters
    ----------
    input_dim : int
        Dimensionality of input data.
    latent_dim : int
        Dimensionality of the latent space.
    hidden_dim : int, default=32
        Width of encoder/decoder hidden layers.
    """

    def __init__(self, input_dim: int, latent_dim: int, hidden_dim: int = 32) -> None:
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        scale = 0.1
        self.enc_w1 = np.random.randn(input_dim, hidden_dim) * scale
        self.enc_b1 = np.zeros((hidden_dim,))
        self.enc_w_mu = np.random.randn(hidden_dim, latent_dim) * scale
        self.enc_b_mu = np.zeros((latent_dim,))
        self.enc_w_logvar = np.random.randn(hidden_dim, latent_dim) * scale
        self.enc_b_logvar = np.zeros((latent_dim,))

        self.dec_w1 = np.random.randn(latent_dim, hidden_dim) * scale
        self.dec_b1 = np.zeros((hidden_dim,))
        self.dec_w2 = np.random.randn(hidden_dim, input_dim) * scale
        self.dec_b2 = np.zeros((input_dim,))

    def encode(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode input to latent mean, logvar, and a sample.

        Parameters
        ----------
        x : np.ndarray of shape (batch, input_dim)

        Returns
        -------
        mean : np.ndarray of shape (batch, latent_dim)
        logvar : np.ndarray of shape (batch, latent_dim)
        z : np.ndarray of shape (batch, latent_dim)
            Reparameterised sample.
        """
        h = x @ self.enc_w1 + self.enc_b1
        h = np.maximum(h, 0.0)
        mean = h @ self.enc_w_mu + self.enc_b_mu
        logvar = h @ self.enc_w_logvar + self.enc_b_logvar
        std = np.exp(0.5 * logvar)
        eps = np.random.randn(*mean.shape)
        z = mean + std * eps
        return mean, logvar, z

    def decode(self, z: np.ndarray) -> np.ndarray:
        """Decode latent representation back to input space.

        Parameters
        ----------
        z : np.ndarray of shape (batch, latent_dim)

        Returns
        -------
        x_recon : np.ndarray of shape (batch, input_dim)
        """
        h = z @ self.dec_w1 + self.dec_b1
        h = np.maximum(h, 0.0)
        x_recon = h @ self.dec_w2 + self.dec_b2
        return x_recon

    def loss(self, x: np.ndarray) -> Tuple[float, float, float]:
        """Compute VAE loss: reconstruction + KL.

        Parameters
        ----------
        x : np.ndarray of shape (batch, input_dim)

        Returns
        -------
        recon_loss : float
        kl_loss : float
        total : float
        """
        mean, logvar, z = self.encode(x)
        x_recon = self.decode(z)
        recon_loss = np.mean((x_recon - x) ** 2)
        kl_loss = np.mean(-0.5 * (1.0 + logvar - mean ** 2 - np.exp(logvar)))
        kl_loss = kl_loss.sum() if kl_loss.ndim > 0 else kl_loss
        return recon_loss, kl_loss, recon_loss + kl_loss


class LatentDiffusion:
    """Diffusion process in the latent space.

    After training a VAE for perceptual compression, this class performs
    diffusion (DDPM-style) in the compressed latent space, making the
    generative process much more efficient.

    Parameters
    ----------
    vae : AutoencoderKL
        Trained VAE for encoding/decoding.
    diffusion_model : Callable[[np.ndarray, np.ndarray], np.ndarray]
        Noise-prediction network operating in latent space.
    T : int, default=100
        Number of diffusion steps.
    """

    def __init__(
        self,
        vae: AutoencoderKL,
        diffusion_model: Callable[[np.ndarray, np.ndarray], np.ndarray],
        T: int = 100,
    ) -> None:
        self.vae = vae
        self.diffusion_model = diffusion_model
        self.T = T

        betas = np.linspace(1e-4, 0.02, T)
        self.alphas = 1.0 - betas
        self.alpha_bars = np.cumprod(self.alphas)

    def train_step(self, x: np.ndarray) -> float:
        """Perform one training step in latent space.

        Parameters
        ----------
        x : np.ndarray of shape (batch, input_dim)
            Data samples (in pixel / original space).

        Returns
        -------
        loss : float
            Diffusion loss in latent space.
        """
        _, _, z = self.vae.encode(x)
        batch = z.shape[0]
        t = np.random.randint(1, self.T, size=(batch,))
        eps = np.random.randn(*z.shape)

        sqrt_ab = np.sqrt(self.alpha_bars[t]).reshape(-1, 1)
        sqrt_1m_ab = np.sqrt(1.0 - self.alpha_bars[t]).reshape(-1, 1)
        z_t = sqrt_ab * z + sqrt_1m_ab * eps

        eps_pred = self.diffusion_model(z_t, t.astype(np.float64))
        return np.mean((eps_pred - eps) ** 2)

    def sample(
        self,
        n_samples: int,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Generate samples by diffusing in latent space and decoding.

        Parameters
        ----------
        n_samples : int
            Number of samples to generate.
        rng : np.random.Generator, optional

        Returns
        -------
        samples : np.ndarray of shape (n_samples, input_dim)
            Generated data in original space.
        """
        if rng is None:
            rng = np.random.default_rng()

        z = rng.standard_normal(size=(n_samples, self.vae.latent_dim))

        for t in range(self.T - 1, 0, -1):
            t_arr = np.full((n_samples,), float(t))
            eps_pred = self.diffusion_model(z, t_arr)
            coef1 = 1.0 / np.sqrt(self.alphas[t])
            coef2 = (1.0 - self.alphas[t]) / np.sqrt(1.0 - self.alpha_bars[t])
            z = coef1 * (z - coef2 * eps_pred)
            if t > 1:
                z += np.sqrt(beta_for_t(self.betas(), t)) * rng.standard_normal(size=z.shape)

        return self.vae.decode(z)

    def betas(self) -> np.ndarray:
        """Return the noise schedule."""
        return 1.0 - self.alphas


def beta_for_t(betas: np.ndarray, t: int) -> float:
    """Get beta at timestep t (clamped to valid range)."""
    return betas[max(0, min(len(betas) - 1, t - 1))]
