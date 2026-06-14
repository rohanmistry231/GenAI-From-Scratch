import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from utils.distributions import DiagonalGaussian


class TestVAEComponents:
    def test_forward_shapes(self):
        rng = np.random.default_rng(42)
        batch, dim = (16, 10)
        x = rng.standard_normal((batch, dim))
        mu = rng.standard_normal((batch, 4))
        log_var = rng.standard_normal((batch, 4))
        dist = DiagonalGaussian(mu, log_var)
        z = dist.sample(rng)
        assert z.shape == (batch, 4)
        lp = dist.log_prob(z)
        assert lp.shape == (batch,)

    def test_loss_computation(self):
        rng = np.random.default_rng(42)
        mu = rng.standard_normal((8, 3))
        log_var = rng.standard_normal((8, 3))
        dist = DiagonalGaussian(mu, log_var)
        kl = dist.kl_to_standard()
        assert kl.shape == (8,)
        assert np.all(kl >= -1e-10)
        recon = rng.standard_normal((8, 3))
        recon_loss = np.mean((recon - mu) ** 2)
        total_loss = recon_loss + np.mean(kl)
        assert total_loss >= 0

    def test_generate_produces_correct_shapes(self):
        rng = np.random.default_rng(42)
        n_samples = 20
        latent_dim = 5
        mean = np.zeros((n_samples, latent_dim))
        log_var = np.zeros((n_samples, latent_dim))
        prior = DiagonalGaussian(mean, log_var)
        samples = prior.sample(rng)
        assert samples.shape == (n_samples, latent_dim)
