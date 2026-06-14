import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from utils.distributions import Gaussian, StandardNormal, DiagonalGaussian


class TestGaussian:
    def test_log_prob_shape(self):
        rng = np.random.default_rng(42)
        mean = rng.standard_normal((10, 4))
        std = np.exp(rng.standard_normal((10, 4)))
        dist = Gaussian(mean, std)
        value = rng.standard_normal((10, 4))
        lp = dist.log_prob(value)
        assert lp.shape == (10,), f"Expected (10,), got {lp.shape}"

    def test_sample_shape(self):
        rng = np.random.default_rng(42)
        mean = rng.standard_normal((8, 3))
        std = np.exp(rng.standard_normal((8, 3)))
        dist = Gaussian(mean, std)
        samples = dist.sample(rng)
        assert samples.shape == (8, 3), f"Expected (8, 3), got {samples.shape}"


class TestKLDivergence:
    def test_kl_non_negative(self):
        rng = np.random.default_rng(42)
        mean1 = rng.standard_normal((5, 2))
        std1 = np.exp(rng.standard_normal((5, 2)))
        mean2 = rng.standard_normal((5, 2))
        std2 = np.exp(rng.standard_normal((5, 2)))
        dist1 = Gaussian(mean1, std1)
        dist2 = Gaussian(mean2, std2)
        kl = dist1.kl(dist2)
        assert np.all(kl >= -1e-10), f"KL has negative values: {kl}"
        assert kl.shape == (5,)

    def test_kl_self_zero(self):
        rng = np.random.default_rng(42)
        mean = rng.standard_normal((3, 4))
        std = np.exp(rng.standard_normal((3, 4)))
        dist = Gaussian(mean, std)
        kl = dist.kl(dist)
        assert np.allclose(kl, 0.0, atol=1e-10), f"KL(self, self) should be 0, got {kl}"


class TestReparameterization:
    def test_gradient_flows(self):
        rng = np.random.default_rng(42)
        mean = rng.standard_normal((4, 2))
        log_var = rng.standard_normal((4, 2))
        dist = DiagonalGaussian(mean, log_var)
        samples = dist.sample(rng)
        assert samples.shape == mean.shape
        assert not np.allclose(samples, mean), "Sample should differ from mean via noise"

    def test_kl_to_standard_non_negative(self):
        rng = np.random.default_rng(42)
        mean = rng.standard_normal((6, 3))
        log_var = rng.standard_normal((6, 3))
        dist = DiagonalGaussian(mean, log_var)
        kl = dist.kl_to_standard()
        assert np.all(kl >= -1e-10), f"KL to standard has negative values: {kl}"
