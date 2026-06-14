"""
Probability distributions used in generative models.

Provides Gaussian, StandardNormal, Bernoulli, Categorical,
and DiagonalGaussian (with reparameterization trick).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


class Gaussian:
    """Multivariate Gaussian (diagonal covariance) distribution.

    Parameters
    ----------
    mean : np.ndarray of shape (batch, dim)
    std : np.ndarray of shape (batch, dim)
    """

    def __init__(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean = mean
        self.std = std

    def log_prob(self, value: np.ndarray) -> np.ndarray:
        """Compute log-probability under this Gaussian.

        Parameters
        ----------
        value : np.ndarray of shape (batch, dim)

        Returns
        -------
        log_prob : np.ndarray of shape (batch,)
        """
        var = self.std ** 2
        log_scale = np.log(self.std)
        log_prob = -0.5 * ((value - self.mean) ** 2 / var + 2.0 * log_scale + np.log(2.0 * np.pi))
        return log_prob.sum(axis=-1)

    def sample(self, rng: np.random.Generator | None = None) -> np.ndarray:
        """Sample from this Gaussian via reparameterization.

        Parameters
        ----------
        rng : np.random.Generator, optional

        Returns
        -------
        sample : np.ndarray of shape (batch, dim)
        """
        if rng is None:
            rng = np.random.default_rng()
        eps = rng.standard_normal(size=self.mean.shape)
        return self.mean + self.std * eps

    def kl(self, other: Gaussian) -> np.ndarray:
        """KL divergence between this Gaussian and another diagonal Gaussian.

        KL(N(mu1, sigma1) || N(mu2, sigma2))

        Parameters
        ----------
        other : Gaussian

        Returns
        -------
        kl : np.ndarray of shape (batch,)
        """
        var_1 = self.std ** 2
        var_2 = other.std ** 2
        log_ratio = np.log(other.std / self.std)
        kl = log_ratio + (var_1 + (self.mean - other.mean) ** 2) / (2.0 * var_2) - 0.5
        return kl.sum(axis=-1)


class StandardNormal:
    """Standard Normal distribution N(0, 1)."""

    def log_prob(self, value: np.ndarray) -> np.ndarray:
        """Compute log-probability under N(0, 1).

        Parameters
        ----------
        value : np.ndarray

        Returns
        -------
        log_prob : np.ndarray
        """
        log_prob = -0.5 * (value ** 2 + np.log(2.0 * np.pi))
        return log_prob.sum(axis=-1) if value.ndim > 1 else log_prob

    def sample(self, shape: Tuple[int, ...] | int, rng: np.random.Generator | None = None) -> np.ndarray:
        """Sample from N(0, 1).

        Parameters
        ----------
        shape : tuple of ints or int
        rng : np.random.Generator, optional

        Returns
        -------
        sample : np.ndarray
        """
        if rng is None:
            rng = np.random.default_rng()
        return rng.standard_normal(size=shape)


class Bernoulli:
    """Bernoulli distribution.

    Parameters
    ----------
    probs : np.ndarray of probabilities in [0, 1]
    """

    def __init__(self, probs: np.ndarray) -> None:
        self.probs = probs

    def log_prob(self, value: np.ndarray) -> np.ndarray:
        """Compute log-probability.

        Parameters
        ----------
        value : np.ndarray of 0s and 1s, same shape as probs

        Returns
        -------
        log_prob : np.ndarray
        """
        eps = 1e-12
        log_prob = value * np.log(self.probs + eps) + (1.0 - value) * np.log(1.0 - self.probs + eps)
        return log_prob.sum(axis=-1) if log_prob.ndim > 1 else log_prob

    def sample(self, rng: np.random.Generator | None = None) -> np.ndarray:
        """Sample from Bernoulli.

        Parameters
        ----------
        rng : np.random.Generator, optional

        Returns
        -------
        sample : np.ndarray same shape as probs
        """
        if rng is None:
            rng = np.random.default_rng()
        return (rng.uniform(size=self.probs.shape) < self.probs).astype(np.float64)

    def kl(self, other: Bernoulli) -> np.ndarray:
        """KL divergence between this Bernoulli and another Bernoulli.

        Parameters
        ----------
        other : Bernoulli

        Returns
        -------
        kl : np.ndarray
        """
        eps = 1e-12
        p = np.clip(self.probs, eps, 1.0 - eps)
        q = np.clip(other.probs, eps, 1.0 - eps)
        kl = p * (np.log(p) - np.log(q)) + (1.0 - p) * (np.log(1.0 - p) - np.log(1.0 - q))
        return kl.sum(axis=-1) if kl.ndim > 1 else kl


class Categorical:
    """Categorical distribution over discrete classes.

    Parameters
    ----------
    probs : np.ndarray of shape (batch, n_classes) summing to 1 per row
    """

    def __init__(self, probs: np.ndarray) -> None:
        self.probs = probs

    def log_prob(self, value: np.ndarray) -> np.ndarray:
        """Compute log-probability of chosen classes.

        Parameters
        ----------
        value : np.ndarray of shape (batch,) with integer class indices

        Returns
        -------
        log_prob : np.ndarray of shape (batch,)
        """
        eps = 1e-12
        return np.log(np.take_along_axis(self.probs, value[:, None], axis=1).squeeze(-1) + eps)

    def sample(self, rng: np.random.Generator | None = None) -> np.ndarray:
        """Sample class indices.

        Parameters
        ----------
        rng : np.random.Generator, optional

        Returns
        -------
        sample : np.ndarray of shape (batch,)
        """
        if rng is None:
            rng = np.random.default_rng()
        return rng.multinomial(1, self.probs).argmax(axis=-1)


class DiagonalGaussian:
    """Diagonal Gaussian for VAE with reparameterization trick.

    Parameters
    ----------
    mean : np.ndarray of shape (batch, dim)
    log_var : np.ndarray of shape (batch, dim)
    """

    def __init__(self, mean: np.ndarray, log_var: np.ndarray) -> None:
        self.mean = mean
        self.log_var = log_var
        self.std = np.exp(0.5 * log_var)

    def log_prob(self, value: np.ndarray) -> np.ndarray:
        """Compute log-probability.

        Parameters
        ----------
        value : np.ndarray of shape (batch, dim)

        Returns
        -------
        log_prob : np.ndarray of shape (batch,)
        """
        var = self.std ** 2
        log_prob = -0.5 * ((value - self.mean) ** 2 / var + self.log_var + np.log(2.0 * np.pi))
        return log_prob.sum(axis=-1)

    def sample(self, rng: np.random.Generator | None = None) -> np.ndarray:
        """Reparameterized sample.

        Parameters
        ----------
        rng : np.random.Generator, optional

        Returns
        -------
        sample : np.ndarray of shape (batch, dim)
        """
        if rng is None:
            rng = np.random.default_rng()
        eps = rng.standard_normal(size=self.mean.shape)
        return self.mean + self.std * eps

    def kl_to_standard(self) -> np.ndarray:
        """KL divergence from this DiagonalGaussian to N(0, 1).

        Returns
        -------
        kl : np.ndarray of shape (batch,)
        """
        kl = -0.5 * (1.0 + self.log_var - self.mean ** 2 - np.exp(self.log_var))
        return kl.sum(axis=-1)
