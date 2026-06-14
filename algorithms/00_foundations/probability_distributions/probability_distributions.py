import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from typing import Tuple, Optional
from scipy.special import logsumexp


class Gaussian:
    def __init__(self, mean: np.ndarray, cov: np.ndarray):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.cov = np.asarray(cov, dtype=np.float64)
        self.dim = self.mean.shape[0]
        self._log_det_cov = np.linalg.slogdet(self.cov)[1]
        self._inv_cov = np.linalg.inv(self.cov)
        self._norm_const = -0.5 * self.dim * np.log(2 * np.pi)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[np.newaxis, :]
        diff = x - self.mean[np.newaxis, :]
        inside = np.sum(diff @ self._inv_cov * diff, axis=1)
        return self._norm_const - 0.5 * self._log_det_cov - 0.5 * inside

    def sample(self, n: int) -> np.ndarray:
        return np.random.multivariate_normal(self.mean, self.cov, size=n)

    def kl_divergence(self, other: "Gaussian") -> float:
        d = self.dim
        trace = np.trace(other._inv_cov @ self.cov)
        mu_diff = other.mean - self.mean
        quad = mu_diff @ other._inv_cov @ mu_diff
        log_det_ratio = other._log_det_cov - self._log_det_cov
        return 0.5 * (trace + quad - d + log_det_ratio)

    def plot_distribution(self, ax=None):
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(1, 1)
        samples = self.sample(1000)
        ax.hist2d(samples[:, 0], samples[:, 1], bins=50, density=True, cmap="Blues")
        ax.set_title("Gaussian")
        return ax


class Bernoulli:
    def __init__(self, p: np.ndarray):
        self.p = np.asarray(p, dtype=np.float64)
        self._log_p = np.log(self.p + 1e-12)
        self._log_1mp = np.log(1.0 - self.p + 1e-12)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return np.sum(x * self._log_p + (1.0 - x) * self._log_1mp, axis=-1)

    def sample(self, n: int) -> np.ndarray:
        return np.random.binomial(1, self.p, size=(n, *self.p.shape))

    def kl_divergence(self, other: "Bernoulli") -> float:
        p, q = self.p, other.p
        term1 = p * (np.log(p + 1e-12) - np.log(q + 1e-12))
        term2 = (1.0 - p) * (np.log(1.0 - p + 1e-12) - np.log(1.0 - q + 1e-12))
        return np.sum(term1 + term2)

    def plot_distribution(self, ax=None):
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(1, 1)
        ax.bar(range(len(self.p)), self.p)
        ax.set_title("Bernoulli")
        return ax


class Categorical:
    def __init__(self, probs: np.ndarray):
        self.probs = np.asarray(probs, dtype=np.float64)
        self._log_probs = np.log(self.probs + 1e-12)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.int64)
        if x.ndim == 0:
            x = x[np.newaxis]
        return self._log_probs[x]

    def sample(self, n: int) -> np.ndarray:
        return np.random.choice(len(self.probs), size=n, p=self.probs)

    def kl_divergence(self, other: "Categorical") -> float:
        p, q = self.probs, other.probs
        return np.sum(p * (np.log(p + 1e-12) - np.log(q + 1e-12)))

    def plot_distribution(self, ax=None):
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(1, 1)
        ax.bar(range(len(self.probs)), self.probs)
        ax.set_title("Categorical")
        return ax


class GaussianMixture:
    def __init__(self, means: np.ndarray, covs: np.ndarray, weights: np.ndarray):
        self.K = len(weights)
        self.means = [np.asarray(m, dtype=np.float64) for m in means]
        self.covs = [np.asarray(c, dtype=np.float64) for c in covs]
        self.weights = np.asarray(weights, dtype=np.float64)
        self.components = [Gaussian(m, c) for m, c in zip(self.means, self.covs)]
        self._log_weights = np.log(self.weights + 1e-12)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[np.newaxis, :]
        log_probs = np.zeros((x.shape[0], self.K))
        for k in range(self.K):
            log_probs[:, k] = self.components[k].log_prob(x) + self._log_weights[k]
        return logsumexp(log_probs, axis=1)

    def sample(self, n: int) -> np.ndarray:
        comp_idx = np.random.choice(self.K, size=n, p=self.weights)
        samples = []
        for i in range(n):
            samples.append(self.components[comp_idx[i]].sample(1)[0])
        return np.array(samples)

    def kl_divergence(self, other: "GaussianMixture") -> float:
        raise NotImplementedError("KL for GMM has no closed form; use Monte Carlo.")

    def plot_distribution(self, ax=None):
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(1, 1)
        samples = self.sample(2000)
        ax.hist2d(samples[:, 0], samples[:, 1], bins=50, density=True, cmap="Blues")
        ax.set_title("Gaussian Mixture")
        return ax
