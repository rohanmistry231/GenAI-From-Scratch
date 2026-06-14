"""
Fréchet Inception Distance (FID) — From Scratch
=================================================
Computes the Wasserstein-2 distance between two multivariate Gaussian
distributions fitted to real and generated feature representations.

Since we don't have access to InceptionV3, this implementation uses
synthetic random projections as a stand-in for feature extraction,
illustrating the core FID formula.

Pure Python + NumPy implementation.  No ML libraries.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def compute_statistics(features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute mean and covariance of a feature set.

    Parameters
    ----------
    features : np.ndarray of shape (n_samples, n_features)
        Feature vectors for a set of samples.

    Returns
    -------
    mean : np.ndarray of shape (n_features,)
        Mean vector.
    cov : np.ndarray of shape (n_features, n_features)
        Covariance matrix.
    """
    mean = np.mean(features, axis=0)
    cov = np.cov(features, rowvar=False)
    return mean, cov


def _sqrtm(mat: np.ndarray) -> np.ndarray:
    """Matrix square root via eigendecomposition.

    Parameters
    ----------
    mat : np.ndarray of shape (n, n)
        Symmetric positive semi-definite matrix.

    Returns
    -------
    sqrt_mat : np.ndarray of shape (n, n)
    """
    eigvals, eigvecs = np.linalg.eigh(mat)
    eigvals = np.maximum(eigvals, 0.0)
    return eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T


def fid_score(
    real_mean: np.ndarray,
    real_cov: np.ndarray,
    fake_mean: np.ndarray,
    fake_cov: np.ndarray,
) -> float:
    """Compute the Fréchet Inception Distance.

    FID = ||mu_r - mu_f||^2 + Tr(Sigma_r + Sigma_f - 2 * (Sigma_r Sigma_f)^{1/2})

    Parameters
    ----------
    real_mean : np.ndarray of shape (n_features,)
        Mean of real feature distribution.
    real_cov : np.ndarray of shape (n_features, n_features)
        Covariance of real feature distribution.
    fake_mean : np.ndarray of shape (n_features,)
        Mean of fake feature distribution.
    fake_cov : np.ndarray of shape (n_features, n_features)
        Covariance of fake feature distribution.

    Returns
    -------
    fid : float
        Fréchet Inception Distance (lower = more similar).
    """
    mean_diff = real_mean - fake_mean
    mean_sq = mean_diff @ mean_diff

    cov_prod = real_cov @ fake_cov
    cov_sqrt = _sqrtm(cov_prod)
    trace_term = np.trace(real_cov + fake_cov - 2.0 * cov_sqrt)

    return float(mean_sq + trace_term)


def random_feature_extractor(
    n_features: int = 2048,
    seed: int = 42,
) -> callable:
    """Create a random projection feature extractor (stand-in for InceptionV3).

    Parameters
    ----------
    n_features : int, default=2048
        Number of random projections (feature dimensions).
    seed : int, default=42
        Random seed.

    Returns
    -------
    extract_fn : callable
        Function that maps (n_samples, data_dim) -> (n_samples, n_features).
    """
    rng = np.random.default_rng(seed)
    projection = rng.standard_normal(size=(n_features,))  # stored for state

    def extract(data: np.ndarray) -> np.ndarray:
        """Apply random projections to data.

        Parameters
        ----------
        data : np.ndarray of shape (n_samples, data_dim)

        Returns
        -------
        features : np.ndarray of shape (n_samples, n_features)
        """
        n_samples, data_dim = data.shape
        proj = rng.standard_normal(size=(data_dim, n_features)) * 0.1
        features = data @ proj
        features = np.abs(features)  # simple non-linearity
        features = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-8)
        return features

    return extract
