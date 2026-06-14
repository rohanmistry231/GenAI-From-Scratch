"""
Generative model evaluation metrics: FID, Inception Score, Precision/Recall.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
def _matrix_sqrt(A: np.ndarray) -> np.ndarray:
    """Compute matrix square root via eigendecomposition."""
    eigvals, eigvecs = np.linalg.eigh(A)
    eigvals = np.maximum(eigvals, 0.0)
    return eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T


def calculate_fid(real_features: np.ndarray, fake_features: np.ndarray) -> float:
    """Fréchet Inception Distance between real and fake feature sets.

    Parameters
    ----------
    real_features : np.ndarray of shape (n_real, dim)
    fake_features : np.ndarray of shape (n_fake, dim)

    Returns
    -------
    fid : float
        Lower is better; 0 indicates identical distributions.
    """
    mu_real = real_features.mean(axis=0)
    mu_fake = fake_features.mean(axis=0)
    sigma_real = np.cov(real_features, rowvar=False)
    sigma_fake = np.cov(fake_features, rowvar=False)

    diff = mu_real - mu_fake
    cov_sqrt = _matrix_sqrt(sigma_real @ sigma_fake)

    fid = diff @ diff + np.trace(sigma_real + sigma_fake - 2.0 * cov_sqrt)
    return float(fid)


def calculate_inception_score(predictions: np.ndarray, num_splits: int = 10) -> Tuple[float, float]:
    """Inception Score for generated image quality.

    Parameters
    ----------
    predictions : np.ndarray of shape (n_samples, n_classes)
        Softmax classifier outputs.
    num_splits : int, default=10

    Returns
    -------
    mean_iscore : float
    std_iscore : float
    """
    n = predictions.shape[0]
    split_size = n // num_splits
    scores = []
    for i in range(num_splits):
        start = i * split_size
        end = start + split_size if i < num_splits - 1 else n
        p_yx = predictions[start:end]
        p_y = p_yx.mean(axis=0, keepdims=True)
        kl = p_yx * (np.log(p_yx + 1e-12) - np.log(p_y + 1e-12))
        kl = kl.sum(axis=1).mean()
        scores.append(np.exp(kl))
    return float(np.mean(scores)), float(np.std(scores))


def calculate_precision_recall(
    real_features: np.ndarray, fake_features: np.ndarray, k: int = 3
) -> Tuple[float, float]:
    """Improved Precision and Recall for generative models [Kynkäänniemi et al. 2019].

    Parameters
    ----------
    real_features : np.ndarray of shape (n_real, dim)
    fake_features : np.ndarray of shape (n_fake, dim)
    k : int, default=3
        Number of nearest neighbors.

    Returns
    -------
    precision : float
    recall : float
    """
    def compute_radius(features: np.ndarray) -> np.ndarray:
        dists = np.linalg.norm(features[:, None, :] - features[None, :, :], axis=-1)
        dists.sort(axis=-1)
        return dists[:, k]

    real_radius = compute_radius(real_features)
    fake_radius = compute_radius(fake_features)

    dist_rf = np.linalg.norm(real_features[:, None, :] - fake_features[None, :, :], axis=-1)
    dist_fr = dist_rf.T

    n_real = real_features.shape[0]
    n_fake = fake_features.shape[0]

    recall_count = 0
    for i in range(n_real):
        if (dist_rf[i] <= real_radius[i]).any():
            recall_count += 1

    precision_count = 0
    for j in range(n_fake):
        if (dist_fr[j] <= fake_radius[j]).any():
            precision_count += 1

    precision = precision_count / n_fake if n_fake > 0 else 0.0
    recall = recall_count / n_real if n_real > 0 else 0.0
    return float(precision), float(recall)
