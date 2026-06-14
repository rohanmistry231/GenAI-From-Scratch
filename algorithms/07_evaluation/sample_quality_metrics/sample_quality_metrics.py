"""
Precision, Recall, Density, Coverage — From Scratch
=====================================================
Metrics for evaluating generative model sample quality and diversity,
based on manifold estimation via k-nearest neighbours.

References:
  - Precision & Recall (Kynkäänniemi et al., 2019)
  - Density & Coverage (Naeem et al., 2020)

Pure Python + NumPy implementation.  No ML libraries.
"""

from __future__ import annotations

import numpy as np
from typing import Tuple


def _compute_manifold_thresholds(
    features: np.ndarray,
    k: int = 3,
) -> np.ndarray:
    """Compute per-sample radii for manifold estimation.

    The radius for sample i is the distance to its k-th nearest neighbour.

    Parameters
    ----------
    features : np.ndarray of shape (n_samples, n_features)
    k : int, default=3
        Number of nearest neighbours.

    Returns
    -------
    radii : np.ndarray of shape (n_samples,)
    """
    n = features.shape[0]
    dists = np.zeros((n, n))
    for i in range(n):
        diffs = features - features[i]
        dists[i] = np.linalg.norm(diffs, axis=1)
    dists.sort(axis=1)
    return dists[:, k]  # k-th neighbour distance (0-indexed, so k-th = index k)


def compute_precision_recall(
    real_features: np.ndarray,
    fake_features: np.ndarray,
    k: int = 3,
) -> Tuple[float, float]:
    """Compute improved Precision and Recall.

    Precision: fraction of fake samples that lie within the real manifold.
    Recall:    fraction of real samples whose manifold contains at least
               one fake sample.

    Parameters
    ----------
    real_features : np.ndarray of shape (n_real, n_features)
    fake_features : np.ndarray of shape (n_fake, n_features)
    k : int, default=3
        Number of nearest neighbours for manifold estimation.

    Returns
    -------
    precision : float
        Fraction of fake samples in real manifold.
    recall : float
        Fraction of real samples covered by fake manifold.
    """
    real_radii = _compute_manifold_thresholds(real_features, k)
    fake_radii = _compute_manifold_thresholds(fake_features, k)

    n_real = real_features.shape[0]
    n_fake = fake_features.shape[0]

    # Precision: fake sample is in real manifold
    in_manifold = 0
    for i in range(n_fake):
        dists = np.linalg.norm(real_features - fake_features[i], axis=1)
        if np.any(dists <= real_radii):
            in_manifold += 1

    # Recall: real sample contains at least one fake sample in its manifold
    covered = 0
    for i in range(n_real):
        dists = np.linalg.norm(fake_features - real_features[i], axis=1)
        if np.any(dists <= real_radii[i]):
            covered += 1

    return in_manifold / max(n_fake, 1), covered / max(n_real, 1)


def compute_density_coverage(
    real_features: np.ndarray,
    fake_features: np.ndarray,
    k: int = 3,
) -> Tuple[float, float]:
    """Compute Density and Coverage.

    Density:  average number of fake samples within each real sample's
              manifold (higher = better fit).
    Coverage: fraction of real samples whose manifold contains at least
              one fake sample (non-parametric version of recall).

    Parameters
    ----------
    real_features : np.ndarray of shape (n_real, n_features)
    fake_features : np.ndarray of shape (n_fake, n_features)
    k : int, default=3
        Number of nearest neighbours for manifold estimation.

    Returns
    -------
    density : float
        Average count of fake samples per real manifold ball.
    coverage : float
        Fraction of real manifolds containing at least one fake sample.
    """
    real_radii = _compute_manifold_thresholds(real_features, k)

    n_real = real_features.shape[0]
    n_fake = fake_features.shape[0]

    density_sum = 0.0
    coverage_count = 0

    for i in range(n_real):
        dists = np.linalg.norm(fake_features - real_features[i], axis=1)
        count = np.sum(dists <= real_radii[i])
        density_sum += count
        if count > 0:
            coverage_count += 1

    density = density_sum / max(n_real, 1) / (k if n_fake > k else 1)
    # Normalise density by k for interpretability
    coverage = coverage_count / max(n_real, 1)

    return density, coverage
