"""
Data utilities: synthetic 2D datasets and one-hot encoding.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def sample_2d_grid(
    n_per_cluster: int, n_clusters: int, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Sample from a 2D Gaussian mixture arranged in a grid.

    Each cluster is a 2D Gaussian with std=0.3, placed on a grid of
    equally-spaced means in [-3, 3] x [-3, 3].

    Parameters
    ----------
    n_per_cluster : int
        Number of samples per cluster.
    n_clusters : int
        Total number of clusters (must be a perfect square for even spacing).
    rng : np.random.Generator, optional

    Returns
    -------
    data : np.ndarray of shape (n_per_cluster * n_clusters, 2)
    """
    if rng is None:
        rng = np.random.default_rng()

    side = int(np.sqrt(n_clusters))
    assert side * side == n_clusters, "n_clusters must be a perfect square."

    means = np.linspace(-3.0, 3.0, side)
    xv, yv = np.meshgrid(means, means)
    means_flat = np.stack([xv.ravel(), yv.ravel()], axis=-1)

    samples = []
    for mu in means_flat:
        cluster = mu + 0.3 * rng.standard_normal(size=(n_per_cluster, 2))
        samples.append(cluster)

    return np.concatenate(samples, axis=0)


def sample_swiss_roll(n_samples: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Sample the Swiss roll dataset.

    Parameters
    ----------
    n_samples : int
    rng : np.random.Generator, optional

    Returns
    -------
    data : np.ndarray of shape (n_samples, 2)
    """
    if rng is None:
        rng = np.random.default_rng()

    t = 1.5 * np.pi * (1.0 + 2.0 * rng.uniform(size=n_samples))
    x = t * np.cos(t)
    y = t * np.sin(t)
    data = np.stack([x, y], axis=-1)
    data += 0.1 * rng.standard_normal(size=data.shape)
    return data


def sample_moons(n_samples: int, noise: float = 0.05, rng: np.random.Generator | None = None) -> np.ndarray:
    """Sample the two moons dataset.

    Parameters
    ----------
    n_samples : int
    noise : float, default=0.05
        Standard deviation of Gaussian noise added to points.
    rng : np.random.Generator, optional

    Returns
    -------
    data : np.ndarray of shape (n_samples, 2)
    """
    if rng is None:
        rng = np.random.default_rng()

    n_half = n_samples // 2
    t = np.linspace(0, np.pi, n_half)

    moon1_x = np.cos(t)
    moon1_y = np.sin(t)
    moon2_x = 1.0 - np.cos(t)
    moon2_y = np.sin(t) - 0.5

    x = np.concatenate([moon1_x, moon2_x])
    y = np.concatenate([moon1_y, moon2_y])
    data = np.stack([x, y], axis=-1)
    data += noise * rng.standard_normal(size=data.shape)

    return data


def sample_circle(n_samples: int, noise: float = 0.05, rng: np.random.Generator | None = None) -> np.ndarray:
    """Sample concentric circles dataset.

    Parameters
    ----------
    n_samples : int
    noise : float, default=0.05
    rng : np.random.Generator, optional

    Returns
    -------
    data : np.ndarray of shape (n_samples, 2)
    """
    if rng is None:
        rng = np.random.default_rng()

    n_half = n_samples // 2
    t1 = rng.uniform(0, 2 * np.pi, size=n_half)
    t2 = rng.uniform(0, 2 * np.pi, size=n_half)

    inner = np.stack([np.cos(t1), np.sin(t1)], axis=-1)
    outer = 2.0 * np.stack([np.cos(t2), np.sin(t2)], axis=-1)

    data = np.concatenate([inner, outer], axis=0)
    data += noise * rng.standard_normal(size=data.shape)
    return data


def to_one_hot(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Convert integer labels to one-hot encoding.

    Parameters
    ----------
    labels : np.ndarray of shape (n,) with integer class indices
    n_classes : int

    Returns
    -------
    one_hot : np.ndarray of shape (n, n_classes)
    """
    one_hot = np.zeros((labels.shape[0], n_classes), dtype=np.float64)
    one_hot[np.arange(labels.shape[0]), labels] = 1.0
    return one_hot
