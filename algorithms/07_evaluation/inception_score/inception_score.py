"""
Inception Score (IS) — From Scratch
======================================
Measures both the quality and diversity of generated images.
IS = exp( E[ KL(p(y|x) || p(y)) ] ), where:
  - p(y|x) should be confident (high peak) for each sample  →  quality
  - p(y) = avg_x p(y|x) should be uniform across classes   →  diversity

Since we don't have InceptionV3, this implementation uses synthetic
predictions to illustrate the IS formula.

Pure Python + NumPy implementation.  No ML libraries.
"""

from __future__ import annotations

import numpy as np


def inception_score(
    predictions: np.ndarray,
    num_splits: int = 10,
) -> tuple:
    """Compute Inception Score.

    IS = exp( E_{x~p_g}[ KL(p(y|x) || p(y)) ] )

    where p(y) = integral_x p(y|x) p_g(x) dx ≈ mean over batches.

    Parameters
    ----------
    predictions : np.ndarray of shape (n_samples, n_classes)
        Softmax probabilities p(y|x) for each generated sample.
    num_splits : int, default=10
        Number of splits for computing mean and std of IS.

    Returns
    -------
    is_mean : float
        Mean Inception Score across splits.
    is_std : float
        Standard deviation of Inception Score across splits.
    """
    n_samples = predictions.shape[0]
    split_size = n_samples // num_splits

    scores = []
    for i in range(num_splits):
        start = i * split_size
        end = start + split_size if i < num_splits - 1 else n_samples
        pred_split = predictions[start:end]

        # Marginal p(y) = average over samples
        p_y = np.mean(pred_split, axis=0, keepdims=True)

        # KL divergence for each sample: KL(p(y|x) || p(y))
        kl = pred_split * (np.log(pred_split + 1e-12) - np.log(p_y + 1e-12))
        kl_per_sample = np.sum(kl, axis=1)

        # Mean KL, then exp
        mean_kl = np.mean(kl_per_sample)
        scores.append(np.exp(mean_kl))

    return float(np.mean(scores)), float(np.std(scores))


def make_synthetic_predictions(
    n_samples: int = 5000,
    n_classes: int = 10,
    quality: float = 0.9,
    seed: int = 42,
) -> np.ndarray:
    """Generate synthetic classifier predictions.

    Parameters
    ----------
    n_samples : int, default=5000
        Number of generated samples.
    n_classes : int, default=10
        Number of classes.
    quality : float, default=0.9
        How confident the "classifier" is (0.0 = uniform, 1.0 = one-hot).
    seed : int, default=42

    Returns
    -------
    predictions : np.ndarray of shape (n_samples, n_classes)
        Softmax probability vectors.
    """
    rng = np.random.default_rng(seed)
    preds = rng.uniform(0.1, 1.0, size=(n_samples, n_classes))

    # Make predictions peaky (confident) — higher quality = peakier
    scale = quality * 5.0 + 0.1
    preds = preds ** scale * rng.uniform(0.5, 2.0, size=(n_samples, 1))

    # Normalise to probability simplex
    preds /= preds.sum(axis=1, keepdims=True)
    return preds
