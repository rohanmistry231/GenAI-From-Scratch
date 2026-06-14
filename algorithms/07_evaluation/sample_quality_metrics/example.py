"""
Example — Sample Quality Metrics (Precision, Recall, Density, Coverage)
========================================================================
Compare metrics for different quality levels of generated data,
showing how precision drops with outliers and recall drops with mode collapse.

Usage:
    python algorithms/07_evaluation/sample_quality_metrics/example.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from sample_quality_metrics import (
    compute_precision_recall,
    compute_density_coverage,
)


def make_data(n_real: int = 1000, seed: int = 42):
    """Create real data as 2D mixture of Gaussians."""
    rng = np.random.default_rng(seed)
    real = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 2]], size=n_real)
    return real


def make_fake_good(n: int, seed: int = 42) -> np.ndarray:
    """Good fake: similar distribution to real."""
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal([0.1, -0.1], [[1.1, 0.45], [0.45, 1.9]], size=n)


def make_fake_low_quality(n: int, seed: int = 42) -> np.ndarray:
    """Low quality: scattered, high variance."""
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal([2, 2], [[4, 1], [1, 4]], size=n)


def make_fake_mode_collapse(n: int, seed: int = 42) -> np.ndarray:
    """Mode collapse: only one cluster."""
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal([2, 0], [[0.2, 0], [0, 0.2]], size=n)


def make_fake_outliers(n: int, seed: int = 42) -> np.ndarray:
    """Good samples with outliers."""
    rng = np.random.default_rng(seed)
    good = rng.multivariate_normal([0.1, -0.1], [[1.1, 0.45], [0.45, 1.9]], size=n - 50)
    outliers = rng.uniform(-10, 10, size=(50, 2))
    return np.vstack([good, outliers])


def main():
    print("=" * 55)
    print("  Sample Quality Metrics — From Scratch")
    print("=" * 55)

    real = make_data(2000)

    datasets = {
        "Good": make_fake_good(2000),
        "Low Quality": make_fake_low_quality(2000),
        "Mode Collapse": make_fake_mode_collapse(2000),
        "With Outliers": make_fake_outliers(2000),
    }

    header = f"{'Dataset':<20} {'Prec':>8} {'Recall':>8} {'Density':>8} {'Coverage':>8}"
    print(f"\n  {header}")
    print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for label, fake in datasets.items():
        prec, recall = compute_precision_recall(real, fake, k=5)
        dens, cov = compute_density_coverage(real, fake, k=5)
        print(f"  {label:<20} {prec:>8.4f} {recall:>8.4f} {dens:>8.4f} {cov:>8.4f}")

    # Effect of k on metrics
    print("\n  Effect of k (nearest neighbours) on 'Good' dataset:")
    for k in [1, 3, 5, 10, 20]:
        prec, recall = compute_precision_recall(real, datasets["Good"], k=k)
        print(f"    k={k:2d} -> Precision={prec:.4f}, Recall={recall:.4f}")

    print("\n  Interpretation:")
    print("    - Precision drops with outliers (many fakes outside real manifold)")
    print("    - Recall drops with mode collapse (many real modes not covered)")
    print("    - Density measures concentration, Coverage measures coverage")
    print("    - Together, these 4 metrics give a complete picture of sample quality")


if __name__ == "__main__":
    main()
