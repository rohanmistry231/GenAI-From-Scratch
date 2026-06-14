"""
Example — Fréchet Inception Distance
======================================
Generate "real" and "fake" 2D feature sets, compute FID, and show how
FID decreases as the fake distribution approaches the real one.

Usage:
    python algorithms/07_evaluation/fid_score/example.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from fid_score import compute_statistics, fid_score, random_feature_extractor


def make_datasets(n: int = 1000, seed: int = 42):
    """Create real data and fake data at varying quality levels."""
    rng = np.random.default_rng(seed)
    real = rng.multivariate_normal(
        mean=[0.0, 0.0],
        cov=[[1.0, 0.5], [0.5, 2.0]],
        size=n,
    )
    # Fake 1: far away (different mean)
    fake_bad = rng.multivariate_normal(
        mean=[3.0, 3.0],
        cov=[[1.5, 0.2], [0.2, 2.5]],
        size=n,
    )
    # Fake 2: closer mean, similar cov
    fake_medium = rng.multivariate_normal(
        mean=[0.5, 0.5],
        cov=[[1.2, 0.4], [0.4, 1.8]],
        size=n,
    )
    # Fake 3: very close (nearly identical)
    fake_good = rng.multivariate_normal(
        mean=[0.05, 0.05],
        cov=[[1.05, 0.48], [0.48, 1.95]],
        size=n,
    )
    return real, fake_bad, fake_medium, fake_good


def main():
    print("=" * 55)
    print("  Fréchet Inception Distance — From Scratch")
    print("=" * 55)

    real, fake_bad, fake_medium, fake_good = make_datasets(2000)
    extractor = random_feature_extractor(n_features=128)

    real_feats = extractor(real)
    real_mean, real_cov = compute_statistics(real_feats)

    datasets = [
        ("Bad   (μ=[3,3])", fake_bad),
        ("Medium(μ=[0.5,0.5])", fake_medium),
        ("Good  (μ≈real)", fake_good),
    ]

    print(f"\n  {'Dataset':<20} {'FID':>10}")
    print(f"  {'-'*20} {'-'*10}")
    for label, data in datasets:
        fake_feats = extractor(data)
        fake_mean, fake_cov = compute_statistics(fake_feats)
        fid = fid_score(real_mean, real_cov, fake_mean, fake_cov)
        print(f"  {label:<20} {fid:>10.4f}")

    # Show that adding more data improves FID estimate stability
    print("\n  Effect of sample size on FID estimate:")
    for n in [100, 500, 2000]:
        r_small, *_ = make_datasets(n)
        f_small = fake_bad[:n]
        rf = extractor(r_small)
        ff = extractor(f_small)
        rm, rc = compute_statistics(rf)
        fm, fc = compute_statistics(ff)
        fid = fid_score(rm, rc, fm, fc)
        print(f"    n={n:5d} -> FID = {fid:.4f}")


if __name__ == "__main__":
    main()
