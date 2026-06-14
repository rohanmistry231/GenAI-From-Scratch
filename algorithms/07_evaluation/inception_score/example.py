"""
Example — Inception Score
===========================
Compute Inception Score for different quality levels of synthetic predictions.
Show how IS increases with both quality (confidence) and diversity (uniform marginals).

Usage:
    python algorithms/07_evaluation/inception_score/example.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from inception_score import inception_score, make_synthetic_predictions


def main():
    print("=" * 55)
    print("  Inception Score — From Scratch")
    print("=" * 55)

    # Scenario 1: Varying quality (confidence of predictions)
    print("\n  Effect of prediction quality (confidence):")
    print(f"  {'Quality':<10} {'IS Mean':>10} {'IS Std':>8}")
    print(f"  {'-'*10} {'-'*10} {'-'*8}")
    for quality in [0.1, 0.3, 0.5, 0.7, 0.9, 0.99]:
        preds = make_synthetic_predictions(5000, 10, quality=quality, seed=42)
        is_mean, is_std = inception_score(preds, num_splits=10)
        print(f"  {quality:<10.2f} {is_mean:>10.4f} {is_std:>8.4f}")

    # Scenario 2: Mode collapse (lack of diversity)
    print("\n  Effect of mode collapse (all samples, same class):")
    rng = np.random.default_rng(42)
    uniform_preds = np.ones((5000, 10)) / 10.0
    is_mean, is_std = inception_score(uniform_preds, num_splits=10)
    print(f"  Uniform (all classes equal):    mean={is_mean:.4f}, std={is_std:.4f}")

    collapsed_preds = np.zeros((5000, 10))
    collapsed_preds[:, 0] = 1.0
    is_mean, is_std = inception_score(collapsed_preds, num_splits=10)
    print(f"  Collapsed (class 0 only):       mean={is_mean:.4f}, std={is_std:.4f}")

    collapsed_peaky = np.zeros((5000, 10))
    collapsed_peaky[:, 0] = 0.95
    collapsed_peaky[:, 1:] = 0.05 / 9.0
    is_mean, is_std = inception_score(collapsed_peaky, num_splits=10)
    print(f"  Collapsed + peaky (class 0):    mean={is_mean:.4f}, std={is_std:.4f}")

    # Scenario 3: Effect of sample size
    print("\n  Effect of sample size:")
    for n in [200, 1000, 5000, 10000]:
        preds = make_synthetic_predictions(n, 10, quality=0.8, seed=42)
        is_mean, is_std = inception_score(preds, num_splits=min(10, n // 20))
        print(f"  n={n:5d} -> IS = {is_mean:.4f} ± {is_std:.4f}")

    # Summary
    print("\n  Key insight:")
    print("    Inception Score requires BOTH high quality (confident predictions)")
    print("    AND high diversity (uniform class distribution).  Mode collapse")
    print("    is heavily penalised even if individual samples look good.")


if __name__ == "__main__":
    main()
