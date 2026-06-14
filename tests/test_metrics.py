import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from utils.metrics import calculate_fid, calculate_inception_score, calculate_precision_recall


class TestFID:
    def test_fid_non_negative(self):
        rng = np.random.default_rng(42)
        real = rng.standard_normal((100, 64))
        fake = rng.standard_normal((100, 64))
        fid = calculate_fid(real, fake)
        assert fid >= 0, f"FID should be non-negative, got {fid}"
        assert isinstance(fid, float)

    def test_fid_identical_zero(self):
        real = np.random.randn(50, 10)
        fid = calculate_fid(real, real)
        assert np.allclose(fid, 0.0, atol=1e-8), f"FID of identical sets should be ~0, got {fid}"


class TestInceptionScore:
    def test_is_computation(self):
        rng = np.random.default_rng(42)
        n_classes = 10
        n_samples = 200
        preds = np.zeros((n_samples, n_classes))
        preds[np.arange(n_samples), rng.integers(0, n_classes, size=n_samples)] = 0.9
        preds += 0.01 * rng.standard_normal(preds.shape)
        preds = np.exp(preds) / np.exp(preds).sum(axis=1, keepdims=True)
        mean_is, std_is = calculate_inception_score(preds, num_splits=5)
        assert mean_is >= 1.0, f"IS should be >= 1, got {mean_is}"
        assert std_is >= 0


class TestPrecisionRecall:
    def test_values_in_range(self):
        rng = np.random.default_rng(42)
        real = rng.standard_normal((100, 16))
        fake = rng.standard_normal((100, 16))
        precision, recall = calculate_precision_recall(real, fake, k=3)
        assert 0.0 <= precision <= 1.0, f"Precision should be in [0, 1], got {precision}"
        assert 0.0 <= recall <= 1.0, f"Recall should be in [0, 1], got {recall}"

    def test_perfect_match(self):
        rng = np.random.default_rng(42)
        data = rng.standard_normal((50, 8))
        precision, recall = calculate_precision_recall(data, data, k=3)
        assert precision == 1.0, f"Expected precision=1, got {precision}"
        assert recall == 1.0, f"Expected recall=1, got {recall}"
