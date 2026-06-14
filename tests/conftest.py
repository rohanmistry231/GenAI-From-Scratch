import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest


@pytest.fixture
def sample_2d_data():
    np.random.seed(42)
    return np.random.randn(200, 2)


@pytest.fixture
def sample_image_data():
    np.random.seed(42)
    return np.random.randn(50, 1, 8, 8)


@pytest.fixture
def random_noise():
    np.random.seed(42)
    batch = 16
    latent_dim = 8
    return np.random.randn(batch, latent_dim)
