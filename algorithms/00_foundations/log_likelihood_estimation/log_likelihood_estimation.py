import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from typing import Callable, Optional
from scipy.special import logsumexp


def elbo(
    log_p_x_z: np.ndarray,
    log_p_z: np.ndarray,
    log_q_z_x: np.ndarray,
) -> float:
    log_w = log_p_x_z + log_p_z - log_q_z_x
    return np.mean(logsumexp(log_w, axis=1) - np.log(log_w.shape[1]))


def elbo_single(
    log_p_x_z: np.ndarray,
    log_p_z: np.ndarray,
    log_q_z_x: np.ndarray,
) -> np.ndarray:
    return log_p_x_z + log_p_z - log_q_z_x


def importance_weighted_elbo(log_weights: np.ndarray, k: int) -> float:
    log_w = np.array(log_weights)
    if log_w.ndim == 1:
        log_w = log_w[np.newaxis, :]
    log_surrogate = logsumexp(log_w, axis=1) - np.log(k)
    return float(np.mean(log_surrogate))


def estimate_log_likelihood(
    log_p_x_z_fn: Callable[[np.ndarray], np.ndarray],
    log_p_z_fn: Callable[[np.ndarray], np.ndarray],
    log_q_z_x_fn: Callable[[np.ndarray], np.ndarray],
    sample_fn: Callable[[int], np.ndarray],
    x: np.ndarray,
    n_samples: int = 1000,
) -> Tuple[float, float]:
    z = sample_fn(n_samples)
    log_w = log_p_x_z_fn(z) + log_p_z_fn(z) - log_q_z_x_fn(z)
    log_evidence = logsumexp(log_w) - np.log(n_samples)
    log_evidence_iw = importance_weighted_elbo(log_w, n_samples)
    return float(log_evidence), float(log_evidence_iw)


def compute_iwae_bound(
    log_p_x_z_fn: Callable,
    log_p_z_fn: Callable,
    log_q_z_x_fn: Callable,
    sample_q_fn: Callable[[int], np.ndarray],
    x: np.ndarray,
    k: int,
    n_mc: int = 10,
) -> float:
    iwae_vals = []
    for _ in range(n_mc):
        z = sample_q_fn(k)
        log_w = log_p_x_z_fn(z) + log_p_z_fn(z) - log_q_z_x_fn(z)
        log_bound = logsumexp(log_w) - np.log(k)
        iwae_vals.append(log_bound)
    return float(np.mean(iwae_vals))


if __name__ == "__main__":
    print("Module loaded: log_likelihood_estimation.py")
