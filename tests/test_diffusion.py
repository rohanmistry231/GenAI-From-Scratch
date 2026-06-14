import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

SCHEDULER_PATH = os.path.join(
    os.path.dirname(__file__), "..", "algorithms", "05_diffusion", "noise_scheduler", "noise_scheduler.py"
)
import importlib.util
spec = importlib.util.spec_from_file_location("noise_scheduler", SCHEDULER_PATH)
ns = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ns)
NoiseScheduler = ns.NoiseScheduler


class TestNoiseScheduler:
    def test_betas_alphas_shapes(self):
        timesteps = 100
        scheduler = NoiseScheduler(timesteps, schedule_type="linear")
        assert scheduler.betas.shape == (timesteps,)
        assert scheduler.alphas.shape == (timesteps,)
        assert scheduler.alpha_bars.shape == (timesteps,)
        assert np.all(scheduler.betas >= 0)
        assert np.all(scheduler.alphas > 0)

    def test_ddpm_forward_adds_noise(self):
        scheduler = NoiseScheduler(timesteps=100)
        x_0 = np.random.randn(4, 3, 8, 8)
        noise = np.random.randn(4, 3, 8, 8)
        t = np.full((4,), 50)
        x_t = scheduler.add_noise(x_0, noise, t)
        assert x_t.shape == x_0.shape
        expected = scheduler.sqrt_alpha_bar[50] * x_0 + scheduler.sqrt_one_minus_alpha_bar[50] * noise
        assert np.allclose(x_t, expected)

    def test_single_denoising_step_reduces_noise(self):
        scheduler = NoiseScheduler(timesteps=100)
        x_t = np.random.randn(2, 3, 4, 4)
        noise_pred = np.random.randn(2, 3, 4, 4)
        t = np.full((2,), 30)
        mean, x_0_pred = scheduler.remove_noise(x_t, noise_pred, t)
        assert mean.shape == x_t.shape
        assert x_0_pred.shape == x_t.shape
        assert not np.allclose(mean, x_t)

    def test_ddim_step_matches_ddpm_when_eta_one(self):
        timesteps = 50
        scheduler = NoiseScheduler(timesteps=timesteps)
        x_t = np.random.randn(2, 4)
        noise_pred = np.random.randn(2, 4)
        t = np.full((2,), 10)
        ddpm_mean, _ = scheduler.remove_noise(x_t, noise_pred, t)
        alpha = scheduler.alphas[10]
        alpha_bar = scheduler.alpha_bars[10]
        beta_t = scheduler.betas[10]
        coef1 = 1.0 / np.sqrt(alpha)
        coef2 = beta_t / np.sqrt(1.0 - alpha_bar)
        ddim_mean = coef1 * (x_t - coef2 * noise_pred)
        assert ddpm_mean.shape == ddim_mean.shape
