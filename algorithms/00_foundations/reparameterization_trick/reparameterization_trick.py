import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Callable


class ReparameterizedSample(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, mean: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mean + std * eps


class ScoreFunctionEstimator(nn.Module):
    def __init__(self, log_prob_fn: Callable, params: nn.Parameter):
        super().__init__()
        self.log_prob_fn = log_prob_fn
        self.params = params

    def forward(self, n_samples: int) -> Tuple[torch.Tensor, torch.Tensor]:
        samples = torch.randn(n_samples, *self.params.shape) * self.params
        log_probs = self.log_prob_fn(samples, self.params)
        loss = torch.mean(log_probs.detach() * log_probs)
        return samples, loss


def reparameterize(mean: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    std = torch.exp(0.5 * log_var)
    eps = torch.randn_like(std)
    return mean + std * eps


def score_function_gradient(
    f: Callable[[torch.Tensor], torch.Tensor],
    theta: torch.Tensor,
    n_samples: int = 10,
    sigma: float = 1.0,
) -> torch.Tensor:
    dist = torch.distributions.Normal(theta, sigma)
    samples = dist.sample((n_samples,))
    log_probs = dist.log_prob(samples)
    f_vals = f(samples)
    grads = torch.autograd.grad(
        torch.mean(f_vals.detach() * log_probs.sum(dim=-1)), theta, retain_graph=True
    )[0]
    return grads


def reparameterization_gradient(
    f: Callable[[torch.Tensor], torch.Tensor],
    theta: torch.Tensor,
    sigma: float = 1.0,
) -> torch.Tensor:
    eps = torch.randn_like(theta)
    z = theta + sigma * eps
    f_val = f(z)
    grad = torch.autograd.grad(f_val, theta, retain_graph=True)[0]
    return grad
