import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import torch
import torch.nn as nn
import numpy as np
from algorithms._00_foundations.reparameterization_trick.reparameterization_trick import (
    ReparameterizedSample,
    reparameterize,
    reparameterization_gradient,
    score_function_gradient,
)


def objective(x: torch.Tensor) -> torch.Tensor:
    return (x ** 2).sum()


if __name__ == "__main__":
    print("=" * 60)
    print("Reparameterization Trick vs Score Function Gradient")
    print("=" * 60)

    theta = torch.tensor([2.0, 3.0], requires_grad=True)
    sigma = 2.0

    print(f"\nComputing gradients of E[ f(z) ] where z ~ N(theta, {sigma}^2)")
    print(f"f(z) = sum(z^2), true gradient = 2*theta = {2 * theta.detach().numpy()}")

    n_repeats = 50
    rep_grads = []
    sf_grads = []
    for _ in range(n_repeats):
        theta_rep = theta.clone().detach().requires_grad_(True)
        grad_rep = reparameterization_gradient(objective, theta_rep, sigma)
        rep_grads.append(grad_rep.detach().numpy())

        theta_sf = theta.clone().detach().requires_grad_(True)
        grad_sf = score_function_gradient(objective, theta_sf, sigma, n_samples=20)
        sf_grads.append(grad_sf.detach().numpy())

    rep_grads = np.array(rep_grads)
    sf_grads = np.array(sf_grads)
    true_grad = (2 * theta.detach().numpy())

    print(f"\nReparameterization grad (mean): {rep_grads.mean(axis=0)}")
    print(f"Score function grad (mean):    {sf_grads.mean(axis=0)}")
    print(f"True gradient:                 {true_grad}")
    print(f"\nReparameterization variance: {rep_grads.var(axis=0)}")
    print(f"Score function variance:    {sf_grads.var(axis=0)}")

    print("\n" + "=" * 60)
    print("Reparameterized Sample Module Demo")
    print("=" * 60)

    rsample = ReparameterizedSample()
    mean = torch.tensor([0.0, 0.0])
    log_var = torch.tensor([0.0, 0.0])
    z = rsample(mean, log_var)
    print(f"mean={mean}, log_var={log_var}")
    print(f"z = {z}")
    z.sum().backward()
    print("Backprop through reparameterized sample: SUCCESS")

    print("\nAll demonstrations completed.")
