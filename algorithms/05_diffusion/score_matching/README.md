# Score Matching & Score-Based Generative Models

## One-Line Summary
Score-based models learn the gradient of the log-density (score function) and generate samples by following this gradient field via Langevin dynamics across multiple noise scales.

## Intuition
Instead of learning the density $p(x)$ directly (which requires a normalizing constant), learn its gradient $\nabla_x \log p(x)$ — the "score" — which points in the direction of increasing probability. Starting from random noise, iteratively follow the score uphill with Langevin dynamics to land on a data point. Multiple noise levels are needed because the score is ill-defined in low-density regions; adding noise smooths the distribution.

## Math / LaTeX
**Score function**:  
$$s(x) = \nabla_x \log p(x)$$

**Denoising score matching objective**:  
$$\frac{1}{2} \mathbb{E}_{q_\sigma(\tilde{x}, x)} \left[ \| s_\theta(\tilde{x}) - \nabla_{\tilde{x}} \log q_\sigma(\tilde{x} | x) \|^2 \right]$$

For Gaussian perturbation $q_\sigma(\tilde{x} | x) = \mathcal{N}(\tilde{x}; x, \sigma^2 I)$:  
$$\nabla_{\tilde{x}} \log q_\sigma(\tilde{x} | x) = -\frac{\tilde{x} - x}{\sigma^2}$$

**Annealed Langevin dynamics**:  
$$x_{i+1} = x_i + \frac{\epsilon}{2} \sigma_i^2 s_\theta(x_i, \sigma_i) + \epsilon \sigma_i z_i$$

## Pseudocode
```
class ScoreMatching:
    init(score_net, sigmas):
        store network and noise levels

    forward(x):
        sigma_idx = random(n_levels)
        sigma = sigmas[sigma_idx]
        x_pert = x + sigma * noise
        score_pred = score_net(x_pert)
        target = -noise / sigma
        loss = mean(sigma^2 * (score_pred - target)^2)

    sample(n_samples, n_steps, step_size):
        x = randn(n, d) * max_sigma
        for step in range(n_steps):
            score = score_net(x)
            x += 0.5 * step_size * sigma^2 * score + step_size * sigma * noise
        return x
```

## Assumptions
- The score function exists and is Lipschitz continuous
- Langevin dynamics converges to the target distribution (requires small enough step size)
- Multiple noise levels are needed to cover low-density regions
- The perturbation kernel is Gaussian

## Pros / Cons
| Pros | Cons |
|------|------|
| No normalizing constant needed | Langevin sampling requires careful tuning |
| Flexible architecture (any network outputting gradient) | Slow mixing in high dimensions |
| Theoretically grounded (SDE/ODE framework) | Multiple noise levels increase computation |
| Direct connection to diffusion models | Score can be unbounded near data manifold |

## Complexity
- Training step: O(N) forward pass through score network
- Sampling (Langevin): O(S * N) where S = number of Langevin steps
- Score field evaluation: O(N) per grid point

## Hyperparameters
- `sigmas`: noise levels (typically log-spaced from 0.01 to 1.0)
- `hidden_dims`: architecture of the score network
- `n_steps`: number of Langevin sampling steps
- `step_size`: Langevin step size ($\epsilon$)
- `n_levels`: number of noise scales (10 typical)

## Implementation Notes
- The score matching loss is weighted by $\sigma^2$ to balance across noise levels (as in the original NCSN paper)
- The target score for Gaussian perturbation is $-\frac{x - x_0}{\sigma^2} = -\frac{\text{noise}}{\sigma}$
- Langevin dynamics requires annealed noise scheduling: start with large noise, gradually reduce
- The score network output has the same dimensionality as the input (it's a vector field)
- For plotting, use quiver plots to visualize the learned vector field

## How to Run
```bash
python algorithms/05_diffusion/score_matching/example.py
```

## Interview Q&A
**Q**: Why can't we just learn the score at a single noise level?  
**A**: In low-density regions of the data manifold, the score is nearly zero or undefined. Adding noise smoothes the distribution and provides non-zero gradients everywhere. Multiple noise levels let the model learn the score from coarse (high noise) to fine (low noise).

**Q**: How does score matching relate to diffusion models?  
**A**: DDPM training (predicting noise) is equivalent to score matching: the noise predicted by a DDPM's U-Net is proportional to the score function scaled by $\sqrt{1-\bar{\alpha}_t}$. Score-based models and diffusion models are unified under the SDE framework (Song et al., 2021).

## Further Reading
- Song & Ermon, *Generative Modeling by Estimating Gradients of the Data Distribution* (2019) — NCSN
- Song et al., *Score-Based Generative Modeling through Stochastic Differential Equations* (2021) — SDE unification
- Hyvärinen, *Estimation of Non-Normalized Statistical Models by Score Matching* (2005)
- Vincent, *A Connection Between Score Matching and Denoising Autoencoders* (2011)
