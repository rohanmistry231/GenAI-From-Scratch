# Denoising Diffusion Implicit Models (DDIM)

## One-Line Summary
DDIMs generalize DDPM to a family of non-Markovian forward processes, enabling deterministic (ODE-like) sampling with significantly fewer steps while reusing DDPM-trained networks.

## Intuition
DDPM requires 1000 sequential forward passes because its reverse chain is Markovian — each step depends on the previous. DDIM breaks this dependency by designing a forward process that is still marginal-equivalent to DDPM but allows "jumping" directly from any timestep to any earlier timestep. With eta=0 the sampling becomes fully deterministic, producing a latent ODE trajectory from noise to data.

## Math / LaTeX
**Non-Markovian forward process**:  
$$q_\sigma(x_{t-1} | x_t, x_0) = \mathcal{N}\left(\sqrt{\bar{\alpha}_{t-1}} x_0 + \sqrt{1-\bar{\alpha}_{t-1} - \sigma_t^2} \frac{x_t - \sqrt{\bar{\alpha}_t} x_0}{\sqrt{1-\bar{\alpha}_t}}, \sigma_t^2 I\right)$$

**DDIM sampling step** (eta controls stochasticity):  
$$x_{t-1} = \sqrt{\bar{\alpha}_{t-1}} \underbrace{\left(\frac{x_t - \sqrt{1-\bar{\alpha}_t} \epsilon_\theta(x_t, t)}{\sqrt{\bar{\alpha}_t}}\right)}_{\text{predicted } x_0} + \underbrace{\sqrt{1-\bar{\alpha}_{t-1} - \sigma_t^2} \epsilon_\theta(x_t, t)}_{\text{direction}} + \underbrace{\sigma_t \epsilon_t}_{\text{random noise}}$$

where $\sigma_t = \eta \sqrt{\frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t}} \sqrt{1 - \frac{\bar{\alpha}_t}{\bar{\alpha}_{t-1}}}$.

When $\eta=0$: deterministic ODE-like sampling.

## Pseudocode
```
class DDIM:
    init(unet, scheduler):
        store models (same as DDPM)

    sample(n, img_size, eta=0.0, sampling_steps=50):
        step_indices = linspace(T, 0, sampling_steps)
        x_t = randn(n, c, h, w)
        for t, t_prev in zip(step_indices[:-1], step_indices[1:]):
            eps_pred = unet(x_t, t)
            x_0_pred = (x_t - sqrt(1-alpha_bar[t]) * eps_pred) / sqrt(alpha_bar[t])
            sigma = eta * sqrt(...)
            x_t = sqrt(alpha_bar[t_prev]) * x_0_pred
                 + sqrt(1 - alpha_bar[t_prev] - sigma^2) * eps_pred
                 + sigma * noise
        return x_t
```

## Assumptions
- The reverse process is non-Markovian but marginal distributions match DDPM
- The same DDPM-trained noise predictor $\epsilon_\theta$ can be reused
- Fewer sampling steps are valid because the process skips intermediate timesteps

## Pros / Cons
| Pros | Cons |
|------|------|
| 10-50x faster sampling than DDPM | Deterministic mode (eta=0) has slightly lower diversity |
| Can reuse any pre-trained DDPM | Quality degrades at very low step counts (< 10) |
| Interpolates between DDPM and ODE | Requires careful step scheduling |
| Enables latent space interpolation | |

## Complexity
- Sampling: O(S * N) where S = sampling_steps (e.g., 50 vs 1000 for DDPM)
- Training: identical to DDPM — no retraining needed

## Hyperparameters
- `eta`: stochasticity level (0 = deterministic ODE, 1 = DDPM-like)
- `sampling_steps`: number of reverse steps (10–100 typical)
- `step_indices`: how to subsample the full 1000-step schedule

## Implementation Notes
- The same U-Net trained for DDPM can be used directly — no new training required
- When `eta=1`, the DDIM sampling process is equivalent to DDPM sampling
- The predicted $x_0$ term is clipped in practice to stabilize sampling
- Subsampling time steps linearly often works well; quadratic spacing can improve low-step regimes

## How to Run
```bash
python algorithms/05_diffusion/ddim/example.py
```

## Interview Q&A
**Q**: How does DDIM achieve faster sampling than DDPM?  
**A**: DDPM's reverse process is Markovian — each step depends on $x_t$. DDIM generalizes to a non-Markovian process that maintains the same marginal distributions but allows skipping steps. This enables a "subsequence" of the full reverse chain.

**Q**: What does eta=0 mean in practice?  
**A**: eta=0 makes the process fully deterministic. Given the same initial noise, you always get the same output. This turns the generative process into an ODE from noise to data, enabling latent space interpolation and inversion.

## Further Reading
- Song, Meng, & Ermon, *Denoising Diffusion Implicit Models* (2020)
- Song et al., *Score-Based Generative Modeling through Stochastic Differential Equations* (2021)
