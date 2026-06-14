# Noise Scheduler

## One-Line Summary
Noise schedulers define the variance schedule that controls how noise is added during the forward diffusion process and removed during the reverse denoising process.

## Intuition
The forward diffusion process gradually destroys data by adding Gaussian noise over many timesteps. The scheduler determines how much noise to add at each step — too fast and the process becomes unstable; too slow and too many steps are needed. Different schedules (linear, cosine, scaled-linear) trade off reconstruction quality, sampling speed, and training stability.

## Math / LaTeX
**Forward diffusion**:  
$$q(x_t | x_{t-1}) = \mathcal{N}(x_t; \sqrt{1-\beta_t} \, x_{t-1}, \beta_t I)$$

**Closed form marginal**:  
$$q(x_t | x_0) = \mathcal{N}(x_t; \sqrt{\bar{\alpha}_t} \, x_0, (1-\bar{\alpha}_t) I)$$

where $\alpha_t = 1 - \beta_t$, $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$.

**Linear schedule**: $\beta_t = \beta_{\text{start}} + \frac{t}{T}(\beta_{\text{end}} - \beta_{\text{start}})$

**Cosine schedule** (improved DDPM): $\bar{\alpha}_t = \frac{f(t)}{f(0)}$, $f(t) = \cos^2\left(\frac{t/T + s}{1+s} \cdot \frac{\pi}{2}\right)$

**Scaled linear**: $\beta_t = \left(\sqrt{\beta_{\text{start}}} + \frac{t}{T}(\sqrt{\beta_{\text{end}}} - \sqrt{\beta_{\text{start}}})\right)^2$

## Pseudocode
```
class NoiseScheduler:
    init(timesteps, schedule_type):
        betas = schedule_fn(timesteps)
        alphas = 1 - betas
        alpha_bars = cumprod(alphas)
    add_noise(x_0, noise, t):
        return sqrt(alpha_bar[t]) * x_0 + sqrt(1 - alpha_bar[t]) * noise
    remove_noise(x_t, noise_pred, t):
        mean = (1/sqrt(alpha[t])) * (x_t - beta[t]/sqrt(1-alpha_bar[t]) * noise_pred)
        return mean
```

## Assumptions
- Gaussian noise is added independently per timestep
- The Markov property holds: $q(x_t|x_{t-1})$ depends only on $x_{t-1}$
- The schedule is pre-computed and fixed; it can be learned (learned variance) but usually isn't

## Pros / Cons
| Pros | Cons |
|------|------|
| Simple, pre-computed schedules | Fixed schedule may not be optimal |
| Cosine schedule prevents signal destruction | Too many timesteps required for linear |
| Scaled-linear works well for latent diffusion | Poor schedule hurts both sampling and training |

## Complexity
- Computing schedule: O(T) where T = number of timesteps
- add_noise / remove_noise: O(N) where N = number of elements
- Pre-computation of alpha_bars: O(T)

## Hyperparameters
- `timesteps` (T): number of diffusion steps (1000 typical)
- `beta_start`, `beta_end`: noise range for linear and scaled-linear schedules
- `s`: offset for cosine schedule (default 0.008)
- `schedule_type`: "linear", "cosine", or "scaled_linear"

## Implementation Notes
- Clip betas to avoid numerical instability (cosine can produce values > 0.999)
- All schedules produce betas in [0, 1] — alpha_bars should be monotonically decreasing
- The `add_noise` function uses broadcasting to handle arbitrary batch/channel/spatial dimensions
- `remove_noise` returns both the predicted x_0 and the posterior mean; the mean is used in sampling

## How to Run
```bash
python algorithms/05_diffusion/noise_scheduler/example.py
```

## Interview Q&A
**Q**: Why does the cosine schedule outperform linear for image diffusion?  
**A**: Linear schedule adds noise too quickly in early timesteps, destroying signal structure. Cosine schedule keeps signal-to-noise ratio higher for longer, letting the model learn better representations.

**Q**: What happens if beta_end is too large?  
**A**: Large betas cause instability in the reverse process — the denoising step becomes a poor approximation because the Gaussian assumption of small step size breaks down.

## Further Reading
- Ho, Jain, & Abbeel, *Denoising Diffusion Probabilistic Models* (2020) — linear schedule
- Nichol & Dhariwal, *Improved Denoising Diffusion Probabilistic Models* (2021) — cosine schedule
- Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models* (2022) — scaled-linear schedule
