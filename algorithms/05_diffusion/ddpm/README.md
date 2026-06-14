# Denoising Diffusion Probabilistic Models (DDPM)

## One-Line Summary
DDPMs learn to reverse a Markov chain that gradually adds Gaussian noise to data, enabling high-quality generative sampling from pure noise.

## Intuition
Imagine taking an image and slowly adding more and more noise until it becomes pure static. A DDPM learns to reverse this process: starting from random noise, it progressively removes noise step by step to generate a coherent image. The key insight is that each small denoising step is easy to learn, and chaining hundreds of these steps produces high-quality samples.

## Math / LaTeX
**Forward process** (fixed):  
$$q(x_t | x_{t-1}) = \mathcal{N}(x_t; \sqrt{1-\beta_t} \, x_{t-1}, \beta_t I)$$

**Reverse process** (learned):  
$$p_\theta(x_{t-1} | x_t) = \mathcal{N}(x_{t-1}; \mu_\theta(x_t, t), \sigma_t^2 I)$$

**Training objective** (simplified):  
$$L_{\text{simple}} = \mathbb{E}_{t, x_0, \epsilon} \left[ \|\epsilon - \epsilon_\theta(x_t, t)\|^2 \right]$$

**Sampling**:  
$$x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}} \epsilon_\theta(x_t, t) \right) + \sigma_t z$$

## Pseudocode
```
class DDPM:
    init(unet, scheduler):
        store models

    forward(x_0):
        t = random(0, T)
        noise = randn_like(x_0)
        x_t = add_noise(x_0, noise, t)
        noise_pred = unet(x_t, t)
        return MSE(noise, noise_pred)

    sample(n, img_size):
        x_T = randn(n, c, h, w)
        for t = T down to 1:
            noise_pred = unet(x_t, t)
            x_t = denoise_step(x_t, noise_pred, t)
        return x_0
```

## Assumptions
- The forward process is a fixed Markov chain with Gaussian transitions
- Each denoising step is Gaussian with small enough variance
- T must be large enough (e.g., 1000) for the Gaussian assumption to hold
- The U-Net architecture can represent the denoising function

## Pros / Cons
| Pros | Cons |
|------|------|
| State-of-the-art image quality | Slow sampling (1000 steps) |
| Stable training (no adversarial loss) | Requires many parameters |
| Mode coverage (no mode collapse) | Log-likelihood worse than autoregressive |
| Simple loss function | Sensitive to noise schedule |

## Complexity
- Training step: O(N) forward pass through U-Net
- Sampling: O(T * N) — T forward passes
- Memory: O(N) for activations

## Hyperparameters
- `timesteps` (T): number of diffusion steps (1000)
- `hidden_channels`: base channel count in U-Net
- `time_embed_dim`: dimension of sinusoidal time embedding
- `lr`: learning rate (typically 1e-4 to 2e-4)
- `batch_size`: training batch size

## Implementation Notes
- The time embedding uses sinusoidal encoding, similar to transformers, to let the network know which timestep it's at
- The U-Net has skip connections between downsampling and upsampling paths for better gradient flow
- Training predicts the noise $\epsilon$, not the image $x_0$ directly — this is more stable
- The variance $\sigma_t^2$ is typically set to $\beta_t$ (or the learned variance in improved DDPM)

## How to Run
```bash
python algorithms/05_diffusion/ddpm/example.py
```

## Interview Q&A
**Q**: Why does DDPM predict noise $\epsilon$ instead of the image $x_0$?  
**A**: Predicting noise is more stable because the target distribution stays roughly unit Gaussian across timesteps, while $x_0$ becomes increasingly noisy. The reparameterization also connects naturally to score matching.

**Q**: Why is DDPM sampling so slow?  
**A**: Each of the 1000 denoising steps requires a full U-Net forward pass. DDIM and other methods reduce this by using non-Markovian or ODE-based sampling.

## Further Reading
- Ho, Jain, & Abbeel, *Denoising Diffusion Probabilistic Models* (2020)
- Sohl-Dickstein et al., *Deep Unsupervised Learning using Nonequilibrium Thermodynamics* (2015)
- Nichol & Dhariwal, *Improved Denoising Diffusion Probabilistic Models* (2021)
