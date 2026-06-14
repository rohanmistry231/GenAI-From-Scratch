# Beta-VAE

## One-Line Summary
$\beta$-VAE is a VAE variant that adds a $\beta > 1$ weight on the KL term to encourage factorized, disentangled latent representations.

## Intuition
By increasing the pressure on $q(z|x)$ to match the factorized prior $\mathcal{N}(0, I)$, each latent dimension is forced to encode independent generative factors. A higher $\beta$ trades reconstruction quality for disentanglement.

## Math / LaTeX
**$\beta$-VAE objective**:  
$$\mathcal{L}(\theta, \phi; x, z, \beta) = \mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)] - \beta \cdot D_{KL}(q_\phi(z|x) \parallel p(z))$$

**Disentanglement**: With $\beta > 1$, the latent bottleneck forces the model to learn factorized codes where each dimension captures a distinct generative factor (e.g., rotation, scale, color).

## Pseudocode
```
class BetaVAE(VAE):
    loss_fn(x, recon, mu, log_var):
        recon_loss = MSE(x, recon)
        kl_loss = -0.5 * sum(1 + log_var - mu^2 - exp(log_var))
        return recon_loss + beta * kl_loss  # beta > 1
```

## Assumptions
- Generative factors are independent
- Latent variables are conditionally independent (diagonal Gaussian)
- Higher $\beta$ pushes latent units to be more independent

## Pros / Cons
| Pros | Cons |
|------|------|
| Simple hyperparameter change ($\beta$) | High $\beta$ degrades reconstruction quality |
| Encourages disentangled representations | Disentanglement is hard to measure |
| Matches information bottleneck principle | No guarantee of meaningful factors |

## Complexity
- Same as VAE: O(H * L) per forward pass
- No additional parameters compared to VAE

## Hyperparameters
- `beta`: KL weight (typical values: 1–10)
- `latent_dim`: should match number of generative factors
- `hidden_dims`: encoder/decoder architecture

## Implementation Notes
- $\beta = 1$ recovers the standard VAE
- Start with $\beta = 1$ and gradually increase (KL annealing) to avoid posterior collapse
- Common values: $\beta = 4$ for moderate disentanglement, $\beta = 10$ for strong disentanglement
- Use the same architecture as VAE for fair comparison

## How to Run
```bash
python algorithms/02_variational/beta_vae/example.py
```

## Interview Q&A
**Q**: How does $\beta$-VAE relate to the InfoGAN?  
**A**: Both aim for disentangled representations. $\beta$-VAE uses a weighted KL term; InfoGAN maximizes mutual information between latents and observations. They are connected through the rate-distortion tradeoff.

**Q**: What metrics measure disentanglement?  
**A**: Common metrics: FactorVAE score, Mutual Information Gap (MIG), BetaVAE metric, DCI disentanglement. They measure how well latent dimensions correspond to ground-truth generative factors.

## Further Reading
- Higgins et al., *Beta-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework* (2017)
- Burgess et al., *Understanding Disentangling in Beta-VAE* (2018)
- Chen et al., *Isolating Sources of Disentanglement in VAEs* (2018)
