# Variational Autoencoder (VAE)

## One-Line Summary
VAE is a generative model that learns a latent representation by maximizing the ELBO: reconstruction + KL divergence regularization.

## Intuition
Encode data into a distribution over latent space, sample from it, and decode back. The KL term forces the latent codes to match a standard Gaussian prior, creating a structured latent space for smooth interpolation and generation.

## Math / LaTeX
**ELBO**:  
$$\log p(x) \geq \mathbb{E}_{q(z|x)}[\log p(x|z)] - D_{KL}(q(z|x) \parallel p(z))$$

**Loss**:  
$$\mathcal{L} = \underbrace{\|x - \hat{x}\|^2}_{\text{reconstruction}} + \beta \cdot D_{KL}(\mathcal{N}(\mu, \sigma^2) \parallel \mathcal{N}(0, I))$$

**KL closed form**:  
$$D_{KL} = -\frac{1}{2} \sum_{j=1}^J \left(1 + \log \sigma_j^2 - \mu_j^2 - \sigma_j^2\right)$$

## Pseudocode
```
class VAE:
    forward(x):
        mu, log_var = encoder(x)
        z = reparameterize(mu, log_var)
        recon = decoder(z)
        return recon, mu, log_var
    loss_fn(x, recon, mu, log_var):
        recon_loss = MSE(x, recon)
        kl_loss = -0.5 * sum(1 + log_var - mu^2 - exp(log_var))
        return recon_loss + beta * kl_loss
    generate(n):
        z ~ N(0, I)
        return decoder(z)
```

## Assumptions
- Data lies near a low-dimensional manifold
- Approximate posterior $q(z|x)$ is Gaussian
- Decoder likelihood $p(x|z)$ is Gaussian (MSE) or Bernoulli (BCE)

## Pros / Cons
| Pros | Cons |
|------|------|
| Smooth latent space for interpolation | Generated samples can be blurry |
| Principled variational inference | ELBO may be loose |
| Efficient sampling after training | Posterior collapse with powerful decoders |

## Complexity
- Forward pass: O(d_enc + d_dec) = O(H * L)
- Training: O(N * H * L * epochs)
- Generation: O(H_dec * L)

## Hyperparameters
- `latent_dim`: bottleneck size (e.g., 2–512)
- `hidden_dims`: encoder/decoder architecture
- `beta`: KL weight (default 1.0; >1 for disentanglement)
- `lr`, `batch_size`, `epochs`: optimization

## Implementation Notes
- Use `log_var` (not std) for numerical stability
- Reparameterization trick ensures gradient flow through sampling
- MSE loss assumes Gaussian observation noise
- Monitor KL loss to detect posterior collapse

## How to Run
```bash
python algorithms/02_variational/variational_autoencoder/example.py
```

## Interview Q&A
**Q**: Why does VAE produce blurry images?  
**A**: The Gaussian decoder with MSE loss averages over plausible modes, producing blur. Using a more expressive likelihood (e.g., pixelCNN decoder) helps.

**Q**: What is posterior collapse?  
**A**: When the decoder ignores the latent code $z$ (because it's powerful enough), the KL term forces $q(z|x) \to p(z)$, losing the latent structure. Solutions: KL annealing, free bits, or $\beta$-VAE.

## Further Reading
- Kingma & Welling, *Auto-Encoding Variational Bayes* (2013)
- Rezende et al., *Stochastic Backpropagation and Approximate Inference* (2014)
- Doersch, *Tutorial on Variational Autoencoders* (2016)
