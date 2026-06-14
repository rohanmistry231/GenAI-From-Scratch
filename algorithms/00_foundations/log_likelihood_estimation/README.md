# Log-Likelihood Estimation

## One-Line Summary
Estimating log-likelihood in latent variable models requires marginalizing over latents; the ELBO and IWAE provide tractable lower bounds.

## Intuition
The true log-likelihood $\log p(x)$ requires integrating out $z$: $\log p(x) = \log \int p(x|z) p(z) dz$, which is intractable. The ELBO replaces this with a tractable bound using a variational posterior $q(z|x)$.

## Math / LaTeX
**ELBO** (Evidence Lower Bound):  
$$\log p(x) \geq \mathbb{E}_{q(z|x)}[\log p(x|z)] - D_{KL}(q(z|x) \parallel p(z))$$

**IWAE** (Importance Weighted Autoencoder):  
$$\log p(x) \geq \mathbb{E}_{z_1,\dots,z_k \sim q(z|x)} \left[ \log \frac{1}{k} \sum_{i=1}^k \frac{p(x|z_i) p(z_i)}{q(z_i|x)} \right]$$

**Relationship**: IWAE with $k=1$ reduces to the standard ELBO.

## Pseudocode
```
def elbo(log_p_x_z, log_p_z, log_q_z_x):
    log_w = log_p_x_z + log_p_z - log_q_z_x
    return mean(logsumexp(log_w, axis=1) - log(k))

def iwae_bound(log_p_x_z, log_p_z, log_q_z_x, K):
    z = sample_q(K)
    log_w = log_p_x_z(z) + log_p_z(z) - log_q_z_x(z)
    return logsumexp(log_w) - log(K)
```

## Assumptions
- Latent variable model with tractable conditional likelihoods
- Variational posterior $q(z|x)$ is a valid distribution
- Importance weights are unbiased estimates of $p(x)$

## Pros / Cons
| Pros | Cons |
|------|------|
| IWAE gives tighter bounds than ELBO | IWAE has higher variance for large k |
| ELBO is simple to optimize | ELBO is often loose for complex models |
| Unbiased estimate of log-likelihood with many samples | Needs many samples for accurate estimate |

## Complexity
- ELBO: O(k * d) where k = number of MC samples
- IWAE: O(K * d) where K = importance samples
- Importance sampling estimate: O(N * d) where N = number of weighted samples

## Hyperparameters
- `k`: number of importance samples (IWAE)
- `n_samples`: Monte Carlo samples for ELBO estimation
- `log_p_x_z`, `log_p_z`, `log_q_z_x`: the model's conditional distributions

## Implementation Notes
- Use `scipy.special.logsumexp` for numerical stability
- IWAE reweighting happens in log-space to avoid underflow
- The ELBO is a special case of IWAE with K=1
- For model evaluation, use importance sampling with many samples

## How to Run
```bash
python algorithms/00_foundations/log_likelihood_estimation/example.py
```

## Interview Q&A
**Q**: Why is IWAE a tighter bound than ELBO?  
**A**: IWAE uses multiple importance samples. Jensen's inequality applied inside the log gives a tighter bound: $\mathbb{E}[\log \frac{1}{k} \sum w_i] \geq \mathbb{E}[\log w_1] = \text{ELBO}$.

**Q**: What happens as $k \to \infty$?  
**A**: The IWAE bound converges to the true log-likelihood $\log p(x)$ as the importance sampling estimate becomes exact.

## Further Reading
- Burda et al., *Importance Weighted Autoencoders* (2015)
- Kingma & Welling, *Auto-Encoding Variational Bayes* (2013)
- Blei et al., *Variational Inference: A Review for Statisticians* (2017)
