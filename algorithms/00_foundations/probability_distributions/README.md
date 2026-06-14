# Probability Distributions

## One-Line Summary
Probability distributions assign probabilities to outcomes; in generative modeling they define the data likelihood and prior/latent distributions.

## Intuition
A distribution describes how probability mass is spread over possible values. The Gaussian bell curve is the most common; Bernoulli models coin flips; Categorical handles dice rolls; Mixtures combine multiple simple distributions to model complex data.

## Math / LaTeX
**Gaussian**:  
$$p(x) = \frac{1}{(2\pi)^{d/2}|\Sigma|^{1/2}} \exp\left(-\frac{1}{2}(x-\mu)^\top \Sigma^{-1} (x-\mu)\right)$$

**Bernoulli**:  
$$p(x) = p^x (1-p)^{1-x}$$

**Categorical**:  
$$p(x=k) = \pi_k, \quad \sum_k \pi_k = 1$$

**KL Divergence**:  
$$D_{KL}(p \parallel q) = \mathbb{E}_{x\sim p}\left[\log \frac{p(x)}{q(x)}\right]$$

**Gaussian Mixture**:  
$$p(x) = \sum_{k=1}^K \pi_k \, \mathcal{N}(x \mid \mu_k, \Sigma_k)$$

## Pseudocode
```
class Gaussian:
    init(mean, cov):
        store params, precompute inv_cov, log_det
    log_prob(x):
        diff = x - mean
        return -0.5 * (d*log(2π) + log_det + diff^T inv_cov diff)
    sample(n):
        return np.random.multivariate_normal(mean, cov, n)
    kl_divergence(other):
        return 0.5 * (trace(inv_cov_q @ cov_p) + (mu_q-mu_p)^T inv_cov_q (mu_q-mu_p) - d + log|Sigma_q|/|Sigma_p|)
```

## Assumptions
- Gaussian: data is real-valued, unimodal
- Bernoulli: binary data, independent dimensions
- Categorical: mutually exclusive discrete outcomes
- GMM: data is generated from K clusters each Gaussian

## Pros / Cons
| Pros | Cons |
|------|------|
| Closed-form KL for exponential families | Real data rarely follows simple distributions |
| Efficient sampling | GMM suffers from local optima (EM required) |
| Intuitive and interpretable | Curse of dimensionality in high-D |

## Complexity
- Gaussian log_prob: O(d^3) due to inversion (cached)
- Bernoulli/Categorical log_prob: O(d)
- GMM log_prob: O(K d^3)

## Hyperparameters
- `mean`, `cov` / `p` / `probs`: distribution parameters
- `K`: number of mixture components (GMM)
- `weights`: mixing proportions (GMM)

## Implementation Notes
- Precompute `inv_cov` and `log_det` for efficiency
- Add small epsilon to log inputs to avoid log(0)
- KL for GMM has no closed form — use Monte Carlo estimation
- The `scipy.special.logsumexp` prevents underflow in GMM log_prob

## How to Run
```bash
python algorithms/00_foundations/probability_distributions/example.py
```

## Interview Q&A
**Q**: Why is KL divergence asymmetric?  
**A**: $D_{KL}(p\|q) \neq D_{KL}(q\|p)$ because the expectation is taken over different distributions. Forward KL averages over p, reverse KL over q.

**Q**: What's the reparameterization trick connection?  
**A**: Sampling $z \sim \mathcal{N}(\mu, \sigma^2)$ is non-differentiable. Reparameterization writes $z = \mu + \sigma \epsilon$ with $\epsilon \sim \mathcal{N}(0,1)$, making it differentiable w.r.t. $\mu, \sigma$.

## Further Reading
- Bishop, *Pattern Recognition and Machine Learning* (Ch. 1–2)
- Murphy, *Probabilistic Machine Learning*
- Kingma & Welling, *Auto-Encoding Variational Bayes* (2013)
