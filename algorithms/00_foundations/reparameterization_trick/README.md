# Reparameterization Trick

## One-Line Summary
The reparameterization trick expresses a random variable as a deterministic function of parameters and noise, enabling gradient flow through sampling operations.

## Intuition
Sampling from $z \sim \mathcal{N}(\mu, \sigma^2)$ is a stochastic operation — you can't backprop through it. By rewriting $z = \mu + \sigma \cdot \epsilon$ with $\epsilon \sim \mathcal{N}(0,1)$, the randomness comes from $\epsilon$ (an input) while $\mu, \sigma$ are deterministic, allowing gradients to flow.

## Math / LaTeX
**Reparameterization**:  
$$z = \mu + \sigma \odot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$

**Gradient of expectation**:  
$$\nabla_\theta \mathbb{E}_{p_\theta(z)}[f(z)] = \mathbb{E}_{p(\epsilon)}[\nabla_\theta f(g_\theta(\epsilon))]$$

**Score function estimator (REINFORCE)**:  
$$\nabla_\theta \mathbb{E}_{p_\theta(z)}[f(z)] = \mathbb{E}_{p_\theta(z)}[f(z) \nabla_\theta \log p_\theta(z)]$$

## Pseudocode
```
def reparameterize(mean, log_var):
    std = exp(0.5 * log_var)
    eps = randn_like(std)
    return mean + std * eps   # differentiable!
```

## Assumptions
- The distribution can be expressed as a differentiable transformation of a base noise distribution
- Works for location-scale families (Gaussian, etc.)
- Not all distributions are reparameterizable (e.g., discrete)

## Pros / Cons
| Pros | Cons |
|------|------|
| Low-variance gradients | Only works for continuous distributions |
| Simple to implement | Requires reparameterizable distributions |
| Unbiased gradient estimates | Gumbel-Softmax needed for discrete |

## Complexity
- Reparameterization: O(d) — same as direct sampling
- Score function: O(d) per sample, but much higher variance

## Hyperparameters
- `mean`, `log_var`: parameters of the Gaussian
- `epsilon ~ N(0, I)`: noise source (no learnable params)

## Implementation Notes
- Use `torch.randn_like` for $\epsilon$ so shape is inferred
- `log_var` instead of `std` ensures positivity via `exp(0.5 * log_var)`
- The score function estimator is unbiased but high-variance; control variates help

## How to Run
```bash
python algorithms/00_foundations/reparameterization_trick/example.py
```

## Interview Q&A
**Q**: Why can't we backprop through a direct sample?  
**A**: The sampling operation is stochastic with no well-defined gradient. Reparameterization moves the stochasticity to an input noise variable, making the parameters differentiable.

**Q**: When would you use REINFORCE over reparameterization?  
**A**: For discrete latent variables (e.g., VQ-VAE, text models) where reparameterization is not directly applicable, or when the distribution isn't location-scale.

## Further Reading
- Kingma & Welling, *Auto-Encoding Variational Bayes* (2013)
- Schulman et al., *Gradient Estimation Using Stochastic Computation Graphs* (2015)
- Jang et al., *Categorical Reparameterization with Gumbel-Softmax* (2016)
