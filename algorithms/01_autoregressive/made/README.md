# MADE — Masked Autoencoder for Density Estimation

## One-Line Summary
MADE converts an autoencoder into an autoregressive density estimator by masking the weight matrices to enforce a causal ordering.

## Intuition
An autoencoder normally learns an identity function. By masking weights such that output dimension $i$ only depends on inputs $x_{<i}$, the model becomes an autoregressive density estimator that outputs conditional distribution parameters for each dimension.

## Math / LaTeX
**Autoregressive decomposition**:  
$$p(x) = \prod_{i=1}^{d} p(x_i \mid x_{<i})$$

**MADE parameterizes each conditional**:  
$$p(x_i \mid x_{<i}) = \mathcal{N}(x_i \mid \mu_i(x_{<i}), \sigma_i^2(x_{<i}))$$

**Masking**: For layer $l$, assign each unit a degree $m^{(l)} \in [1, d]$. Connect unit $j$ to unit $i$ only if $m^{(l)}_j \geq m^{(l-1)}_i$.

## Pseudocode
```
class MADE:
    init(input_dim, hidden_dims):
        build layer dimensions: [input_dim] + hidden_dims + [input_dim]
    _create_mask():
        assign degrees to each unit
        mask[l][i,j] = 1 if deg_i(l+1) >= deg_j(l) else 0
    forward(x):
        for each masked linear + ReLU:
            h = relu(W * mask @ h)
        return params  # [mu, log_std]
    log_prob(x):
        predict mu, log_std per dimension
        return sum Normal(mu, exp(log_std)).log_prob(x)
    sample(n):
        generate autoregressively dimension by dimension
```

## Assumptions
- Natural ordering (or random ordering) of input dimensions
- Conditional distributions are Gaussian (can be mixture of Gaussians)
- Data is continuous (can be adapted for discrete)

## Pros / Cons
| Pros | Cons |
|------|------|
| Simple MLP architecture | Pre-defined ordering matters |
| Exact likelihood evaluation | Conditional distributions are simple |
| Parallel training (teacher forcing) | Sequential sampling (O(d) steps) |

## Complexity
- Training: O(d * H² * L) parallel
- Sampling: O(d * H² * L * d) sequential
- Parameters: O(H² * L)

## Hyperparameters
- `input_dim`: dimensionality of data
- `hidden_dims`: list of hidden layer sizes
- `num_masks`: number of distinct masks (resampling improves mixing)
- `natural_ordering`: whether to use natural ordering

## Implementation Notes
- Weight masking is done by elementwise multiplication with a binary mask
- The mask must ensure the autoregressive property: output i depends only on inputs 1..i-1
- Resampling masks between epochs is a form of regularization
- MADE can output mixture of Gaussians for each conditional for more expressivity

## How to Run
```bash
python algorithms/01_autoregressive/made/example.py
```

## Interview Q&A
**Q**: How does MADE differ from PixelCNN?  
**A**: MADE uses fully connected layers with masked weights for tabular data; PixelCNN uses masked convolutional layers for image data.

**Q**: Can MADE model discrete data?  
**A**: Yes — replace the Gaussian output with a Categorical distribution (e.g., softmax over discrete values).

## Further Reading
- Germain et al., *MADE: Masked Autoencoder for Density Estimation* (2015)
- Papamakarios et al., *Normalizing Flows for Probabilistic Modeling and Inference* (2019)
- Kingma et al., *Glow: Generative Flow with Invertible 1x1 Convolutions* (2018)
