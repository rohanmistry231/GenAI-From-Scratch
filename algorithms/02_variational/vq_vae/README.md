# VQ-VAE (Vector Quantized Variational Autoencoder)

## One-Line Summary
VQ-VAE learns a discrete latent representation by quantizing encoder outputs to a learned codebook, enabling high-quality generation with autoregressive priors.

## Intuition
Instead of a continuous latent space, VQ-VAE maps encoder outputs to the nearest embedding in a discrete codebook. This creates a discrete latent space ideal for modeling with autoregressive priors like PixelCNN or Transformers.

## Math / LaTeX
**Quantization**:  
$$z_q = e_k \quad \text{where} \quad k = \arg\min_j \|z_e - e_j\|_2$$

**Loss**:  
$$\mathcal{L} = \underbrace{\|x - \hat{x}\|^2}_{\text{reconstruction}} + \underbrace{\|\text{sg}[z_e] - z_q\|_2^2}_{\text{codebook loss}} + \beta \underbrace{\|z_e - \text{sg}[z_q]\|_2^2}_{\text{commitment loss}}$$

where $\text{sg}[\cdot]$ is the stop-gradient operator.

## Pseudocode
```
class VectorQuantizer:
    forward(z_e):
        find nearest embedding e_k for each z_e
        z_q = e_k  (discrete)
        vq_loss = MSE(sg[z_e], z_q) + commitment * MSE(z_e, sg[z_q])
        z_q = z_e + (z_q - z_e).detach()  # straight-through estimator
        return z_q, vq_loss, indices

class VQVAE:
    forward(x):
        z_e = encoder(x)
        z_q, vq_loss, indices = quantizer(z_e)
        x_recon = decoder(z_q)
        return x_recon, vq_loss
```

## Assumptions
- Discrete latent space is appropriate for the data (images, audio, etc.)
- Codebook is large enough to represent all meaningful variations
- Straight-through estimator works for gradient flow through argmin

## Pros / Cons
| Pros | Cons |
|------|------|
| Discrete latent space (interpretable) | Codebook collapse (dead embeddings) |
| High-quality generation | Requires auxiliary loss terms |
| No posterior collapse (unlike VAE) | Slower training due to KNN search |

## Complexity
- Forward: O(encoder + decoder + N * K * D) where K = codebook size, D = embedding dim
- Codebook lookup: O(N * K * D) via brute-force or O(N * D * log K) with approximate search

## Hyperparameters
- `num_embeddings`: codebook size (e.g., 512)
- `embedding_dim`: dimension of each codebook vector
- `commitment_cost`: $\beta$ weight on commitment loss (typical: 0.25)
- Encoder/decoder architecture (convolutional)

## Implementation Notes
- Use exponential moving average (EMA) for codebook updates instead of MSE loss (more stable)
- Codebook collapse happens when most embeddings are unused; use perplexity to monitor
- Straight-through estimator copies gradients from $z_q$ to $z_e$ directly
- VQ-VAE is typically paired with a PixelCNN prior over discrete indices for generation

## How to Run
```bash
python algorithms/02_variational/vq_vae/example.py
```

## Interview Q&A
**Q**: How does VQ-VAE avoid posterior collapse?  
**A**: The discrete bottleneck and commitment loss force the encoder to use the codebook. Unlike Gaussian VAEs, the decoder cannot ignore the discrete latents.

**Q**: What is codebook collapse and how to fix it?  
**A**: Some embeddings are never selected by the encoder. Fixes: EMA updates, codebook resetting, increasing commitment cost, or using cosine similarity instead of Euclidean distance.

## Further Reading
- van den Oord et al., *Neural Discrete Representation Learning* (VQ-VAE, 2017)
- Razavi et al., *Generating Diverse High-Fidelity Images with VQ-VAE-2* (2019)
- Esser et al., *Taming Transformers for High-Resolution Image Synthesis* (VQGAN, 2021)
