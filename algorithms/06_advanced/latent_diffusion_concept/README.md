# Latent Diffusion Model (LDM) Concept

> **Category:** 06_advanced — Latent Diffusion

---

## 1. One-Line Summary
Latent diffusion performs the diffusion process in a compressed latent space (via a VAE) rather than pixel space, dramatically reducing computational cost while preserving generation quality.

## 2. Intuition
Instead of adding and removing noise from high-resolution pixels, first compress the data into a smaller, meaningful latent representation (perceptual compression). Then run diffusion in this efficient latent space. The decoder maps the denoised latent back to a high-quality image. This is like writing a draft on a sticky note before writing the final version on a large canvas.

## 3. The Math

**Stage 1 — Perceptual Compression (VAE):**
$$\mathcal{L}_{\text{VAE}} = \underbrace{\|x - D(E(x))\|^2}_{\text{reconstruction}} + \underbrace{\beta \cdot D_{\text{KL}}(q(z|x) \parallel p(z))}_{\text{regularisation}}$$

**Stage 2 — Diffusion in Latent Space:**
$$z_t = \sqrt{\bar{\alpha}_t}\, z_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon$$
$$\mathcal{L}_{\text{diff}} = \mathbb{E}_{t, z_0, \epsilon} \left[ \| \epsilon_\theta(z_t, t) - \epsilon \|^2 \right]$$

**Generation:**
$$z_0 \leftarrow \text{DDPM reverse}(z_T), \quad x_0 = D(z_0)$$

| Symbol | Meaning |
|--------|---------|
| E | Encoder (compresses to latent) |
| D | Decoder (reconstructs from latent) |
| z | Latent representation |
| β | KL weight |

## 4. Pseudocode
```
# Stage 1: Train VAE
for each batch:
    recon, kl = vae_loss(x)
    update encoder, decoder via ∇(recon + β * kl)

# Stage 2: Train diffusion in latent space
for each batch:
    z = encoder(x)
    t ~ Uniform(1, T)
    ε ~ N(0, I)
    z_t = √ᾱ_t * z + √(1-ᾱ_t) * ε
    loss = MSE(ε_θ(z_t, t), ε)
    update ε_θ

# Generate
z_T ~ N(0, I)
z_0 = DDPM_sample(z_T)
x_0 = decoder(z_0)
```

## 5. Assumptions & When to Use
- **Data has a lower-dimensional manifold** (most real data does).
- **When to use:** High-resolution image generation, video generation, 3D shape generation.
- **When to avoid:** Low-dimensional data where compression offers no benefit; when interpretable latents are required.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| 4–16× cheaper than pixel-space diffusion | VAE training adds complexity |
| Better quality at same compute budget | Slight information loss from compression |
| Flexible latent space for conditioning | Two-stage training pipeline |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| VAE training | O(batch · input_dim · hidden²) | O(input_dim) |
| Latent diffusion training | O(batch · latent_dim · hidden²) | O(latent_dim) |
| Generation | O(T · latent_dim · hidden²) | O(latent_dim) |

where latent_dim << input_dim (e.g., 4× downsampling).

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| latent_dim | Compression factor | 1–4 for 2D data; 4–64 for images. |
| β | KL weight in VAE loss | 1e-6–1e-3. Higher = more regularised. |
| T | Diffusion steps | 50–1000. |

## 9. Implementation Notes
- The VAE and diffusion model are trained separately. First train the VAE to convergence, freeze it, then train the diffusion model in latent space.
- The downsampling factor f = input_dim / latent_dim controls the compression rate. Typical LDMs use f = 4–16 for images.
- Cross-attention conditioning (text, class labels, images) can be applied in the latent space for controlled generation.
- The VAE uses a small KL weight (β < 0.001) to avoid blurring reconstructions — unlike standard VAEs.

## 10. How to Run
```bash
python algorithms/06_advanced/latent_diffusion_concept/example.py
```
**Expected output:**
```
  Step 1: Training VAE (2D -> 1D)...
    Epoch  200 | Recon: 0.012345 | KL: 0.001234 | Total: 0.013579
    Epoch 1000 | Recon: 0.001234 | KL: 0.000567 | Total: 0.001801
  Step 2: Training diffusion in 1D latent space...
  Step 3: Generating samples...
  Saved latent_diffusion_demo.png
```

## 11. Interview Q&A

**Q1: Why is latent diffusion more efficient than pixel-space diffusion?**
> The latent space is much smaller (e.g., 64×64 instead of 512×512). The diffusion model operates on fewer dimensions, requiring less compute per step and often fewer steps overall.

**Q2: Does the VAE compression hurt quality?**
> With a well-trained VAE (perceptual loss + small KL weight), the compression is nearly lossless for perceptual quality. The decoder can reconstruct high-frequency details lost in the latent.

**Q3: How does cross-attention conditioning work in LDMs?**
> The diffusion U-Net receives conditioning embeddings (e.g., text from a CLIP encoder) via cross-attention layers inserted at each resolution level. The latent representation queries the conditioning context.

**Q4: What is the resolution gap problem?**
> LDMs can generate images at higher resolutions than trained on because the latent space is spatially smaller and the convolutional U-Net generalises to larger grids.

**Q5: How is LDM different from DALL·E 2 or Imagen?**
> DALL·E 2 and Imagen use a prior model (autoregressive or diffusion) to map text to image embeddings, then a decoder. LDM directly conditions the latent diffusion U-Net with cross-attention, which is simpler and more efficient.

## 12. Further Reading
- Rombach et al. (2022). "High-Resolution Image Synthesis with Latent Diffusion Models"
- Esser et al. (2021). "Taming Transformers for High-Resolution Image Synthesis" (VQGAN prior)
- Kingma & Welling (2013). "Auto-Encoding Variational Bayes"
- Stable Diffusion — open-source implementation of LDM
