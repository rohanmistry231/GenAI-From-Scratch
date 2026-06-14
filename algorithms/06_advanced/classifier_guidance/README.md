# Classifier-Guided Diffusion

> **Category:** 06_advanced — Classifier Guidance

---

## 1. One-Line Summary
Classifier guidance uses an auxiliary classifier's gradient to steer a diffusion model's sampling process toward a desired class, trading off diversity for fidelity.

## 2. Intuition
At each denoising step, ask a classifier: "What small change to this noisy image would make class y more likely?" Then adjust the predicted noise in that direction. The result: samples that the classifier confidently assigns to the target class. The strength of this push is controlled by the *guidance scale*.

## 3. The Math

**Unconditional diffusion sampling:**
$$x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}} \epsilon_\theta(x_t, t) \right) + \sigma_t z$$

**Classifier-guidance adjustment:**
$$\tilde{\epsilon}_\theta(x_t, t) = \epsilon_\theta(x_t, t) - w \sqrt{1 - \bar{\alpha}_t} \, \nabla_{x_t} \log p_\phi(y | x_t)$$

**Equivalent score formulation:**
$$\nabla_{x_t} \log p(x_t | y) = \nabla_{x_t} \log p(x_t) + w \cdot \nabla_{x_t} \log p_\phi(y | x_t)$$

| Symbol | Meaning |
|--------|---------|
| w | Guidance scale (adversarial strength) |
| p_φ(y|x_t) | Classifier probability of class y |
| ε_θ | Unconditional noise prediction |

## 4. Pseudocode
```
function guided_sample(classifier, denoiser, y, w):
    x_T ~ N(0, I)
    for t = T-1 down to 1:
        ε = denoiser(x_t, t)
        grad = ∇_{x_t} log p_φ(y | x_t)
        ε_guided = ε - w * √(1-ᾱ_t) * grad
        x_{t-1} = 1/√α_t * (x_t - (1-α_t)/√(1-ᾱ_t) * ε_guided) + σ_t z
    return x_0
```

## 5. Assumptions & When to Use
- **Classifier can generalise to noisy inputs** at all timesteps (needs to be trained on noisy data).
- **When to use:** Conditional generation with a pretrained unconditional model; improving sample quality.
- **When to avoid:** When no classifier is available; when you want to avoid adversarial gradients (use classifier-free guidance instead).

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Works with any unconditional diffusion model | Requires training noise-robust classifier |
| Simple, intuitive control via guidance scale | Adversarial gradients can degrade diversity |
| Strong conditional quality (SOTA on ImageNet 256×256) | Guidance scale needs careful tuning |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Extra cost per sampling step | O(classifier forward + backward) | O(classifier params) |
| Total sampling (N steps) | O(N · (denoiser + classifier)) | O(model weights) |

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| guidance_scale (w) | Strength of classifier influence | 0.0 (unconditional) to 10.0 (strong). |
| T | Diffusion timesteps | 100–1000. |
| classifier_noise | Train classifier on noisy data at all noise levels | Add Gaussian noise during training. |

## 9. Implementation Notes
- The classifier must be trained on noisy data at varying noise levels (corresponding to all t = 1..T), otherwise its gradient is uninformative at early timesteps.
- The guidance gradient is multiplied by `sqrt(1 - alpha_bar(t))` to account for the noise level — this normalises the gradient magnitude.
- High guidance scales (> 5) can produce adversarial artifacts (overly saturated, weird textures). This is called *guidance poisoning*.
- Classifier-free guidance (Ho & Salimans, 2021) avoids the need for a separate classifier by training the diffusion model both conditionally and unconditionally.

## 10. How to Run
```bash
python algorithms/06_advanced/classifier_guidance/example.py
```
**Expected output:**
```
  Step 1: Training denoiser (DDPM)...
    Denoiser Epoch  100 | Loss: 0.987654
    Denoiser Epoch  500 | Loss: 0.123456
  Step 2: Training classifier...
    Classifier Epoch  100 | Loss: 0.456789
    Classifier Epoch  500 | Loss: 0.012345
  Step 3: Guided sampling...
  Saved classifier_guidance_demo.png
```

## 11. Interview Q&A

**Q1: How does classifier guidance affect the sampling distribution?**
> It steepens the score function in the direction of class y, effectively sampling from p(x) * p(y|x)^w. This is equivalent to sampling from a tempered distribution p(y|x)^w p(x).

**Q2: Why does the classifier need to be trained on noisy data?**
> During sampling, the classifier receives x_t which has noise level corresponding to timestep t. If the classifier hasn't seen noisy inputs, its gradient w.r.t. x_t will be misaligned with the true conditional score.

**Q3: What is the difference between classifier guidance and classifier-free guidance?**
> Classifier guidance uses a separate classifier. Classifier-free guidance trains a single conditional diffusion model that can also run unconditionally (by nullifying the condition). CFG doesn't need a classifier but requires conditional training data.

**Q4: Does increasing the guidance scale always improve quality?**
> Up to a point (typically w=1–3). Beyond that, the adversarial nature of the classifier gradient can degrade sample quality, producing overly saturated or unnatural images (FID may increase even as Inception Score improves).

**Q5: How does this relate to GANs?**
> Both use a classifier/discriminator to guide generation. In GANs the discriminator provides feedback during training; in classifier guidance it provides feedback during sampling from a pretrained diffusion model.

## 12. Further Reading
- Dhariwal & Nichol (2021). "Diffusion Models Beat GANs on Image Synthesis"
- Ho & Salimans (2021). "Classifier-Free Diffusion Guidance"
- Song et al. (2020). "Denoising Diffusion Probabilistic Models"
- Goodfellow et al. (2014). "Generative Adversarial Nets"
