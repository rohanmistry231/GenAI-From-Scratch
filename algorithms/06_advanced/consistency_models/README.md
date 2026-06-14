# Consistency Models

> **Category:** 06_advanced — Consistency Models

---

## 1. One-Line Summary
Consistency models learn a function that maps any noisy sample directly to the clean data in a single step, enabling fast generation while preserving trajectory consistency.

## 2. Intuition
A consistency function f(x_t, t) predicts the clean data x₀ from any point along the diffusion ODE trajectory. The key property: if you start at x_t and follow the ODE to x_s, then f(x_t, t) = f(x_s, s) — the output is *consistent* along the entire trajectory. This allows single-step generation: x₀ = f(x_T, T).

## 3. The Math

**Consistency function definition:**
$$f(x_t, t) = x_0, \quad f(x_t, t) = f(x_s, s) \ \forall t,s \text{ on same trajectory}$$

**Self-consistency loss (direct training):**
$$\mathcal{L} = \mathbb{E}_{t, x_0, \epsilon} \left[ \| f(x_t, t) - f(x_{t-1}, t-1) \|^2 \right]$$

**Distillation loss (from teacher DDPM):**
$$x_0^{\text{teacher}} = \frac{x_t - \sqrt{1 - \bar{\alpha}_t}\, \epsilon_\theta(x_t, t)}{\sqrt{\bar{\alpha}_t}}$$
$$\mathcal{L} = \mathbb{E}_{t, x_0, \epsilon} \left[ \| f_\theta(x_t, t) - x_0^{\text{teacher}} \|^2 \right]$$

**Single-step generation:**
$$x_0 = f(x_T, T), \quad x_T \sim \mathcal{N}(0, I)$$

| Symbol | Meaning |
|--------|---------|
| f(x_t, t) | Consistency function |
| ε_θ | Teacher noise-prediction U-Net |
| ᾱ_t | Cumulative noise schedule |

## 4. Pseudocode
```
function distill(f_student, denoiser, x_0):
    t ~ Uniform(1, T)
    ε ~ N(0, I)
    x_t = √ᾱ_t * x_0 + √(1-ᾱ_t) * ε
    x_0_teacher = (x_t - √(1-ᾱ_t) * denoiser(x_t, t)) / √ᾱ_t
    loss = MSE(f_student(x_t, t), x_0_teacher)
    update f_student ← ∇ loss

function sample(f, n):
    x_T ~ N(0, I)
    return f(x_T, T)           # single step!
```

## 5. Assumptions & When to Use
- **Consistency trajectory** exists (ODE path is well-defined).
- **When to use:** Real-time generation, low-latency applications, resource-constrained deployment.
- **When to avoid:** When quality must match best multi-step diffusion; when teacher model is unavailable for distillation.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Single-step generation (orders of magnitude faster) | Slightly lower quality than multi-step diffusion |
| Trajectory-preserving property enables trade-off | Requires either distillation or careful training |
| Natural multi-step refinement possible | Less flexible than score-based models |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Training (distill, 1 step) | O(batch · hidden²) | O(weights) |
| Generation (1 step) | O(hidden²) | O(weights) |
| Multi-step refinement (N steps) | O(N · hidden²) | O(weights) |

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| T | Number of discretisation levels | 100–1000. More = smoother training targets. |
| network_width | Capacity of consistency function | 64–256 for 2D, larger for images. |
| lr | Learning rate | 1e-4–1e-2. |

## 9. Implementation Notes
- The consistency function shares the same architecture as the denoiser but outputs x₀ instead of ε.
- During distillation, the teacher model is frozen; only the consistency function is updated.
- For direct training (without teacher), the self-consistency loss uses adjacent timesteps.
- A common trick: use exponential moving average (EMA) of the consistency function as the target network.
- Single-step samples can be refined by running a few steps of the ODE from the predicted x₀.

## 10. How to Run
```bash
python algorithms/06_advanced/consistency_models/example.py
```
**Expected output:**
```
  Step 1: Training teacher denoiser...
    Epoch  100 | Denoiser loss: 0.987654
    Epoch  300 | Denoiser loss: 0.123456
  Step 2: Distilling into consistency model...
    Epoch  100 | Distill loss: 0.056789
    Epoch  300 | Distill loss: 0.012345
  Step 3: Generating samples...
  Saved consistency_demo.png
```

## 11. Interview Q&A

**Q1: How is a consistency model different from a DDPM?**
> A DDPM requires 100–1000 denoising steps to generate a sample. A consistency model can generate in 1 step by learning a direct mapping from noise to data.

**Q2: What is the self-consistency property?**
> f(x_t, t) should equal f(x_s, s) for any t, s on the same ODE trajectory. This means the function maps any point on the trajectory to the same clean endpoint x₀.

**Q3: How does distillation work?**
> A pretrained DDPM teacher generates clean targets via one-step denoising. The consistency model is trained to match these targets, learning to jump directly from any noisy input to the clean data.

**Q4: Can consistency models be trained without a teacher?**
> Yes — use the self-consistency loss ||f(x_t, t) - f(x_{t-1}, t-1)||² with stop-gradient on the target (like BYOL in self-supervised learning).

**Q5: What is the trade-off between single-step and multi-step?**
> Single step is fast but may lack fine details. Running 2–8 refinement steps can approach multi-step DDPM quality at a fraction of the cost.

## 12. Further Reading
- Song et al. (2023). "Consistency Models"
- Song & Dhariwal (2023). "Improved Techniques for Training Consistency Models"
- Song et al. (2020). "Denoising Diffusion Probabilistic Models" (teacher foundation)
- Ho et al. (2020). "Denoising Diffusion Probabilistic Models"
