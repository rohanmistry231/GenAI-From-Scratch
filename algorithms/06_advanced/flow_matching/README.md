# Flow Matching / Rectified Flow

> **Category:** 06_advanced — Flow Matching

---

## 1. One-Line Summary
Flow matching learns a velocity field that pushes a simple base distribution to a target data distribution along a straight-line probability path, avoiding simulation-based training.

## 2. Intuition
Instead of simulating a diffusion process forward and backward, define a direct *interpolant* between a noise sample x₀ and a data point x₁: x_t = (1-t)x₀ + t x₁. Learn a vector field v_θ(x_t, t) that points in the direction of the data at every t. At generation time, start from noise and follow the field.

## 3. The Math

**Straight-line interpolant:**
$$x_t = (1 - t) x_0 + t x_1, \quad t \in [0,1]$$

**Target velocity (constant along the path):**
$$v(x_t, t) = \frac{d}{dt} x_t = x_1 - x_0$$

**Conditional Flow Matching (CFM) loss:**
$$\mathcal{L}_{\text{CFM}} = \mathbb{E}_{t \sim \mathcal{U}(0,1), x_0 \sim p_0, x_1 \sim p_1} \left[ \| v_\theta(x_t, t) - (x_1 - x_0) \|^2 \right]$$

**ODE sampling:**
$$\frac{dx}{dt} = v_\theta(x_t, t), \quad x_0 \sim \mathcal{N}(0, I)$$

| Symbol | Meaning |
|--------|---------|
| x₀ | Base sample (noise) |
| x₁ | Data sample |
| x_t | Interpolated point at time t |
| v_θ | Learned velocity vector field |

## 4. Pseudocode
```
function train_step(x_0, x_1):
    t ~ Uniform(0, 1)
    x_t = (1-t) * x_0 + t * x_1
    v_target = x_1 - x_0
    v_pred = net(x_t, t)
    loss = MSE(v_pred, v_target)
    update net via ∇_θ loss

function sample(n, dim, steps):
    x = randn(n, dim)
    dt = 1.0 / steps
    for step in steps:
        v = net(x, t)
        x = x + v * dt
    return x
```

## 5. Assumptions & When to Use
- **Straight probability paths** — CFM assumes the simplest linear interpolant.
- **When to use:** Fast generation (fewer steps than diffusion), continuous-time models, likelihood-free training.
- **When to avoid:** When optimal transport paths are strongly curved; when you need exact likelihoods.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Straightforward supervised regression objective | Requires ODE solver at test time |
| Fewer steps than diffusion for good samples | Velocity field may be stiff for complex data |
| Works in both directions (generation + compression) | Less explored than diffusion |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Training (per step) | O(batch · dim · hidden²) | O(dim) |
| Sampling (ODE, N steps) | O(N · dim · hidden²) | O(dim) |

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| n_steps | Number of ODE steps at sampling | 50–200. More steps = better quality. |
| hidden_dim | Width of velocity network | 64–256. Wider = more capacity. |
| learning_rate | Step size for optimizer | 1e-4–1e-2. |

## 9. Implementation Notes
- The target velocity `x_1 - x_0` is constant along the entire path — no need to compute gradients through time.
- Any ODE solver can be used at sampling time (Euler is simplest, Runge-Kutta gives higher accuracy).
- Rectified flow repeats the procedure: learn a flow, then *rectify* by re-sampling with the learned flow to straighten the path further.
- The velocity network takes both `x_t` and `t` as input (concatenated or via sinusoidal embeddings).

## 10. How to Run
```bash
python algorithms/06_advanced/flow_matching/example.py
```
**Expected output:**
```
  Epoch  100 | Loss: 1.234567
  Epoch  200 | Loss: 0.456789
  ...
  Generated 500 samples.
  Saved flow_matching_demo.png
```

## 11. Interview Q&A

**Q1: How is flow matching different from diffusion?**
> Diffusion models learn the score function (gradient of log-density) and rely on a forward noising process. Flow matching directly learns the velocity field that transports samples, without requiring a forward diffusion process or score matching.

**Q2: What does "conditional" in CFM refer to?**
> The loss conditions on a specific data point x₁. The unconditional velocity field is the expectation of the conditional field, which is what the network actually learns.

**Q3: Can flow matching be used for likelihood estimation?**
> Yes — by integrating the ODE and using the instantaneous change-of-variables formula (continuity equation), you can compute log-likelihoods.

**Q4: What is rectification in rectified flow?**
> Rectification iteratively re-samples trajectories using the learned velocity, then retrains on the straighter trajectories. This progressively straightens the flow, enabling generation in fewer steps.

## 12. Further Reading
- Lipman et al. (2022). "Flow Matching for Generative Modeling"
- Liu et al. (2022). "Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow"
- Albergo & Vanden-Eijnden (2022). "Building Normalizing Flows with Stochastic Interpolants"
- Chen et al. (2018). "Neural Ordinary Differential Equations"
