# Classifier-Free Guidance (CFG)

## One-Line Summary
Classifier-free guidance improves conditional generation quality by interpolating between conditional and unconditional noise predictions, trading off diversity for sample fidelity.

## Intuition
During training, the model sometimes sees a real class label and sometimes a "null" label (no condition). At sampling time, the model makes two predictions: one conditioned on the desired class, and one unconditioned. By extrapolating away from the unconditional prediction toward the conditional one, the model produces samples that are more strongly aligned with the class — at the cost of reduced diversity.

## Math / LaTeX
**CFG noise prediction**:  
$$\tilde{\epsilon}_\theta(x_t, t, c) = \epsilon_\theta(x_t, t, \emptyset) + w \cdot \big(\epsilon_\theta(x_t, t, c) - \epsilon_\theta(x_t, t, \emptyset)\big)$$

where $w$ is the guidance scale and $\emptyset$ is the null condition.

**Training**: randomly replace the condition $c$ with $\emptyset$ with probability $p_{\text{drop}}$ (typically 10%).

## Pseudocode
```
class DDPMWithCFG:
    forward(x_0, class_idx):
        noise = randn_like(x_0)
        t = random(T)
        # randomly dropout condition
        if random() < dropout_prob:
            class_idx = null_idx
        x_t = add_noise(x_0, noise, t)
        noise_pred = unet(x_t, t, class_idx)
        return MSE(noise, noise_pred)

    sample(n, guidance_scale, class_idx):
        x_T = randn(n, c, h, w)
        for t = T down to 1:
            cond = unet(x_t, t, class_idx)
            uncond = unet(x_t, t, null_idx)
            pred = uncond + guidance_scale * (cond - uncond)
            x_t = denoise_step(x_t, pred, t)
        return x_0
```

## Assumptions
- Class labels (or text embeddings) are available during training
- The unconditional model can be obtained by dropping the condition — no separate classifier needed
- The guidance scale $w \ge 1$ improves quality; $w=1$ is standard conditional; $w=0$ is unconditional

## Pros / Cons
| Pros | Cons |
|------|------|
| No separate classifier needed | Requires two forward passes per step (2x compute) |
| Simple to implement | High guidance reduces diversity |
| Works with any conditioning (class, text) | Can produce artifacts at very high scales |
| Guidance scale controls quality/diversity trade-off | |

## Complexity
- Training: same as DDPM (one forward pass)
- Sampling: O(2 * T * N) — two U-Net forward passes per step (conditional + unconditional)

## Hyperparameters
- `dropout_prob` ($p_{\text{drop}}$): probability of dropping condition during training (0.1)
- `guidance_scale` ($w$): strength of guidance (1.0–7.0 typical)
- `null_condition`: representation for unconditional (e.g., zero embedding or -1 class index)

## Implementation Notes
- The null condition embedding can be a learnable parameter (trained with the rest of the model) or a fixed zero vector
- At training time, condition dropout is applied per-sample in each batch
- CFG works best with classifier-free guidance scales in the 2–7 range; higher scales (>10) often produce artifacts
- For best results, the unconditional prediction should use the same network (with the condition input zeroed out)

## How to Run
```bash
python algorithms/05_diffusion/classifier_free_guidance/example.py
```

## Interview Q&A
**Q**: How is CFG different from classifier guidance?  
**A**: Classifier guidance requires a separate trained classifier that provides gradients to guide sampling. CFG uses the same network for both conditional and unconditional predictions, eliminating the need for an external classifier.

**Q**: What trade-off does the guidance scale control?  
**A**: Higher guidance scales produce samples that better match the condition (higher fidelity) but at the cost of reduced diversity — the distribution becomes narrower and mode-covering. Lower scales produce more diverse samples that may not match the condition as precisely.

## Further Reading
- Ho & Salimans, *Classifier-Free Diffusion Guidance* (2021)
- Dhariwal & Nichol, *Diffusion Models Beat GANs on Image Synthesis* (2021) — classifier guidance
- Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models* (2022) — CFG for text conditioning
