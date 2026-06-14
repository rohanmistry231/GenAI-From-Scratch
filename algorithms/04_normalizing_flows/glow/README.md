# GLOW

## 1. Introduction
GLOW (Generative Flow) extends RealNVP by introducing invertible 1×1 convolutions and activation normalisation, enabling a simpler and more expressive architecture.

## 2. Concept
Each flow step consists of three sub-steps: ActNorm (normalise activations), InvConv1x1 (permute channels invertibly), and AffineCoupling (scale/transform half the dimensions).

## 3. Architecture
- `ActNorm(dim)` — learns scale and bias, initialised from first batch
- `InvConv1x1(dim)` — learnable invertible linear transformation
- `AffineCouplingLayer(dim, mask)` — same as RealNVP
- `FlowStep(dim)` — ActNorm → InvConv1x1 → AffineCoupling
- `Glow(dim, num_steps)` — stacked flow steps

## 4. Maths / Loss
```
log p(x) = log p(z) + Σ log|det(J_k)|
log|det(InvConv1x1)| = log|det(W)|
log|det(ActNorm)| = Σ log|scale_i|
```
Multi-scale architecture splits off half the dimensions at regular intervals.

## 5. Implementation Details
- ActNorm initialised with data-dependent initialisation
- InvConv1x1 uses a random orthogonal matrix
- Affine coupling uses alternating binary masks across steps

## 6. Training
Maximum likelihood with the change-of-variables formula.

## 7. Hyperparameters
- `num_steps`: number of flow steps per scale
- `hidden_dim`: hidden units in coupling networks

## 8. Results
GLOW successfully maps ring-shaped data to a Gaussian latent space and generates realistic samples.

## 9. Limitations
- Computationally intensive due to determinant computation
- Full multi-scale architecture is complex

## 10. Applications
High-quality image generation, density estimation, representation learning.

## 11. References
- Kingma & Dhariwal, "GLOW: Generative Flow with Invertible 1x1 Convolutions" (NeurIPS 2018)

## 12. Future Work
Flow++, Residual Flows, neural ODE-based continuous flows.
