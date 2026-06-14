# RealNVP

## 1. Introduction
RealNVP (Real-valued Non-Volume Preserving) flows, introduced by Dinh et al. (2016), use affine coupling layers to construct bijective transformations with tractable Jacobians.

## 2. Concept
The input is split into two halves. One half is kept unchanged; the other undergoes an affine transformation whose scale and shift are functions of the unchanged half.

## 3. Architecture
- `AffineCouplingLayer(dim, mask)` — split by binary mask, apply scale+shift
- `RealNVP(dim, num_layers, hidden_dim)` — stack with alternating masks

## 4. Maths / Loss
```
Forward:  (x1, x2) → (x1, x2 * exp(s(x1)) + t(x1))
log|det J| = Σ s(x1)_i
```
The Jacobian is triangular, so the determinant is simply the product of the scaling factors.

## 5. Implementation Details
- Alternating binary masks ensure all dimensions are transformed across layers
- Scale network and translation network are small MLPs with tanh activation
- Forward returns `(z, log_det)`, inverse reverses the affine transform

## 6. Training
Maximum likelihood: minimise negative log-likelihood. `log p(x) = log p(z) + log|det J|`.

## 7. Hyperparameters
- `num_layers`: depth of coupling layers
- `hidden_dim`: hidden units in scale/translation networks

## 8. Results
RealNVP warps a simple isotropic Gaussian into the target distribution, with exact density estimation.

## 9. Limitations
- Affine coupling is a restricted family of transformations
- Requires careful design of the mask pattern

## 10. Applications
Density estimation, image generation, variational inference.

## 11. References
- Dinh et al., "Density Estimation using Real NVP" (ICLR 2017)

## 12. Future Work
GLOW (1×1 convolutions), Flow++, Neural Spline Flows.
