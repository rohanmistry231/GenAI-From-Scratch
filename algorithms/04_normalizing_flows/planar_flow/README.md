# Planar Flow

## 1. Introduction
Planar flows, introduced by Rezende & Mohamed (2015), are a family of normalising flows that warp a base density through a series of invertible transformations.

## 2. Concept
Each planar flow applies a contraction/expansion along a hyperplane: f(z) = z + u · tanh(w^T z + b). The transformation is invertible and its Jacobian determinant is computable in O(D) time.

## 3. Architecture
- `PlanarFlow(hidden_dim)` — single flow layer
- `PlanarFlowK(num_flows, hidden_dim)` — stacked composition of K flows

## 4. Maths / Loss
```
f(z) = z + u * tanh(w^T z + b)
log|det J| = log|1 + u^T ψ(z)|  where ψ(z) = tanh'(w^T z + b) · w
log p_K(z_K) = log p_0(z_0) - Σ log|det J_k|
```

## 5. Implementation Details
- Forward returns transformed z and log determinant
- Inverse uses fixed-point iteration (no analytical form)
- Constraint `u^T w ≥ -1` ensures invertibility (simplified here)

## 6. Training
Maximum likelihood: minimise negative log-likelihood of data under the flow.

## 7. Hyperparameters
- `num_flows`: depth of flow (more flows = more expressive)
- `hidden_dim`: dimensionality of the space

## 8. Results
Planar flows warp a Gaussian base into complex multimodal distributions.

## 9. Limitations
- Single planar flow has limited expressivity
- Requires many stacked flows for complex densities
- Numerical inverse is slow

## 10. Applications
Density estimation, variational inference (posterior approximation).

## 11. References
- Rezende & Mohamed, "Variational Inference with Normalizing Flows" (ICML 2015)

## 12. Future Work
Sylvester flows, radial flows, neural ODE flows.
