# CycleGAN (Conceptual)

## 1. Introduction
CycleGAN enables unpaired image-to-image translation by learning a bidirectional mapping between two domains without requiring aligned pairs.

## 2. Concept
Two generators (G: X→Y, F: Y→X) and two discriminators (D_X, D_Y) are trained jointly with cycle consistency: translating an image to the other domain and back should recover the original.

## 3. Architecture
- **Generator G**: maps domain X → domain Y
- **Generator F**: maps domain Y → domain X
- **Discriminator D_X**: distinguishes real X from F(Y)
- **Discriminator D_Y**: distinguishes real Y from G(X)

## 4. Maths / Loss
```
L(G, F, D_X, D_Y) = L_GAN(G, D_Y) + L_GAN(F, D_X) + λ * L_cycle(G, F) + λ_id * L_identity(G, F)
L_cycle = E[||F(G(x)) - x||₁] + E[||G(F(y)) - y||₁]
L_identity = E[||F(x) - x||₁] + E[||G(y) - y||₁]
```

## 5. Implementation Details
- Simplified: small MLP generators/discriminators instead of deep convnets
- `CycleGAN(G, F, D_X, D_Y, input_dim, lambda_cycle, lambda_identity)`
- Cycle consistency ensures content preservation during translation

## 6. Training
- Update both discriminators and both generators each step
- Cycle loss + identity loss provide strong regularisation

## 7. Hyperparameters
- `lambda_cycle`: weight for cycle consistency (default 10)
- `lambda_identity`: weight for identity mapping (default 5)

## 8. Results
CycleGAN successfully translates between two synthetic 2D domains while preserving cycle consistency.

## 9. Limitations
- Can introduce artefacts when domains are too dissimilar
- Requires large batch sizes in practice

## 10. Applications
Style transfer, season translation, object transfiguration, photo enhancement.

## 11. References
- Zhu et al., "Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks" (ICCV 2017)

## 12. Future Work
CutMix-based unpaired translation, contrastive unpaired translation.
