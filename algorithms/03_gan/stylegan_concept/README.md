# StyleGAN (Conceptual)

## 1. Introduction
StyleGAN introduces a style-based generator architecture that separates high-level attributes (style) from stochastic details, enabling disentangled control over generated images.

## 2. Concept
Instead of feeding latent code directly, a mapping network transforms it into an intermediate latent space W, which is then injected at each synthesis block via Adaptive Instance Normalization (AdaIN).

## 3. Architecture
- **Mapping Network**: MLP: Z → W (intermediate latent space)
- **Synthesis Network**: learned constant → conv → AdaIN → conv → AdaIN → ... → image
- **AdaIN**: normalise activations channel-wise, then modulate with style from W

## 4. Maths / Loss
Standard GAN loss. The key innovation is the generator architecture, not the loss.

## 5. Implementation Details
- `MappingNetwork(latent_dim, w_dim)` — 3–8 layer MLP
- `AdaIN(channels)` — w × scale + bias after instance normalisation
- Style mixing: use different W vectors for different synthesis blocks

## 6. Training
Same as vanilla GAN. Style mixing is applied as a regularisation during training.

## 7. Hyperparameters
- `w_dim`: dimensionality of intermediate latent space
- Noise injection per layer for stochastic variation

## 8. Results
Style mixing shows that coarse layers control pose/shape and fine layers control texture/colour.

## 9. Limitations
- Computationally expensive
- Full implementation requires progressive growing, mixing regularisation

## 10. Applications
Face generation, style transfer, image editing via latent space manipulation.

## 11. References
- Karras et al., "A Style-Based Generator Architecture for Generative Adversarial Networks" (CVPR 2019)

## 12. Future Work
StyleGAN2 (remove artefacts), StyleGAN3 (translation equivariance).
