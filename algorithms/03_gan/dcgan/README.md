# DCGAN (Deep Convolutional GAN)

## 1. Introduction
DCGAN adapts the GAN framework to convolutional architectures for image generation, introducing design guidelines that stabilise training.

## 2. Concept
Replace MLP layers with strided convolutions (discriminator) and transposed convolutions (generator), accompanied by batch normalisation and specific activation choices.

## 3. Architecture
- **Generator**: Dense → reshape → ConvTranspose2D → BN → ReLU → ConvTranspose2D → BN → ReLU → ConvTranspose2D → Tanh
- **Discriminator**: Conv2D → BN → LeakyReLU → Conv2D → BN → LeakyReLU → Dense → Sigmoid

## 4. Maths / Loss
Same minimax objective as vanilla GAN, but with architectural inductive biases.

## 5. Implementation Details
- No fully connected hidden layers after the initial projection
- BatchNorm applied after every conv layer except generator output and discriminator input
- ReLU in generator, LeakyReLU (α=0.2) in discriminator

## 6. Training
- Same alternating update as vanilla GAN
- Use smaller learning rate (e.g., 0.0002) and Adam optimiser

## 7. Hyperparameters
- `stride=2` for down/up-sampling (no pooling)
- Filter sizes: 32→64→128, kernel size 3×3 or 4×4

## 8. Results
DCGAN generates structured 8×8 image patterns (circles, blobs) after training.

## 9. Limitations
- Still suffers from mode collapse and training instability
- Requires careful hyperparameter tuning

## 10. Applications
Unsupervised representation learning, image generation, text-to-image synthesis.

## 11. References
- Radford et al., "Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks" (ICLR 2016)

## 12. Future Work
Conditional DCGAN, Wasserstein GAN, StyleGAN.
