# Vanilla GAN

## 1. Introduction
The Generative Adversarial Network (GAN), introduced by Ian Goodfellow et al. in 2014, consists of two neural networks — a Generator and a Discriminator — that compete in a zero-sum game.

## 2. Concept
The Generator maps random noise from a latent space to the data distribution, while the Discriminator tries to distinguish real data from generated (fake) data.

## 3. Architecture
- **Generator**: MLP mapping latent vector → data-space output
- **Discriminator**: MLP mapping data → scalar probability (real vs. fake)

## 4. Maths / Loss
The minimax objective:
```
min_G max_D V(D, G) = E_real[log D(x)] + E_z[log(1 - D(G(z)))]
```
At Nash equilibrium, the Generator recovers the true data distribution and D(x) = 0.5 everywhere.

## 5. Implementation Details
- `Generator(latent_dim, output_dim, hidden_dims)` — fully connected layers with LeakyReLU activations
- `Discriminator(input_dim, hidden_dims)` — fully connected layers with LeakyReLU, Sigmoid output
- `GAN(generator, discriminator, latent_dim)` — orchestrates the minimax game

## 6. Training
- Alternating updates: Discriminator on real + fake batches, then Generator on fake batches
- Binary cross-entropy loss for both networks
- `fit(X, epochs, batch_size, lr)` — full training loop

## 7. Hyperparameters
- `latent_dim`: dimensionality of noise vector (e.g., 8–100)
- `hidden_dims`: list of hidden layer sizes
- `lr`: learning rate for both networks

## 8. Results
After training on 2D Gaussian data, the Generator produces samples resembling the true distribution. Loss curves show the adversarial dynamics.

## 9. Limitations
- **Training instability**: mode collapse, vanishing gradients, oscillating loss
- Sensitive to hyperparameter choices

## 10. Applications
Image generation, data augmentation, anomaly detection, super-resolution.

## 11. References
- Goodfellow et al., "Generative Adversarial Nets" (NeurIPS 2014)

## 12. Future Work
WGAN, LSGAN, conditional GAN, StyleGAN — all build on this foundation.
