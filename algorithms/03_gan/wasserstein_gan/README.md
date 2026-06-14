# Wasserstein GAN (WGAN)

## 1. Introduction
WGAN replaces the standard GAN loss with the Earth-Mover (Wasserstein-1) distance, providing more stable training and meaningful loss curves.

## 2. Concept
The Wasserstein distance measures the cost of transporting mass from one distribution to another. It has desirable gradient properties — it does not saturate.

## 3. Architecture
- **Critic**: maps data to a real-valued score (no sigmoid). Must be 1-Lipschitz.
- **Generator**: same as vanilla GAN.

## 4. Maths / Loss
```
Critic: max E[D(real)] - E[D(fake)]
Generator: max E[D(fake)]
```
Lipschitz constraint enforced via weight clipping.

## 5. Implementation Details
- Critic outputs a real scalar (no sigmoid)
- Weight clipping after each critic update: clamp weights to [-c, c]
- Train critic `n_critic` steps per generator step

## 6. Training
- More critic iterations per generator update (typically 5)
- Lower learning rates (e.g., 0.0001)
- No momentum-based optimiser recommended originally

## 7. Hyperparameters
- `clip_value`: weight clipping bound (e.g., 0.01)
- `n_critic`: number of critic updates per generator update

## 8. Results
WGAN shows more stable loss curves than vanilla GAN and less mode collapse on 2D data.

## 9. Limitations
- Weight clipping can lead to capacity underuse or vanishing gradients
- Gradient penalty (WGAN-GP) addresses these issues

## 10. Applications
Any application where training stability of GANs is critical.

## 11. References
- Arjovsky et al., "Wasserstein GAN" (ICML 2017)

## 12. Future Work
WGAN-GP (gradient penalty), spectral normalisation.
