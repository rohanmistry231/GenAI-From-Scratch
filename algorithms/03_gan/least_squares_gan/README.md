# LSGAN (Least Squares GAN)

## 1. Introduction
LSGAN replaces the binary cross-entropy loss of vanilla GAN with a least squares loss, which penalises samples that are far from the decision boundary.

## 2. Concept
The least squares loss provides smoother gradients, mitigating the vanishing gradient problem when the discriminator is too confident.

## 3. Architecture
Same as vanilla GAN, except discriminator outputs a real-valued score (no sigmoid).

## 4. Maths / Loss
```
min_D L(D) = 0.5 * E[(D(x) - 1)²] + 0.5 * E[(D(G(z)))²]
min_G L(G) = 0.5 * E[(D(G(z)) - 1)²]
```

## 5. Implementation Details
- Discriminator output is linear (no sigmoid)
- Loss penalises squared deviations from target values (1 for real, 0 for fake)

## 6. Training
Same alternating update procedure as vanilla GAN.

## 7. Hyperparameters
Same as vanilla GAN; LSGAN is less sensitive to learning rate choices.

## 8. Results
LSGAN produces smoother loss curves and more stable training than vanilla GAN on 2D data.

## 9. Limitations
- Still vulnerable to mode collapse
- The quadratic loss can overly penalise correctly classified samples

## 10. Applications
Image generation, where training stability is desired.

## 11. References
- Mao et al., "Least Squares Generative Adversarial Networks" (ICCV 2017)

## 12. Future Work
WGAN, Relativistic GAN, Hinge loss GAN.
