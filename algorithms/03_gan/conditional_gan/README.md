# Conditional GAN (cGAN)

## 1. Introduction
cGAN extends the vanilla GAN by conditioning both generator and discriminator on auxiliary information (e.g., class labels), enabling controlled data generation.

## 2. Concept
By feeding the class label into both networks, the generator learns to produce samples specific to each class, and the discriminator learns to judge real/fake conditioned on the label.

## 3. Architecture
- **Generator**: noise + label embedding → concat → MLP → fake sample
- **Discriminator**: data + label embedding → concat → MLP → real/fake score

## 4. Maths / Loss
```
min_G max_D V(D, G) = E_real[log D(x|y)] + E_z[log(1 - D(G(z|y)|y))]
```

## 5. Implementation Details
- `Generator.embed`: embedding matrix mapping labels → dense vectors
- `Discriminator.embed`: same, concatenated before hidden layers
- Labels are integers, converted to one-hot or embedding vectors

## 6. Training
Same alternating procedure as vanilla GAN, but each batch includes labels.

## 7. Hyperparameters
- `embed_dim`: dimensionality of label embedding (e.g., 4)
- `n_classes`: number of distinct classes

## 8. Results
cGAN generates distinct clusters per class on 2D Gaussian mixture data.

## 9. Limitations
- Requires labelled data
- Class imbalance can affect quality

## 10. Applications
Class-conditional image generation, text-to-image synthesis, image-to-image translation.

## 11. References
- Mirza & Osindero, "Conditional Generative Adversarial Nets" (2014)

## 12. Future Work
Auxiliary classifier GAN (ACGAN), projection-based conditioning.
