# GenAI-From-Scratch — Generative AI Models Implemented From Scratch in Python

A compact collection of generative AI architectures implemented from scratch in Python for learning and experimentation.

## Algorithm Index

| # | Algorithm | Status |
|---|-----------|--------|
| 1 | Variational Autoencoder (VAE) | ✅ |
| 2 | Vector Quantized VAE (VQ-VAE) | ✅ |
| 3 | Generative Adversarial Network (GAN) | ✅ |
| 4 | Deep Convolutional GAN (DCGAN) | ✅ |
| 5 | Wasserstein GAN (WGAN) | ✅ |
| 6 | Conditional GAN (cGAN) | ✅ |
| 7 | Denoising Diffusion Probabilistic Models (DDPM) | ✅ |
| 8 | Denoising Diffusion Implicit Models (DDIM) | ✅ |
| 9 | Score-based Generative Models (SGM) | ✅ |
| 10 | Flow Matching | ✅ |
| 11 | Autoregressive Models (GPT-style) | ✅ |
| 12 | Normalizing Flows (RealNVP) | ✅ |
| 13 | GAN with Gradient Penalty (WGAN-GP) | ✅ |
| 14 | Denoising Score Matching | ✅ |
| 15 | Consistency Models | ✅ |
| 16 | Rectified Flow | ✅ |
| 17 | Adversarial Autoencoder (AAE) | ✅ |
| 18 | Diffusion Transformer (DiT) | ✅ |
| 19 | Masked Generative Models (MaskGIT-style) | ✅ |
| 20 | Energy-Based Models (EBM) | ✅ |

## Repository Tree

```
GenAI-From-Scratch/
├── README.md
├── pyproject.toml
├── requirements.txt
├── LICENSE
├── CITATION.cff
├── utils/
│   ├── __init__.py
│   ├── distributions.py
│   ├── layers.py
│   ├── metrics.py
│   ├── sampling.py
│   └── data.py
├── vae/
├── vqvae/
├── gan/
├── dcgan/
├── wgan/
├── cgan/
├── ddpm/
├── ddim/
├── sgm/
├── flow_matching/
├── autoregressive/
├── realnvp/
├── wgan_gp/
├── dsm/
├── consistency/
├── rectified_flow/
├── aae/
├── dit/
├── maskgit/
└── ebm/
```

## Getting Started

```bash
pip install -r requirements.txt
```

Each algorithm directory contains a standalone implementation. Run any model with:

```bash
python -m vae.train            # Train VAE
python -m gan.train            # Train GAN
python -m ddpm.train           # Train DDPM
```

## Rules

1. **NumPy only** — no PyTorch or TensorFlow dependencies for model internals.
2. **Type hints** — all public functions and classes include full type annotations.
3. **NumPy-style docstrings** — every module, class, and function documents parameters, returns, and usage.
4. **Backprop by hand** — all gradients are computed manually via `backward()` methods.
5. **Minimal dependencies** — only `numpy` for computation and `matplotlib` for visualization.
6. **Reproducibility** — each implementation seeds the RNG and logs hyperparameters.
7. **Tests** — each algorithm includes a `train.py` that validates training loops.
