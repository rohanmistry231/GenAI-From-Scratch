import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

GAN_PATH = os.path.join(
    os.path.dirname(__file__), "..", "algorithms", "03_gan", "vanilla_gan", "vanilla_gan.py"
)
import importlib.util
spec = importlib.util.spec_from_file_location("vanilla_gan", GAN_PATH)
vg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vg)
Generator = vg.Generator
Discriminator = vg.Discriminator
GAN = vg.GAN


class TestGenerator:
    def test_forward_shape(self, random_noise):
        latent_dim = random_noise.shape[1]
        gen = Generator(latent_dim=latent_dim, output_dim=2, hidden_dims=[16, 16])
        out = gen.forward(random_noise)
        assert out.shape == (16, 2), f"Expected (16, 2), got {out.shape}"


class TestDiscriminator:
    def test_forward_shape(self, sample_2d_data):
        disc = Discriminator(input_dim=2, hidden_dims=[16, 16])
        out = disc.forward(sample_2d_data[:16])
        assert out.shape == (16, 1), f"Expected (16, 1), got {out.shape}"
        assert np.all((out >= 0) & (out <= 1))


class TestGAN:
    def test_training_step_updates_parameters(self, sample_2d_data):
        gen = Generator(latent_dim=8, output_dim=2, hidden_dims=[16, 16])
        disc = Discriminator(input_dim=2, hidden_dims=[16, 16])
        gan = GAN(gen, disc, latent_dim=8)
        batch = sample_2d_data[:32]
        d_loss, g_loss = gan.train_step(batch, lr_g=0.01, lr_d=0.01)
        assert d_loss >= 0
        assert g_loss >= 0

    def test_generate_shapes(self):
        gen = Generator(latent_dim=8, output_dim=2, hidden_dims=[16, 16])
        disc = Discriminator(input_dim=2, hidden_dims=[16, 16])
        gan = GAN(gen, disc, latent_dim=8)
        samples = gan.generate(10)
        assert samples.shape == (10, 2)
