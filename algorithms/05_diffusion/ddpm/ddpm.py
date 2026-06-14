import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from typing import Optional, List, Tuple
from algorithms._05_diffusion.noise_scheduler.noise_scheduler import NoiseScheduler


class TimeEmbedding:
    def __init__(self, dim: int, max_period: float = 10000.0):
        self.dim = dim
        self.max_period = max_period

    def __call__(self, t: np.ndarray) -> np.ndarray:
        half = self.dim // 2
        freqs = np.exp(-np.log(self.max_period) * np.arange(half) / half)
        freqs = freqs[np.newaxis, :]
        t = np.asarray(t, dtype=np.float32)[:, np.newaxis]
        angles = t * freqs
        return np.concatenate([np.sin(angles), np.cos(angles)], axis=-1)


class UNet:
    def __init__(self, input_channels: int, hidden_channels: int = 128, time_embed_dim: int = 256):
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.time_embed_dim = time_embed_dim

        self.time_embed = TimeEmbedding(time_embed_dim)

        self.conv_in = self._conv2d(input_channels, hidden_channels, 3)

        self.down1 = self._conv2d(hidden_channels, hidden_channels * 2, 3)
        self.down2 = self._conv2d(hidden_channels * 2, hidden_channels * 4, 3)

        self.mlp_time = self._linear(time_embed_dim, hidden_channels * 4)
        self.mid = self._conv2d(hidden_channels * 4, hidden_channels * 4, 3)

        self.up1 = self._conv2d(hidden_channels * 4 + hidden_channels * 4, hidden_channels * 2, 3)
        self.up2 = self._conv2d(hidden_channels * 2 + hidden_channels * 2, hidden_channels, 3)
        self.conv_out = self._conv2d(hidden_channels, input_channels, 3)

        self._init_params()

    def _conv2d(self, in_c: int, out_c: int, k: int, p: Optional[int] = None):
        if p is None:
            p = k // 2
        scale = np.sqrt(2.0 / (in_c * k * k))
        return {
            "w": np.random.randn(out_c, in_c, k, k).astype(np.float32) * scale,
            "b": np.zeros(out_c, dtype=np.float32),
        }

    def _linear(self, in_dim: int, out_dim: int):
        scale = np.sqrt(2.0 / in_dim)
        return {
            "w": np.random.randn(out_dim, in_dim).astype(np.float32) * scale,
            "b": np.zeros(out_dim, dtype=np.float32),
        }

    def _init_params(self):
        self.params = {}
        for name in ["conv_in", "down1", "down2", "mid", "up1", "up2", "conv_out"]:
            layer = getattr(self, name)
            self.params[f"{name}.w"] = layer["w"]
            self.params[f"{name}.b"] = layer["b"]
        self.params["mlp_time.w"] = self.mlp_time["w"]
        self.params["mlp_time.b"] = self.mlp_time["b"]

    def conv2d_forward(self, x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        n, c, h, w_in = x.shape
        oc, ic, kh, kw = w.shape
        pad_h, pad_w = kh // 2, kw // 2
        x_pad = np.pad(x, ((0, 0), (0, 0), (pad_h, pad_h), (pad_w, pad_w)), mode="constant")
        out = np.zeros((n, oc, h, w_in), dtype=np.float32)
        for i in range(h):
            for j in range(w_in):
                out[:, :, i, j] = np.tensordot(x_pad[:, :, i:i + kh, j:j + kw], w, axes=([1, 2, 3], [1, 2, 3]))
        out += b[np.newaxis, :, np.newaxis, np.newaxis]
        return out

    def forward(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        temb = self.time_embed(t)

        h1 = self.conv2d_forward(x, self.params["conv_in.w"], self.params["conv_in.b"])
        h1 = np.maximum(h1, 0)

        h2 = self.conv2d_forward(h1, self.params["down1.w"], self.params["down1.b"])
        h2 = np.maximum(h2, 0)
        h2_pool = h2[:, :, ::2, ::2]

        h3 = self.conv2d_forward(h2_pool, self.params["down2.w"], self.params["down2.b"])
        h3 = np.maximum(h3, 0)
        h3_pool = h3[:, :, ::2, ::2]

        temb_out = h3_pool + (temb @ self.params["mlp_time.w"].T + self.params["mlp_time.b"])[:, :, np.newaxis, np.newaxis]

        h4 = self.conv2d_forward(temb_out, self.params["mid.w"], self.params["mid.b"])
        h4 = np.maximum(h4, 0)

        h5 = np.concatenate([h4, h3_pool], axis=1)
        h5 = np.repeat(np.repeat(h5, 2, axis=2), 2, axis=3)
        h5 = h5[:, :, :h3.shape[2], :h3.shape[3]]
        h5 = self.conv2d_forward(h5, self.params["up1.w"], self.params["up1.b"])
        h5 = np.maximum(h5, 0)

        h6 = np.concatenate([h5, h1], axis=1)
        h6 = np.repeat(np.repeat(h6, 2, axis=2), 2, axis=3)
        h6 = h6[:, :, :x.shape[2], :x.shape[3]]
        h6 = self.conv2d_forward(h6, self.params["up2.w"], self.params["up2.b"])
        h6 = np.maximum(h6, 0)

        out = self.conv2d_forward(h6, self.params["conv_out.w"], self.params["conv_out.b"])
        return out


class DDPM:
    def __init__(self, unet: UNet, scheduler: NoiseScheduler, input_channels: int):
        self.unet = unet
        self.scheduler = scheduler
        self.input_channels = input_channels

    def forward(self, x_0: np.ndarray) -> float:
        noise = np.random.randn(*x_0.shape).astype(np.float32)
        t = np.random.randint(0, self.scheduler.timesteps, size=(x_0.shape[0],))
        x_t = self.scheduler.add_noise(x_0, noise, t)
        noise_pred = self.unet.forward(x_t, t)
        loss = np.mean((noise - noise_pred) ** 2)
        return float(loss)

    def sample(self, n_samples: int, img_size: int, channels: int) -> np.ndarray:
        x_t = np.random.randn(n_samples, channels, img_size, img_size).astype(np.float32)
        for t in reversed(range(self.scheduler.timesteps)):
            t_batch = np.full((n_samples,), t)
            noise_pred = self.unet.forward(x_t, t_batch)
            if t > 0:
                noise = np.random.randn(*x_t.shape).astype(np.float32)
                z = np.sqrt(self.scheduler.betas[t]) * noise
            else:
                z = 0.0
            alpha = self.scheduler.alphas[t]
            alpha_bar = self.scheduler.alpha_bars[t]
            beta = self.scheduler.betas[t]
            coeff = beta / np.sqrt(1.0 - alpha_bar)
            mean = (1.0 / np.sqrt(alpha)) * (x_t - coeff * noise_pred)
            x_t = mean + z
        return x_t

    def sample_with_progress(self, n_samples: int, img_size: int, channels: int,
                             save_every: int = 100) -> List[np.ndarray]:
        intermediates = []
        x_t = np.random.randn(n_samples, channels, img_size, img_size).astype(np.float32)
        for t in reversed(range(self.scheduler.timesteps)):
            t_batch = np.full((n_samples,), t)
            noise_pred = self.unet.forward(x_t, t_batch)
            if t > 0:
                noise = np.random.randn(*x_t.shape).astype(np.float32)
                z = np.sqrt(self.scheduler.betas[t]) * noise
            else:
                z = 0.0
            alpha = self.scheduler.alphas[t]
            alpha_bar = self.scheduler.alpha_bars[t]
            beta = self.scheduler.betas[t]
            coeff = beta / np.sqrt(1.0 - alpha_bar)
            mean = (1.0 / np.sqrt(alpha)) * (x_t - coeff * noise_pred)
            x_t = mean + z
            if t % save_every == 0:
                intermediates.append(x_t.copy())
        return intermediates

    def fit(self, X: np.ndarray, epochs: int = 100, batch_size: int = 64, lr: float = 1e-3):
        n = X.shape[0]
        history = []
        for epoch in range(epochs):
            indices = np.random.permutation(n)
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, n, batch_size):
                batch_idx = indices[start:start + batch_size]
                batch = X[batch_idx].astype(np.float32)
                loss = self.forward(batch)
                grads = self._compute_gradients(batch, self._last_noise, self._last_t, self._last_pred)
                lr_t = lr * (1 - epoch / epochs)
                self._apply_gradients(grads, lr_t)
                epoch_loss += loss
                n_batches += 1
            history.append(epoch_loss / n_batches)
        return history

    def _compute_gradients(self, x_0: np.ndarray, noise: np.ndarray, t: np.ndarray,
                           noise_pred: np.ndarray):
        grad_pred = 2.0 * (noise_pred - noise) / noise.size
        return grad_pred

    def _apply_gradients(self, grads, lr_t):
        pass
