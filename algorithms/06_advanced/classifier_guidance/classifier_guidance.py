"""
Classifier-Guided Diffusion (Dhariwal & Nichol, 2021) — From Scratch
=======================================================================
Uses an auxiliary classifier to guide the diffusion sampling process
toward a desired class.  At each denoising step, the predicted noise
is adjusted by the gradient of the classifier's log-probability with
respect to the noisy image.

Pure Python + NumPy implementation.  No ML libraries.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -100.0, 100.0)))


class Classifier:
    """Auxiliary classifier for guiding diffusion sampling.

    Takes a noisy sample x_t and predicts logits over n_classes.
    The gradient of log p(y|x_t) w.r.t. x_t is used to steer sampling.

    Parameters
    ----------
    input_dim : int
        Dimensionality of the data (e.g., 2 for 2D, 784 for MNIST).
    n_classes : int
        Number of classes.
    hidden_dims : List[int], default=[64, 32]
        Dimensions of hidden layers.
    """

    def __init__(
        self,
        input_dim: int,
        n_classes: int,
        hidden_dims: Optional[List[int]] = None,
    ) -> None:
        if hidden_dims is None:
            hidden_dims = [64, 32]
        self.n_classes = n_classes
        self.hidden_dims = hidden_dims

        scale = 0.1
        dims = [input_dim] + hidden_dims + [n_classes]
        self.weights: List[np.ndarray] = []
        self.biases: List[np.ndarray] = []
        for i in range(len(dims) - 1):
            self.weights.append(np.random.randn(dims[i], dims[i + 1]) * scale)
            self.biases.append(np.zeros((dims[i + 1],)))

    def forward(self, x: np.ndarray) -> List[np.ndarray]:
        """Forward pass, returning hidden activations for gradient computation.

        Parameters
        ----------
        x : np.ndarray of shape (batch, input_dim)

        Returns
        -------
        activations : list of np.ndarray
            List of pre-activation values at each layer (for grad computation).
        """
        activations = []
        h = x
        for i in range(len(self.weights) - 1):
            h = h @ self.weights[i] + self.biases[i]
            activations.append(h)
            h = np.maximum(h, 0.0)
        # Last layer (logits, no activation)
        logits = h @ self.weights[-1] + self.biases[-1]
        activations.append(logits)
        return activations

    def predict_logits(self, x: np.ndarray) -> np.ndarray:
        """Predict class logits.

        Parameters
        ----------
        x : np.ndarray of shape (batch, input_dim)

        Returns
        -------
        logits : np.ndarray of shape (batch, n_classes)
        """
        return self.forward(x)[-1]

    def predict_probs(self, x: np.ndarray) -> np.ndarray:
        """Predict class probabilities via softmax.

        Parameters
        ----------
        x : np.ndarray of shape (batch, input_dim)

        Returns
        -------
        probs : np.ndarray of shape (batch, n_classes)
        """
        logits = self.predict_logits(x)
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def grad_log_prob(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute gradient of log p(y|x) w.r.t. x.

        Parameters
        ----------
        x : np.ndarray of shape (batch, input_dim)
        y : np.ndarray of shape (batch,) — class indices.

        Returns
        -------
        grad : np.ndarray of shape (batch, input_dim)
        """
        activations = self.forward(x)
        logits = activations[-1]

        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)

        batch = x.shape[0]
        grad_logit = probs.copy()
        grad_logit[np.arange(batch), y] -= 1.0

        h = x
        # Backprop through layers in reverse
        grad = grad_logit
        for i in range(len(self.weights) - 1, -1, -1):
            if i == len(self.weights) - 1:
                h_pre = activations[i - 1] if i > 0 else x
            elif i == 0:
                h_pre = x
            else:
                h_pre = activations[i - 1]
                h_pre = np.maximum(h_pre, 0.0)

            d_w = h_pre.T @ grad
            d_b = grad.sum(axis=0)
            grad = grad @ self.weights[i].T

            if i > 0:
                mask = (activations[i - 1] > 0).astype(np.float64)
                grad = grad * mask

        return grad

    def loss(self, x: np.ndarray, y: np.ndarray) -> float:
        """Cross-entropy loss.

        Parameters
        ----------
        x : np.ndarray of shape (batch, input_dim)
        y : np.ndarray of shape (batch,)

        Returns
        -------
        loss : float
        """
        logits = self.predict_logits(x)
        logits -= logits.max(axis=1, keepdims=True)
        log_probs = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
        batch = x.shape[0]
        return -np.mean(log_probs[np.arange(batch), y])

    def train_step(self, x: np.ndarray, y: np.ndarray, lr: float) -> float:
        """Single training step.

        Parameters
        ----------
        x : np.ndarray of shape (batch, input_dim)
        y : np.ndarray of shape (batch,)
        lr : float

        Returns
        -------
        loss : float
        """
        loss_val = self.loss(x, y)

        # Compute gradients via backprop
        activations = self.forward(x)
        logits = activations[-1]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)

        batch = x.shape[0]
        d_logits = probs
        d_logits[np.arange(batch), y] -= 1.0
        d_logits /= batch

        grads_w = []
        grads_b = []

        d_h = d_logits
        for i in range(len(self.weights) - 1, -1, -1):
            if i == 0:
                h_pre = x
            else:
                h_pre = activations[i - 1]
                h_pre = np.maximum(h_pre, 0.0)

            grads_w.insert(0, h_pre.T @ d_h)
            grads_b.insert(0, d_h.sum(axis=0))

            if i > 0:
                d_h = d_h @ self.weights[i].T
                mask = (activations[i - 1] > 0).astype(np.float64)
                d_h = d_h * mask
            else:
                d_h = d_h @ self.weights[i].T

        for i in range(len(self.weights)):
            self.weights[i] -= lr * grads_w[i]
            self.biases[i] -= lr * grads_b[i]

        return loss_val


class ClassifierGuidance:
    """Classifier-guided diffusion sampling.

    Wraps a DDPM-style denoiser and a classifier to guide sampling
    toward a specified class.

    Parameters
    ----------
    denoiser : Callable[[np.ndarray, np.ndarray], np.ndarray]
        Noise-prediction network eps_theta(x_t, t).
    classifier : Classifier
        Auxiliary classifier.
    T : int, default=100
        Number of diffusion steps.
    """

    def __init__(
        self,
        denoiser,
        classifier: Classifier,
        T: int = 100,
    ) -> None:
        self.denoiser = denoiser
        self.classifier = classifier
        self.T = T

        betas = np.linspace(1e-4, 0.02, T)
        self.alphas = 1.0 - betas
        self.alpha_bars = np.cumprod(self.alphas)
        self.sqrt_1m_alpha_bars = np.sqrt(1.0 - self.alpha_bars)
        self.betas = betas

    def guided_sample(
        self,
        n_samples: int,
        dim: int,
        y: np.ndarray,
        guidance_scale: float = 1.0,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Generate samples guided toward class y.

        noise_pred = noise_pred - guidance_scale * sqrt(1 - alpha_bar)
                     * grad_x_t log p(y | x_t)

        Parameters
        ----------
        n_samples : int
        dim : int
        y : np.ndarray of shape (n_samples,)
            Target class labels.
        guidance_scale : float, default=1.0
            Strength of classifier guidance.
        rng : np.random.Generator, optional

        Returns
        -------
        samples : np.ndarray of shape (n_samples, dim)
        """
        if rng is None:
            rng = np.random.default_rng()

        x_t = rng.standard_normal(size=(n_samples, dim))

        for t in range(self.T - 1, 0, -1):
            t_arr = np.full((n_samples,), float(t))

            eps_pred = self.denoiser(x_t, t_arr)

            grad_log = self.classifier.grad_log_prob(x_t, y)
            eps_pred = eps_pred - guidance_scale * self.sqrt_1m_alpha_bars[t] * grad_log

            coef1 = 1.0 / np.sqrt(self.alphas[t])
            coef2 = (1.0 - self.alphas[t]) / self.sqrt_1m_alpha_bars[t]
            x_t = coef1 * (x_t - coef2 * eps_pred)

            if t > 1:
                x_t += np.sqrt(self.betas[t]) * rng.standard_normal(size=x_t.shape)

        return x_t
