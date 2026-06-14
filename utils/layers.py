"""
Neural network layers for generative models built from scratch with NumPy.

All trainable layers implement forward() and backward() for manual backprop.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


class Linear:
    """Fully-connected layer: y = x W^T + b.

    Parameters
    ----------
    in_features : int
    out_features : int
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        limit = np.sqrt(6.0 / (in_features + out_features))
        self.w: np.ndarray = np.random.uniform(-limit, limit, size=(out_features, in_features))
        self.b: np.ndarray = np.zeros((out_features,))
        self.x: Optional[np.ndarray] = None
        self.dw: Optional[np.ndarray] = None
        self.db: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass.

        Parameters
        ----------
        x : ndarray of shape (batch, in_features)

        Returns
        -------
        y : ndarray of shape (batch, out_features)
        """
        self.x = x
        return x @ self.w.T + self.b

    def backward(self, grad: np.ndarray) -> np.ndarray:
        """Backward pass.

        Parameters
        ----------
        grad : ndarray of shape (batch, out_features)

        Returns
        -------
        dx : ndarray of shape (batch, in_features)
        """
        self.dw = grad.T @ self.x
        self.db = grad.sum(axis=0)
        return grad @ self.w

    def parameters(self) -> List[np.ndarray]:
        """Return list of parameter tensors."""
        return [self.w, self.b]

    def gradients(self) -> List[np.ndarray]:
        """Return list of gradient tensors matching parameters()."""
        return [self.dw, self.db]


class Conv2D:
    """2D convolution layer.

    Parameters
    ----------
    in_channels : int
    out_channels : int
    kernel_size : int
    stride : int, default=1
    padding : int, default=0
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
    ) -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        scale = np.sqrt(2.0 / (in_channels * kernel_size * kernel_size))
        self.w: np.ndarray = np.random.uniform(
            -scale, scale, size=(out_channels, in_channels, kernel_size, kernel_size)
        )
        self.b: np.ndarray = np.zeros((out_channels,))
        self.x: Optional[np.ndarray] = None
        self.dw: Optional[np.ndarray] = None
        self.db: Optional[np.ndarray] = None

    def _pad(self, x: np.ndarray) -> np.ndarray:
        if self.padding == 0:
            return x
        return np.pad(
            x,
            pad_width=((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)),
            mode="constant",
        )

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass.

        Parameters
        ----------
        x : ndarray of shape (batch, in_channels, height, width)

        Returns
        -------
        y : ndarray of shape (batch, out_channels, out_h, out_w)
        """
        self.x = x
        batch, _, h, w = x.shape
        x_pad = self._pad(x)
        k = self.kernel_size
        s = self.stride
        out_h = (h + 2 * self.padding - k) // s + 1
        out_w = (w + 2 * self.padding - k) // s + 1

        out = np.zeros((batch, self.out_channels, out_h, out_w))
        for i in range(out_h):
            for j in range(out_w):
                h_start = i * s
                w_start = j * s
                x_slice = x_pad[:, :, h_start : h_start + k, w_start : w_start + k]
                out[:, :, i, j] = (
                    np.tensordot(x_slice, self.w, axes=([1, 2, 3], [1, 2, 3])) + self.b
                )
        return out

    def backward(self, grad: np.ndarray) -> np.ndarray:
        """Backward pass.

        Parameters
        ----------
        grad : ndarray of shape (batch, out_channels, out_h, out_w)

        Returns
        -------
        dx : ndarray of shape (batch, in_channels, height, width)
        """
        batch, in_c, h, w = self.x.shape
        k = self.kernel_size
        s = self.stride
        out_h, out_w = grad.shape[2], grad.shape[3]

        x_pad = self._pad(self.x)
        pad_h = h + 2 * self.padding
        pad_w = w + 2 * self.padding
        dx_pad = np.zeros_like(x_pad)
        self.dw = np.zeros_like(self.w)
        self.db = grad.sum(axis=(0, 2, 3))

        for i in range(out_h):
            for j in range(out_w):
                h_start = i * s
                w_start = j * s
                x_slice = x_pad[:, :, h_start : h_start + k, w_start : w_start + k]
                g = grad[:, :, i, j]
                self.dw += np.tensordot(g, x_slice, axes=([0], [0]))
                dx_pad[:, :, h_start : h_start + k, w_start : w_start + k] += np.tensordot(
                    g, self.w, axes=([1], [0])
                )

        if self.padding > 0:
            dx = dx_pad[:, :, self.padding : -self.padding, self.padding : -self.padding]
        else:
            dx = dx_pad
        return dx

    def parameters(self) -> List[np.ndarray]:
        return [self.w, self.b]

    def gradients(self) -> List[np.ndarray]:
        return [self.dw, self.db]


class ConvTranspose2D:
    """Transposed 2D convolution for upsampling.

    Parameters
    ----------
    in_channels : int
    out_channels : int
    kernel_size : int
    stride : int, default=2
    padding : int, default=1
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 2,
        padding: int = 1,
    ) -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        scale = np.sqrt(2.0 / (in_channels * kernel_size * kernel_size))
        self.w: np.ndarray = np.random.uniform(
            -scale, scale, size=(in_channels, out_channels, kernel_size, kernel_size)
        )
        self.b: np.ndarray = np.zeros((out_channels,))
        self.x: Optional[np.ndarray] = None
        self.dw: Optional[np.ndarray] = None
        self.db: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass.

        Parameters
        ----------
        x : ndarray of shape (batch, in_channels, height, width)

        Returns
        -------
        y : ndarray of shape (batch, out_channels, out_h, out_w)
        """
        self.x = x
        batch, in_c, h, w = x.shape
        k = self.kernel_size
        s = self.stride
        p = self.padding
        out_h = (h - 1) * s + k - 2 * p
        out_w = (w - 1) * s + k - 2 * p

        full_h = (h - 1) * s + k
        full_w = (w - 1) * s + k
        out = np.zeros((batch, self.out_channels, full_h, full_w))
        for i in range(h):
            for j in range(w):
                h_start = i * s
                w_start = j * s
                for c_in in range(in_c):
                    out[:, :, h_start : h_start + k, w_start : w_start + k] += (
                        x[:, c_in, i, j][:, None, None, None] * self.w[c_in, :, :, :][None, :, :, :]
                    )
        out += self.b[None, :, None, None]

        if p > 0:
            out = out[:, :, p:-p, p:-p]
        return out

    def backward(self, grad: np.ndarray) -> np.ndarray:
        """Backward pass.

        Parameters
        ----------
        grad : ndarray of shape (batch, out_channels, out_h, out_w)

        Returns
        -------
        dx : ndarray of shape (batch, in_channels, height, width)
        """
        batch, in_c, h, w = self.x.shape
        k = self.kernel_size
        s = self.stride
        p = self.padding

        full_h = (h - 1) * s + k
        full_w = (w - 1) * s + k
        grad_full = np.zeros((batch, self.out_channels, full_h, full_w))
        grad_full[:, :, p : p + grad.shape[2], p : p + grad.shape[3]] = grad

        dx = np.zeros_like(self.x)
        self.dw = np.zeros_like(self.w)
        self.db = grad.sum(axis=(0, 2, 3))

        for i in range(h):
            for j in range(w):
                h_start = i * s
                w_start = j * s
                g_slice = grad_full[:, :, h_start : h_start + k, w_start : w_start + k]
                for c_in in range(in_c):
                    dx[:, c_in, i, j] = (g_slice * self.w[c_in, :, :, :][None, :, :, :]).sum(
                        axis=(1, 2, 3)
                    )
                    for c_out in range(self.out_channels):
                        self.dw[c_in, c_out, :, :] += (
                            self.x[:, c_in, i, j][:, None, None] * g_slice[:, c_out, :, :]
                        ).sum(axis=0)
        return dx

    def parameters(self) -> List[np.ndarray]:
        return [self.w, self.b]

    def gradients(self) -> List[np.ndarray]:
        return [self.dw, self.db]


class BatchNorm1D:
    """Batch Normalization for 1D features.

    Parameters
    ----------
    num_features : int
    eps : float, default=1e-5
    momentum : float, default=0.9
    """

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.9) -> None:
        self.eps = eps
        self.momentum = momentum
        self.gamma: np.ndarray = np.ones((num_features,))
        self.beta: np.ndarray = np.zeros((num_features,))
        self.running_mean: np.ndarray = np.zeros((num_features,))
        self.running_var: np.ndarray = np.ones((num_features,))
        self.x: Optional[np.ndarray] = None
        self.x_norm: Optional[np.ndarray] = None
        self.mean: Optional[np.ndarray] = None
        self.var: Optional[np.ndarray] = None
        self.dgamma: Optional[np.ndarray] = None
        self.dbeta: Optional[np.ndarray] = None
        self.training: bool = True

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass.

        Parameters
        ----------
        x : ndarray of shape (batch, num_features)

        Returns
        -------
        y : ndarray of same shape
        """
        if not self.training:
            return self.gamma * (x - self.running_mean) / np.sqrt(self.running_var + self.eps) + self.beta

        self.x = x
        self.mean = x.mean(axis=0)
        self.var = x.var(axis=0)
        self.x_norm = (x - self.mean) / np.sqrt(self.var + self.eps)
        self.running_mean = self.momentum * self.running_mean + (1.0 - self.momentum) * self.mean
        self.running_var = self.momentum * self.running_var + (1.0 - self.momentum) * self.var
        return self.gamma * self.x_norm + self.beta

    def backward(self, grad: np.ndarray) -> np.ndarray:
        """Backward pass.

        Parameters
        ----------
        grad : ndarray of shape (batch, num_features)

        Returns
        -------
        dx : ndarray of same shape
        """
        batch = grad.shape[0]
        self.dgamma = (grad * self.x_norm).sum(axis=0)
        self.dbeta = grad.sum(axis=0)

        dx_norm = grad * self.gamma
        dvar = (dx_norm * (self.x - self.mean) * -0.5 * (self.var + self.eps) ** -1.5).sum(axis=0)
        dmean = dx_norm.sum(axis=0) * -1.0 / np.sqrt(self.var + self.eps) + dvar * (-2.0 * (self.x - self.mean)).mean(axis=0)
        dx = dx_norm / np.sqrt(self.var + self.eps) + dvar * 2.0 * (self.x - self.mean) / batch + dmean / batch
        return dx

    def parameters(self) -> List[np.ndarray]:
        return [self.gamma, self.beta]

    def gradients(self) -> List[np.ndarray]:
        return [self.dgamma, self.dbeta]


class BatchNorm2D:
    """Batch Normalization for 2D feature maps.

    Parameters
    ----------
    num_features : int
    eps : float, default=1e-5
    momentum : float, default=0.9
    """

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.9) -> None:
        self.eps = eps
        self.momentum = momentum
        self.gamma: np.ndarray = np.ones((num_features,))
        self.beta: np.ndarray = np.zeros((num_features,))
        self.running_mean: np.ndarray = np.zeros((num_features,))
        self.running_var: np.ndarray = np.ones((num_features,))
        self.x: Optional[np.ndarray] = None
        self.x_norm: Optional[np.ndarray] = None
        self.mean: Optional[np.ndarray] = None
        self.var: Optional[np.ndarray] = None
        self.dgamma: Optional[np.ndarray] = None
        self.dbeta: Optional[np.ndarray] = None
        self.training: bool = True

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass.

        Parameters
        ----------
        x : ndarray of shape (batch, num_features, height, width)

        Returns
        -------
        y : ndarray of same shape
        """
        if not self.training:
            return self.gamma[None, :, None, None] * (
                x - self.running_mean[None, :, None, None]
            ) / np.sqrt(self.running_var[None, :, None, None] + self.eps) + self.beta[None, :, None, None]

        self.x = x
        self.mean = x.mean(axis=(0, 2, 3), keepdims=True)
        self.var = x.var(axis=(0, 2, 3), keepdims=True)
        self.x_norm = (x - self.mean) / np.sqrt(self.var + self.eps)
        self.running_mean = self.momentum * self.running_mean + (1.0 - self.momentum) * self.mean.squeeze()
        self.running_var = self.momentum * self.running_var + (1.0 - self.momentum) * self.var.squeeze()
        return self.gamma[None, :, None, None] * self.x_norm + self.beta[None, :, None, None]

    def backward(self, grad: np.ndarray) -> np.ndarray:
        """Backward pass.

        Parameters
        ----------
        grad : ndarray of shape (batch, num_features, height, width)

        Returns
        -------
        dx : ndarray of same shape
        """
        batch, c, h, w = grad.shape
        n = batch * h * w
        x_centered = self.x - self.mean
        std_inv = 1.0 / np.sqrt(self.var + self.eps)

        self.dgamma = (grad * self.x_norm).sum(axis=(0, 2, 3))
        self.dbeta = grad.sum(axis=(0, 2, 3))

        dx_norm = grad * self.gamma[None, :, None, None]
        dvar = (dx_norm * x_centered * -0.5 * (self.var + self.eps) ** -1.5).sum(axis=(0, 2, 3), keepdims=True)
        dmean = (dx_norm * -std_inv).sum(axis=(0, 2, 3), keepdims=True) + dvar * (-2.0 * x_centered).mean(
            axis=(0, 2, 3), keepdims=True
        )
        dx = dx_norm * std_inv + dvar * 2.0 * x_centered / n + dmean / n
        return dx

    def parameters(self) -> List[np.ndarray]:
        return [self.gamma, self.beta]

    def gradients(self) -> List[np.ndarray]:
        return [self.dgamma, self.dbeta]


class ReLU:
    """Rectified Linear Unit activation."""

    def __init__(self) -> None:
        self.mask: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass.

        Parameters
        ----------
        x : ndarray

        Returns
        -------
        y : ndarray of same shape
        """
        self.mask = (x > 0).astype(np.float64)
        return x * self.mask

    def backward(self, grad: np.ndarray) -> np.ndarray:
        """Backward pass.

        Parameters
        ----------
        grad : ndarray

        Returns
        -------
        dx : ndarray of same shape
        """
        return grad * self.mask


class LeakyReLU:
    """Leaky ReLU activation.

    Parameters
    ----------
    alpha : float, default=0.01
    """

    def __init__(self, alpha: float = 0.01) -> None:
        self.alpha = alpha
        self.mask: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass.

        Parameters
        ----------
        x : ndarray

        Returns
        -------
        y : ndarray of same shape
        """
        self.mask = (x > 0).astype(np.float64)
        return np.where(x > 0, x, self.alpha * x)

    def backward(self, grad: np.ndarray) -> np.ndarray:
        """Backward pass.

        Parameters
        ----------
        grad : ndarray

        Returns
        -------
        dx : ndarray of same shape
        """
        return grad * np.where(self.mask > 0, 1.0, self.alpha)


class Sigmoid:
    """Sigmoid activation."""

    def __init__(self) -> None:
        self.out: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass.

        Parameters
        ----------
        x : ndarray

        Returns
        -------
        y : ndarray of same shape
        """
        self.out = 1.0 / (1.0 + np.exp(-np.clip(x, -100.0, 100.0)))
        return self.out

    def backward(self, grad: np.ndarray) -> np.ndarray:
        """Backward pass.

        Parameters
        ----------
        grad : ndarray

        Returns
        -------
        dx : ndarray of same shape
        """
        return grad * self.out * (1.0 - self.out)


class Tanh:
    """Hyperbolic tangent activation."""

    def __init__(self) -> None:
        self.out: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass.

        Parameters
        ----------
        x : ndarray

        Returns
        -------
        y : ndarray of same shape
        """
        self.out = np.tanh(x)
        return self.out

    def backward(self, grad: np.ndarray) -> np.ndarray:
        """Backward pass.

        Parameters
        ----------
        grad : ndarray

        Returns
        -------
        dx : ndarray of same shape
        """
        return grad * (1.0 - self.out ** 2)


class Flatten:
    """Flatten input to shape (batch, -1)."""

    def __init__(self) -> None:
        self.input_shape: Optional[Tuple[int, ...]] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass.

        Parameters
        ----------
        x : ndarray of shape (batch, ...)

        Returns
        -------
        y : ndarray of shape (batch, -1)
        """
        self.input_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, grad: np.ndarray) -> np.ndarray:
        """Backward pass.

        Parameters
        ----------
        grad : ndarray of shape (batch, -1)

        Returns
        -------
        dx : ndarray of original input shape
        """
        return grad.reshape(self.input_shape)


class Unflatten:
    """Reshape input to (batch, *shape).

    Parameters
    ----------
    shape : tuple of ints
        Target spatial shape (channels, height, width) excluding batch dim.
    """

    def __init__(self, shape: Tuple[int, int, int]) -> None:
        self.shape = shape
        self.batch: Optional[int] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass.

        Parameters
        ----------
        x : ndarray of shape (batch, -1)

        Returns
        -------
        y : ndarray of shape (batch, *shape)
        """
        self.batch = x.shape[0]
        return x.reshape(self.batch, *self.shape)

    def backward(self, grad: np.ndarray) -> np.ndarray:
        """Backward pass.

        Parameters
        ----------
        grad : ndarray of shape (batch, *shape)

        Returns
        -------
        dx : ndarray of shape (batch, -1)
        """
        return grad.reshape(self.batch, -1)


class ResidualBlock:
    """Residual block: y = F(x) + x.

    Expects in_features == out_features for the residual connection.

    Parameters
    ----------
    in_features : int
    out_features : int
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        self.linear1 = Linear(in_features, out_features)
        self.relu = ReLU()
        self.linear2 = Linear(out_features, out_features)
        self.skip: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass.

        Parameters
        ----------
        x : ndarray of shape (batch, in_features)

        Returns
        -------
        y : ndarray of shape (batch, out_features)
        """
        self.skip = x
        out = self.linear1.forward(x)
        out = self.relu.forward(out)
        out = self.linear2.forward(out)
        return out + self.skip

    def backward(self, grad: np.ndarray) -> np.ndarray:
        """Backward pass.

        Parameters
        ----------
        grad : ndarray of shape (batch, out_features)

        Returns
        -------
        dx : ndarray of shape (batch, in_features)
        """
        grad = self.linear2.backward(grad)
        grad = self.relu.backward(grad)
        grad = self.linear1.backward(grad)
        return grad

    def parameters(self) -> List[np.ndarray]:
        return self.linear1.parameters() + self.linear2.parameters()

    def gradients(self) -> List[np.ndarray]:
        return self.linear1.gradients() + self.linear2.gradients()
