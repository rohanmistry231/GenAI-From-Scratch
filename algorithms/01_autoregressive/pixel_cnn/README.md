# PixelCNN

## One-Line Summary
PixelCNN is an autoregressive generative model that models pixel probabilities conditioned on all previous pixels using masked convolutions.

## Intuition
Generate an image pixel-by-pixel, left-to-right, top-to-bottom. Each pixel's value depends on all previously generated pixels. Masked convolutions ensure the model never sees "future" pixels during training.

## Math / LaTeX
**Autoregressive decomposition**:  
$$p(x) = \prod_{i=1}^{H} \prod_{j=1}^{W} p(x_{i,j} \mid x_{<i,<j})$$

**Loss (binary case)**:  
$$\mathcal{L} = -\sum_{i,j} \left[ x_{i,j} \log \hat{x}_{i,j} + (1 - x_{i,j}) \log(1 - \hat{x}_{i,j}) \right]$$

## Pseudocode
```
class MaskedConv2d:
    init(in_ch, out_ch, kernel, mask_type):
        create zero mask for future pixels
        if mask_type == 'A': also zero the center pixel
    forward(x):
        weight *= mask  # zero out future connections
        return conv2d(x)

class PixelCNN:
    init(input_channels, hidden_channels, n_layers):
        stack masked convs: A then B, B, ...
    forward(x):
        return logits per pixel
    generate(shape):
        for each pixel in raster order:
            sample from predicted distribution
```

## Assumptions
- Causal ordering: pixels depend only on previous pixels (raster scan)
- Conditional distributions are modeled independently per pixel
- Binary or discrete pixel values (can be extended to continuous)

## Pros / Cons
| Pros | Cons |
|------|------|
| Exact likelihood (no latent variables) | Slow generation (O(H*W) sequential) |
| Simple masked convolution design | Suffers from "blind spot" in receptive field |
| Parallel training (all pixels at once) | Gated variants needed for large images |

## Complexity
- Training: O(H * W * C * K² * L) parallel
- Generation: O(H * W * C * K² * L) sequential (H*W times slower)
- Parameters: O(L * C² * K²)

## Hyperparameters
- `input_channels`: 1 (grayscale) or 3 (RGB)
- `hidden_channels`: number of feature maps (e.g., 64)
- `n_layers`: depth (e.g., 8–15)
- `kernel_size`: receptive field (e.g., 7)

## Implementation Notes
- Mask type A: first layer (center pixel excluded)
- Mask type B: subsequent layers (center pixel included)
- Padding must be `kernel_size // 2` to preserve spatial dims
- Gated PixelCNN (van den Oord, 2016) improves with gated activations and vertical/horizontal stacks

## How to Run
```bash
python algorithms/01_autoregressive/pixel_cnn/example.py
```

## Interview Q&A
**Q**: What's the blind spot problem?  
**A**: Stacking masked convolutions results in a receptive field that misses some pixels above and to the left. Gated PixelCNN fixes this with separate vertical and horizontal stacks.

**Q**: Why is generation slow but training fast?  
**A**: Training is fully parallel (teacher forcing). Generation is sequential because each pixel depends on previously generated ones.

## Further Reading
- van den Oord et al., *Pixel Recurrent Neural Networks* (2016)
- van den Oord et al., *Conditional Image Generation with PixelCNN Decoders* (2016)
- Salimans et al., *PixelCNN++* (2017)
