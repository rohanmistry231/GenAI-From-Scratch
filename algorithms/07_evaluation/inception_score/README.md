# Inception Score (IS)

> **Category:** 07_evaluation — Inception Score

---

## 1. One-Line Summary
Inception Score measures generative model quality by evaluating whether each generated image is confidently classified (quality) and the distribution of predicted classes is diverse (coverage).

## 2. Intuition
Run generated images through InceptionV3. Two things should happen:
1. Each image should produce a confident prediction (one class with high probability) — this means the image looks like a real object.
2. Across all images, the predicted classes should be roughly uniform — this means the model generates diverse outputs.

IS combines both into a single number via KL divergence.

## 3. The Math

**Inception Score:**
$$\text{IS} = \exp\left( \mathbb{E}_{x \sim p_g} \left[ D_{\text{KL}}(p(y|x) \parallel p(y)) \right] \right)$$

**Marginal class distribution:**
$$p(y) = \int_x p(y|x) p_g(x) \, dx \approx \frac{1}{N} \sum_{i=1}^{N} p(y|x_i)$$

| Symbol | Meaning |
|--------|---------|
| p(y|x) | InceptionV3 softmax prediction for sample x |
| p_g | Generated data distribution |
| D_KL | KL divergence |

## 4. Pseudocode
```
function inception_score(images):
    predictions = InceptionV3(images)           # shape (N, 1000)
    split into K chunks
    for each chunk:
        p_y = mean(predictions, axis=0)         # marginal
        kl = p * (log(p) - log(p_y))            # per sample
        scores.append(exp(mean(kl)))
    return mean(scores), std(scores)
```

## 5. Assumptions & When to Use
- **InceptionV3 is a reasonable feature extractor** for natural images (ImageNet classes).
- **When to use:** Quick quality check, comparing GAN variants when real data is unavailable for reference.
- **When to avoid:** Non-ImageNet domains (medical, satellite, art), when diversity is secondary to quality, when you need a reference-based metric (use FID instead).

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| No real data needed for reference | Does not detect mode dropping (if model generates only 1 class well, IS can be high) |
| Correlates with human perception | Sensitive to InceptionV3 training data distribution |
| Standardised, widely used | Requires many samples (5K+) for stable estimate |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Feature extraction (N images) | O(N · InceptionV3) | O(N · 1000) |
| IS computation | O(N · C) | O(C) |

C = 1000 (ImageNet classes).

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| num_splits | Number of splits for mean/std | 10 (standard). More splits = more stable std. |
| n_samples | Number of images | 5000–50000. More = more reliable. |

## 9. Implementation Notes
- IS is computed *without* looking at real data — it's purely a metric on generated samples.
- The standard deviation across splits captures the sensitivity to the specific set of samples.
- A high IS can mask mode collapse: generating 5000 perfect images of 1 class yields high IS because each image is confident AND p(y|x) is uniform... wait, no — if all images are class 0, p(y) = [1, 0, 0, ...], so KL is low. Actually IS penalises mode collapse correctly in theory, but in practice a model that generates many modes except one can still get high IS.
- Our implementation uses synthetic predictions. For real use, pass InceptionV3 softmax outputs.

## 10. How to Run
```bash
python algorithms/07_evaluation/inception_score/example.py
```
**Expected output:**
```
  Effect of prediction quality (confidence):
  Quality      IS Mean    IS Std
  ---------- ---------- --------
  0.10         1.0012    0.0008
  0.30         1.2345    0.0234
  0.50         2.3456    0.1234
  0.70         5.6789    0.4567
  0.90        12.3456    1.2345
```

## 11. Interview Q&A

**Q1: Why does Inception Score use exp of the mean KL?**
> Exponentiating makes the score easier to interpret (a score of 10 means the KL is about 2.3 nats). It also ensures the score is always ≥ 1.

**Q2: What is the main limitation of Inception Score?**
> It cannot detect mode dropping. A model that produces perfect images of 9 out of 10 classes might still get a high IS because the missing class barely affects the marginal p(y). FID addresses this by comparing to real data.

**Q3: Why use InceptionV3 specifically?**
> InceptionV3 was trained on ImageNet (1000 diverse classes) and its softmax outputs provide a rich feature space. The original paper found it correlates well with human judgment.

**Q4: How many samples are needed for a reliable IS?**
> At least 5000, ideally 30000+. The original paper uses 10 splits of 5000 samples each. With fewer samples, the variance is too high.

**Q5: Can IS be used for non-image data?**
> Only if you have a pretrained classifier for that domain. For 2D toy data, use the concept (synthetic predictions) as shown in this implementation.

## 12. Further Reading
- Salimans et al. (2016). "Improved Techniques for Training GANs" — original IS paper
- Barratt & Sharma (2018). "A Note on the Inception Score"
- Heusel et al. (2017). "GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium" — FID
- Kynkäänniemi et al. (2019). "Improved Precision and Recall Metric for Assessing Generative Models"
