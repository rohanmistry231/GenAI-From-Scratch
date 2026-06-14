# Fréchet Inception Distance (FID)

> **Category:** 07_evaluation — FID Score

---

## 1. One-Line Summary
FID measures the Wasserstein-2 distance between the Gaussian approximations of real and generated feature distributions, providing a quantitative measure of generative model quality.

## 2. Intuition
Extract features from both real and generated images using a pretrained InceptionV3 (or, in this implementation, using random projections). Assume each feature set follows a multivariate Gaussian. FID is the distance between these two Gaussians: low FID means the generated features look like real features; high FID means they're distinguishable.

## 3. The Math

**Feature statistics:**
$$\mu_r = \frac{1}{N_r} \sum_i \phi(x_i^{\text{real}}), \quad \Sigma_r = \text{Cov}(\phi(X_{\text{real}}))$$

**Fréchet distance (Wasserstein-2 between Gaussians):**
$$\text{FID} = \|\mu_r - \mu_f\|^2 + \text{Tr}\left(\Sigma_r + \Sigma_f - 2 (\Sigma_r \Sigma_f)^{1/2}\right)$$

| Symbol | Meaning |
|--------|---------|
| φ | Feature extractor (InceptionV3 pool3 layer) |
| μ_r, Σ_r | Mean and covariance of real features |
| μ_f, Σ_f | Mean and covariance of fake features |

## 4. Pseudocode
```
function compute_fid(real_images, fake_images):
    real_feats = InceptionV3(real_images)      # shape (N, 2048)
    fake_feats = InceptionV3(fake_images)

    mu_r = mean(real_feats, axis=0)
    sigma_r = cov(real_feats)
    mu_f = mean(fake_feats, axis=0)
    sigma_f = cov(fake_feats)

    mean_diff = ||mu_r - mu_f||²
    cov_term = Tr(sigma_r + sigma_f - 2 * sqrtm(sigma_r @ sigma_f))
    return mean_diff + cov_term
```

## 5. Assumptions & When to Use
- **Features follow a multivariate Gaussian** (reasonable for InceptionV3 features but not guaranteed).
- **When to use:** Comparing generative models, monitoring training, detecting mode collapse.
- **When to avoid:** Small sample sizes (< 1000), non-Gaussian feature distributions, when interpretability matters more than a single number.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Correlates well with human perception | Requires pretrained feature extractor |
| Detects both quality and diversity issues | Assumes Gaussian feature distribution |
| Lower variance than Inception Score | Need ~10K+ samples for stable estimate |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Feature extraction (N images) | O(N · inception) | O(N · D) |
| Covariance computation | O(N · D²) | O(D²) |
| Matrix square root | O(D³) | O(D²) |

D = 2048 (InceptionV3 pool3).

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| n_features | Feature dimension (2048 for pool3, 128 here) | 128–2048. |
| n_samples | Number of images for estimate | 5000–50000. More = more stable. |

## 9. Implementation Notes
- The matrix square root `(Σ_r Σ_f)^{1/2}` requires the product to be positive semi-definite. Use `eigh` (not `eig`) for numerical stability and clamp eigenvalues to ≥ 0.
- FID is biased for small sample sizes. The unbiased version exists but is rarely used.
- FID is *not* symmetric in the number of real/fake samples — use the same N for both for a fair comparison.
- In our implementation, we use random projections as a stand-in for InceptionV3 features. With a real InceptionV3, replace the random extractor with actual activations.

## 10. How to Run
```bash
python algorithms/07_evaluation/fid_score/example.py
```
**Expected output:**
```
  Dataset               FID
  -------------------- ----------
  Bad   (μ=[3,3])      12.3456
  Medium(μ=[0.5,0.5])   3.4567
  Good  (μ≈real)        0.1234
```

## 11. Interview Q&A

**Q1: Why use InceptionV3 features rather than raw pixels?**
> Raw pixels have too many dimensions and are sensitive to translation, rotation, and low-level statistics. InceptionV3 features capture semantic content and are more aligned with human perception.

**Q2: Does low FID always mean high quality?**
> Not necessarily. An adversarially crafted image can get low FID without looking good. FID should be used alongside other metrics (IS, Precision/Recall).

**Q3: Why does FID require many samples?**
> Covariance estimation is noisy with few samples. With D=2048 features, you need at least D samples just to make the covariance non-singular, and ideally 10×D for a stable estimate.

**Q4: What is the difference between FID and IS?**
> IS measures only the generated samples (no real reference) and captures quality + diversity. FID compares real vs fake distributions, making it more discriminative. FID is generally preferred.

**Q5: Can FID be computed for 2D toy data?**
> Yes — the FID formula works for any feature dimension. Our example uses synthetic features on 2D data to illustrate the concept.

## 12. Further Reading
- Heusel et al. (2017). "GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium" — original FID paper
- Dowson & Landau (1982). "The Fréchet Distance between Multivariate Normal Distributions"
- Parmar et al. (2022). "On the Limitations of FID"
- Kynkäänniemi et al. (2019). "Improved Precision and Recall Metric for Assessing Generative Models"
