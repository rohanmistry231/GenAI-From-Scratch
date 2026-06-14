# Precision, Recall, Density, Coverage

> **Category:** 07_evaluation — Sample Quality Metrics

---

## 1. One-Line Summary
These metrics decompose generative model quality into fidelity (precision) and diversity (recall) by estimating the data manifold via k-nearest neighbours and measuring how well real and fake samples cover each other's manifolds.

## 2. Intuition
Instead of a single number like FID, precision and recall separately tell you *how many generated samples look real* (precision) and *how many real data modes are covered* (recall). Density and coverage are refinements that handle edge cases better.

## 3. The Math

**Manifold estimation (per sample):**
$$r_i = \text{distance to } k\text{-th nearest neighbour of sample } i$$

**Precision (fakes in real manifold):**
$$\text{Precision} = \frac{1}{N_f} \sum_{j=1}^{N_f} \mathbb{1}\left[ \exists i : \|f_j - r_i\| \leq r_i \right]$$

**Recall (real covered by fakes):**
$$\text{Recall} = \frac{1}{N_r} \sum_{i=1}^{N_r} \mathbb{1}\left[ \exists j : \|r_i - f_j\| \leq r_i \right]$$

**Density (average fakes per real ball):**
$$\text{Density} = \frac{1}{k \cdot N_r} \sum_{i=1}^{N_r} \sum_{j=1}^{N_f} \mathbb{1}\left[ \|r_i - f_j\| \leq r_i \right]$$

**Coverage (fraction of real balls with ≥1 fake):**
$$\text{Coverage} = \frac{1}{N_r} \sum_{i=1}^{N_r} \mathbb{1}\left[ \sum_{j} \mathbb{1}\left[ \|r_i - f_j\| \leq r_i \right] > 0 \right]$$

| Symbol | Meaning |
|--------|---------|
| r_i | Real sample i |
| f_j | Fake sample j |
| r_i | Manifold radius of real sample i |
| k | Number of nearest neighbours |

## 4. Pseudocode
```
function precision_recall(real, fake, k=3):
    real_radii = [dist_to_kth_nn(real_i, real, k) for each real_i]
    fake_radii = [dist_to_kth_nn(fake_j, fake, k) for each fake_j]

    precision = count(fake_j where any dist(real_i, fake_j) <= real_radii[i]) / N_f
    recall = count(real_i where any dist(fake_j, real_i) <= real_radii[i]) / N_r
    return precision, recall

function density_coverage(real, fake, k=3):
    real_radii = [dist_to_kth_nn(real_i, real, k)]
    density = sum over i,j of [dist(real_i, fake_j) <= real_radii[i]] / (k * N_r)
    coverage = count(real_i where at least one fake_j is within real_radii[i]) / N_r
    return density, coverage
```

## 5. Assumptions & When to Use
- **Manifold hypothesis** holds (data lies on a lower-dimensional manifold).
- **When to use:** Diagnosing generative models, comparing trade-offs between quality and diversity, detecting mode collapse.
- **When to avoid:** Very high-dimensional data without dimensionality reduction; when you need a single-number summary.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Separates quality (precision) from diversity (recall) | Sensitive to choice of k and feature space |
| Detects mode collapse that FID/IS miss | Computationally expensive (pairwise distances) |
| Density/Coverage handle edge cases better | No reference to real data baseline |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Manifold estimation (N samples) | O(N² · D) | O(N²) |
| Precision/Recall | O(N_r · N_f · D) | O(1) |
| Density/Coverage | O(N_r · N_f · D) | O(1) |

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| k | Number of neighbours for manifold estimation | 3–10. Lower k = tighter manifold, higher k = more inclusive. |
| feature_dim | Feature space for distance computation | Use pretrained features or raw data. |

## 9. Implementation Notes
- The choice of `k` significantly affects results. Larger k makes the manifold estimate more inclusive (higher precision, lower recall). Always report k.
- Pairwise distance computation is O(N²) — for large datasets, use batch or approximate nearest neighbours.
- Precision and Recall are not symmetric: Precision is measured in the real manifold, Recall in the fake manifold (Kynkäänniemi et al.) OR vice versa depending on convention.
- Density normalises by k to make it independent of the number of neighbours, giving an interpretable scale: density > 1 means more fakes than expected near each real sample.

## 10. How to Run
```bash
python algorithms/07_evaluation/sample_quality_metrics/example.py
```
**Expected output:**
```
  Dataset               Prec    Recall   Density  Coverage
  -------------------- -------- -------- -------- --------
  Good                 0.9500   0.9300   1.0234   0.9567
  Low Quality          0.3200   0.4500   0.1234   0.4567
  Mode Collapse        0.8500   0.1200   0.3456   0.1567
  With Outliers        0.6700   0.8900   0.7890   0.8345
```

## 11. Interview Q&A

**Q1: How are these metrics different from FID?**
> FID is a single number that can't distinguish between fidelity and diversity issues. Precision/Recall give separate diagnostics. FID is better for ranking models, PR is better for understanding *why* a model is failing.

**Q2: What does a low precision, high recall scenario indicate?**
> The model covers all data modes but produces many low-quality samples (e.g., high-variance generator that sprays everywhere).

**Q3: What does a high precision, low recall scenario indicate?**
> The model produces high-quality samples but misses many data modes — classic mode collapse.

**Q4: Why use k nearest neighbours instead of a fixed radius?**
> A fixed radius doesn't adapt to local data density. In sparse regions, a fixed radius would be too small; in dense regions, too large. The k-NN radius adapts automatically.

**Q5: What is the difference between Recall and Coverage?**
> Recall (Kynkäänniemi) is measured in the *fake* manifold (binary per real point: does fake manifold cover this real point?). Coverage is also per real point but uses real manifold radii directly. Density additionally counts *how many* fakes fall in each real ball, providing a finer-grained measure.

## 12. Further Reading
- Kynkäänniemi et al. (2019). "Improved Precision and Recall Metric for Assessing Generative Models"
- Naeem et al. (2020). "Reliable Fidelity and Diversity Metrics for Generative Models"
- Sajjadi et al. (2018). "Assessing Generative Models via Precision and Recall"
- Heusel et al. (2017). "GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium"
