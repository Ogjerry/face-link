---
name: forbidden-entropy-loss
description: NEVER suggest entropy loss H=-Σw·log(w) as a sharpness regularizer — it has a degenerate zero-density attractor and diverging gradients. Proven fatal in Runs 81-82.
metadata:
  type: feedback
---

## NEVER USE ENTROPY LOSS AS A GEOMETRY SHARPNESS TERM

**The loss:** `H = -Σ wᵢ log(wᵢ + ε)`

**Why it is fatally broken:**

Entropy has TWO zero-gradient minima — both give H = 0:
1. Delta function: one wₖ ≈ O_r, all others ≈ 0 ← desired
2. All-zero density: all wᵢ = 0, O_r = 0 ← **degenerate attractor**

Worse, the gradient **diverges** as wᵢ → 0:
```
dH/dwᵢ = -(log(wᵢ + ε) + 1)  →  log(1/ε) ≈ 18   as wᵢ → 0
```

This gradient is up to **18× stronger** than any bounded restorative force (e.g., alpha supervision, which is bounded by O_r ∈ [0,1]). The network always finds the path of least resistance to the all-zero degenerate minimum. Density collapses by step ~1900.

**Run 81**: Pure entropy → collapse by step 1900.
**Run 82 (first attempt)**: Entropy + alpha supervision → still collapsed. Alpha is bounded by 1×; entropy diverges at 18×. No restorative force can compete.

**Why:** Entropy diverges at zero. Concentration vanishes at zero. That's the whole difference.

## The Correct Alternative: Weight Concentration

**Loss:** Minimize `-C` where `C = Σ wᵢ²` (maximize sum of squared weights).

**Gradient:** `dC/dσₖ = 2·dtₖ·(wₖ·T_{k+1} - Sₖ)` where Sₖ = suffix sum of wᵢ².

**Critical property:** gradient ∝ wᵢ → goes to **zero** as wᵢ → 0. Cannot collapse density.

A delta function (one wₖ = O_r, rest = 0) maximizes C. A thick cloud minimizes it. Same sharpness goal as entropy, none of the instability.

**Why:** Concentration is bounded and vanishes near the degenerate minimum → alpha supervision's restorative force dominates → no collapse.

## How to apply

When asked to add a "sharpness loss", "geometry regularizer", or "bimodal alpha" term:
- ❌ Do NOT suggest entropy: `-Σ w·log(w)`, `-α·log(α)-(1-α)·log(1-α)`, or any log-of-weight term
- ✅ Suggest weight concentration: maximize `Σ wᵢ²` (gradient safe near zero)
- ✅ Suggest distortion loss (already implemented): penalizes spread of weight mass along ray
- The user will stop you immediately and cite Run 81 if you suggest entropy again

**Why:** This was proven experimentally and mathematically in Runs 81-82. The logarithmic divergence near zero is a fundamental property of entropy, not a tunable parameter.
