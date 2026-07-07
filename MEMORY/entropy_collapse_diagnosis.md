---
name: entropy-collapse-diagnosis
description: Why entropy minimization collapsed density to zero in Runs 81-82, and the correct fix with weight concentration gradient
metadata:
  type: project
---

## The Goal
Replace the arbitrary `mask_weight` scalar with a Tier 1 structural loss that forces the NeRF weight distribution to a delta function (sharp surface), eliminating thick point clouds.

## Run 81 — Pure Entropy (COLLAPSED)
**What was tried:** `H = -Σ wᵢ log(wᵢ + ε)`. Applied alone (no alpha supervision) to foreground rays.

**Why it collapsed:** Entropy has TWO minima — both have H = 0:
1. **Delta function:** one wᵢ ≈ O_r, all others ≈ 0 ← DESIRED
2. **All-zero density:** all wᵢ = 0, O_r = 0 ← DEGENERATE ATTRACTOR

Without alpha supervision providing a restorative force, the network took the path of least resistance to the degenerate minimum. Density collapsed to zero by step ~1900.

## Run 82 (first attempt) — Entropy + Alpha Supervision (STILL COLLAPSED)
**What was tried:** Added alpha supervision `mask_grad = rgb_grad_scale * (O_r - gt_alpha) * dt` alongside entropy.

**Why it still collapsed:** The entropy gradient DIVERGES as wᵢ → 0:
```
g_i = dH/dwᵢ = -(log(wᵢ + ε) + 1) → log(1/ε) ≈ 18  as wᵢ → 0
```

Magnitude comparison at wᵢ → 0:
- Entropy gradient per sample: `rgb_grad_scale × 18 × dt`
- Alpha supervision per sample: `rgb_grad_scale × |O_r - gt_alpha| × dt ≤ rgb_grad_scale × 1 × dt`
- **Entropy is 18× stronger than alpha at worst case — it always wins.**

Alpha supervision is bounded by O_r ∈ [0,1]. Entropy gradient is unbounded as wᵢ → 0. Collapse is **mathematically inevitable** regardless of alpha supervision strength.

## The Correct Sharpness Measure: Weight Concentration

**Loss:** Minimize `-C` where `C = Σ wᵢ²` (maximize sum of squared weights).

**Why this works:** A delta function (one wₖ = O_r, rest = 0) maximizes C; a thick cloud (uniform wᵢ = O_r/N) minimizes it. Same sharpness goal as entropy.

**Critical property:** `gradient ∝ wᵢ` — goes to ZERO as wᵢ → 0. Cannot collapse density.

**Gradient derivation (chain rule):**
```
S_k = Σ_{i>k} wᵢ²           (suffix sum of squared weights, accumulated backward)
dC/dσ_k = 2·dt_k·(w_k·T_{k+1} - S_k)
d(-C)/dσ_k = -2·dt_k·(w_k·T_{k+1} - S_k)   ← injected as loss gradient
```

**Implementation in `compute_backward_initial_grads_kernel`:**
```cpp
float S = 0.f;  // suffix sum Σ_{j>k} w_j²
// (backward loop, i from n_samples-1 to 0)
if (is_foreground) {
    const float T_k1 = T_next[i];  // precomputed in forward pre-pass
    conc_grad = -2.f * rgb_grad_scale * dt_i * (wi * T_k1 - S);
    S += wi * wi;  // accumulate AFTER using S
}
dL_d_density[s_idx] += dL_si + mask_grad + conc_grad;
```

**Why concentration + alpha supervision work together without collapse:**
- Alpha supervision: `rgb_grad_scale × (O_r - gt_alpha) × dt` → bounded, pulls density toward target
- Concentration: `2 × rgb_grad_scale × wᵢ × dt × ...` → goes to zero as wᵢ → 0
- At wᵢ → 0: concentration vanishes, alpha supervision dominates → restorative force prevents collapse ✓
- At wᵢ → large (sharp surface): concentration reinforces it, alpha satisfied ✓

## Current Code State (Run 82 corrected)
The kernel in `src/nerf/renderer.cu` (`compute_backward_initial_grads_kernel`) has:
- Pre-pass computes `T_next[256]` (T_{k+1} for each sorted sample position)
- Backward loop has: `dL_si + mask_grad + conc_grad` per sample
- Concentration applied to foreground rays only (`is_foreground = gt_alpha > 0`)
- Alpha supervision applied to ALL rays (background clearing)

## What to Test Tomorrow
Launch Run 82 and monitor:
1. **Step 2000:** alpha mean should be > 0 (no collapse). Norm should be 0.5-1.5.
2. **Step 5000:** EMA should be dropping from ~0.15 toward 0.10
3. **Semi%:** Should be LOWER than Run 80's 3% — concentration forces sharper weight peaks → less semi-transparent voxels
4. **occ%:** Should settle lower than Run 80's 35% — sharper surfaces occupy fewer voxels

## Why: **Entropy diverges at zero; Concentration vanishes at zero. That's the whole difference.**
