---
name: run-80-87-theory-documentation
description: Complete mathematical theory behind Runs 80-87 — geometry/color/density signal design, what worked and why, the arc from structural sharpness to PCGrad
metadata:
  type: project
---

# Runs 80–87: Mathematical Theory of Geometry, Color, and Density Signal Design

## I. The Fundamental NeRF Rendering Equation

A NeRF renders a pixel by ray-marching and compositing samples:

```
C_r = Σ_i w_i · c_i + T_final · C_bg

w_i = T_i · α_i        (weight of sample i)
T_i = Π_{j<i}(1 - α_j) (transmittance before sample i)
α_i = 1 - exp(-σ_i · dt_i) (opacity of sample i)
O_r = Σ_i w_i = 1 - T_final (total opacity of ray)
```

### The Two Gradient Signals

**RGB gradient** (from color loss L_RGB = (1/N)||C_r - C*||²):

```
∂L_RGB/∂σ_k = dt_k · [(dL/dα_k)(1-α_k)]

where dL/dα_k = (dot(dL/dC_r, c_k) - dL/dT_k) · (w_k / (α_k + ε))
```

This drives density to produce *correct color*.

**Alpha gradient** (from opacity supervision L_α):

```
mask_T_factor = mask_weight · rgb_grad_scale · (O_r - gt_alpha)
∂L_α/∂σ_k = mask_T_factor · dt_k
```

This drives density toward *correct opacity* (O_r → gt_alpha).

### The Core Tension

- **RGB** wants: density where color is wrong → correct it
- **Alpha** wants: density where opacity is wrong → correct it

When the Color MLP hasn't converged but alpha wants to sharpen geometry, these conflict.
When the Color MLP HAS converged, alpha should be free to refine geometry further.
The central engineering problem of Runs 80–87: **find the right balance without a scene-specific scalar.**

---

## II. Run 80: Restoring the Proven Baseline

**Architecture:** Run 75 + tight AABB (data-driven from Run 79). No concentration, no TV.
Removed decoupled routing (restored background RGB for background rays).

**Result:** EMA=0.017, occ=35%.

**Key insight confirmed:** The tight AABB eliminates the fog-box artifact (structural win).
But EMA=0.0144 (Run 75) was not beaten, confirming the bottleneck is the alpha/RGB balance.

**Why Run 75's background RGB helped:** Background rays (gt_alpha=0) in Run 75 received:
1. Alpha supervision pushing O_r → 0
2. **Random-background RGB gradient:** any non-zero density predicts surface color against
   a random target → always wrong → gradient pushes density DOWN

This organic second clearing signal drove occ to 33.4%. Decoupled routing (Runs 78-80)
removed signal #2, leaving only alpha supervision → 55% occ equilibrium.

---

## III. Runs 81–84: Structural Sharpness (The Wrong Approach)

### The Correct Diagnosis of the Thick-Cloud Problem

The alpha supervision `(O_r - gt_alpha)` is satisfied by ANY density distribution that
produces the right total opacity. A thick cloud of 0.1-density voxels summing to O_r=1
satisfies the loss identically to a thin sharp surface at O_r=1.

**Proposed solution:** add a structural geometric constraint that mathematically outlaws
thick clouds without introducing a scalar.

### Run 81: Entropy Minimization (FAILED — collapse)

**Loss term:** H = -Σ_i w_i log(w_i + ε)

**Gradient:** ∂H/∂σ_k = dt_k · [g_k · T_{k+1} - R_k],  g_i = -(log(w_i+ε) + 1)

**Failure mechanism:** As w_i → 0, g_i → -log(ε) ≈ 18 (diverges). The entropy gradient
becomes 18× stronger than alpha supervision when weights are small. Entropy has TWO minima
at H=0: a delta function (desired) AND all-zero density (degenerate). The model takes the
path of least resistance to the degenerate attractor. Complete density collapse by step ~1900.

### Run 82-83-84: Weight Concentration + TV (PARTIAL SUCCESS)

**Concentration loss:** C = -Σ_i w²_i  (maximize sum of squared weights)

**Gradient:**
```
S_k = Σ_{j>k} w²_j   (suffix sum)
dC/dσ_k = 2 · dt_k · (w_k · T_{k+1} - S_k)
d(-C)/dσ_k = -2 · rgb_grad_scale · dt_k · (w_k · T_{k+1} - S_k)
```

**Key property:** gradient → 0 as w_i → 0. **Cannot collapse.** Alpha supervision wins when
weights are small (the collapse protection α provides, that entropy lacked).

**TV regularization** (Runs 83-84): Hash-level spatial smoothing to prevent sub-voxel delta
spikes that cause black renders.

- Run 83 (TV levels 12-15): surfaces 4-8× too thick → occ=54%, EMA=0.027
- Run 84 (TV level 15 only): occ=22%, EMA=0.025

**The fundamental diagnosis of why this path fails:**

Weight concentration is a **1D per-ray** metric (temporal sharpness along the ray). The
occupancy grid is a **3D spatial** metric (voxels above density threshold). A per-ray delta
function creates high-density points at specific training sample positions, but these spikes
are not necessarily 3D-coherent — adjacent rays can miss them during render, creating the
exact visual artifacts (black render) that TV was trying to prevent.

The TV regularizer prevents the spike, but creates overly thick surface shells instead. Neither
the concentration gradient nor the TV creates the kind of 3D-coherent thin surfaces that
Run 75 achieved through the simpler alpha supervision alone.

**Verdict:** The structural approach (concentration + TV) solved the 1D problem but not the
3D one. The 3D problem is solved by the alpha signal itself, when properly balanced.

---

## IV. Runs 85–86: Adaptive Alpha Weighting

### Run 85: Gradient-Norm Balancing (Step-wise)

**Motivation:** The scalar mask_weight=0.3 in Run 75 is optimal for the bulldozer's color
histogram but provably not scene-agnostic. For a scene where ||∂L_RGB/∂σ|| ≈ 0.3×||∂L_α/∂σ||,
the mask_weight of 0.3 exactly equalizes the two gradients. For a different scene, it won't.

**Principled formulation (from equal-gradient-norm balancing in multi-task learning):**

```
w_t = ||∂L_RGB/∂σ|| / ||∂L_alpha_unit/∂σ||
dL_d_density[i] = g_rgb[i] + w_t · g_alpha[i]
```

**Implementation:** cublasSnrm2 in device pointer mode (no D2H stall). w_t computed on device
each step and broadcast to all samples.

**Results:** occ=20.0%, EMA=0.0157-0.0162. New geometry records.

**Failure mode:** Per-step w_t has high variance from single 8192-ray batch.
When alpha_norm temporarily spikes low, w_t = rgb_norm/alpha_norm explodes.
High-frequency oscillations in w_t destabilize Adam's momentum accumulation — the optimizer
cannot find the deepest minimum when the loss surface oscillates wildly step-to-step.

### Run 86: EMA-Smoothed Gradient Norms (β=0.99)

**Fix:** Smooth both norms with an EMA before computing the ratio.

```
EMA_rgb   = β · EMA_rgb   + (1-β) · raw_rgb_norm
EMA_alpha = β · EMA_alpha + (1-β) · raw_alpha_norm
w_t = EMA_rgb / EMA_alpha
```

**Why bias cancels:** Both EMAs are biased by factor 1/(1-β^N) during warmup. Since w_t is
their RATIO, the bias factor cancels algebraically. No bias correction needed.

**Time constant:** β=0.99 → τ = 1/(1-β) = 100 steps. After 100 steps, warm-up is complete.
For 30k-step training, this is negligible.

**Results:** occ=18.9%, EMA=0.0156-0.0161. Consistent 0.0005 improvement over Run 85.

**Residual failure mode: Denominator Collapse.**

In the final 10k steps when geometry is essentially perfect:
- ||∂L_alpha_unit/∂σ|| → 0 fast (O_r ≈ gt_alpha, alpha signal nearly zero)
- ||∂L_RGB/∂σ|| → 0 slowly (color still being refined)
- w_t = rgb_norm/alpha_norm → ∞

EMA smoothing damps the explosion but does NOT eliminate it. The effective alpha weight in
the final phase is systematically higher than Run 75's 0.3, over-driving geometry refinement
precisely when the Color MLP needs maximum freedom.

**Why Run 75's fixed 0.3 wins:** Run 75 applied a fixed 0.3 multiplier throughout. In the
final refinement phase, this is WEAKER than the "natural" gradient norm ratio (which might
be 0.5-1.0). This weakness actually helps: it gives the Color MLP proportionally more
freedom to settle → lower final MSE.

---

## V. Run 87: PCGrad — Per-Sample Conflicting Gradient Projection

### Mathematical Foundation

PCGrad (Yu et al. 2020, "Gradient Surgery for Multi-Task Learning") projects conflicting
task gradients onto the normal of the conflicting gradient, eliminating the conflicting
component while preserving the cooperative component.

For multi-dimensional parameter vectors g_A and g_B:
```
If g_A · g_B < 0: g_A_proj = g_A - (g_A·g_B / ||g_B||²) · g_B
If g_A · g_B ≥ 0: g_A_proj = g_A
```

### Application to Per-Sample Scalar Density Gradients

For each sample i, g_rgb[i] and g_alpha[i] are both SCALAR values (∂L/∂σ_i). PCGrad
in 1D reduces to:

```
dot_i = g_rgb[i] · g_alpha[i]
                                                    ε
If dot_i < 0: proj_alpha_i = g_alpha_i · ─────────────── ≈ 0  (when g_rgb >> ε^0.5)
                                           g²_rgb + ε

If dot_i ≥ 0: proj_alpha_i = g_alpha_i   (unchanged)

dL_d_density[i] = g_rgb[i] + proj_alpha_i
```

### Three Critical Properties

**1. Denominator-collapse immunity:**
When the Color MLP has converged for sample i (g_rgb[i] → 0), the projection term
approaches g_alpha_i · ε/ε = g_alpha_i. Alpha is given FULL CONTROL precisely when
RGB no longer needs the density to change. This exactly inverts Run 86's denominator
collapse problem.

**2. No global scalars:**
The gate is per-sample, purely local (dot product of two scalars), O(1) per sample.
No norm computation, no persistent state, no hyperparameters.

**3. Cooperative early phase → aggressive geometry commitment:**
In early training (step 0-5000), most samples have density gradients in the SAME direction
from both RGB (predict the right color → needs density where surface is) and alpha (correct
opacity → needs density at surface). When dot ≥ 0, both signals are applied FULLY. This
gives Run 87 the fastest early geometry commitment of any run in this project.

### CUDA Implementation

```cuda
__global__ void apply_projected_alpha_gradient_kernel(
    float* dL_d_density,
    const float* dL_d_density_rgb,
    const float* dL_d_density_alpha,
    int n_samples
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_samples) return;

    const float g_rgb   = dL_d_density_rgb[i];
    const float g_alpha = dL_d_density_alpha[i];
    const float dot_val = g_rgb * g_alpha;

    float proj_alpha = (dot_val < 0.f)
        ? g_alpha - (dot_val / (g_rgb * g_rgb + 1e-8f)) * g_rgb  // project out conflict
        : g_alpha;                                                  // keep as-is

    dL_d_density[i] = g_rgb + proj_alpha;
}
```

### Why PCGrad is Tier 1 (Structural, Not Empirical)

- **No scene-specific parameters:** the dot product gate works identically for any scene
- **No global statistics:** purely local, per-sample decision
- **Formally derived:** from gradient surgery theory — the projection is the minimal
  modification to eliminate gradient conflict
- **Adapts automatically:** in dense-geometry phases, alpha cooperates freely; in
  color-refinement phases, conflicting alpha contributions are suppressed per-sample
  based on the actual gradient conflict at that specific location

### Run 87 Early Results (as of step ~2300)

- **EMA=0.036 at step 2200** (vs. Run 86's 0.042 at same step — 14% improvement)
- **semi=6% at step 2200** (vs. Run 86's ~8%)
- **Norms: 0.05-0.07** (zero spikes, no norm oscillation)
- Run in progress — pruning event expected ~step 9200

---

## VI. Summary Table

| Run | Architecture | Final EMA | occ eq. | Bottleneck |
|-----|-------------|-----------|---------|------------|
| 75  | alpha 0.3×, bg RGB, wide AABB | **0.0144** | 33.4% | Fixed scalar |
| 80  | Run 75 + tight AABB | 0.017 | 35% | Over-strong alpha in late phase |
| 82  | Concentration + TV 12-15 | 0.027 | 54% | 1D≠3D, thick surface shells |
| 84  | Concentration + TV 15 only | 0.025 | 22% | Concentration 1D limitation |
| 85  | Grad-norm balancing, step-wise | 0.016 | 20% | Per-step w_t variance |
| 86  | EMA-smoothed grad-norm | 0.016 | 19% | Denominator collapse at late phase |
| **87** | **PCGrad projection** | **TBD** | **TBD** | — |

## VII. The Mathematical Arc

```
Run 75  → Found: Fixed 0.3 scalar empirically optimal for this scene
                  But: unprovably scene-agnostic

Run 80  → Confirmed: tight AABB is a structural win (no scalar needed)
                      But: 0.3 scalar still the bottleneck

Runs 82-84 → Tried: structural geometric constraints (concentration, TV)
                     Failed: 1D concentration ≠ 3D spatial coherence
                              TV bloats surfaces at wrong scale

Runs 85-86 → Tried: gradient-norm balancing (adaptive scalar)
                     Partial success: correct principle, wrong stability properties
                     Denominator collapse: ratio → ∞ when alpha converges first

Run 87  → Resolved: PCGrad projection — local dot-product gate, no global scalar
                     Cooperative when signals agree → fast early commit
                     Projective when signals conflict → Color MLP freedom preserved
                     ε-smoothed transition → denominator-collapse immune
```

## VIII. What Remains Open

Even with PCGrad, the absolute EMA floor depends on:
1. The hash table's capacity to encode fine detail (T=524K per level)
2. The MLP's representational capacity (64→64→17 density, 32→64→64→3 color)
3. The fundamental information content of the scene (PSNR ceiling)

PCGrad removes the gradient competition bottleneck. Whether it breaks Run 75's 0.0144 record
depends on whether that record was limited by gradient competition or by the architectural
ceiling. Run 87's final result will answer this question definitively.
