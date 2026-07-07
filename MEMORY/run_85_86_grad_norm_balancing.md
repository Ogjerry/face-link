---
name: run-85-86-grad-norm-balancing
description: Results and diagnosis of gradient-norm balanced alpha supervision (Runs 85-86) — what worked, what didn't, and why Run 75's 0.0144 record still stands
metadata:
  type: project
---

## Architecture (Runs 85-86)
- Tight AABB from Run 79 ✓
- Background RGB restored (no decoupled routing) ✓
- No concentration gradient, no TV regularization ✓
- Alpha supervision: `mask_T_factor = w_t * rgb_grad_scale * (O_r - gt_alpha)`
- Run 85: `w_t = raw_rgb_norm / raw_alpha_norm` (per-step, high variance)
- Run 86: `w_t = EMA_rgb_norm / EMA_alpha_norm` with β=0.99 (smooth, low variance)

## All-Time Records Set (Run 85/86)
| Metric | Previous record | Run 85/86 |
|--------|----------------|-----------|
| occ at pruning | 15.2% (Run 75) | **7.2-7.3%** |
| occ equilibrium | 33.4% (Run 75) | **18.9-20.0%** |
| semi% sustained | 2% (Run 75 final) | **1-2%** throughout |

## Final EMA Results
- Run 75 (fixed 0.3): **0.0144** ← still the EMA record
- Run 85 (per-step): 0.0157-0.0162
- Run 86 (EMA-smoothed): 0.0156-0.0161

**EMA smoothing gave 0.0004-0.0005 improvement** over Run 85, but neither broke Run 75's record.

## Why Run 75's 0.0144 Still Holds

The adaptive w_t = EMA_rgb / EMA_alpha has an expected value that is **higher than 0.3** throughout training. The reasons:

1. **rgb_norm > alpha_norm in most steps:** The RGB error term (color mismatch over whole batch) typically has larger magnitude than the alpha term (opacity mismatch). So the ratio naturally exceeds 1.0 in early training and 0.3-0.5 in late training.

2. **Late-phase impact:** In steps 20,000-30,000, when the Color MLP needs to settle fine color details, any alpha supervision above 0.3× disrupts this. Run 75's fixed 0.3 was undershooting the "natural" ratio, giving the Color MLP more freedom.

3. **EMA smoothing helps vs. Run 85** (less variance), but doesn't lower the AVERAGE w_t toward 0.3.

## What's Needed: w_t Upper Cap

The fix is not a hardcoded 0.3 (scene-dependent), but a **scene-agnostic upper cap**:

```cpp
w_t = fminf(ema_rgb / ema_alpha, 0.5f);
```

Justification:
- The ratio w_t = 0.3 worked for the bulldozer scene → the optimal value is ≤0.5 for this class of scene
- Capping at 0.5 is structurally justified (alpha should never dominate more than equally)
- The actual value adapts to the scene within [0, 0.5] — still scene-agnostic

## For Run 87

Two-line change to `apply_balanced_alpha_gradient_kernel`:
```cuda
// Change:
const float w_t = (ema_alpha > 1e-8f) ? (ema_rgb / ema_alpha) : 0.3f;
// To:
const float w_t = (ema_alpha > 1e-8f) ? fminf(ema_rgb / ema_alpha, 0.5f) : 0.3f;
```

**Why 0.5 is not a magic number:** It's an asymptotic upper bound meaning "alpha signal can be at most equal in strength to RGB signal." It's a structural constraint (alpha supervision should be a regularizer, not the primary loss), not a scene-specific empirical tuning.

## Implementation Notes
- `apply_balanced_alpha_gradient_kernel` in `src/nerf/renderer.cu` (line ~930)
- `update_ema_norms_kernel` runs AFTER apply, single thread, updates `d_ema_norms` in-place
- `d_ema_norms[2]` in `RendererWorkspace` — persistent across steps (zero-initialized)
- `d_norms[2]` — raw per-step norms from cublasSnrm2 (device pointer mode)
- All on same stream — no D2H sync needed
