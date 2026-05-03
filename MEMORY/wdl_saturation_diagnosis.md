---
name: WDL Saturation — Full Diagnosis & Fix History
description: Complete trace from WDL one-sided loss discovery through Runs 28-30 fixes, to prevent re-diagnosing the same root cause
type: project
---

# WDL Saturation Trap — Full Diagnosis & Fix History

## The Core Problem

The WDL (Weight Distribution Loss) is **one-sided**: gradient fires only when the proposal
UNDER-covers the main distribution. There is no loss penalizing over-coverage.

Once the proposal saturates (all coarse samples opaque), a second failure mode compounds it —
the **chain-rule collapse**:

```
dL/d_sigma_j = dL/dw_j  *  dw_dsigma
                            ^^^^^^^^^^^
               dw_dsigma = T_j * (1 - alpha_j) * dt_j
```

When alpha→1 for all bins: `(1 - alpha_j) → 0` for ALL bins simultaneously.
The existing `T_FLOOR=1e-3` only fixes the T_j half; (1-alpha) is still zero.

**Result**: Every gradient pathway to the proposal goes to zero. The proposal is
permanently stuck at mean_alpha=1.000. No signal can escape.

## Why Run 21 Worked (The Baseline)

Run 21 achieved 99% opaque at step 800 with proposal mean=0.321 (not saturated).
The gate `train_proposal = (plateau_drop_count > 0)` **disabled WDL backward until ~step 3500**.
The proposal forward pass still ran (random importance sampling from init), but the proposal
weights never updated. Random sampling = diverse positions = main network could find surfaces.

The geometry formed WITHOUT a trained proposal, purely from the main network + random sampling.

## Why Enabling train_proposal=true from Step 0 Causes Saturation

With WDL backward active from step 0 and the main network in diffuse-fog mode
(every position has some weight), WDL pushes the proposal to match:
"all positions have weight" → proposal density rises everywhere → saturation.

The one-sided loss has no mechanism to stop this. Once saturated, WDL gradient = 0.

## Run Timeline

### Run 28 (first run with train_proposal=true)
- Proposal bias: -1.5 (main MLP bias, may have been shared)
- train_proposal=true from step 0
- **Saturation**: step ~1300-1400, mean_alpha=1.000
- **Consequence**: Fine samples cluster at t_min (first saturated bin eats all transmittance →
  CDF degenerate → all 128 fine samples at near-camera depth)
- Main network geometry collapses: opaque 7% → 2%
- Recurring density norm spikes: 106K (step 2930), 9433 (step 3730), 195K (step 4230)
- **Fix attempted**: Add anti-saturation gravity

### Run 29 (gravity=1e-3, uniform)
- Proposal bias: -3.0 (already set in ProposalNetwork constructor)
  - Starting accumulated alpha: ~27% (vs ~76% with bias=-1.5)
  - Still saturated by step 1300-1400 despite lower start
- Gravity: `GRAVITY_LAMBDA=1e-3`, applied as `dL_d_sigma += 1e-3 * alpha_arr[j]`
- **Why 1e-3 failed**:
  - Individual per-bin alphas ≈ 0.07 (not 1.0 — "mean=1.0" is ACCUMULATED, not per-bin)
  - Effective gravity per bin: 1e-3 × 0.07 = **7e-5**
  - Adam v-buffer momentum from prior WDL updates: much larger
  - 7e-5 cannot overcome accumulated Adam momentum → proposal stays saturated
- PROP_DENS_GRAD frozen at rms=1.3-1.6e-4 for 2600+ steps after saturation
- opaque peaked at 6% (step 2000), eroded to 1% by step 3700
- Density spikes recurring: 31K (step 2030), 2834 (step 2680), 5704 (step 4480)

### Run 30 (adaptive gravity — current)
- Proposal bias: -3.0 (unchanged, already correct)
- **Adaptive gravity** (renderer.cu, after chain-rule loop):
  ```cuda
  for (int j = 0; j < n_coarse; j++) {
      const int s_idx = cinfo.sample_start_idx + j;
      const float gravity_weight = (alpha_arr[j] > 0.5f) ? 1e-2f : 1e-3f;
      dL_d_proposal_density[s_idx] += gravity_weight * alpha_arr[j];
  }
  ```
- **Why 1e-2 for alpha>0.5**:
  - At alpha=0.7 (moderately saturated bin): gravity = 1e-2 × 0.7 = **7e-3**
  - This is comparable to the WDL gradient magnitude during active learning (~6e-3)
  - Strong enough to counteract Adam momentum and prevent further saturation
  - At alpha≤0.5 (unsaturated): gravity = 1e-3 × alpha ≤ 5e-4 → negligible vs WDL → won't
    interfere with WDL shaping the distribution pre-saturation

## Key Diagnostics to Watch

| Metric | Healthy | Saturated |
|--------|---------|-----------|
| PROP_ALPHA mean | <0.5, growing slowly | 1.000, frozen |
| PROP_ALPHA opaque(>0.5) | 0/6144 early | 6144/6144 |
| PROP_DENS_GRAD rms | >1e-3 | <2e-4 (gravity floor only) |
| PROP_DENS_GRAD max | varies widely | capped at 1e-3 (gravity ceiling) |
| opaque% | growing toward 90%+ | eroding, <10% |
| Density norm spikes | one small spike ~step 680 | recurring large spikes 10K-200K |

**The max=1.000e-03 cap** in PROP_DENS_GRAD is a fingerprint of gravity-only signal
(no WDL contribution). When max > 1e-3, WDL is firing — proposal is in healthy learning mode.

## What NOT to Do

1. **Do not increase train_proposal delay to step 3500** — geometry forms before plateau fires,
   so proposal never gets trained during critical window. Random sampling works but is suboptimal.

2. **Do not use uniform gravity=1e-3** — per-bin alphas ~0.07 make effective gravity 7e-5,
   invisible to Adam. Proved in Run 29 (2600 steps at saturation with no recovery).

3. **Do not apply gravity in w_prop space** — at saturation w_prop collapses to [1,0,...,0],
   leaving bins 1..127 with zero gravity. Must use alpha_arr[j] which is pre-normalization.

4. **Do not rely on entropy regularization alone** — entropy term also goes through the
   chain rule `dw_dsigma = T*(1-alpha)*dt → 0` at saturation. Same failure mode as WDL.

5. **Do not add T_FLOOR without ALPHA_CEIL** — T_FLOOR=1e-3 only fixes one half of dw_dsigma.
   (1-alpha) is independently zero at saturation. Both must be addressed, OR bypass via gravity.

## File Locations

- Gravity patch: `src/nerf/renderer.cu`, inside `compute_wdl_proposal_backward_kernel`,
  after the chain-rule loop (search "Anti-saturation gravity")
- Proposal bias: `src/nerf/mlp.cu`, `ProposalNetwork::ProposalNetwork()`, line ~1550
  (`set_bias_kernel(..., -3.0f, D_out)`)
- WDL kernel: `src/nerf/renderer.cu:1026`, `compute_wdl_proposal_backward_kernel`
- Entropy regularization: `renderer.cu:1114-1129` (exists but ineffective alone at saturation)
