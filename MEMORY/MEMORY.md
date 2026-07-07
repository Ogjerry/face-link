# Project: CUDA Instant-NGP NeRF

## Build
- `PATH=/usr/local/cuda-13.0/bin:/usr/bin:$PATH make USE_CUTLASS=1`
- Binary: `./nerf_app`

## Key Architecture
- Hash encoding: 16 levels, F=4, T=524288, 33M params
- Density MLP: 64→64→17, Color MLP: 32→64→64→3
- SUB_BATCH_SIZE: 8192 rays (vs 262k in original Instant-NGP)

## Bugs Fixed (across sessions)
1. **Sign bug in transmittance gradient** (`renderer.cu:783`): had `-` instead of `+`
2. **Loss not normalized by batch size**: Added `rgb_grad_scale = 1/SUB_BATCH_SIZE`
3. **AGC too aggressive**: Original lambda=0.1 clipped hash grads to 0.001 (params ~0.01)
4. **Huber loss delta=0.1 starved hash encoding** (`renderer.cu:912-945`):
   - **What Huber loss is**: Robust loss that combines MSE (for small errors) and L1 (for large errors). Switches at threshold `delta`. For |error| ≤ delta: loss = 0.5×error², gradient = error. For |error| > delta: loss = delta×(|error| - 0.5×delta), gradient = ±delta (clamped).
   - **Why it was used initially**: Prevents outliers from dominating gradients. Common in robust estimation, NeRF papers often use delta=0.1.
   - **The problem**: Early training errors are HUGE (0.5+ per RGB channel). Hash encoding (33M params, starting random) needs strong gradient signals to learn spatial structure. With delta=0.1, all errors > 0.1 get the SAME gradient magnitude (±0.1), regardless of whether error is 0.2 or 0.9. This **flattens the learning signal** - hash can't distinguish "very wrong" from "slightly wrong".
   - **Why it starved hash specifically**: MLP has strong structural priors (dense layers, relu) so it learns coarse structure even with weak gradients. Hash encoding has NO structural prior - it's just a lookup table that must learn everything from gradients. Weak gradients → hash stays random → MLP learns alone → mediocre results.
   - **Fix: Switch to pure MSE**: gradient = error (no capping). Large errors (0.5) → large gradients (0.5). Hash gets strong signals proportional to error magnitude → learns spatial structure in ~1000 steps.
   - **Trade-off**: MSE is less robust to outliers (one bad pixel can produce huge gradient). But for NeRF training with clean synthetic data, outliers are rare. The benefit (faster hash learning) outweighs the risk.
   - **Implementation**: Switched from Huber to pure MSE at renderer.cu:908-928. Removed 40+ lines of Huber branching logic, replaced with simple `grad = diff`.
5. **Weight scaling 0.1x/0.01x**: Attenuated backward gradient 10-100× to hash. Removed.
6. **Training instability after 1000 steps**: Hash LR too high for 8k batch → gradient spikes
7. **Distortion loss destabilizing hash at step 3000**: `get_distortion_weight()` returned >0 at step 3000. Backward kernel divides by `weight_sum` (clamped 1e-5), amplifying gradients ~100,000× for semi-transparent rays. Disabled until basic convergence achieved.
8. **OOM from occupancy grid temp buffers**: Made CudaDeviceBuffer locals `static` in `occupancy_grid.cu`
9. **Alternating black/random bg caused loss oscillation 0.03-0.94**: Odd steps=black, even=random. Contradictory gradient signals. Fixed: use consistent white bg (matches lego dataset).
10. **Positive density bias (+0.1) created opaque fog**: exp(0.1)=1.1 density everywhere → transmittance=2e-6 after 256 samples. Fog occluded bulldozer, stealing gradient signal. Fixed: bias=-1.0 → exp(-1)=0.37, starts semi-transparent.
11. **Double exp() in renderer**: MLP's `prepare_color_input_and_activate_density_kernel` (mlp.cu:379) already applies `exp()` to raw density before storing into `d_all_raw_densities` (misleading name - it's activated, not raw). Adding another `exp()` in renderer composite kernels gave `exp(exp(bias))` ≈ 1.0 for any reasonable bias, creating inescapable fog. Fix: renderer uses density directly from buffer (already positive/activated). MLP backward (mlp.cu:857-867) handles exp() chain rule internally.

## Key Lessons
- Hash gradient L2 norm over 33M params can be ~0.01 and still mean meaningful per-entry learning (Adam normalizes per-parameter)
- With small batch (8k vs 262k), scale LR by ~1/sqrt(batch_ratio) ≈ 1/5.7
- Per-entry gradient clamp (±0.01) prevents catastrophic gradient spikes without AGC's over-suppression
- Removing weight scaling improves early learning but needs LR reduction for stability
- The model can learn bulldozer shape from MLP alone in ~1000 steps, but hash needs to co-learn for refinement
- **Distortion loss is a refinement technique, not needed for convergence. Adding auxiliary losses that divide by weight_sum can amplify gradients for low-opacity rays by orders of magnitude.**
- **Background color must match dataset.** Alternating bg colors creates contradictory gradients: model learns dark colors for black-bg steps, then fails on white-bg rendering.
- **Positive density bias creates an occluding fog trap.** With exp() activation, initial density > 1 means the fog consumes all transmittance before reaching the actual surface, preventing the surface from receiving gradient signal.
- **Know which buffer is raw vs activated.** `d_all_raw_densities` is misleadingly named — MLP stores `exp(raw)` there. Renderer must NOT apply exp() again. MLP backward handles the exp() chain rule internally (mlp.cu:857-867).

12. **Occupancy grid warmup prevented pruning**: During warmup (500 grid updates = 8000 steps!), `decay=1.0` and `atomicMax` meant density could only increase. Grid stayed 100% occupied forever. With bias=0, model collapsed to "predict white" attractor by step 1400 since all 256 samples spread through empty space. Fix: always use decay=0.95, reduced warmup to 16 updates (256 steps), and separated warmup count from skip-activation step.

## Key Lessons (continued)
- **Occupancy grid MUST decay during warmup.** Without decay, atomicMax makes density monotonically increasing → 100% occupied forever. The original Instant-NGP always decays.
- **Warmup count vs skip-activation are separate concerns.** Warmup controls how many grid updates evaluate ALL voxels. Skip-activation controls when the grid is used for ray skipping. Old code conflated these with one 500-value constant.

13. **Density erosion after convergence**: Model achieves best quality at ~3600 steps but then progressively erases density (opaque 100%→76%, semi 0%→20%). Root cause: LR decayed over MAX_STEPS=30000, so at step 3600 LR was still 73% of peak. With 8k batch + random bg, high noise + near-optimum = destructive updates. Fix: LR_DECAY_STEPS=10000 (LR at 35% by step 3600, 3.3% by step 10000).
14. **LR_DECAY_STEPS=10000 caused blurriness**: Faster decay prevented hash from learning fine spatial details. Hash needs high LR (~70-80% peak) in first 3000-4000 steps. Fix: step drop schedule — use original slow decay (30000 steps) for sharp features, then 5x LR drop at step 4000 for stability.

## Key Lessons (continued 2)
- **Decouple LR decay from total training steps.** With small batch, model converges early but LR schedule designed for 30k steps keeps LR high, causing noise-driven erosion.
- **Adam near optima**: signal gradients ≈ 0 but Adam normalizes per-parameter, so even tiny noisy gradients produce full step sizes. Must lower LR to prevent random walk.
- **Step LR schedule > continuous decay for small batch.** Hash needs high LR to encode fine details, but high LR causes erosion after convergence. A step drop at convergence gives both sharp features AND stability.

15. **Hardcoded step drop at 4000 was too late**: Training log showed erosion started at step 2900, but hardcoded LR drop happened at step 4000. Not scene-agnostic — different scenes converge at different steps. Fix: ReduceLROnPlateau with patience=500, factor=0.2, min_delta=0.005, max 3 drops, min_step=1500.

## Key Lessons (continued 3)
- **ReduceLROnPlateau is scene-agnostic.** Monitors EMA loss and reduces LR when improvement stalls, adapting to any convergence timeline. Bulldozer plateau detected at step 2030 (not 4000), preventing erosion completely. Opaque density stayed 98-99% through 10000 steps.
- **Hardcoded schedules are brittle.** Step drop at 4000 works for bulldozer but fails for scenes that converge earlier/later. Instant-NGP doesn't need special scheduling because 262k rays/batch = low gradient noise.

## Understanding the Diagnostics

### Density Metrics (main.cu:1078-1107)
Per-ray alpha tracking reveals density distribution quality:
- **opaque** (alpha > 0.9): Rays that hit solid surfaces cleanly. Should be ~95-99% for good geometry.
- **semi** (0.1 ≤ alpha ≤ 0.9): Partial occlusion (edges, thin structures). Too high = blurry/foggy.
- **transparent** (alpha < 0.1): Rays see mostly background. Low % means good coverage.
- **color_all**: Average RGB across all 8192 rays in batch. Tracks overall scene brightness.
- **color_opaque**: Average RGB for only opaque rays (alpha > 0.9). Reveals true surface colors without background contamination.

**Why these matter:**
- Erosion signature: opaque% drops (99→76%), semi% rises (1→20%). Density dissolving into fog.
- Convergence signature: opaque% stabilizes high (98-99%), semi% stays low (1-2%). Sharp geometry learned.
- If color_opaque differs significantly from color_all, background is contaminating the signal.

### Occupancy Grid (occupancy_grid.cu:225-253)
Spatial acceleration structure for ray marching:
- **Update**: After decay × old_density, query MLP at voxel center, atomicMax the result into grid
- **Threshold**: If density > threshold (typically 0.01), mark voxel as occupied in bitfield
- **Bitfield**: uint32 array where each bit = one voxel. Fast lookup during ray marching to skip empty space.
- **occ%**: Percentage of voxels with density > threshold. Tracks how "filled" the scene is.
  - 100% during warmup without decay = grid can't prune, model spreads density everywhere
  - ~30-50% after warmup = good pruning, model concentrates density where objects are

## The Erosion Mechanism Explained

**Why density erodes after convergence (bug #13):**
1. Model converges at ~3600 steps (EMA loss plateaus, geometry looks good)
2. Signal gradients ≈ 0 near optimum, but gradient noise from small batch (8k rays) remains high
3. Adam normalizes per-parameter: `update = LR × sign(gradient) / sqrt(variance)`
   - Even tiny noisy gradients → full step sizes in random directions
4. With LR still high (73% peak at step 3600 due to 30k decay schedule), noise-driven updates overpower signal
5. Random walk: parameters drift away from optimum, density dissolves from sharp (opaque=99%) to fog (opaque=76%, semi=20%)

**Why ReduceLROnPlateau fixes it:**
- Detects when EMA loss stops improving (patience=500 steps, min_delta=0.005)
- Reduces LR by 5x immediately when plateau detected
- Adaptive: catches plateau whenever it happens (step 2030 for bulldozer, not hardcoded 4000)
- Prevents noise-driven random walk by lowering LR before erosion starts

## Background Color Effects

**Negative density bias + white background = splash nebula:**
- Negative bias (e.g., -1.0) → exp(-1)=0.37 → model starts semi-transparent everywhere
- If training bg doesn't match rendering bg:
  - Train with random bg → model learns to be transparent where no object
  - Render with white bg → transparent regions show white artifacts (splash nebula effect)
  - Or vice versa: train with white, render with black → black splotches
- **Fix**: Training bg must match intended rendering bg. Random bg during training forces model to learn proper transparency for ANY bg color.

**Why alternating bg causes oscillation (bug #9):**
- Odd steps: black bg → model learns dark colors minimize loss
- Even steps: random/white bg → model learns bright colors minimize loss
- Contradictory gradients → loss oscillates 0.03-0.94, no convergence

## Batch Size and Gradient Noise

**Why larger batch reduces noise:**
- Gradient estimate: `∇L = (1/N) Σ ∇L_i` where N = batch size
- Variance of estimate: `Var(∇L) ∝ 1/N`
- Standard deviation (noise): `σ ∝ 1/sqrt(N)`

**Instant-NGP vs our implementation:**
- Instant-NGP: 262,144 rays/batch
- Our impl: 8,192 rays/batch
- Ratio: 262k / 8k = 32.75×
- Noise ratio: sqrt(32.75) ≈ **5.7× higher gradient noise**

**Why this matters:**
- Higher noise → need lower LR for stability (we use 1e-2 vs Instant-NGP's likely ~5e-2)
- Higher noise → need adaptive LR scheduling (ReduceLROnPlateau) to prevent erosion near optimum
- Alternative: increase HASH_ACCUM_STEPS from 8 to 32 → effective batch 262k → match Instant-NGP noise level

## Potential Next Steps for Image Quality

**Reduce gradient noise (most impactful):**
1. **Increase HASH_ACCUM_STEPS to 16 or 32**: Accumulate hash gradients over multiple batches before updating
   - 32 steps × 8k rays = 262k effective batch size → match Instant-NGP noise level
   - May allow higher base LR, faster convergence, sharper details
   - Trade-off: 4× slower training (32 forward passes per update)

2. **EMA weights for inference**: Maintain exponential moving average of parameters (decay=0.999)
   - Smooths out noise-driven parameter oscillations
   - Improves render quality without retraining
   - Common in Instant-NGP, StableDiffusion, etc.

**Refinement after convergence:**
3. **Enable distortion loss at step 5000+**: After basic geometry converges, distortion loss refines edges
   - Encourages sharp depth transitions (penalizes "fog" between surfaces)
   - Only safe after convergence — destabilizes learning if enabled too early (bug #7)

4. **Increase hash table size**: T_per_level from 1<<19 (512K) to 1<<20 (1M entries)
   - Better collision resistance → finer spatial details
   - 2× memory usage (~4GB total)
   - Diminishing returns — 512K already pretty good

**Hyperparameter tuning:**
5. **Density bias sweep**: Try -0.5, 0.0, +0.5 to see optimal transparency/opacity trade-off
   - Current +0.1 gives dense fog start (exp(0.1)=1.1) but strong gradients
   - Negative bias starts transparent, may learn faster but needs more steps to fill in

6. **Background strategy**: Experiment with white-only, black-only, or random-with-higher-weight-white
   - Random bg is good regularization but may slow convergence slightly
   - White bg matches lego dataset ground truth

7. **Grid threshold tuning**: Lower occupancy threshold (0.01 → 0.005) to keep more "borderline" voxels
   - May improve fine detail capture (thin structures, edges)
   - Trade-off: more samples → slower rendering

## FINAL DERIVATION: mask_weight = 1/L_ray (the complete proof)
- [lray_derivation_final.md](lray_derivation_final.md) — full dimensional mismatch proof, derivation, validation, 20-run summary table

## Ray-Length Normalization — Run 94 (1/L_ray coupling constant)
- [run_94_lray_normalization.md](run_94_lray_normalization.md) — mask_weight=1/L_ray proven scene-agnostic; occ=27.3% (matches Run 75 level); EMA=0.0161; 0.0017 gap vs. 0.0144 explained

## Run 80-87 Theory (Full Mathematical Arc)
- [run_80_87_theory_documentation.md](run_80_87_theory_documentation.md) — Complete math: NeRF rendering eq, RGB/alpha gradient signals, why entropy collapses, why concentration fails in 3D, grad-norm balancing, PCGrad projection derivation

## Grad-Norm Balancing (Runs 85-86)
- [run_85_86_grad_norm_balancing.md](run_85_86_grad_norm_balancing.md) — occ records 18.9%, EMA floor 0.016; why 0.3 still wins; cap fix for Run 87

## Concentration + TV Diagnosis (Runs 82–84)
- [concentration_tv_diagnosis.md](concentration_tv_diagnosis.md) — Why 55% occ equilibrium persists; why decoupled routing removed the random-bg background clearing that gave Run 75 its 33.4% occ; path to Run 85

## ❌ FORBIDDEN: Entropy Loss as Geometry Sharpness Term
- [forbidden_entropy_loss.md](forbidden_entropy_loss.md) — **NEVER suggest** `-Σw·log(w)` or `-α·log(α)-(1-α)·log(1-α)`. Gradient diverges 18× at zero → degenerate all-zero attractor. Fatal in Runs 81-82. Use weight concentration (`Σwᵢ²`) instead.

## Entropy Collapse Diagnosis (Runs 81-82)
- [entropy_collapse_diagnosis.md](entropy_collapse_diagnosis.md) — Why entropy + alpha supervision still collapses, and the correct fix (weight concentration gradient)

## WDL Saturation Bug — Complete History
**Full diagnosis in**: [wdl_saturation_diagnosis.md](wdl_saturation_diagnosis.md)

**Short summary of the trap** (Runs 28–29):
- One-sided WDL pushes proposal density up with no ceiling
- Once all bins saturate (alpha→1), chain rule collapses: `dw_dsigma = T*(1-alpha)*dt → 0`
- Every gradient pathway (WDL, entropy, uniform gravity) silenced simultaneously
- Proposal frozen at mean=1.000 for 2600+ steps, fine samples cluster at t_min, geometry erodes

**Key lessons — DO NOT REPEAT:**
1. `PROP_DENS_GRAD max=1.000e-03` (exactly) = gravity-only signal, WDL is dead — saturation confirmed
2. Uniform gravity=1e-3 is insufficient: per-bin alpha≈0.07 → effective 7e-5/bin < Adam momentum
3. Do not apply gravity to `w_prop` (collapses to [1,0,...,0] at saturation, leaves bins 1–127 dead)
4. Entropy regularization also goes through chain rule — same collapse, not a fix alone
5. Proposal bias=-3.0 (already set in ProposalNetwork constructor) gives 27% start but WDL still
   saturates by step 1300 — bias alone is insufficient without strong gravity

**Fix in Run 30** (`renderer.cu`, `compute_wdl_proposal_backward_kernel`, after chain-rule loop):
```cuda
for (int j = 0; j < n_coarse; j++) {
    const int s_idx = cinfo.sample_start_idx + j;
    const float gravity_weight = (alpha_arr[j] > 0.5f) ? 1e-2f : 1e-3f;
    dL_d_proposal_density[s_idx] += gravity_weight * alpha_arr[j];
}
```
At alpha=0.7: gravity=7e-3, comparable to WDL — overcomes Adam momentum.
At alpha≤0.5: gravity≤5e-4, negligible vs WDL — won't interfere pre-saturation.

## Current State (2026-05-24, Run 110 complete — NEW RECORDS)
- **Run 110**: 30000 steps, final EMA=**0.0121** (all-time record), occ=**3.2%** (all-time record)
  - Plateau-Driven State Machine: Phase 2 auto-triggered at step 20000 (occ=3.4%, EMA=0.0194)
  - Phase 2: distortion=0, LR warm-restart to 1e-3, cosine over remaining 10000 steps
  - EMA descent in Phase 2: 0.0194→0.0132 (step 25000)→0.0121 (step 30000) — fastest ever
  - Beat Run 103 on BOTH axes: EMA −8.3%, occ −79%
- **Run 108**: EMA=0.0184, occ=3.5% — edge-exempt distortion made no difference (1-2% of rays)
- **Run 107**: EMA=0.0185, occ=3.5% — SGDR fixed restart at step 15000
- **Run 103 (prev record)**: EMA=0.0132, occ=15.0%, no distortion loss

## Proven: Plateau-Driven State Machine (Run 110)
**Key insight**: Distortion running past geometry commit (~step 20000) is pure friction. Shutting it off adaptively unlocks both better color AND better geometry simultaneously.

**Architecture**:
- Phase 1: distortion ON (ramp 10000-13000, hold 13000-plateau), single cosine LR over MAX_STEPS
- Plateau detector: fires when EMA improves < PLATEAU_MIN_DELTA=0.001 over PLATEAU_PATIENCE=2000 steps, gated on step≥PLATEAU_START_STEP=18000
- Phase 2: distortion=0, LR instantly resets to max (no warmup), cosine over MAX_STEPS-trigger_step
- Bulldozer triggered at step 20000 (scene-determined, not hardcoded)

**Parameters confirmed working**: PLATEAU_PATIENCE=2000, PLATEAU_MIN_DELTA=0.001, PLATEAU_START_STEP=18000

- **Bug #22**: Distortion backward 1/weight_sum² amplification. Fix: remove extra /weight_sum. gradient = dist_weight * dL_dw * w * dt.

## Archived State (2026-05-02, Run 69 complete)
- **Run 69 finished**: distortion_weight=0.0001, HASH_GRAD_SCALE=1, dynamic Phase 2 + fallback at step 15000
- Phase 2 fired organically at step 3841 (earliest ever). 26,159 Phase 2 steps — most ever.
- Final state: occ=6.9%, opaque=0%, hash rms=0.0035 (highest ever). Same attractor as Runs 66-68.
- All Phase 2 hypotheses falsified. Need fundamentally different loss formulation for Run 70.
- **Full run history (Runs 34–69):** [run_history_34_69.md](run_history_34_69.md)
- See [wdl_saturation_diagnosis.md](wdl_saturation_diagnosis.md) for Run 28-30 trace
