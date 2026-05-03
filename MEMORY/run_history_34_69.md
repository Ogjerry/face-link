# Run History: Runs 34–69

This document covers experimental runs from Run 34 (first clean geometry commit with
proposal network) through Run 69 (end of distortion-loss exploration). Runs 1–33 are
documented in MEMORY.md and wdl_saturation_diagnosis.md.

---

## Run 34 — First clean geometry commit with proposal network
**Config:** bias=-1.0, `train_proposal = (EMA < 0.15)` gate, HASH_ACCUM_STEPS=max(8,...),
T_per_level=1<<19
**Result:** Clean geometry commit. exp(-1)=0.37 gives sparse start; occupancy grid prunes
background from step 0. WDL gate prevents saturation during geometry formation phase.
**Key insight:** Proposal forward always runs (nearly-uniform CDF from bias=-3.0), but WDL
backward must wait until EMA<0.15 so the proposal doesn't saturate against a fog distribution.

---

## Runs 35–49 — Phase 2 curriculum exploration (summary)
Multiple runs testing various LR schedules, HASH_ACCUM_STEPS values, and distortion loss
timing. Key findings:
- HASH_ACCUM_STEPS=8 proven optimal; 16 causes density erosion from infrequent updates
- EMA_START_STEP=1000 with re-initialization from current params (Bug #16) fixed blurry renders
- Phase 2 concept introduced: Phase 1 (WDL active) → Phase 2 (WDL frozen, geometry hardens)
- Run 40 established the "0.3 occupancy threshold" baseline

---

## Run 50 — First Phase 2 curriculum
**Config:** Phase 1 (0–15000): WDL trains proposal. Phase 2 (15000+): WDL frozen.
**Motivation:** Static probe at step 28000 confirmed healthy proposal CDF (Herfindahl=0.302,
effective ~3.3 bins). Freezing locks in healthy CDF so fine samples reach surface in Phase 2.
**Result:** First successful two-phase curriculum.

---

## Runs 54–56 — Polynomial Alpha Penalty (first attempt)
**Config:** Phase 2 only. L_alpha = λ·O_r·(1-O_r). Lambda=0.05–0.50.
**Problem:** Background rays overwhelmed the batch. Penalty drives O_r→0 for background
(which already has O_r~0) AND for foreground (O_r~0.25). Transparent collapse at all
lambda values above ~0.001.

---

## Run 57 — Polynomial Alpha Penalty (knife-edge)
**Config:** LAMBDA_ALPHA=0.002 (one order below WDL).
**Result:** Sparse skeleton equilibrium. The penalty was correctly bimodal but even at 0.002
it overwhelmed MSE for foreground pixels with semi-transparent geometry. User described
this as "the knife-edge."

---

## Run 58 — MLP Adam state reset at Phase 2
**Config:** Added `d_mlps[i]->reset_adam_state()` at Phase 2 start.
**Motivation:** v_t accumulated from fog-blending era damps Phase 2 gradients.
**Result:** Geometry slightly stronger (geo_feat rms=0.15→0.26) but still semi-transparent.

---

## Run 59 — Decoupled density clip in Phase 2
**Config:** Phase 2: clip ONLY density MLP at threshold 5000. Hash/color skipped.
**Motivation:** Hash LR=0, color grad=0 in Phase 2 — their spikes polluted the norm log.
**Result:** Marginal improvement in gradient signal clarity.

---

## Run 60 — Color MLP unfrozen in Phase 2 (critical discovery)
**Config:** Removed color MLP freezing in Phase 2.
**Discovery:** Freezing colors caused geometry distortion. Voxel colors were calibrated for
semi-transparent blending; forcing O_r→1 with frozen colors made density warp to find
voxels with accidentally correct blend colors. Unfreezing was necessary but insufficient alone.
**Result:** More coherent geometry but still semi-transparent scaffold.

---

## Run 62 — Pure MSE baseline (Tier 2 clean)
**Config:** LAMBDA=0.0 (no penalty), hash+color+proposal all unfrozen in Phase 2, global
clip=1000 always. Dynamic Phase 2 trigger (EMA plateau + LR drop). Full Adam reset at
Phase 2 start (MLP + hash).
**Phase 2 triggered:** Step 3571, EMA=0.0899
**Result:** occ=21%, opaque=1%, EMA≈0.09–0.10 stable for 26,000+ Phase 2 steps.
**Diagnosis:** Pure MSE has a degenerate solution space — semi-transparent blending at
mean_alpha≈0.21 minimizes MSE as well as opaque geometry. No gradient signal for opacity.

---

## Run 63 — LR reset to peak at Phase 2
**Config:** Same as Run 62 + LR reset to peak (1e-3/1e-4) at Phase 2.
**Result:** geo_feat rms=0.2634 max=2.5254 (stronger than Run 62), but opaque=1%. LR
injection increased gradient energy but didn't break the attractor. Same equilibrium.

---

## Run 64 — Complete Adam reset (all networks)
**Config:** Same as Run 63 + hash table Adam reset added (`host_hash_tables[i]->reset_adam_state()`).
**Motivation:** geo_feat rms=0.2634 indicated distorted features from fog-era momentum
in color MLP and hash. Complete reset needed.
**Result:** opaque=1%, occ=21%, flatlined for 26,000 Phase 2 steps. Adam momentum
crater hypothesis ruled out — the attractor is not optimizer state.

---

## Run 65 — Gated polynomial penalty (color residual gate)
**Config:** Re-introduced polynomial penalty with color residual gate:
`apply_penalty = (|dL_d_pixel| > 0.05) AND (step > phase2_start)`.
LAMBDA=0.05. Motivation: background rays have error≈0 → not gated → no collapse.
**Result:** opaque=1%, occ drifted 1%→2% with transp growing. Massive random norm spikes
(248k, 60k) at steps 24560, 20560, 18610. The `(1-O_r)` term explodes at low density.
Penalty generated pathological gradients rather than clean geometry-forming signals.
**Diagnosis:** Polynomial penalty at any LAMBDA fails. It cannot distinguish the surface
saddle point (O_r≈0.25) from background, and the (1-O_r) factor amplifies uncontrollably
for sparse samples.

---

## Run 66 — Native Distortion Loss (Tier 1 architectural fix)
**Config:** `distortion_weight=0.001`. Removed ALL custom penalties, Phase 2 freezing,
decoupled clipping. `train_proposal=true` always. Global clip=1000 always. Distortion
backward kernel `distortion_loss_bwd_kernel_stable` active from step 0.
**Result:** occ=4.1%, opaque=0%, mean_alpha≈0.08 (down from fog attractor's 0.21).
Hash rms=0.0033 (flatlined). Distortion at 0.001 successfully destroyed the fog attractor
but drove model to the skeleton attractor (occ=4.1% vs 21%).
**Key observation:** Two attractors mapped:
- No distortion → fog (occ=21%, mean_alpha=0.21)
- distortion=0.001 → skeleton (occ=4.1%, mean_alpha=0.08)

---

## Run 67 — HASH_GRAD_SCALE=100 (epsilon floor experiment)
**Config:** `HASH_GRAD_SCALE=100`, distortion=0.001. Hypothesis: raw hash gradients
(~2.4e-7) hover at Adam's ε floor (1e-8), making the denominator ε-dominated → no
learning signal.
**Result:** hash rms rose 0.0033→0.0047. Massive gradient spikes: 107k (step 5330),
248k (step 24560), 40M (step 28280). ALL clipped to 1000 → 40,000× attenuation.
occ=5.8%, opaque=0%.
**Diagnosis:** HASH_GRAD_SCALE=100 amplified gradients past the clip threshold. A spike
of 10M clipped to 1000 is 0.01% of the gradient landing. The amplification and clipping
are self-defeating. occ=5.8% > 4.1% but still skeleton attractor.

---

## Run 68 — Gentle distortion (sweet-spot search)
**Config:** `HASH_GRAD_SCALE=1` (restored). `distortion_weight=0.0001` (10× gentler than
Run 66). Dynamic Phase 2 trigger (EMA plateau + LR drop). Adam+LR reset at Phase 2.
**Phase 2:** Never triggered organically — EMA noise (stochastic batch variance) kept
ema_change > 3% threshold. LR decayed from 8.57e-4 → 1.26e-4 without Phase 2.
**Result:** occ=6.7–6.9%, opaque=0%, hash rms=0.0033, stable for 17,000+ steps.
New attractor between fog (21%) and skeleton (4.1%). Distortion at 0.0001 is still too
strong — equilibrium ≠ surface. occ floor: 6.8%.
**Spatial aliasing test:** Static diagnostic confirmed coordinates are clean [0,1], normalization
and AABB correct. Not a coordinate pipeline bug.

---

## Run 69 — Guaranteed Phase 2 fallback at step 15,000
**Config:** Same as Run 68 + fallback: `if (step == 15000 && phase2_step < 0) force_phase2`.
**Phase 2:** Fired ORGANICALLY at step 3841 (EMA=0.0669, ema_change=0.036%) — the
earliest Phase 2 in any run. LR+Adam reset executed. 26,159 Phase 2 steps (most ever).
**Result:** occ=6.8–6.9%, opaque=0%, hash rms=0.0035 (highest sustained value in any run).
Phase 2 never moved opaque% off 0%.
**Key diagnosis:** Phase 2 timing and duration are irrelevant to the fundamental attractor.
The system has a genuine Nash equilibrium of `L_MSE + 0.0001·L_distortion` at occ≈6.8%.
Neither Adam resets, LR injection, nor 26k Phase 2 steps break it.

---

## Summary of Attractor Map (Runs 62–69)

| Run | distortion_weight | HASH_GRAD_SCALE | occ% | opaque% | hash rms | Attractor type |
|-----|-------------------|-----------------|------|---------|----------|----------------|
| 62  | 0 (MSE only)      | 1               | 21%  | 1%      | 0.0047   | Fog            |
| 63  | 0                 | 1               | 21%  | 1%      | —        | Fog            |
| 64  | 0                 | 1               | 21%  | 1%      | —        | Fog            |
| 65  | 0 + poly penalty  | 1               | 1-2% | 0%      | —        | Collapsing     |
| 66  | 0.001             | 1               | 4.1% | 0%      | 0.0033   | Skeleton       |
| 67  | 0.001             | 100             | 5.8% | 0%      | 0.0047   | Skeleton       |
| 68  | 0.0001            | 1               | 6.8% | 0%      | 0.0033   | Sparse scaffold|
| 69  | 0.0001            | 1               | 6.9% | 0%      | 0.0035   | Sparse scaffold|

## Hypotheses Ruled Out (Runs 62–69)
1. **Adam momentum crater** (Run 64): Full reset of all Adam states had zero effect.
2. **Spatial aliasing** (Run 68 diagnostic): Coordinates confirmed clean [0,1].
3. **Phase 2 timing** (Run 69): Earliest possible Phase 2 (step 3841) with 26k runway → no change.
4. **Hash epsilon floor** (Run 67): HASH_GRAD_SCALE=100 amplified hash learning but clipping
   nullified it. occ moved slightly (4.1→5.8%) but no surface commitment.
5. **Polynomial alpha penalty** (Runs 57, 65): Always creates new pathological attractors.

## Open Question for Run 70+
The model is stuck in a semi-transparent scaffold that equally minimizes MSE + distortion.
The distortion loss correctly suppresses fog but cannot force density consolidation onto
a single-depth surface. A different loss formulation is needed — something that provides
an explicit positive gradient toward opaque surfaces, not just a penalty on weight spread.
Candidates: Beta distribution loss, opacity regularization with foreground mask supervision,
or returning to the Run 21 approach (no proposal network, bias=+0.1) to verify that the
proposal network architecture itself is the source of the semi-transparent equilibrium.
