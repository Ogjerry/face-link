# Run 74–76 Documentation
**Date range:** 2026-05-03 (Run 74) → 2026-05-15 (Run 75) → 2026-05-16 (Run 76)
**Branch:** test/proposal-network-+-mlp

---

## Architecture Overview (all three runs)

- **Hash encoding:** 16 levels, F=4, T_per_level=524288 (512K), N_min=16, N_max=2048 → ~33M params
- **Density MLP:** 64→64→17 (1 density + 16 geo_feat), CUTLASS GEMMs
- **Color MLP:** 32→64→64→3 (SH_COEFS=16 + geo_feat=16 input)
- **Occupancy Grid:** 128³, decay=0.95, threshold=0.01
- **SUB_BATCH_SIZE:** 8192 rays per GPU per step
- **MAX_STEPS:** 30,000
- **LR_MLP:** 1e-4, **LR_HASH:** 1e-3
- **LR schedule:** Exponential decay to 3.3% over 30k steps with 1000-step warmup
- **HASH_ACCUM_STEPS:** 8 (hash Adam updated every 8 steps)
- **Loss:** MSE (no Huber, no distortion, no TV)
- **Background:** Random color each step (forces true transparency learning)

---

## What Did NOT Change Across Run 74 → 75 → 76

| Component | State |
|-----------|-------|
| Direct Alpha Supervision formula | `mask_T_factor = mask_weight × (O_r − gt_alpha)` — **NO (1−O_r) term**. This was the breakthrough of Run 74. |
| Transmittance sign bug fix | `+` not `−` in backward kernel. Fixed before Run 74. |
| Loss normalization | `rgb_grad_scale = 1/SUB_BATCH_SIZE` (mean loss). |
| cfree() crash fix | `d_mlps[i]->~MLP(); cudaFree(d_mlps[i])` for cudaMallocManaged pointers. Introduced in Run 75. |
| 5000-step checkpoints | MLP FP16 params + Hash FP16 entries saved every 5k steps. Introduced in Run 75. |
| Occupancy grid params | decay=0.95, threshold=0.01, warmup=16 updates. |
| Gradient clipping | Global norm threshold=1000. |
| HASH_ACCUM_STEPS | 8 throughout. |
| MLP architecture | Density 64→64→17, Color 32→64→64→3. |
| Hash architecture | 16 levels, F=4, T=524288. |
| Render camera | Training camera #50 (set in Run 75, kept in Run 76). |

---

## Run 74 — "Direct Alpha Supervision" (Best Pre-76 Run)

### What Run 74 Changed vs Earlier Runs
- **Removed Proposal Network** (was causing WDL saturation in Runs 28–69)
- **Removed Distortion Loss** (was amplifying gradients 100,000× for low-opacity rays)
- **Removed ReduceLROnPlateau** (replaced with pure exponential decay)
- **Removed WDL, Phase 2 curriculum, EMA trigger**
- **Added Direct Alpha Supervision:** `mask_T_factor = mask_weight × (O_r − gt_alpha)`
  - Removed `(1−O_r)` chain-rule term which vanished to ~0.001 at O_r=0.999 (the fog-block failure mode)
  - Background rays (gt_alpha=0): gradient pushes density DOWN → clears volume
  - Foreground rays (gt_alpha=1, O_r<1): gradient pushes density UP → builds surface
- **mask_weight:** `0.1f × rgb_grad_scale`
- **density bias (p_density_b2):** +0.1 (fog start, exp(0.1)=1.105)

### Run 74 Results
- **Final EMA:** 0.0184 (all-time record at the time)
- **Final occ%:** 61.2% (all-time low at the time)
- **opaque%:** 27–28%
- **semi%:** 4–5%
- **cfree() crash:** YES — at step 29,900, due to nvidia driver update (580.126.09→580.126.20) during training. Kernel module/userspace mismatch caused bad pointer during CUDA cleanup. Code was correct; driver was the bug.
- **Checkpoints saved:** NONE (crash before save)
- **Render saved:** YES — binary saved render before the crash killed the process

---

## Run 75 — "3× Mask + Hygiene" (Best Overall Run)

### What Run 75 Changed vs Run 74

| Change | Run 74 | Run 75 |
|--------|--------|--------|
| **mask_weight** | `0.1f × rgb_grad_scale` | **`0.3f × rgb_grad_scale`** ← primary geometry change |
| **cfree() crash fix** | Not present | ✅ `~MLP(); cudaFree()` pattern for cudaMallocManaged |
| **5000-step checkpoints** | Not present | ✅ MLP + Hash binary files |
| **Render camera** | Novel view camera | **Training camera #50** (training view for 1:1 quality comparison) |
| **Proposal Network** | Disabled | Still disabled |
| **density bias** | +0.1 | +0.1 (unchanged) |

### Why mask_weight=0.3 Was Critical
With mask_weight=0.1 (Run 74), the alpha supervision signal was too weak to drive aggressive occupancy pruning past 61.2%. Tripling to 0.3 gave a stronger, constant-strength gradient regardless of density saturation. The model settled at occ=33.4% — nearly half the occupancy of Run 74. This represents the thinnest, most accurate geometry shell achieved.

### Run 75 Results
| Metric | Value |
|--------|-------|
| **Final EMA** | 0.0144 (all-time record) |
| **All-time EMA low** | 0.0144 (step 29,620) |
| **Final occ%** | 33.4% |
| **Final opaque%** | 28% |
| **Final semi%** | 2–3% |
| **Final transp%** | 67–68% |
| **color_opaque** | (0.57, 0.49, 0.29) — bulldozer yellow-brown |
| **cfree() crash** | NONE — clean exit |
| **Checkpoints** | 6 saved (5k, 10k, 15k, 20k, 25k, 30k) |
| **Render saved** | YES — render-image/render.png |
| **occ at pruning (step 9500)** | Dropped 100% → 15.2% in one pruning event |
| **Zero spikes throughout** | ~23,000 consecutive spike-free steps |

### Key Dynamics of Run 75
- **occ=15.2%** at first pruning activation (step 9500) — much more aggressive than Run 74's ~55%
- **Recovery:** occ rebuilt to 34-35% equilibrium as model refilled surface voxels
- **EMA broke 0.015** for the first time around step 16,300
- **EMA broke 0.014** around step 21,520
- **EMA broke 0.013x** individual losses in the final third

---

## Run 76 — "Proposal Network Revival" (Incomplete Architecture Match)

### What Run 76 Changed vs Run 75

| Change | Run 75 | Run 76 |
|--------|--------|--------|
| **Proposal Network** | Disabled | ✅ **Re-enabled** (ProposalNetwork class, ProposalWorkspace) |
| **Proposal Hash Table** | None | ✅ Added: `N_LEVELS=16, N_min=16, N_max=2048, PROP_T_per_level=1<<16` (64K entries/level, ~8 MB FP16) |
| **WDL backward** | None | ✅ Re-enabled (in `Renderer::render_wdl_backward`) |
| **WDL gate** | N/A | `ema_loss < 0.08f` — **signal-based, not step-based** |
| **Proposal LR** | N/A | `LR_MLP × 0.1f` for MLP, `LR_HASH × 0.1f` for hash |
| **N_PROP_SAMPLES** | N/A | 64 uniform samples per ray (proposal pass) |
| **mask_weight** | `0.3f × rgb_grad_scale` | **`0.1f × rgb_grad_scale`** ← **reverted** (too soft) |
| **density bias** | +0.1 | **-1.0** (sparse start for proposal compatibility) |
| **Proposal forward sampling** | None | 64 uniform samples → hash encode → forward_train → populates prop_ws for WDL |

### New Code in Run 76

#### ProposalRendererWorkspace
A new workspace struct allocated per GPU per double-buffer containing:
- Proposal position buffers (64 samples × 8192 rays)
- Proposal hash feature buffers (64 × 8192 × 64 FP16)
- Proposal hidden activation buffers (saved for WDL backward)
- WDL gradient buffers at coarse positions

#### ProposalNetwork::forward_train()
New method (in addition to existing `forward()`):
- Takes `d_save_hidden` (caller-provided __half* buffer) instead of allocating internally
- Outputs FP32 densities (post-softplus) in addition to hidden
- Required to make backward gradient computation feasible without saving pre-softplus logits

Uses the identity: `sigmoid(x) = 1 - exp(-softplus(x))` to avoid needing raw logits in backward.

#### ProposalNetwork::backward_wdl()
New method replacing the buggy original backward:
- Converts FP16 inputs (d_hidden, d_inputs) to FP32 first (FP16×FP32 not supported in cublasGemmEx)
- Uses FP32 master weights for all GemmEx calls (fixes Bug 20)
- Correct lda/ldb for row-major C++ data in column-major cuBLAS:
  - **Rule:** `row-major C[M×N] = A[M×K] × B[K×N]` → cuBLAS `CUBLAS_OP_N, CUBLAS_OP_N, m=N, n=M, k=K, A=B_ptr lda=N, B=A_ptr ldb=K`

#### Renderer::render_wdl_backward()
New method:
1. Hash-encodes coarse positions with PROPOSAL hash (hash-only kernel, no SH)
2. Runs proposal `forward_train()` at coarse positions
3. Computes bounded WDL: `dL/d_sigma_proposal = -2 × max(0, sigma_main - sigma_proposal) × scale`
4. Runs `backward_wdl()` → gradients into proposal MLP params
5. Scatters proposal hash gradients via `accumulate_hash_gradients_kernel`

### Bugs Fixed in Run 76

#### Bug 20 (Reprise): ProposalNetwork adam_update biases used wrong master buffers
```cpp
// BEFORE (broken):
update_buf(m_biases1_grad, m_biases1, m_biases1_grad, m_b1_m, m_b1_v);  // grad as master!
update_buf(m_weights2_grad, m_biases2, m_biases2_grad, m_b2_m, m_b2_v); // grad as master!

// AFTER (fixed):
update_buf(m_biases1_master, m_biases1, m_biases1_grad, m_b1_m, m_b1_v);
update_buf(m_biases2_master, m_biases2, m_biases2_grad, m_b2_m, m_b2_v);
```

#### Bug: HGEMM lda/ldb in forward_train (XERBLA param 8=lda, param 10=ldb)
```cpp
// BEFORE (broken — CUBLAS_OP_T,T with wrong leading dimensions):
cublasHgemm(handle, CUBLAS_OP_T, CUBLAS_OP_T,
            D_hidden, n_points, D_in,
            &alpha, m_weights1.get(), D_hidden,
            d_inputs, D_in,    // ldb=D_in but CUBLAS_OP_T requires ldb ≥ n_points!
            &beta, d_save_hidden, D_hidden);

// AFTER (fixed — column-major equivalence of row-major multiply):
// hidden[n×D_h] = X[n×D_in] × W1[D_in×D_h] → cuBLAS: N,N; m=D_h, n=n, k=D_in; A=W1 lda=D_h, B=X ldb=D_in
cublasHgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
            D_hidden, n_points, D_in,
            &alpha,
            m_weights1.get(), D_hidden,  // A = W1, lda = D_h ≥ D_h ✓
            d_inputs, D_in,              // B = X,  ldb = D_in ≥ D_in ✓
            &beta, d_save_hidden, D_hidden);
```
Same fix applied to Layer 2 HGEMM.

#### Bug: GemmEx FP16/FP32 mixing in backward_wdl
cuBLAS `GemmEx` does NOT support `Atype=CUDA_R_16F` with `Btype=CUDA_R_32F`. Must convert FP16 inputs (d_hidden, d_inputs) to FP32 first via `half_to_float_kernel_prop()` before all backward GemmEx calls.

### Run 76 Results

| Metric | Value |
|--------|-------|
| **Final EMA** | ~0.0217 |
| **All-time EMA low** | 0.0210 (step 26,820–26,860) |
| **Final occ%** | ~69.8% |
| **Final opaque%** | 26–27% |
| **Final semi%** | 5–6% |
| **color_opaque** | (0.58, 0.50, 0.30) |
| **cfree() crash** | NONE — clean exit (two HashTable destructors = main + proposal) |
| **Checkpoints** | 6 saved (5k, 10k, 15k, 20k, 25k, 30k) |
| **Render saved** | YES |
| **Proposal LR gate activated** | ~step 1,500–2,000 (EMA dropped below 0.08f) |

### Why Run 76 Underperformed Run 75

**Root cause: mask_weight=0.1 was too soft.**

With mask_weight=0.1 (vs Run 75's 0.3), the alpha supervision gradient was too weak to drive aggressive occupancy pruning. The occupancy grid plateaued at ~70–72% for most of training. Late-stage WDL learning caused slow pruning (70% → 69.8% in final 5,000 steps), but could not overcome the weak geometric supervision.

**occ trajectory comparison:**

| Step | Run 75 | Run 76 |
|------|--------|--------|
| 9,500 | 15.2% (pruning event) | ~100% (still in warmup mode) |
| 14,000 | ~62% (stabilizing) | ~72% (plateau) |
| 21,000 | ~35% | 71.4% |
| 30,000 | 33.4% | 69.8% |

The proposal network DID learn (WDL drove late-stage occ reduction from 71.5% → 69.8%), proving the architecture is sound. The bottleneck was purely the mask signal strength.

**The density bias change (−1.0 vs +0.1)** gave a better sparse start, but its effect was secondary.

---

## Comparative Summary

| Metric | Run 74 | Run 75 | Run 76 |
|--------|--------|--------|--------|
| **Proposal Network** | ❌ | ❌ | ✅ |
| **WDL** | ❌ | ❌ | ✅ |
| **mask_weight** | 0.1× | **0.3×** | 0.1× |
| **density bias** | +0.1 | +0.1 | **−1.0** |
| **Final EMA** | 0.0184 | **0.0144** | 0.0217 |
| **Final occ%** | 61.2% | **33.4%** | 69.8% |
| **semi%** | 4–5% | **2–3%** | 5–6% |
| **cfree() crash** | ❌ (driver) | ✅ | ✅ |
| **Checkpoints** | None | 6 | 6 |
| **Render** | ✅ | ✅ | ✅ |

---

## Directives for Run 77 (pending user approval)

Based on the evidence:

1. **Restore mask_weight=0.3** — proven to drive occ below 35%, non-negotiable for tight geometry
2. **Keep Proposal Network + WDL** — architecture now correct (HGEMM fixed, backward fixed, adam fixed)
3. **Keep density bias=−1.0** — better sparse initialization for proposal sampling
4. **Keep WDL gate as signal-based** (`ema_loss < 0.08f`) — no tier-3 step thresholds
5. **Keep cfree() fix and 5k checkpoints** — hygiene established in Run 75
6. **Keep render camera = training #50** — for 1:1 quality comparison

**Hypothesis for Run 77:** With mask_weight=0.3 driving occ toward 33% AND the proposal network providing higher-resolution surface sampling via WDL-trained CDF, the Color MLP should receive better-concentrated samples near the actual surface boundary → finer geometric detail than either Run 74 or Run 75 alone.

---

## File References

- Run 74 full documentation: [run_74_documentation.md](run_74_documentation.md)
- WDL saturation history (Runs 28–30): [wdl_saturation_diagnosis.md](wdl_saturation_diagnosis.md)
- Run history 34–69: [run_history_34_69.md](run_history_34_69.md)
