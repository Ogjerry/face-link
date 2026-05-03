# Run 74 — Direct Alpha Supervision (Best Run)

**Date:** 2026-05-03  
**Branch:** test/proposal-network-+-mlp  
**Steps:** 29,900 / 30,000 (terminated by cfree() crash before render)  
**Architecture:** Hash Grid + Density MLP + Color MLP — NO Proposal Network

---

## What Changed vs Run 69 (Last Proposal Network Run)

### Architecture Purge (Run 70 baseline, kept through Run 74)
| Component | Run 69 | Run 74 |
|-----------|--------|--------|
| Proposal Network | Active (128 coarse + 128 fine WDL) | **DEAD** |
| Distortion Loss | 0.0001 | **0.0** |
| Phase 2 curriculum | Dynamic EMA trigger + Adam reset | **REMOVED** |
| ReduceLROnPlateau | Active | **REMOVED** |
| HASH_GRAD_SCALE | 1.0 | **1.0** |
| Alpha penalty | 0.0 | **0.0** |

### New Feature: Direct Alpha Supervision (Run 73→74)
The single most important change: **remove the vanishing (1-O_r) chain-rule term** from the mask gradient.

**Run 73 (broken):**
```cpp
float mask_T_factor = mask_weight * (O_r - gt_alpha) * (1.f - O_r);
// At O_r=0.999: 0.1 * 0.999 * 0.001 = 0.0001  (1000× too weak)
```

**Run 74 (fixed):**
```cpp
float mask_T_factor = mask_weight * (O_r - gt_alpha);
// At O_r=0.999: 0.1 * 0.999 = 0.1  (constant strength regardless of density)
```

**Why:** The `(1-O_r)` term is a chain-rule approximation that goes to zero when the scene inflates to 99% opacity — exactly the concrete-block failure mode. The fix bypasses this vanishing gradient, giving a direct silhouette supervision signal that stays strong even at full saturation.

**Gradient semantics:**
- Background ray (gt_alpha=0, O_r>0): gradient pushes density DOWN → clears volume
- Foreground ray (gt_alpha=1, O_r<1): gradient pushes density UP → builds surface

### LR Schedule
```cpp
// Run 74: exponential decay, no plateau drops
get_learning_rate(step, base_lr, decay_steps):
    warmup 1000 steps, then decay to 3.3% of peak over 30000 steps
// LR_MLP = 1e-4, LR_HASH = 1e-3
```

### Mask Weight
```cpp
const float mask_weight = 0.1f * rgb_grad_scale;  // 0.1 × (1/SUB_BATCH_SIZE)
```

---

## What Changed vs Run 21 (The Original Clear Render)

Run 21 used the original committed code with:
- Density bias = **+0.1** (exp(0.1)=1.1, dense fog start)
- No proposal network at that early stage
- Simple MSE loss, no distortion, no auxiliary losses
- High LR: hash=1e-2, mlp=1e-3
- Result: ~78% opaque, occ=100%, geometry committed but foggy

Run 74 differs in every dimension:
- Density bias = **-1.0** (sparse start, exp(-1)=0.37)
- **Ground-truth alpha supervision** from dataset's silhouette mask
- Lower LR: hash=1e-3, mlp=1e-4 (10× lower)
- Exponential decay to 3.3% of peak
- Result: 27–28% opaque, occ=61.2%, geometry stable, colors converging

---

## Training Statistics (Run 74)

| Metric | Value |
|--------|-------|
| Final EMA loss | 0.0184–0.0189 (all-time record) |
| Minimum individual loss | 0.013 (step ~25040) |
| Final opaque% | 27–28% |
| Final semi% | 4–5% |
| Final transp% | 66–68% |
| Final occ% | 61.2% (all-time low) |
| color_opaque (final) | (0.57–0.58, 0.49–0.50, 0.29–0.30) |
| Consecutive spike-free steps | ~23,000 |
| Total norm throughout | 0.02–0.05 (zero spikes >1.0) |

---

## Timeline of Key Events

| Step range | Event |
|-----------|-------|
| 0–1000 | Linear LR warmup |
| 1000–3500 | Occupancy grid pre-warmup (occ=100% initial fog) |
| 3500–5000 | First geometry commitment wave (occ 91%→50%) |
| 5000–9500 | Sparse scaffold phase (occ ~62–63%) |
| 9500 | Occupancy grid activates pruning: occ drops to 55% |
| 9500–14000 | Geometry stabilization at occ=62–64%, opaque=26–28% |
| 14000–29900 | Deep color refinement: EMA 0.020→0.018, occ slowly declining |
| 29900 | Training terminated by cfree() crash before render |

---

## Why Run 74 > All Previous Runs

**Runs 62–65 (MSE only):** Semi-transparent fog attractor (occ=21%, opaque=1%)  
**Runs 66–69 (distortion):** Skeleton attractor (occ=4–7%, opaque=0%)  
**Runs 70–71 (purge, no alpha):** Geometry committed then exploded (occ=99%, concrete block)  
**Runs 72–73 (distortion/mask):** Either skeleton or explosion  
**Run 74 (direct alpha, no (1-O_r)):** First run to achieve **stable committed geometry** without explosion or skeleton:
- 27% opaque rays confirm real surface exists
- 67% transparent rays confirm background is cleared
- 62% occ confirms sparse, pruned volume (not full fog)
- Zero spikes for 23,000 steps confirms no numerical instability
- EMA=0.018 is the best color fit in the experiment

---

## Remaining Issues

1. **cfree() crash** at program termination prevents render. Fix: audit `HashTable::release_optimizer_states()` and workspace destruction order.
2. **No checkpoint saving** — 30k steps of training lost to end-of-run crash. Fix: save model every 5000 steps.
3. **occ=61% not 20–50%** — the alpha supervision equilibrates at a higher occ than ideal. Fix for Run 75: increase mask_weight from 0.1 to 0.3–0.5.
4. **Render not saved** — cannot evaluate visual quality.
