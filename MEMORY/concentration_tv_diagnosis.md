---
name: concentration-tv-diagnosis
description: Why concentration gradient + TV regularization improved early convergence but not final EMA vs. Run 75 — the 55% occ equilibrium bottleneck
metadata:
  type: project
---

## Runs 82–84 Architecture: Concentration + TV

**Goal:** Replace mask_weight scalar with structural constraints that force delta-function surfaces.

**What worked:**
- Weight Concentration (`-Σwᵢ²`) prevented entropy collapse (entropy diverges at wᵢ→0, concentration vanishes at wᵢ→0)
- TV at level 15 only (N_15=2048, voxel≈0.001 world units) prevented sub-voxel delta spikes
- Occupancy grid pruned correctly at 16.8–16.9% (identical to Run 75/79)
- Render is NOT black (confirmed by correct pruning)
- Spectacular early convergence: EMA=0.045 at step 2000 vs. ~0.12 for all other runs

**What didn't work:**
- occ equilibrium stabilized at **54–55%** (vs. Run 75's 33.4%)
- Final EMA: ~0.025 (vs. Run 75's 0.0144)

## Root Cause: occ Equilibrium is a 3D Metric, Concentration is 1D

The concentration gradient sharpens weight distributions ALONG INDIVIDUAL RAYS (1D).
The occ metric counts voxels above density threshold in 3D SPACE.

These are orthogonal: a ray with a perfectly delta-function weight distribution still passes through
many 3D voxels. If those voxels have nonzero density (from other rays' gradients or hash collisions),
they count as occupied regardless of how sharp any single ray's distribution is.

## Why Run 75 Achieved 33.4% occ vs. Runs 82–84's 55%

Run 75 had TWO downward forces on background density:
1. Alpha supervision (mask_weight=0.3×, weak but present): pushes O_r → 0 for background
2. RGB gradient on background rays: random background color means predicting ANY surface color
   gives high loss → gradients push density DOWN to avoid contributing wrong color

Runs 82–84 have decoupled routing (zero RGB for background rays) → ONLY alpha supervision
clears background. Even though alpha supervision is stronger (1.0× vs 0.3×), the loss of
the RGB background signal reduces total clearance pressure on background voxels.

**The random-background RGB gradient was accidentally acting as additional background density
clearing force in Run 75. Decoupled routing eliminated this.**

## The Simplest Path to Beat Run 75

Combine Run 75's proven geometry signal with Run 79's tight AABB:
- Keep tight AABB (data-driven, eliminates fog box, clear visual win)
- Restore mask_weight=0.3×rgb_grad_scale (Run 75's proven balance)
- Remove decoupled routing (restore background RGB gradients as background clearance)
- Remove concentration gradient and TV (they add overhead without improving occ)
- Keep density bias=-1.0, no proposal network

This is exactly Run 75 but with the tight AABB. Expected results:
- occ equilibrium: ~33.4% (same as Run 75)
- Final EMA: ≤0.0144 (same or better, due to tighter AABB = better sample efficiency)
- Render: no fog box (tight AABB), sharp geometry (same as Run 75)

## Current Code State (Run 84)
- `src/nerf/renderer.cu`: concentration gradient active + alpha supervision + TV call
- `src/nerf/hashing.cu`: `accumulate_tv_gradients_kernel` implemented (TV level 15)
- `main.cu`: TV called every step with TV_LEVEL_START=TV_LEVEL_END=15

## For Run 85
Revert renderer.cu backward kernel to Run 80 baseline:
- Remove concentration gradient (the `-2*rgb_grad_scale*dt*(wi*T_k1 - S)` term)
- Restore `mask_T_factor = 0.3f * rgb_grad_scale * (O_r - gt_alpha)` (Run 75 strength)
- Restore background RGB gradients (remove `is_foreground` gate on `effective_rgb_grad`)
- Remove TV kernel call from main.cu
- Keep tight AABB in dataset.cuh (clear structural win, no regression)
