#pragma once

#ifndef NERF_CONFIG_CUH_
#define NERF_CONFIG_CUH_
// This file contains the core architectural parameters for the NeRF model,
// allowing other headers to include it without creating circular dependencies.

// The number of features stored per hash table level.
const int F_val = 4;

// The number of resolution levels in the hash grid.
const int N_LEVELS = 16;

// T_per_level: Hash table entries per resolution level
// - 1<<18 (256K): Original Instant-NGP default, minimal memory
// - 1<<19 (512K): Good balance of collision resistance and memory
// - 1<<20 (1M): Best collision resistance, but ~2GB+ total memory
// Note: With Nsight Compute profiling, use 1<<19 to avoid OOM
static constexpr int T_per_level = 1 << 23;  // 8M entries — Run 112: 4× expansion to fix hash collision aliasing


static constexpr int N_min = 16;
static constexpr int N_max = 2048;

// Proposal network hash table: smaller than main (64K vs 512K entries per level)
static constexpr int PROP_T_per_level = 1 << 16;   // 64K entries per level
static constexpr int N_PROP_SAMPLES   = 64;         // Uniform proposal samples per ray


// Mip-NeRF cone sampling: number of octahedral samples per hash query (Run 122: 8)
static constexpr int CONE_N_SAMPLES = 8;

// FOR GRADIENT Scaling that matches with magnitude of MLP gradients
// History (all tuned with sign bug in transmittance gradient - now fixed):
// - 512.0f: Caused gradient explosion (hash grad norm ~30k)
// - 1.0f: Hash gradients too small (0.14 vs MLP 35) - BUT this was with broken gradients
// - 128.0f: Compensated for sign bug, no longer needed
// With correct transmittance gradient recurrence (+ not -), hash gradients have
// proper magnitude and don't need artificial amplification.
constexpr float HASH_GRAD_SCALE = 1.0f;

#endif