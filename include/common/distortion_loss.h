#pragma once
#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include "../nerf/renderer_workspace.cuh"
#include <device_launch_parameters.h>

/**
 * @brief EFFICIENT O(N) Forward Pass for Distortion Loss
 * Uses a linear scan (prefix sum) to compute the integral.
 * * Distortion Loss = \sum_i \sum_j w_i w_j |m_i - m_j| + 1/3 \sum_i w_i^2 dt_i
 * Can be rewritten as: 2 \sum_i w_i (m_i * PrefixSum(w) - PrefixSum(w*m)) + 1/3 term
 */
static __global__ void distortion_loss_fwd_kernel_stable(
    int n_rays,
    const RayCompactInfo* __restrict__ d_ray_info,
    const TIndexPair* __restrict__ d_final_sorted_tpairs,
    const float* __restrict__ d_all_sample_dts,
    const float* __restrict__ d_all_weights,
    float* d_total_distortion_loss
) {
    const int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray_idx >= n_rays) return;

    const RayCompactInfo info = d_ray_info[ray_idx];
    if (info.n_samples <= 1) return;

    // 1. Compute Ray Total Weight for Normalization
    float weight_sum = 0.0f;
    for (int i = 0; i < info.n_samples; ++i) {
        const int s_idx_sorted = info.sample_start_idx + i;
        const uint32_t original_idx = d_final_sorted_tpairs[s_idx_sorted].original_idx;
        if (original_idx == 0xFFFFFFFF) continue;
        weight_sum += d_all_weights[original_idx];
    }

    // Safety check to avoid division by zero or processing empty rays
    if (weight_sum < 1e-5f) return;

    float prefix_w = 0.0f;
    float prefix_wm = 0.0f;
    float ray_distortion = 0.0f;

    for (int i = 0; i < info.n_samples; ++i) {
        const int s_idx_sorted = info.sample_start_idx + i;
        const uint32_t original_idx = d_final_sorted_tpairs[s_idx_sorted].original_idx;
        
        if (original_idx == 0xFFFFFFFF) continue;

        // Normalized weight
        float w = d_all_weights[original_idx] / weight_sum; 
        float t = d_final_sorted_tpairs[s_idx_sorted].t;
        float dt = d_all_sample_dts[original_idx];
        float m = t + dt * 0.5f;

        // Term 1: Inter-sample interaction (The "Scan" part)
        // 2 * w_i * (m_i * Sum(w_j) - Sum(w_j * m_j)) for j < i
        ray_distortion += 2.0f * w * (m * prefix_w - prefix_wm);

        // Term 2: Intra-sample variance
        ray_distortion += (1.0f / 3.0f) * w * w * dt;

        // Update prefix sums for next iteration
        prefix_w += w;
        prefix_wm += w * m;
    }

    // Clamp to ensure numerical stability (loss cannot be negative)
    ray_distortion = fmaxf(ray_distortion, 0.0f);

    if (ray_distortion > 0.0f) {
        atomicAdd(d_total_distortion_loss, ray_distortion);
    }
}

/**
 * @brief EFFICIENT O(N) Backward Pass for Distortion Loss
 * Calculates dL/d_weight for each sample.
 * * Gradient w.r.t w_k:
 * dL/dw_k = 2 * (m_k * PrefixSum(w) - PrefixSum(w*m))  [from samples j < k]
 * + 2 * (SuffixSum(w*m) - m_k * SuffixSum(w))  [from samples j > k]
 * + (2/3) * w_k * dt_k
 */
static __global__ void distortion_loss_bwd_kernel_stable(
    int n_rays,
    const RayCompactInfo* __restrict__ d_ray_info,
    const TIndexPair* __restrict__ d_final_sorted_tpairs,
    const float* __restrict__ d_all_sample_dts,
    const float* __restrict__ d_all_weights,
    const __half* __restrict__ d_all_raw_densities,
    float distortion_loss_weight,
    float* dL_d_density
) {
    const int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray_idx >= n_rays) return;

    const RayCompactInfo info = d_ray_info[ray_idx];
    if (info.n_samples <= 1) return;

    // 1. Re-calculate Weight Sum (needed for normalization)
    float weight_sum = 0.0f;
    for (int i = 0; i < info.n_samples; ++i) {
        const int s_idx_sorted = info.sample_start_idx + i;
        const uint32_t original_idx = d_final_sorted_tpairs[s_idx_sorted].original_idx;
        
        if (original_idx == 0xFFFFFFFF) continue;
        
        weight_sum += d_all_weights[original_idx];
    }
    if (weight_sum < 1e-5f) return;

    // Edge-Exempt Distortion (Run 108): weight_sum == O_r == 1 - T_final (NeRF identity).
    // Rays with partial opacity (0.1 < O_r < 0.9) are grazing edges and require a density
    // spread for SH anti-aliasing. Collapsing them to a single depth point creates hard
    // pixelated edges that spike color error. Skip backward for these rays.
    const float O_r = weight_sum;
    if (O_r > 0.1f && O_r < 0.9f) return;

    // 2. Compute Suffix Sums (Scan from Right to Left)
    // We need temporary storage. Since this is O(N) per thread (ray), we can't use shared mem easily 
    // for variable N. However, distortion loss allows a 2-pass approach.
    // Pass 1: Compute total prefix sums (which become totals at the end)
    float total_w_m = 0.0f;
    float total_w = 0.0f; // Should be 1.0 if normalized correctly, but calculated for safety.
    
    for (int i = 0; i < info.n_samples; ++i) {
        const int s_idx_sorted = info.sample_start_idx + i;
        const uint32_t original_idx = d_final_sorted_tpairs[s_idx_sorted].original_idx;
        
        if (original_idx == 0xFFFFFFFF) continue;

        float w = d_all_weights[original_idx] / weight_sum;
        float t = d_final_sorted_tpairs[s_idx_sorted].t;
        float dt = d_all_sample_dts[original_idx];
        float m = t + dt * 0.5f;
        
        total_w += w;
        total_w_m += w * m;
    }

    // Pass 2: Compute Gradient
    float prefix_w = 0.0f;
    float prefix_wm = 0.0f;

    for (int i = 0; i < info.n_samples; ++i) {
        const int s_idx_sorted = info.sample_start_idx + i;
        const uint32_t original_idx = d_final_sorted_tpairs[s_idx_sorted].original_idx;

        if (original_idx == 0xFFFFFFFF) continue;

        float w = d_all_weights[original_idx] / weight_sum;
        float t = d_final_sorted_tpairs[s_idx_sorted].t;
        float dt = d_all_sample_dts[original_idx];
        float m = t + dt * 0.5f;

        // Suffix sums can be derived from Totals - Prefix sums
        float suffix_w = total_w - prefix_w - w;     // Sum of w for j > i
        float suffix_wm = total_w_m - prefix_wm - w*m; // Sum of w*m for j > i

        // Derivative of Term 1 (Inter-sample)
        // Left side interaction + Right side interaction
        float dL_dw = 2.0f * (m * prefix_w - prefix_wm) + 
                      2.0f * (suffix_wm - m * suffix_w);

        // Derivative of Term 2 (Intra-sample)
        dL_dw += (2.0f / 3.0f) * w * dt;

        // Chain Rule: dL/d_density = dL/dw * dw/d_density
        // w here is the NORMALIZED weight (w_raw / weight_sum). To recover the gradient
        // w.r.t. the raw weight we would divide by weight_sum again, but that causes
        // 1/weight_sum^2 amplification on nearly-transparent rays (the original blow-up).
        // Instead we keep the gradient in normalized-weight space: dL_d_sigma = dL_dw * w * dt
        // and apply distortion_loss_weight directly. This is equivalent to using raw-weight
        // gradients with an implicit 1/weight_sum normalization already baked into w.
        float dL_d_sigma = dL_dw * w * dt;

        float final_grad = distortion_loss_weight * dL_d_sigma;

        if (fabsf(final_grad) > 1e-10f) {
            atomicAdd(&dL_d_density[original_idx], final_grad);
        }

        // Update prefixes
        prefix_w += w;
        prefix_wm += w * m;
    }
}

// Run 116: distortion weight is now controlled externally by the three-phase state machine
// in main.cu. The renderer receives the precomputed weight as a parameter.
// Phase 1 (0–10k):   weight = 0        — build initial geometry
// Phase 2 (10k–plateau): weight = 1e-4  — carve sponge into surface
// Phase 3 (plateau+):  weight = 0        — polish color without friction