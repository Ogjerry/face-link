#pragma once // <-- ADD THIS LINE AT THE VERY TOP

#ifndef RENDERER_WORKSPACE_H // <-- Or use the traditional guard
#define RENDERER_WORKSPACE_H

#include "../common/cuda_wrappers.h"


#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <curand_kernel.h>


// Helper struct for sorting
struct TValuePair {
    float t;
    int original_idx_offset; // To fetch the correct density/color
};



struct TWeightPair {
    float t;
    float weight;
};


struct TIndexPair {
    float t;
    uint32_t original_idx;
};


struct RayCompactInfo {
    int sample_start_idx;
    int n_samples;
};

struct TIndexPair;

struct RendererWorkspace {
    int max_samples;

    CudaDeviceBuffer<char> m_workspace_buffer;


    int* d_sample_counter;
    curandState* d_rng_states;
    float3* d_all_sample_positions;
    uint32_t* d_ray_indices;
    uint32_t* d_sorted_indices;
    __half* d_all_hash_features;
    __half* d_all_sh_features;
    __half* d_all_raw_densities;
    __half* d_all_raw_colors;


    RayCompactInfo* d_coarse_ray_info;
    RayCompactInfo* d_fine_ray_info;
    RayCompactInfo* d_ray_info;

    float* d_all_sample_ts;
    float* d_all_sample_dts;
    float* d_all_weights;
    float* d_all_alphas;

    __half* d_mlp_hidden1;
    __half* d_mlp_density_out_full;
    __half* d_mlp_color_net_input;
    __half* d_mlp_color_hidden1;
    __half* d_mlp_color_hidden2;
    __half* d_mlp_rgb_out;

    // Full Precision Gradients
    float* dL_d_density;
    float* dL_d_color;
    float* dL_d_hash_features;
    float* dL_d_sh_features;

    // --- NEW: Pre-allocated buffers for MLP backward pass ---
    float* d_grad_rgb_out;
    float* d_grad_hidden2;
    float* d_grad_hidden1_color;
    float* d_grad_color_input;
    float* d_grad_density_out;
    float* d_grad_density_hidden;
    
    // --- NEW: Pre-allocated buffers for float conversions ---
    float* p_color_w3_f;
    float* d_hidden2_color_f;
    float* p_color_w2_f;
    float* d_hidden1_color_f;
    float* p_color_w1_f;
    float* d_color_net_input_f;
    float* p_density_w2_f;
    float* d_hidden1_density_f;
    float* p_density_w1_f;
    float* d_input_hash_features_f;

    // --- NEW BUFFERS FOR STREAM COMPACTION ---
    int* d_ray_sample_counter;      // Per-ray counter for valid samples.
    float* d_temp_sample_ts;        // Temporary, uncompacted storage for t-values.
    uint32_t* d_temp_ray_indices;   // Temporary, uncompacted storage for ray indices.
    int* d_compacted_sample_offsets;// Stores the output of the prefix sum.

    // --- ADD THESE TWO NEW BUFFERS FOR THE SORT FIX ---
    int* d_total_samples_per_ray; // Per-ray counter for coarse + fine samples.
    int* d_final_ray_offsets;     // Output of the final prefix sum.

    TIndexPair* d_final_sorted_TPairs;

    float* d_calculated_near_bounds;
    float* d_calculated_far_bounds;

    float* d_distortion_loss;   // 1 float, accumulator for distortion fwd pass

    RendererWorkspace();

    void allocate(int batch_size, int n_coarse_samples, int n_fine_samples, cudaStream_t stream);
};

// ===================================================================
// Run 76: Workspace for the proposal network pass.
// ===================================================================
struct ProposalRendererWorkspace {
    int max_prop_samples;    // batch_size × n_prop_per_ray
    int max_coarse_samples;  // batch_size × n_coarse_per_ray

    CudaDeviceBuffer<char> m_buf;

    // Proposal uniform pass
    int*          d_prop_sample_counter;
    int*          d_prop_ray_sample_counter;
    int*          d_prop_compacted_offsets;
    float*        d_prop_temp_ts;
    uint32_t*     d_prop_temp_ray_indices;
    float3*       d_prop_positions;
    float*        d_prop_ts;
    uint32_t*     d_prop_ray_indices;
    RayCompactInfo* d_prop_ray_info;
    __half*       d_prop_hash;       // [max_prop × D_in_prop]
    __half*       d_prop_hidden;     // [max_prop × D_hidden_prop]
    float*        d_prop_densities;  // [max_prop] FP32
    float*        d_prop_weights;    // [max_prop]

    // WDL: proposal at guided-coarse positions
    __half*       d_coarse_prop_hash;       // [max_coarse × D_in_prop]
    __half*       d_coarse_prop_hidden;     // [max_coarse × D_hidden_prop]
    float*        d_coarse_prop_densities;  // [max_coarse] FP32
    float*        dL_d_prop_density;        // [max_coarse] WDL gradient
    float*        dL_d_prop_hash;           // [max_coarse × D_in_prop]

    ProposalRendererWorkspace() : max_prop_samples(0), max_coarse_samples(0),
        d_prop_sample_counter(nullptr), d_prop_ray_sample_counter(nullptr),
        d_prop_compacted_offsets(nullptr), d_prop_temp_ts(nullptr),
        d_prop_temp_ray_indices(nullptr), d_prop_positions(nullptr),
        d_prop_ts(nullptr), d_prop_ray_indices(nullptr), d_prop_ray_info(nullptr),
        d_prop_hash(nullptr), d_prop_hidden(nullptr),
        d_prop_densities(nullptr), d_prop_weights(nullptr),
        d_coarse_prop_hash(nullptr), d_coarse_prop_hidden(nullptr),
        d_coarse_prop_densities(nullptr), dL_d_prop_density(nullptr),
        dL_d_prop_hash(nullptr) {}

    void allocate(int batch_size, int n_prop_per_ray, int n_coarse_per_ray,
                  int D_in_prop, int D_hidden_prop, cudaStream_t stream);
};

#endif