#pragma once
#ifndef RENDERER_H
#define RENDERER_H

#include "../common/cuda_wrappers.h"
#include "renderer_workspace.cuh"
#include "../common/distortion_loss.h"

#include "hashing.cuh"
#include "mlp.cuh"
#include "occupancy_grid.cuh"


#include <cublas_v2.h>
#include <cub/cub.cuh>
#include <thrust/device_ptr.h> // You will need these headers for the prefix sum
#include <thrust/scan.h>



const int N_PROPOSAL_SAMPLES = 64;
const int N_MAIN_SAMPLES = 128;



// TEST ON CPU FOR SORTING

// TEST ON CPU FOR SORTING



/**
 * @brief this section has changed from ray sample based method,
 *        to image sample based method, then back to ray sample 
 *        methods again. let us see if the stupid gpt would make
 *        further spiraling error.
 */



// Version for TIndexPair
__device__ __forceinline__ void bitonic_sort_step(TIndexPair* data, int i, int j, bool ascending) {
    float t_i = data[i].t;
    uint32_t idx_i = data[i].original_idx;

    float t_j = data[j].t;
    uint32_t idx_j = data[j].original_idx;

    if ((t_i > t_j) == ascending) {
        data[i].t = t_j;
        data[i].original_idx = idx_j;
        data[j].t = t_i;
        data[j].original_idx = idx_i;
    }
}

// Version for TValuePair
__device__ __forceinline__ void bitonic_sort_step(TValuePair* data, int i, int j, bool ascending) {
    float t_i = data[i].t;
    int idx_i = data[i].original_idx_offset; // Using the correct member name

    float t_j = data[j].t;
    int idx_j = data[j].original_idx_offset; // Using the correct member name

    if ((t_i > t_j) == ascending) {
        data[i].t = t_j;
        data[i].original_idx_offset = idx_j;
        data[j].t = t_i;
        data[j].original_idx_offset = idx_i;
    }
}

// Version for TWeightPair
__device__ __forceinline__ void bitonic_sort_step(TWeightPair* data, int i, int j, bool ascending) {
    float t_i = data[i].t;
    float weight_i = data[i].weight; // Using the correct member name

    float t_j = data[j].t;
    float weight_j = data[j].weight; // Using the correct member name

    if ((t_i > t_j) == ascending) {
        data[i].t = t_j;
        data[i].weight = weight_j;
        data[j].t = t_i;
        data[j].weight = weight_i;
    }
}

__device__ __forceinline__ void bitonic_sort_step(float* data, int i, int j, bool ascending) {
    if ((data[i] > data[j]) == ascending) {
        float temp = data[i];
        data[i] = data[j];
        data[j] = temp;
    }
}

//__device__ inline void bitonic_sort_step_t_weight(TWeightPair* data, int i, int j) {
//    if (data[j].t < data[i].t) {
//        TWeightPair temp = data[i];
//        data[i] = data[j];
//        data[j] = temp;
//    }
//};



__global__ void init_rng_kernel(curandState* states, int n, unsigned long long seed);

// NEW: A workspace to hold all temporary buffers for a single batch.


class Renderer {
public:
    // Run 76: proposal_net/proposal_acc/prop_ws may be nullptr for uniform sampling.
    int render_forward(
        cublasHandle_t handle,
        cudaStream_t stream,
        DeviceHashTableAccessor* table_acc,
        const MLP* mlp,
        const OccupancyGrid* grid,
        int n_rays,
        const float4* d_ray_origins,
        const float4* d_ray_directions,
        float* d_out_near_bounds,
        float* d_out_far_bounds,
        int n_coarse_samples,
        int n_fine_samples,
        RendererWorkspace& ws,
        float4* d_out_pixels,
        const float4* d_ground_truth_colors,
        float3 bg_color,
        bool deterministic = false,
        // Proposal network (optional)
        const ProposalNetwork*      proposal_net = nullptr,
        DeviceHashTableAccessor*    proposal_acc = nullptr,
        ProposalRendererWorkspace*  prop_ws      = nullptr,
        int                         n_prop_samples = 64
    );

    // Run 91: mask_weight=0.3 architectural constant baked into backward kernel.
    void render_backward(
        cublasHandle_t handle,
        cudaStream_t stream,
        DeviceHashTableAccessor* table_acc,
        MLP* mlp,
        int n_rays,
        const float3* dL_d_predicted_rgb,
        const float4* d_gt_colors,
        float rgb_grad_scale,
        RendererWorkspace& ws,
        int n_total_samples,
        const float4* d_ray_origins,
        const float4* d_ray_directions,
        const OccupancyGrid* grid = nullptr,
        float dist_weight = 0.0f
    );

    // Run 78: WDL backward + direct proposal alpha supervision (pure derivative).
    void render_wdl_backward(
        cublasHandle_t handle,
        cudaStream_t stream,
        DeviceHashTableAccessor*   proposal_acc,
        ProposalNetwork*           proposal_net,
        const RendererWorkspace&   main_ws,
        ProposalRendererWorkspace& prop_ws,
        int n_rays,
        int n_coarse_samples,
        float wdl_grad_scale,
        const float4* d_gt_colors = nullptr   // for direct proposal masking
    );
};




__global__ void evaluate_samples_kernel(
    int n_total_samples,
    DeviceHashTableAccessor* table_acc,
    const float3* __restrict__ d_all_sample_positions,
    const uint32_t* __restrict__ d_ray_indices,
    const float3* __restrict__ d_ray_directions,
    int n_rays,
    __half* d_all_hash_features,
    __half* d_all_sh_features
);

__global__ void composite_rays_kernel(
    int n_rays,
    const float* __restrict__ d_far_bounds,
    const RayCompactInfo* __restrict__ d_final_ray_info, // Use the final, correct info
    const float* __restrict__ d_final_sorted_ts,      // Use the final, sorted t-values
    const __half* __restrict__ d_all_densities,
    const __half* __restrict__ d_all_colors,
    // --- Outputs ---
    float4* d_out_pixels,
    float* d_all_sample_dts,
    float* d_all_weights,
    float* d_all_alphas
);

__global__ void compute_backward_initial_grads_kernel(
    int n_rays,
    const float3* __restrict__ dL_d_predicted_rgb,
    const RayCompactInfo* __restrict__ d_ray_info,
    const TIndexPair* __restrict__ d_final_sorted_pairs,
    const float* __restrict__ d_all_sample_dts,
    const __half* __restrict__ d_all_colors,
    const float* __restrict__ d_all_weights,
    const float* __restrict__ d_all_alphas,
    float* dL_d_density,
    float* dL_d_color
);

__global__ void calculate_loss_kernel(
    const float4* predicted_pixels, 
    const float4* ground_truth_pixels, 
    const RayCompactInfo* d_ray_info,
    int n_rays,
    float3* dL_d_predicted_rgb,// Output 
    float* d_per_ray_mse_loss, // Output
    float3 background_color,
    float gradient_scale_factor
);


__global__ void calculate_loss_kernel_mse(
    const float4* predicted_pixels,
    const float4* ground_truth_pixels,
    const RayCompactInfo* d_ray_info,
    int n_rays,
    float3* dL_d_predicted_rgb,
    float* d_per_ray_mse_loss,
    float3 background_color,
    float gradient_scale_factor
);


__global__ void accumulate_hash_gradients_kernel(
    int n_total_samples,
    DeviceHashTableAccessor* table_acc,
    const float3* __restrict__ d_all_sample_positions,
    const float* __restrict__ dL_d_hash_features
);




template <int BLOCK_SIZE>
__global__ void sort_ray_samples_kernel(
    int n_rays,
    int total_samples,
    const RayCompactInfo* __restrict__ d_coarse_ray_info,
    const RayCompactInfo* __restrict__ d_fine_ray_info,
    const float* __restrict__ d_all_sample_ts,
    const int* __restrict__ d_final_ray_offsets,
    TIndexPair* d_final_sorted_pairs,
    RayCompactInfo* d_final_ray_info
) {
    const int thread_idx = threadIdx.x;
    const int ray_idx = blockIdx.x;
    if (ray_idx >= n_rays) return;

    __shared__ TIndexPair s_samples[BLOCK_SIZE];

    const RayCompactInfo coarse_info = d_coarse_ray_info[ray_idx];
    const RayCompactInfo fine_info = d_fine_ray_info[ray_idx];
    const int n_total_samples = coarse_info.n_samples + fine_info.n_samples;

    // IMPORTANT: Initialize ALL threads' shared memory properly
    TIndexPair my_pair;
    if (thread_idx < n_total_samples) {
        int global_idx;
        if (thread_idx < coarse_info.n_samples) {
            global_idx = coarse_info.sample_start_idx + thread_idx;
        } else {
            global_idx = fine_info.sample_start_idx + (thread_idx - coarse_info.n_samples);
        }
        
        // Validate global_idx
        if (global_idx >= 0 && global_idx < total_samples) {
            float t_val = d_all_sample_ts[global_idx];
            if (isnan(t_val)) t_val = INFINITY;

            my_pair.t = t_val;
            my_pair.original_idx = (uint32_t)global_idx;
        } else {
            my_pair.t = INFINITY;
            my_pair.original_idx = UINT32_MAX;
        }
    } else {
        // Threads beyond n_total_samples get dummy values
        my_pair.t = INFINITY;
        my_pair.original_idx = UINT32_MAX;
    }
    
    s_samples[thread_idx] = my_pair;
    __syncthreads();

    // Bitonic Sort - Fixed for proper power-of-2 operation
    #pragma unroll
    for (int size = 2; size <= BLOCK_SIZE; size <<= 1) {
        int dir = (thread_idx & (size >> 1)) == 0; // Direction for this thread
        
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int partner = thread_idx ^ stride;
            
            // Only compare if partner is within block
            if (partner < BLOCK_SIZE) {
                TIndexPair my_val = s_samples[thread_idx];
                TIndexPair partner_val = s_samples[partner];
                
                // Compare and swap based on direction
                bool swap = false;
                if (dir) { // Ascending
                    swap = (partner < thread_idx) && (partner_val.t > my_val.t);
                } else { // Descending
                    swap = (partner < thread_idx) && (partner_val.t < my_val.t);
                }
                
                if (swap) {
                    s_samples[thread_idx] = partner_val;
                    s_samples[partner] = my_val;
                }
            }
            __syncthreads();
        }
    }

    // Write sorted data back
    __shared__ int global_start_idx;
    if (thread_idx == 0) {
        global_start_idx = d_final_ray_offsets[ray_idx];
        d_final_ray_info[ray_idx] = {global_start_idx, n_total_samples};
    }
    __syncthreads();

    // Only write valid samples (not the dummy ones)
    if (thread_idx < n_total_samples) {
        int write_idx = global_start_idx + thread_idx;
        
        if (s_samples[thread_idx].original_idx != UINT32_MAX) {
            // Valid sample: Write it
            d_final_sorted_pairs[write_idx] = s_samples[thread_idx];
        } else {
            // Invalid sample: OVERWRITE garbage with a clean Sentinel
            TIndexPair sentinel;
            sentinel.t = INFINITY;
            sentinel.original_idx = UINT32_MAX;
            d_final_sorted_pairs[write_idx] = sentinel;
        }
    }
};


__global__ void calculate_total_samples_per_ray_kernel(
    int n_rays,
    const RayCompactInfo* d_coarse_ray_info,
    const RayCompactInfo* d_fine_ray_info,
    int* d_total_samples_per_ray // Output array
);

__global__ void composite_final_rays_kernel(
    int n_rays,
    int n_total_samples,
    const float* __restrict__ d_near_bounds,
    const float* __restrict__ d_far_bounds,
    const RayCompactInfo* __restrict__ d_final_ray_info,
    const TIndexPair* __restrict__ d_final_sorted_tpairs,
    const __half* __restrict__ d_all_densities,
    const __half* __restrict__ d_all_colors,
    // --- Outputs ---
    float4* d_out_pixels,
    float* d_all_sample_dts,
    float* d_all_weights,
    float* d_all_alphas,
    const float4* __restrict__ d_ground_truth_colors,
    float3 background_color
);


template <int BLOCK_SIZE>
__global__ void generate_fine_samples_kernel_cub_complete(
    int n_rays,
    int n_fine_samples,
    int max_samples,
    // --- Inputs from Coarse Pass ---
    const RayCompactInfo* __restrict__ d_coarse_ray_info,
    const float* __restrict__ d_all_sample_ts,
    const float* __restrict__ d_all_weights,
    // --- General Ray Data ---
    const float* __restrict__ d_far_bounds,
    const float4* __restrict__ d_ray_origins,
    const float4* __restrict__ d_ray_directions,
    curandState* __restrict__ d_rng_states,
    // --- Outputs ---
    int* d_sample_counter,
    float3* d_all_sample_positions,
    float* d_all_sample_ts_output,
    uint32_t* d_ray_indices,
    RayCompactInfo* d_fine_ray_info,
    bool deterministic
) {
    const int thread_idx = threadIdx.x;
    const int ray_idx = blockIdx.x;

    // Shared variables for the block (Ray)
    __shared__ int ray_start_index;
    __shared__ int samples_to_generate;

    // Initialize shared mem
    if (thread_idx == 0) {
        ray_start_index = -1;
        samples_to_generate = 0;
    }

    float4 o4 = d_ray_origins[ray_idx];
    float4 d4 = d_ray_directions[ray_idx];
    const float3 origins = make_float3(o4.x, o4.y, o4.z);
    const float3 directions = make_float3(d4.x, d4.y, d4.z);

    curandState state = d_rng_states[ray_idx];

    // --- 1. CDF & Sampling Logic ---
    const RayCompactInfo coarse_info = d_coarse_ray_info[ray_idx];
    
    // Check validity
    if (ray_idx < n_rays && coarse_info.n_samples > 0) {
        typedef cub::BlockScan<float, BLOCK_SIZE> BlockScan;
        __shared__ struct {
            TWeightPair pairs[BLOCK_SIZE];
            float cdf[BLOCK_SIZE + 1];
            typename BlockScan::TempStorage cub_temp_storage;
        } s_mem;

        // Load & Pad
        if (thread_idx < coarse_info.n_samples) {
            s_mem.pairs[thread_idx].t = d_all_sample_ts[coarse_info.sample_start_idx + thread_idx];
            s_mem.pairs[thread_idx].weight = d_all_weights[coarse_info.sample_start_idx + thread_idx];
        } else {
            s_mem.pairs[thread_idx].t = INFINITY;
            s_mem.pairs[thread_idx].weight = 0.0f;
        }
        __syncthreads();

        // Sort (Bitonic)
        for (int k = 2; k <= BLOCK_SIZE; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                int ixj = thread_idx ^ j;
                if (ixj > thread_idx) {
                    bool ascending = ((thread_idx & k) == 0);
                    bitonic_sort_step(s_mem.pairs, thread_idx, ixj, ascending);
                }
                __syncthreads();
            }
        }

        // Prefix Sum (CDF)
        float thread_weight = (thread_idx < coarse_info.n_samples) ? (s_mem.pairs[thread_idx].weight + 1e-5f) : 0.0f;
        float exclusive_cdf_val, total_weight_sum;
        BlockScan(s_mem.cub_temp_storage).ExclusiveSum(thread_weight, exclusive_cdf_val, total_weight_sum);

        if (total_weight_sum >= 1e-5f) {
            __syncthreads();
            s_mem.cdf[thread_idx] = exclusive_cdf_val / total_weight_sum;
            if (thread_idx == coarse_info.n_samples - 1) {
                s_mem.cdf[coarse_info.n_samples] = 1.0f;
            }
            __syncthreads();

            // --- 2. CONTIGUOUS ALLOCATION ---
            // Only Thread 0 reserves space for the ENTIRE ray
            if (thread_idx == 0) {
                samples_to_generate = n_fine_samples; // Or calculate dynamic amount
                // Reserve one contiguous block
                ray_start_index = atomicAdd(d_sample_counter, samples_to_generate);
            }
            __syncthreads();

            // --- 3. Parallel Writing to Contiguous Block ---
            // Ensure we got a valid block and fit in memory
            if (ray_start_index != -1 && (ray_start_index + samples_to_generate <= max_samples)) {
                
                for (int i = thread_idx; i < samples_to_generate; i += BLOCK_SIZE) {
                    float u;
                    float t_jitter;

                    if (deterministic) {
                        u = (float(i) + 0.5f) / float(samples_to_generate);
                        t_jitter = 0.5f;
                    } else {
                        u = curand_uniform(&state);
                        t_jitter = curand_uniform(&state);
                    }
                    
                    // Inverse CDF Sampling
                    int bin = 0;
                    int low = 0, high = coarse_info.n_samples;
                    while (low < high) {
                        int mid = low + (high - low) / 2;
                        if (u >= s_mem.cdf[mid + 1]) low = mid + 1; else high = mid;
                    }
                    bin = min(low, coarse_info.n_samples - 1);

                    const float t_start = s_mem.pairs[bin].t;
                    const float t_end = (bin + 1 < coarse_info.n_samples) ? s_mem.pairs[bin + 1].t : d_far_bounds[ray_idx];
                    float t = t_start + (t_end - t_start) * t_jitter;

                    // nan sanitation
                    if (isnan(t) || isinf(t)) t = t_start;
                    
                    const int global_write_idx = ray_start_index + i;
                    
                    d_all_sample_positions[global_write_idx] = origins + t * directions;
                    d_ray_indices[global_write_idx] = ray_idx;
                    d_all_sample_ts_output[global_write_idx] = t;
                }
            } else if (thread_idx == 0 && ray_start_index != -1) {
                // Rollback if we exceeded max_samples (optional but good hygiene)
                 atomicSub(d_sample_counter, samples_to_generate);
                 samples_to_generate = 0;
            }
        }
    }

    // --- 4. Final Metadata Update ---
    if (thread_idx == 0 && ray_idx < n_rays) {
        if (samples_to_generate > 0 && ray_start_index != -1) {
            d_fine_ray_info[ray_idx] = {ray_start_index, samples_to_generate};
        } else {
            d_fine_ray_info[ray_idx] = {0, 0};
        }
        d_rng_states[ray_idx] = state;
    }
}





#endif // RENDERER_H