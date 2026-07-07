#pragma once
#ifndef  HASHING_H
#define  HASHING_H


// UTILS libs
#include "nerf_config.cuh"
#include "../../UTIL/cpu_util.h"
#include "../../UTIL/err_handle.h"
#include "../common/cuda_wrappers.h"
#include "../common/math_utils.h"
#include "nerf_config.cuh"


// C/C++ libs
#include <stdio.h>
#include <stdlib.h>
#include <iostream>
#include <cmath>
#include <cassert>
#include <vector>

// CUDA libs
#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <curand_kernel.h> // random values generation in parallel




/////////////////////////////////////////////////////////////////////////
// ------------- Hashing ------------- //
/////////////////////////////////////////////////////////////////////////

class OccupancyGrid;


//const unsigned long PRIMES[3] = {1, 2654435761, 805459861};

struct hash_level {
    int T;  // Number of entries in the hash table
    int F;  // Feature dimension
    int N_l;  // Resolution at this level
    uint32_t primes[3];  // Prime numbers for hashing
    __half2* entries;  // Hash table entries (FP16)
    float2* master;   // Master copy of parameters (FP32)
    float2* sum_grad; // Sum of gradients
    float2* momentum; // 1st moment estimate
    float2* variance; // 2nd moment estimate
    int* count;       // Count of updates
    int* locks;       // For collision resolution

    // Default constructor
    hash_level() : T(0), F(0), N_l(0) {
        primes[0] = 1u;
        primes[1] = 2654435761u;
        primes[2] = 805459861u;
    }

    // Parameterized constructor
    hash_level(int t_val, int f_val) : T(t_val), F(f_val), N_l(0) {
        primes[0] = 1u;
        primes[1] = 2654435761u;
        primes[2] = 805459861u;

    }

    // Rule of Five:
    hash_level(const hash_level&) = delete;
    hash_level& operator=(const hash_level&) = delete;
    hash_level(hash_level&& other) noexcept = default; // Relies on Cuda...Buffer move ops
    hash_level& operator=(hash_level&& other) noexcept = default; // Relies on Cuda...Buffer move ops
};



// --- OPTIMIZATION 1: Define a Cache Entry struct and constants ---
// The cache will store key-value pairs.
// Key: The index in the global gradient table.
// Value: The accumulated gradient.
struct CacheEntry {
    unsigned int key;
    float2 value;
};

// --- Tunable Parameters ---
// CACHE_SIZE must be a power of two. 1024 or 2048 are good starting points.
constexpr int CACHE_SIZE = 2048; 
// The number of times a thread will try to find a spot in the cache before giving up.
constexpr int MAX_PROBES = 16;


typedef struct DeviceHashTableAccessor {
    hash_level* d_levels_array; // <<< This will point to an ARRAY of hash_level structs ON THE DEVICE
    int L;
    int N_min; // If needed by kernels
    int N_max; // If needed by kernels
    int T_per_level; // If needed by kernels
    // Add any other global table parameters kernels might need

    __device__ void encode(
        const float3& pos, 
        __half* out_features
    ) const {
    // Correctly use F_val from your config file.
        const int N_FEAT_PER_LEVEL_H2 = F_val / 2; // This will be 4 / 2 = 2
        
        // Cast the output pointer for __half2 operations.
        __half2* out_features_h2 = reinterpret_cast<__half2*>(out_features);
        
        // It's safer and cleaner to clear the output buffer right before use.
        // The total feature dimension is L * F_val.
        for (int i = 0; i < L * N_FEAT_PER_LEVEL_H2; ++i) {
            out_features_h2[i] = __float2half2_rn(0.0f);
        }
    
        for (int l = 0; l < L; ++l) {
            const hash_level& level = d_levels_array[l];
            const int T_per_level_l = level.T;
            
            // Correctly calculate the output pointer for the current level.
            __half2* level_out_features_h2 = out_features_h2 + l * N_FEAT_PER_LEVEL_H2;
        
            float3 scaled_pos = make_float3(pos.x * level.N_l, pos.y * level.N_l, pos.z * level.N_l);
            float3 floor_pos = make_float3(floorf(scaled_pos.x), floorf(scaled_pos.y), floorf(scaled_pos.z));
            float3 local_pos = scaled_pos - floor_pos;
            int3 base_coords = make_int3(floor_pos.x, floor_pos.y, floor_pos.z);
            
            // --- Accumulate in local registers ---
            // The accumulator array must be sized to hold all features for the level.
            __half2 acc[N_FEAT_PER_LEVEL_H2];
            for(int i = 0; i < N_FEAT_PER_LEVEL_H2; ++i) {
                acc[i] = __float2half2_rn(0.0f);
            }
        
            #pragma unroll
            for (int corner_idx = 0; corner_idx < 8; ++corner_idx) {
                int3 corner_coords;
                corner_coords.x = base_coords.x + (corner_idx & 1);
                corner_coords.y = base_coords.y + ((corner_idx & 2) >> 1);
                corner_coords.z = base_coords.z + ((corner_idx & 4) >> 2);
                
                unsigned int hash = 0;
                hash ^= (unsigned int)corner_coords.x * level.primes[0];
                hash ^= (unsigned int)corner_coords.y * level.primes[1];
                hash ^= (unsigned int)corner_coords.z * level.primes[2];
                
                // This is correct since T_per_level is a power of 2.
                unsigned int table_idx = hash & (T_per_level_l - 1);
                
                float weight = 1.0f;
                weight *= (corner_idx & 1) ? local_pos.x : (1.0f - local_pos.x);
                weight *= (corner_idx & 2) ? local_pos.y : (1.0f - local_pos.y);
                weight *= (corner_idx & 4) ? local_pos.z : (1.0f - local_pos.z);
                __half h_weight = __float2half(weight);
                __half2 h2_weight = __half2(h_weight, h_weight);
                
                // This inner loop now correctly processes all F_val features.
                for (int f = 0; f < N_FEAT_PER_LEVEL_H2; ++f) {
                    __half2 table_val = reinterpret_cast<__half2*>(level.entries)[table_idx * N_FEAT_PER_LEVEL_H2 + f];
                    acc[f] = __hadd2(acc[f], __hmul2(table_val, h2_weight));
                }
            }
        
            // Write the final accumulated values from registers to the output.
            for (int f = 0; f < N_FEAT_PER_LEVEL_H2; ++f) {
                level_out_features_h2[f] = acc[f];
            }
        }
    }

    
    __device__ void add_grid_gradients(
        const float3& pos,          // Input: The 3D position of the sample.
        const float* grad_features  // Input: The incoming gradient for the features (dL/dFeatures).
    ) const {
        
        // Iterate over each hash grid level.
        for (int l = 0; l < L; ++l) {
            const hash_level& level = d_levels_array[l];
            const int F_per_level = level.F; // Typically 2
            const int T_per_level_l = level.T;

            // --- 1. Calculate voxel indices and local coordinates ---
            float3 scaled_pos = make_float3(
                pos.x * level.N_l, 
                pos.y * level.N_l, 
                pos.z * level.N_l
            );
            float3 floor_pos = make_float3(
                floorf(scaled_pos.x), 
                floorf(scaled_pos.y), 
                floorf(scaled_pos.z)
            );
            float3 local_pos = scaled_pos - floor_pos; // Trilinear interpolation weights
            int3 base_coords = make_int3(floor_pos.x, floor_pos.y, floor_pos.z);

            // --- 2. Iterate over the 8 corners of the voxel ---
            for (int corner_idx = 0; corner_idx < 8; ++corner_idx) {
                // --- 3. Compute hash index for the corner ---
                int3 corner_coords;
                corner_coords.x = base_coords.x + ((corner_idx & 1) ? 1 : 0);
                corner_coords.y = base_coords.y + ((corner_idx & 2) ? 1 : 0);
                corner_coords.z = base_coords.z + ((corner_idx & 4) ? 1 : 0);

                unsigned int hash = 0;
                hash ^= (unsigned int)corner_coords.x * level.primes[0];
                hash ^= (unsigned int)corner_coords.y * level.primes[1];
                hash ^= (unsigned int)corner_coords.z * level.primes[2];
                unsigned int table_idx = hash & (T_per_level_l - 1);

                // --- 4. Calculate trilinear interpolation weight for this corner ---
                float weight = 1.0f;
                if (corner_idx & 1) weight *= local_pos.x; else weight *= (1.0f - local_pos.x);
                if (corner_idx & 2) weight *= local_pos.y; else weight *= (1.0f - local_pos.y);
                if (corner_idx & 4) weight *= local_pos.z; else weight *= (1.0f - local_pos.z);

                // --- 5. Distribute gradients and accumulate using atomicAdd ---
                // The features for each level are offset in the input gradient array.
                const float* grad_level_features = grad_features + l * F_per_level;

                // Since gradients are float2 and atomicAdd works on float, we do it per component.
                for (int f = 0; f < F_per_level / 2; ++f) {
                    float grad_x = weight * grad_level_features[f * 2 + 0];
                    float grad_y = weight * grad_level_features[f * 2 + 1];
                    atomicAdd(&(level.sum_grad[table_idx * (F_per_level/2) + f].x), grad_x);
                    atomicAdd(&(level.sum_grad[table_idx * (F_per_level/2) + f].y), grad_y);
                    
                    // DEBUG
                    //if (threadIdx.x == 0 && blockIdx.x == 0 && l == 0 && f == 0) {
                    //    printf("TEST: Incoming grad_features[0]=%.9f, weight=%.6f, product=%.9f\n",
                    //        grad_features[0], weight, weight * grad_level_features[0]);
                    //    }
                    // DEBUG
                    }
                }
            }
    };

    // Per-level octahedral cone (Run 122): 8 sample points per level at radius max(world_cone_r, 0.5/N_L).
    // 6 axis-aligned vertices + 2 body-diagonal vertices cover all major spatial directions.
    //
    // Run 124 (density-weighted cone): instead of a flat 1/8 average, each of the 8
    // sample points is weighted by the L1 norm of its trilinearly-interpolated feature
    // vector. Untrained "air" entries sit near their ~0.01 init scale; trained "surface"
    // entries grow well past it. This biases the blend toward metal, not air, so the
    // cone smooths along the surface instead of bleeding surface features into the void.
    // The weight is treated as detached (not differentiated): backward recomputes the
    // same weights from the current hash table to redistribute gradients consistently.

    // Shared by encode_cone / add_grid_gradients_cone: trilinearly interpolate this
    // level's features at `sp` and return both the feature vector and its L1-norm
    // "presence" weight.
    __device__ void cone_sample(
        const hash_level& lev,
        const float3& sp,
        __half2* fk_out,   // size F_val/2
        float& weight_out
    ) const {
        const int NH2 = F_val / 2;
        float3 sc = make_float3(sp.x * lev.N_l, sp.y * lev.N_l, sp.z * lev.N_l);
        float3 fp = make_float3(floorf(sc.x), floorf(sc.y), floorf(sc.z));
        float3 lp = sc - fp;
        int3 base = make_int3((int)fp.x, (int)fp.y, (int)fp.z);

        for (int f = 0; f < NH2; f++) fk_out[f] = __float2half2_rn(0.0f);

        for (int c = 0; c < 8; c++) {
            int3 corner = make_int3(base.x + (c & 1),
                                   base.y + ((c & 2) >> 1),
                                   base.z + ((c & 4) >> 2));
            unsigned int h = 0;
            h ^= (unsigned int)corner.x * lev.primes[0];
            h ^= (unsigned int)corner.y * lev.primes[1];
            h ^= (unsigned int)corner.z * lev.primes[2];
            unsigned int tidx = h & (lev.T - 1);

            float tw = 1.0f;
            tw *= (c & 1) ? lp.x : (1.0f - lp.x);
            tw *= (c & 2) ? lp.y : (1.0f - lp.y);
            tw *= (c & 4) ? lp.z : (1.0f - lp.z);
            __half2 tw2 = __float2half2_rn(tw);

            for (int f = 0; f < NH2; f++) {
                __half2 val = reinterpret_cast<__half2*>(lev.entries)[tidx * NH2 + f];
                fk_out[f] = __hadd2(fk_out[f], __hmul2(val, tw2));
            }
        }

        float norm = 0.0f;
        for (int f = 0; f < NH2; f++) {
            float2 v = __half22float2(fk_out[f]);
            norm += fabsf(v.x) + fabsf(v.y);
        }
        weight_out = norm;
    }

    __device__ void encode_cone(
        const float3& pos,
        float world_cone_r,
        __half* out_features
    ) const {
        const int NH2 = F_val / 2;
        const float EPS_W = 1e-3f;  // floor: presence ~0.02 at init, stays subdominant
        __half2* out_h2 = reinterpret_cast<__half2*>(out_features);
        for (int i = 0; i < L * NH2; i++) out_h2[i] = __float2half2_rn(0.0f);

        const float EPS = 1e-6f;
        const float S = 0.57735027f;  // 1/sqrt(3)
        const float tdx[8] = { 1, -1,  0,  0,  0,  0,  S, -S};
        const float tdy[8] = { 0,  0,  1, -1,  0,  0,  S, -S};
        const float tdz[8] = { 0,  0,  0,  0,  1, -1,  S, -S};

        for (int l = 0; l < L; l++) {
            const hash_level& lev = d_levels_array[l];
            const float level_r = fmaxf(world_cone_r, 0.5f / lev.N_l);

            __half2 fk[8][2];
            float w_k[8];

            for (int k = 0; k < 8; k++) {
                float3 sp;
                sp.x = fminf(fmaxf(pos.x + level_r * tdx[k], 0.0f), 1.0f - EPS);
                sp.y = fminf(fmaxf(pos.y + level_r * tdy[k], 0.0f), 1.0f - EPS);
                sp.z = fminf(fmaxf(pos.z + level_r * tdz[k], 0.0f), 1.0f - EPS);
                cone_sample(lev, sp, fk[k], w_k[k]);
            }

            float sum_w = EPS_W;
            for (int k = 0; k < 8; k++) sum_w += w_k[k];
            const float inv_sum = 1.0f / sum_w;

            __half2 acc[2];
            acc[0] = __float2half2_rn(0.0f);
            acc[1] = __float2half2_rn(0.0f);
            for (int k = 0; k < 8; k++) {
                __half2 wk2 = __float2half2_rn(w_k[k] * inv_sum);
                for (int f = 0; f < NH2; f++) {
                    acc[f] = __hadd2(acc[f], __hmul2(fk[k][f], wk2));
                }
            }

            __half2* level_out = out_h2 + l * NH2;
            for (int f = 0; f < NH2; f++) level_out[f] = acc[f];
        }
    }

    __device__ void add_grid_gradients_cone(
        const float3& pos,
        float world_cone_r,
        const float* grad_features
    ) const {
        const float EPS = 1e-6f;
        const float EPS_W = 1e-3f;
        const float S = 0.57735027f;
        const float tdx[8] = { 1, -1,  0,  0,  0,  0,  S, -S};
        const float tdy[8] = { 0,  0,  1, -1,  0,  0,  S, -S};
        const float tdz[8] = { 0,  0,  0,  0,  1, -1,  S, -S};

        for (int l = 0; l < L; l++) {
            const hash_level& lev = d_levels_array[l];
            const int FH = lev.F / 2;
            const float level_r = fmaxf(world_cone_r, 0.5f / lev.N_l);
            const float* grad_l = grad_features + l * lev.F;

            // Recompute the same (detached) presence weights as the forward pass so
            // gradients are redistributed in proportion to each point's contribution.
            float w_k[8];
            __half2 fk_tmp[2];
            for (int k = 0; k < 8; k++) {
                float3 sp;
                sp.x = fminf(fmaxf(pos.x + level_r * tdx[k], 0.0f), 1.0f - EPS);
                sp.y = fminf(fmaxf(pos.y + level_r * tdy[k], 0.0f), 1.0f - EPS);
                sp.z = fminf(fmaxf(pos.z + level_r * tdz[k], 0.0f), 1.0f - EPS);
                cone_sample(lev, sp, fk_tmp, w_k[k]);
            }

            float sum_w = EPS_W;
            for (int k = 0; k < 8; k++) sum_w += w_k[k];
            const float inv_sum = 1.0f / sum_w;

            for (int k = 0; k < 8; k++) {
                const float point_weight = w_k[k] * inv_sum;

                float3 sp;
                sp.x = fminf(fmaxf(pos.x + level_r * tdx[k], 0.0f), 1.0f - EPS);
                sp.y = fminf(fmaxf(pos.y + level_r * tdy[k], 0.0f), 1.0f - EPS);
                sp.z = fminf(fmaxf(pos.z + level_r * tdz[k], 0.0f), 1.0f - EPS);

                float3 sc = make_float3(sp.x * lev.N_l, sp.y * lev.N_l, sp.z * lev.N_l);
                float3 fp = make_float3(floorf(sc.x), floorf(sc.y), floorf(sc.z));
                float3 lp = sc - fp;
                int3 base = make_int3((int)fp.x, (int)fp.y, (int)fp.z);

                for (int c = 0; c < 8; c++) {
                    int3 corner = make_int3(base.x + (c & 1),
                                           base.y + ((c & 2) >> 1),
                                           base.z + ((c & 4) >> 2));
                    unsigned int h = 0;
                    h ^= (unsigned int)corner.x * lev.primes[0];
                    h ^= (unsigned int)corner.y * lev.primes[1];
                    h ^= (unsigned int)corner.z * lev.primes[2];
                    unsigned int tidx = h & (lev.T - 1);

                    float w = point_weight;
                    w *= (c & 1) ? lp.x : (1.0f - lp.x);
                    w *= (c & 2) ? lp.y : (1.0f - lp.y);
                    w *= (c & 4) ? lp.z : (1.0f - lp.z);

                    for (int f = 0; f < FH; f++) {
                        atomicAdd(&lev.sum_grad[tidx * FH + f].x, w * grad_l[f * 2 + 0]);
                        atomicAdd(&lev.sum_grad[tidx * FH + f].y, w * grad_l[f * 2 + 1]);
                    }
                }
            }
        }
    }
} DeviceHashTableAccessor;





__global__ void initialize_hash_entries_kernel(
    __half2* entries, size_t n_elements, 
    unsigned long long seed
);


__global__ void copy_half2_to_float2_kernel(
    const __half2* src, float2* dst, size_t n
);


class HashTable {

public:
    std::vector<hash_level> levels; // array of L hash levels
    int L;              // Number of levels (default 16)
    int N_min;          // Coarsest resolution
    int N_max;          // Finest resolution
    int T_per_level;
    std::vector<int> N_l_values;

    CudaDeviceBuffer<__half2> all_entries;
    CudaDeviceBuffer<float2> all_master_params;
    CudaManagedBuffer<float2> all_sum_grads;
    CudaManagedBuffer<float2> all_momentum;
    CudaManagedBuffer<float2> all_variance;
    CudaManagedBuffer<int> all_counts;
    CudaManagedBuffer<int> all_locks;


private:
    // RAII wrappers for the device-side representation
    mutable CudaDeviceBuffer<hash_level> d_levels_array_buffer_;
    mutable CudaDeviceBuffer<DeviceHashTableAccessor> d_accessor_buffer_;
    mutable bool device_representation_synced_;


public:
    // Constructor: move init hash table here
    HashTable(int nlevels, int n_min_val, int n_max_val, int t_val_per_level) :
        L(nlevels),
        N_min(n_min_val),
        N_max(n_max_val),
        T_per_level(t_val_per_level),
        device_representation_synced_(false)
    {
        // Conditions Check
        THROW_IF_ERROR_CONDITION(L <= 0, std::invalid_argument, "L must be > 0");
        THROW_IF_ERROR_CONDITION(N_min <= 0, std::invalid_argument, "N_min must be > 0");

        printf("Constructing HashTable L=%d, N_min=%d, N_max=%d, T_per_level=%d\n", L, N_min, N_max, T_per_level);

        // Calculate total size needed for all levels, assuming F=4
        const int F = F_val;
        size_t elements_per_level_float2 = (size_t)T_per_level * (F / 2);
        size_t total_float2_elements = (size_t)L * elements_per_level_float2;
        
        size_t elements_per_level_half2 = (size_t)T_per_level * (F / 2); // F/2 because a __half2 holds 2 halfs
        size_t total_half2_elements = (size_t)L * elements_per_level_half2;
        
        
        size_t total_int_elements = (size_t)L * T_per_level;


        // Allocate one large, contiguous buffer for each parameter type
        all_entries       = CudaDeviceBuffer<__half2>(total_half2_elements);        
        all_master_params = CudaDeviceBuffer<float2>(total_float2_elements);
        all_sum_grads     = CudaManagedBuffer<float2>(total_float2_elements);
        all_momentum      = CudaManagedBuffer<float2>(total_float2_elements);
        all_variance      = CudaManagedBuffer<float2>(total_float2_elements);
        all_counts        = CudaManagedBuffer<int>(total_int_elements);
        all_locks         = CudaManagedBuffer<int>(total_int_elements);

        // Initialize all allocated memory to zero to be safe
        const int block_size = 256;
        const int grid_size = (all_entries.size() + block_size - 1) / block_size;
        unsigned long long seed = 1337ULL;
        initialize_hash_entries_kernel<<<grid_size, block_size>>>(
            all_entries.get(), 
            all_entries.size(), 
            seed
        );
        CHECK_CUDA_THROW(cudaDeviceSynchronize());

        // Copy initialized FP16 values to FP32 master parameters
        const int copy_threads = 256;
        const int copy_blocks = (total_float2_elements + copy_threads - 1) / copy_threads;
        copy_half2_to_float2_kernel<<<copy_blocks, copy_threads>>>(
            all_entries.get(), all_master_params.get(), total_float2_elements);
        CHECK_CUDA_THROW(cudaDeviceSynchronize());

       
        CHECK_CUDA_THROW(cudaMemset(all_sum_grads.get(), 0, all_sum_grads.nbytes()));
        CHECK_CUDA_THROW(cudaMemset(all_momentum.get(), 0, all_momentum.nbytes()));
        CHECK_CUDA_THROW(cudaMemset(all_variance.get(), 0, all_variance.nbytes()));
        CHECK_CUDA_THROW(cudaMemset(all_counts.get(), 0, all_counts.nbytes()));
        CHECK_CUDA_THROW(cudaMemset(all_locks.get(), 0, all_locks.nbytes()));


        // DEBUG In HashTable constructor, after allocation
        printf("entries buffer: %p\n", all_entries.get());
        printf("sum_grad buffer: %p\n", all_sum_grads.get());


        // ====================================================================
        // === ADD THIS NEW BLOCK TO PREFETCH MANAGED MEMORY TO THE GPU      ===
        // ====================================================================
        printf("  Prefetching managed optimizer states to GPU...\n");
        int device = -1;
        CHECK_CUDA_THROW(cudaGetDevice(&device));

        
        // Calculate and store resolution N_l for each level
        N_l_values.resize(L);
        double b = (L > 1) ? std::exp((std::log((double)N_max) - std::log((double)N_min)) / (L - 1)) : 1.0;
        for (int l = 0; l < L; ++l) {
            N_l_values[l] = static_cast<int>(std::floor(N_min * std::pow(b, (double)l)));
            printf("  HashTable: Level %d configured with N_l=%d\n", l, N_l_values[l]);
        }
    };




    // Method to prepare and get the device-side accessor pointer
    // mad const, but modifies mutable members for caching behavior
    DeviceHashTableAccessor* get_device_accessor() const {
        if (!device_representation_synced_) {
            printf("HashTable: Device representation is not synced. Preparing device data...\n");

            std::vector<hash_level> host_levels_pod(L);
            const size_t elements_per_level_float2 = (size_t)T_per_level * (F_val / 2);
            const size_t elements_per_level_half2 = (size_t)T_per_level * (F_val / 2);
            const size_t elements_per_level_int = (size_t)T_per_level;

            for (int i = 0; i < L; ++i) {
                host_levels_pod[i].T = T_per_level;
                host_levels_pod[i].F = F_val;
                host_levels_pod[i].N_l = N_l_values[i];
                host_levels_pod[i].primes[0] = 1;
                host_levels_pod[i].primes[1] = 2654435761UL;
                host_levels_pod[i].primes[2] = 805459861UL;


                // --- ADD THIS DEBUG PRINT HERE ---
                // This will print the value of T for every single level before it's copied.
                // printf("DEBUG HOST-SIDE: Configuring level %d with T = %u\n", i, host_levels_pod[i].T);


                // Set the raw device pointers by offsetting into the large, consolidated buffers
                host_levels_pod[i].entries   = all_entries.get() + i * elements_per_level_half2;
                host_levels_pod[i].master    = all_master_params.get() + i * elements_per_level_float2;
                host_levels_pod[i].sum_grad  = all_sum_grads.get() + i * elements_per_level_float2;
                host_levels_pod[i].momentum  = all_momentum.get() + i * elements_per_level_float2;
                host_levels_pod[i].variance  = all_variance.get() + i * elements_per_level_float2;
                host_levels_pod[i].count     = all_counts.get() + i * elements_per_level_int;
                host_levels_pod[i].locks     = all_locks.get() + i * elements_per_level_int;
            }

            d_levels_array_buffer_ = CudaDeviceBuffer<hash_level>(L);

            if (L > 0) {
                CHECK_CUDA_THROW(cudaMemcpy(
                    d_levels_array_buffer_.get(),
                    host_levels_pod.data(),
                    d_levels_array_buffer_.nbytes(),
                    cudaMemcpyHostToDevice
                ));
            }

            DeviceHashTableAccessor host_accessor_st;
            host_accessor_st.L = L;
            host_accessor_st.N_min = N_min;
            host_accessor_st.N_max = N_max;
            host_accessor_st.T_per_level = T_per_level;
            host_accessor_st.d_levels_array = d_levels_array_buffer_.get();

            d_accessor_buffer_ = CudaDeviceBuffer<DeviceHashTableAccessor>(1);
            CHECK_CUDA_THROW(cudaMemcpy(
                d_accessor_buffer_.get(),
                &host_accessor_st,
                sizeof(DeviceHashTableAccessor),
                cudaMemcpyHostToDevice
            ));
            printf("  HashTable: Device data prepared successfully.\n");

            device_representation_synced_ = true;
        }
        return d_accessor_buffer_.get();
    };

    // Destructor
    ~HashTable() {
        printf("HashTable Destructor: Cleaning up %d levels. std::vector will handle individual hash_level destructors.\n", L);
        // No explicit delete[] needed for levels_vec.
        // std::vector's destructor calls ~hash_level() for each element.
        // ~hash_level() calls destructors of Cuda...Buffer members.
        // ~Cuda...Buffer() calls cudaFree().
    };


    void adam_update(
        DeviceHashTableAccessor* table_acc,
        float lr, 
        float beta1, 
        float beta2, float epsilon,
        int step, float l2_reg_weight, 
        cudaStream_t stream,
        int batch_size
    );

    void zero_grad(cudaStream_t stream);

    // Calculates the total variation loss across all feature grids
    void tv_loss(float* d_loss_output, cudaStream_t stream = 0);



    // Rule of Five for HashTable:
    // For simplicity in this step, we'll delete copy operations.
    // If you need to copy/move HashTables, you'd implement these carefully.
    HashTable(const HashTable&) = delete;
    HashTable& operator=(const HashTable&) = delete;

    // Move operations can be defaulted if std::vector's move is sufficient.
    //HashTable(HashTable&& other) noexcept = default;
    //HashTable& operator=(HashTable&& other) noexcept = default;

    // Accessor methods
    hash_level& get_level(int index) {
        THROW_IF_ERROR_CONDITION(index < 0 || index >= L,
                                 std::out_of_range,
                                 "HashTable Error: Level index %d out of bounds [0, %d).", index, L);
        return levels[index];
    }

    const hash_level& get_level(int index) const {
        THROW_IF_ERROR_CONDITION(index < 0 || index >= L,
                                 std::out_of_range,
                                 "HashTable Error: Level index %d out of bounds [0, %d).", index, L);
        return levels[index];
    }

    int n_levels() const { return L; }

    // --- MULTI-GPU: Add accessors for gradient synchronization ---
    float2* gradients() {
        return all_sum_grads.get();
    }

    size_t gradients_count_float2() const {
        return all_sum_grads.size();
    }

    size_t gradients_count_floats() const {
        return all_sum_grads.size() * 2;
    }
    // --- End of new methods ---

    void release_optimizer_states();
};


////////////////////// Device Kernels //////////////////////
__device__ __forceinline__ unsigned int spatial_hash(
    int3 grid_coord, 
    const hash_level* level,
    const int N,
    const int level_idx
) {
    /** 
     * Computes a spatial hash index for a 3D grid coordinate.
     * 
     * @param grid_coord Integer 3D coordinates of a voxel corner, typically computed as floor(scaled_xyz).
     * @param T Size of the hash table (number of entries per level).
     * @param primes[3] Large prime numbers used to decorrelate spatial dimensions.
     * 
     * @return A hash index in [0, T-1] mapping the 3D coordinate to a hash table entry.
     * 
     * @note 
     * - Must be called from device code (GPU).
     * - Uses prime number multiplication and XOR to minimize hash collisions.
     * - Does NOT include collision resolution in this base implementation.
     * 
     * Hash Formula:
     * h(x,y,z) = (x ⊕ (y * π₂) ⊕ (z * π₃)) % T
     * Where π₁, π₂, π₃ are large primes (~10⁹ range).
     */
    // First check: Is the 'level' pointer itself valid?
    
    

    
    if (level->T == 0) {
        printf("FATAL ERROR in spatial_hash: level->T is ZERO! level_idx=%d\n", level_idx);
        return 0;
    }

    unsigned int hash = 0;
    hash ^= (unsigned int)grid_coord.x * level->primes[0];
    hash ^= (unsigned int)grid_coord.y * level->primes[1];
    hash ^= (unsigned int)grid_coord.z * level->primes[2];

    // This is the correct, fast method.
    return hash & (level->T - 1);
}







static constexpr int D_in = N_LEVELS * F_val;

__device__ inline void hash_encode_kernel(
    const float3& sample_pos, // [-1.5, 1.5] Coords
    const DeviceHashTableAccessor* table_acc,
    __half* output_features
) {
    const int N_FEAT_PER_LEVEL_H2 = F_val / 2;
    __half2* output_features_h2 = reinterpret_cast<__half2*>(output_features);

    for (int i = 0; i < N_LEVELS * N_FEAT_PER_LEVEL_H2; i++) {
        output_features_h2[i] = __float2half2_rn(0.0f);
    };

    for (int l = 0; l < N_LEVELS; ++l) {
        const hash_level& level = table_acc->d_levels_array[l];
        __half2* level_out_features_h2 = output_features_h2 + l * N_FEAT_PER_LEVEL_H2;

        float3 scaled_pos = make_float3(sample_pos.x * level.N_l, sample_pos.y * level.N_l, sample_pos.z * level.N_l);
        float3 floor_pos = make_float3(floorf(scaled_pos.x), floorf(scaled_pos.y), floorf(scaled_pos.z));
        float3 local_pos = scaled_pos - floor_pos;
        int3 base_coords = make_int3(floor_pos.x, floor_pos.y, floor_pos.z);

        // Use local registers for accumulation
        __half2 acc[N_FEAT_PER_LEVEL_H2];
        for(int i = 0; i < N_FEAT_PER_LEVEL_H2; ++i) acc[i] = __float2half2_rn(0.0f);

        #pragma unroll
        for (int corner_idx = 0; corner_idx < 8; ++corner_idx) {
            int3 corner_coords = make_int3(
                base_coords.x + (corner_idx & 1),
                base_coords.y + ((corner_idx & 2) >> 1),
                base_coords.z + ((corner_idx & 4) >> 2)
            );

            unsigned int hash = 0;
            hash ^= (unsigned int)corner_coords.x * level.primes[0];
            hash ^= (unsigned int)corner_coords.y * level.primes[1];
            hash ^= (unsigned int)corner_coords.z * level.primes[2];

            // Use the fast bitmask instead of the slow modulo
            unsigned int table_idx = hash & (level.T - 1);

            float weight = 1.0f;
            weight *= (corner_idx & 1) ? local_pos.x : (1.0f - local_pos.x);
            weight *= (corner_idx & 2) ? local_pos.y : (1.0f - local_pos.y);
            weight *= (corner_idx & 4) ? local_pos.z : (1.0f - local_pos.z);
            __half2 h2_weight = __float2half2_rn(weight);

            // This loop correctly handles any F_val
            for (int f = 0; f < N_FEAT_PER_LEVEL_H2; ++f) {
                __half2 table_val = level.entries[table_idx * N_FEAT_PER_LEVEL_H2 + f];
                acc[f] = __hadd2(acc[f], __hmul2(table_val, h2_weight));
            }
        }

        for (int f = 0; f < N_FEAT_PER_LEVEL_H2; ++f) {
            level_out_features_h2[f] = acc[f];
        }
    }
};


__global__ void calculate_density_tv_loss_kernel(
    const float* density_grid,  // 3D density grid
    int3 resolution,
    float* tv_loss
);




__global__ void adam_update_kernel(
    DeviceHashTableAccessor* table,
    float lr,
    float beta1,
    float beta2,
    float epsilon,
    int step,
    float grad_clip_val
);

__global__ void calculate_tv_grad_kernel(
    DeviceHashTableAccessor* table,
    float tv_loss_weight,
    float* d_total_tv_loss
);

__global__ void init_gradients_kernel(
    float2* d_sum_grad,
    int n_elements, 
    float val
);

__global__ void zero_grad_kernel(
    float* grad, 
    int n_elements
);


////////////////////// Device Kernels //////////////////////



////////////////////// Host Kernels //////////////////////


// ====================================================================
//  Step 1: Host Allocation (Inside init_hash_table)
// ====================================================================
// 
// [ HOST CPU MEMORY (RAM) ]                                     [ GPU DEVICE MEMORY ]
// -------------------------                                     ---------------------
// 
// 1. hash_table* table = malloc(sizeof(hash_table))
//    +-----------------+
//    | hash_table      | <---- 'table' pointer (Host address, e.g., 0x555...)
//    |-----------------|
//    | L               | (int, e.g., 16)
//    | N_min           | (int)
//    | N_max           | (int)
//    | levels          | (hash_level* pointer, initially garbage)
//    +-----------------+
// 
// 2. table->levels = malloc(L * sizeof(hash_level))
//    +-----------------+
//    | hash_table      |
//    |-----------------|
//    | L               |
//    | N_min           |
//    | N_max           |
//    | levels          | ---+
//    +-----------------+    |
//                         |
//                         V
//                       +-------------------+ <---- table->levels pointer (Host address, e.g., 0x555...)
//                       | hash_level[0]     | (sizeof(hash_level) bytes on HOST)
//                       |-------------------|
//                       | hash_level[1]     | (sizeof(hash_level) bytes on HOST)
//                       |-------------------|
//                       | ...               | (...)
//                       |-------------------|
//                       | hash_level[L-1]   | (sizeof(hash_level) bytes on HOST)
//                       +-------------------+
// 
// ====================================================================
//  Step 2: Per-Level GPU Allocation & Host Pointer Storage
//          (Inside loop in init_hash_table calling init_hash_level)
// ====================================================================
// 
// [ HOST CPU MEMORY (RAM) ]                                     [ GPU DEVICE MEMORY ]
// -------------------------                                     ---------------------
//                                                               (Allocated by cudaMalloc/cudaMallocManaged)
// 
//                       +-------------------+
//  For l = 0:           | hash_level[0]     | <--- Address passed to init_hash_level
//                       |-------------------|
//                       | entries  (ptr) ---|---------------------> [ GPU Buffer: FP16 Entries (Size T*F*half) ]
//                       | master   (ptr) ---|---------------------> [ GPU Buffer: FP32 Master (Size T*F*float) ]
//                       | sum_grad (ptr) ---|---------------------> [ GPU Buffer: float2 Gradients (Size T*float2) ] (Managed)
//                       | momentum (ptr) ---|---------------------> [ GPU Buffer: float2 Momentum (Size T*float2) ] (Managed)
//                       | variance (ptr) ---|---------------------> [ GPU Buffer: float2 Variance (Size T*float2) ] (Managed)
//                       | locks    (ptr) ---|---------------------> [ GPU Buffer: int Locks (Size T*int) ] (Managed)
//                       | T        (int)    | (e.g., 16384) <-- Set by init_hash_level
//                       | F        (int)    | (e.g., 2)     <-- Set by init_hash_level
//                       | N_1      (int)    | (e.g., 16)    <-- Set by init_hash_level
//                       | primes   (arr)    |               <-- Set by init_hash_level
//                       |-------------------|
//  For l = 1:           | hash_level[1]     | <--- Address passed to init_hash_level
//                       |-------------------|
//                       | entries  (ptr) ---|---------------------> [ GPU Buffer: FP16 Entries (Size T*F*half) ] (Separate Allocation)
//                       | master   (ptr) ---|---------------------> [ GPU Buffer: FP32 Master (Size T*F*float) ] (Separate Allocation)
//                       | sum_grad (ptr) ---|---------------------> [ GPU Buffer: float2 Gradients (Size T*float2) ] (Managed, Separate)
//                       | ... etc ...       | (Points to *different* GPU buffers than level 0)
//                       | T        (int)    | (e.g., 16384)
//                       | F        (int)    | (e.g., 2)
//                       | N_1      (int)    | (e.g., 22)
//                       |-------------------|
//                       | ...               | (Repeated for all L levels)
//                       |-------------------|
//                       | hash_level[L-1]   |
//                       +-------------------+
// 
// ====================================================================
//  Step 3: Usage (e.g., in Kernels or Host Code)
// ====================================================================
// 
// * **Host Code (`test_adam_update`)**:
//     * Accesses `table->levels[l]` (the host struct).
//     * Reads `table->levels[l].T` (host value).
//     * Gets `table->levels[l].sum_grad` (the *value* of the pointer, which is a GPU address) and passes it to `init_gradients_kernel`.
//     * Passes `table` (host pointer) to `adam_update_kernel`.
//     * Gets `table->levels[l].master` (GPU address) and passes it to `cudaMemcpy` DtoH.
// 
// * **Device Code (`adam_update_kernel`)**:
//     * Receives `table` pointer (points to host struct, requires Unified Memory or specific handling if not managed/mapped). **Correction:** Often, the relevant *device pointers* from the table are passed directly, or the table struct is copied to device memory if small enough. Assuming Unified Memory or appropriate handling here based on your code running. Let's assume the kernel can access `table->levels[level_idx]`.
//     * Reads `level = table->levels[level_idx]` (makes a local copy of the struct, including the GPU pointer values).
//     * Uses `level.sum_grad` (the GPU address) to read gradient data from GPU memory.
//     * Uses `level.master` (the GPU address) to read/write master parameters in GPU memory.
//     * Uses `level.T`, `level.N_1` (scalar values copied into the kernel's local state).



__device__ __host__ inline int gcd(int a, int b) {
    /**
     * Greatest Common Devisor
     */
    while(b != 0) {
        int temp = b;
        b = a % b;
        a = temp;
    }
    return a;
}

inline void validate_primes(HashTable* table) {
    for(int l=0; l<table->L; l++) {
        // Check pairwise coprime
        assert(gcd(table->levels[l].primes[1], table->levels[l].primes[2]) == 1);
    }
}



/*
static __device__ void accumulate_gradients_merged_kernel(
    DeviceHashTableAccessor* table,
    const float3& sample_pos,          // Input the sample position directly
    const float* __restrict__ dL_d_feat // This is the gradient dL/dy
) {
    const int N_LEVELS = table->L;

    // A single thread now loops over all feature dimensions.
    // It no longer gets its index from threadIdx.x.
    for (int feat_idx = 0; feat_idx < N_LEVELS * F_val; ++feat_idx) {
        
        int level_idx = feat_idx / F_val;
        int feature_dim_in_level = feat_idx % F_val;

        hash_level* level = &table->d_levels_array[level_idx];
        const float grad_component = dL_d_feat[feat_idx];

        // If the gradient for this feature is zero, we can skip the expensive calculations.
        if (grad_component == 0.0f) {
            continue;
        }

        // Calculate resolution for this level
        float b = expf((logf(table->N_max) - logf(table->N_min)) / (N_LEVELS > 1 ? N_LEVELS - 1 : 1));
        float N = floorf(table->N_min * powf(b, level_idx));

        // Calculate grid position and fractions
        float3 pos_grid = sample_pos * N;
        int3 p0 = make_int3(floorf(pos_grid.x), floorf(pos_grid.y), floorf(pos_grid.z));
        float3 fracts = make_float3(pos_grid.x - p0.x, pos_grid.y - p0.y, pos_grid.z - p0.z);

        // Loop over the 8 corners of the voxel
        for (int corner_idx = 0; corner_idx < 8; ++corner_idx) {
            int3 corner_offset = make_int3((corner_idx & 1), (corner_idx & 2) >> 1, (corner_idx & 4) >> 2);
            int3 corner_pos = make_int3(p0.x + corner_offset.x, p0.y + corner_offset.y, p0.z + corner_offset.z);
            
            unsigned int hash_idx = spatial_hash(corner_pos, level, N, level_idx);
            
            float weight = (corner_offset.x ? fracts.x : 1.f - fracts.x) *
                           (corner_offset.y ? fracts.y : 1.f - fracts.y) *
                           (corner_offset.z ? fracts.z : 1.f - fracts.z);

            int buffer_base_idx = hash_idx * 2;
            float* target_grad;

            // This branching is a bit slow. A different data layout for sum_grad could optimize this.
            // But for correctness, this is fine.
            if (feature_dim_in_level == 0) {
                target_grad = &level->sum_grad[buffer_base_idx + 0].x;
            } else if (feature_dim_in_level == 1) {
                target_grad = &level->sum_grad[buffer_base_idx + 0].y;
            } else if (feature_dim_in_level == 2) {
                target_grad = &level->sum_grad[buffer_base_idx + 1].x;
            } else { // feature_dim_in_level == 3
                target_grad = &level->sum_grad[buffer_base_idx + 1].y;
            }
            
            atomicAdd(target_grad, HASH_GRAD_SCALE * grad_component * weight);
        }
    }
}

*/



////////////////////// Host Kernels //////////////////////

/////////////////////////////////////////////////////////////////////////
// ------------- Hashing ------------- //
/////////////////////////////////////////////////////////////////////////












/////////////////////////////////////////////////////////////////////////
// ------------- Input Encoding Buffers ------------- //
/////////////////////////////////////////////////////////////////////////

/////////////////////////////////////////////////////////////////////////
// ------------- Input Encoding Buffers ------------- //
/////////////////////////////////////////////////////////////////////////











/////////////////////////////////////////////////////////////////////////
// ------------- Gradient Accumulation Buffers ------------- //
/////////////////////////////////////////////////////////////////////////

/////////////////////////////////////////////////////////////////////////
// ------------- Gradient Accumulation Buffers ------------- //
/////////////////////////////////////////////////////////////////////////








/////////////////////////////////////////////////////////////////////////
// ------------- Training Metadata ------------- //
/////////////////////////////////////////////////////////////////////////

/////////////////////////////////////////////////////////////////////////
// ------------- Training Metadata ------------- //
/////////////////////////////////////////////////////////////////////////



#endif