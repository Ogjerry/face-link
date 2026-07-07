#include "../../include/nerf/occupancy_grid.cuh"
#include "../../include/nerf/mlp.cuh"  // Ensure this has your MLP definition
#include "../../include/common/math_utils.h" // Ensure this has hrelu or similar if needed

#include <thrust/reduce.h>
#include <thrust/random.h>
#include <numeric>   // For std::iota
#include <random>    // For std::shuffle
#include <algorithm> // For std::min
#include <cuda_fp16.h> // Required for __half

// =========================================================================================
// =================================== DEVICE HELPERS ======================================
// =========================================================================================

void occupancy_set_bounds(float3 min, float3 max) {
    update_constants_locally(min, max);
}

/**
 * @brief Thread-safe atomicMax for floats.
 * @note This implementation assumes POSITIVE floats (IEEE 754 logic). 
 * Since density is >= 0 (output of Exp/ReLU), this is safe.
 */
__device__ __forceinline__ float atomicMax(float* address, float val) {
    int* address_as_int = (int*)address;
    int old = *address_as_int, assumed;
    do {
        assumed = old;
        // __float_as_int preserves order for positive floats
        old = atomicCAS(address_as_int, assumed, __float_as_int(fmaxf(val, __int_as_float(assumed))));
    } while (assumed != old);
    return __int_as_float(old);
}



// Run 125: switched to the right with 1.0 for less thick density
__device__ __forceinline__ __half trunc_exp(__half x) {
    float raw_density_f = __half2float(x);
    float density = expf(raw_density_f);
    // Clamp to prevent float infinity issues
    return __float2half(fminf(density, 1e4f)); 
}





/**
 * @brief Forward pass for density ONLY (no color).
 * Used by the update kernel to query the MLP for specific voxel coordinates.
 */
__device__ __forceinline__ void forward_density_single(
    const MLP* mlp,
    const __half* __restrict__ input_features,
    __half* __restrict__ density_out
) {
    // 1. Layer 1: Input -> Hidden
    __half hidden1[MLP::D_hidden];

    for (int k = 0; k < MLP::D_hidden; ++k) {
        float accum = 0.f;
        for (int j = 0; j < MLP::D_in; ++j) {
            accum += __half2float(input_features[j]) * __half2float(mlp->p_density_w1[j * MLP::D_hidden + k]);
        }
        hidden1[k] = hrelu(__float2half(accum + __half2float(mlp->p_density_b1[k])));
    }

    // 2. Layer 2: Hidden -> Density Output
    __half density_full[MLP::D_density_out];
    for (int k = 0; k < MLP::D_density_out; ++k) {
        float accum = 0.f;
        for (int j = 0; j < MLP::D_hidden; ++j) {
            accum += __half2float(hidden1[j]) * __half2float(mlp->p_density_w2[j * MLP::D_density_out + k]);
        }
        density_full[k] = __float2half(accum + __half2float(mlp->p_density_b2[k]));
    }

    // 3. Activation
    *density_out = trunc_exp(density_full[0]);
}

// =========================================================================================
// ======================================= KERNELS =========================================
// =========================================================================================


__global__ void forward_density_single_kernel(const MLP* mlp, const __half* in, __half* out) {
    // Calls the device-only function defined above
    forward_density_single(mlp, in, out);
}

__global__ void decay_grid_kernel(
    int n_elements, 
    float* density_grid, 
    float decay,
    float hard_cutoff_threshold
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;

    float d = density_grid[idx];
    
    // 1. Decay the old value
    d *= decay;
    
    // 2. Hard Cutoff: If it's too faint, just kill it to zero.
    if (d < hard_cutoff_threshold) {
        d = 0.0f;
    }
    
    density_grid[idx] = d;
}

__global__ void init_grid_rng_kernel(int n, curandState* states, unsigned long long seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        curand_init(seed, idx, 0, &states[idx]);
    }
}




__global__ void prepare_grid_samples_kernel(
    int n_tasks,
    const unsigned int* d_indices, // Optional: list of specific voxel indices to update
    int3 resolution,
    float3* d_out_positions, // Output: World Positions
    curandState* rng_states
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tasks) return;

    // 1. Determine Voxel Index
    int voxel_idx = (d_indices) ? d_indices[idx] : idx;

    // 2. Decode Morton Index -> 3D Grid Coordinate
    // This restores the spatial coherence improvement
    int3 grid_coord = invert_morton3D(voxel_idx);

    // Safety check: Morton codes effectively pad to nearest power of 2, 
    // so we must discard indices outside the actual resolution.
    if (grid_coord.x >= resolution.x || 
        grid_coord.y >= resolution.y || 
        grid_coord.z >= resolution.z) {
        // Write NaN to signal "invalid" if strictly necessary, 
        // or just clamp (clamping is safer for robustness).
        // For now, let's clamp to max valid index to avoid NaNs downstream.
        grid_coord.x = min(grid_coord.x, resolution.x - 1);
        grid_coord.y = min(grid_coord.y, resolution.y - 1);
        grid_coord.z = min(grid_coord.z, resolution.z - 1);
    }

    // 3. Jitter within the voxel
    curandState rng = rng_states[voxel_idx % 4096];
    float3 jitter = make_float3(curand_uniform(&rng), curand_uniform(&rng), curand_uniform(&rng));

    // 4. Calculate Unit Coordinate [0, 1]
    float3 unit_pos = make_float3(
        (grid_coord.x + jitter.x) / (float)resolution.x,
        (grid_coord.y + jitter.y) / (float)resolution.y,
        (grid_coord.z + jitter.z) / (float)resolution.z
    );

    // 5. Transform to World Space using LOCAL constants
    float3 world_pos = normalized_to_world(unit_pos);

    d_out_positions[idx] = world_pos;
}


// --- Kernel 2: Encode World Samples ---
// Normalizes world positions relative to AABB and hashes them.
__global__ void encode_grid_samples_kernel(
    int n_tasks,
    const float3* d_positions,
    const DeviceHashTableAccessor* table_acc,
    __half* d_out_features
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tasks) return;

    float3 pos = d_positions[idx];
    float3 encoded_pos;

    // Normalize World -> [0, 1] relative to the active AABB
    // This exactly matches the logic in renderer.cu -> encode_features_kernel
    encoded_pos.x = (pos.x - aabb_min.x) / aabb_size.x;
    encoded_pos.y = (pos.y - aabb_min.y) / aabb_size.y;
    encoded_pos.z = (pos.z - aabb_min.z) / aabb_size.z;

    // Safety Clamp
    const float EPS = 1e-6f;
    encoded_pos.x = fminf(fmaxf(encoded_pos.x, 0.0f), 1.0f - EPS);
    encoded_pos.y = fminf(fmaxf(encoded_pos.y, 0.0f), 1.0f - EPS);
    encoded_pos.z = fminf(fmaxf(encoded_pos.z, 0.0f), 1.0f - EPS);

    // Hash Encode
    table_acc->encode(encoded_pos, &d_out_features[idx * MLP::D_in]);
}




__global__ void update_grid_from_densities_kernel(
    int n_tasks,
    const unsigned int* d_indices,
    OccupancyGrid* grid,
    const __half* d_densities
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tasks) return;

    int voxel_idx = (d_indices) ? d_indices[idx] : idx;
    float new_density = __half2float(d_densities[idx]);

    // Atomic Max Update
    atomicMax(&grid->density_grid_data()[voxel_idx], new_density);
};



__global__ void finalize_bitfield_and_compact_kernel(
    int n_voxels,
    const float* density_grid,
    float threshold,
    uint32_t* bitfield,
    unsigned int* occupied_indices,
    int* n_occupied_cells_counter
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_voxels) return;

    // If the density (after decay + update) is still significant:
    if (density_grid[idx] > threshold) {
        
        // --- UINT32 BITFIELD LOGIC ---
        // 1. Find the 32-bit integer that holds this voxel
        int bitfield_idx = idx / 32;
        // 2. Find the bit position (0-31)
        uint32_t bit_mask = 1u << (idx % 32);
        
        // 3. Atomic OR to set the bit
        atomicOr(&bitfield[bitfield_idx], bit_mask);
        // -----------------------------

        // 4. Append to the compact list of occupied cells for the next frame
        int old_count = atomicAdd(n_occupied_cells_counter, 1);
        occupied_indices[old_count] = idx;
    }
}

__global__ void sample_from_occupied_kernel(
    int n_to_sample,
    const unsigned int* d_occupied_indices,
    int n_occupied_total,
    unsigned int* d_output_indices,
    curandState* rng_states
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_to_sample) return;

    curandState_t state = rng_states[idx];

    // Pick a random index from the previously known occupied cells
    // (Exploitation strategy)
    int sample_idx = curand(&state) % n_occupied_total;
    d_output_indices[idx] = d_occupied_indices[sample_idx];

    rng_states[idx] = state;
}


// =========================================================================================
// ========================== CASCADED BITFIELD KERNELS (TOP-DOWN) =========================
// =========================================================================================

/**
 * @brief Sample 8 random L3 sub-voxels within each occupied L0 voxel and evaluate the
 * density MLP to set or clear the corresponding L3 bitfield bits.
 *
 * MLP evaluation is confined to the L3 level only (~880K evals per call — same order
 * as the existing L0 update). Coarser levels are derived by bitwise reduction, with no
 * additional MLP or hash-table calls.
 */
__global__ void update_l3_from_l0_occupied_kernel(
    int n_occupied_l0,
    const unsigned int* __restrict__ d_l0_occupied,  // Morton codes of occupied L0 voxels
    uint32_t* l3_bitfield,
    const DeviceHashTableAccessor* table_acc,
    const MLP* mlp,
    float threshold,
    curandState* rng_states
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_occupied_l0) return;

    int3 l0 = invert_morton3D(d_l0_occupied[idx]);
    curandState rng = rng_states[idx % 4096];

    // Sample 8 random L3 sub-voxels (out of 8³=512) within this L0 voxel.
    // After ~64 update() calls every occupied sub-voxel is expected to have been sampled.
    for (int s = 0; s < 8; s++) {
        int rx = min((int)(curand_uniform(&rng) * 8.f), 7);
        int ry = min((int)(curand_uniform(&rng) * 8.f), 7);
        int rz = min((int)(curand_uniform(&rng) * 8.f), 7);

        int fx = l0.x * 8 + rx;
        int fy = l0.y * 8 + ry;
        int fz = l0.z * 8 + rz;

        float3 norm = make_float3(
            (fx + curand_uniform(&rng)) / 1024.f,
            (fy + curand_uniform(&rng)) / 1024.f,
            (fz + curand_uniform(&rng)) / 1024.f
        );
        float3 world = normalized_to_world(norm);
        float3 enc = make_float3(
            fmaxf(0.f, fminf(1.f - 1e-6f, (world.x - aabb_min.x) / aabb_size.x)),
            fmaxf(0.f, fminf(1.f - 1e-6f, (world.y - aabb_min.y) / aabb_size.y)),
            fmaxf(0.f, fminf(1.f - 1e-6f, (world.z - aabb_min.z) / aabb_size.z))
        );

        __half features[MLP::D_in];
        table_acc->encode(enc, features);
        __half density;
        forward_density_single(mlp, features, &density);

        uint32_t l3_vi = (uint32_t)get_index_morton(fx, fy, fz);
        if (__half2float(density) > threshold)
            atomicOr( &l3_bitfield[l3_vi >> 5],  1u << (l3_vi & 31u));
        else
            atomicAnd(&l3_bitfield[l3_vi >> 5], ~(1u << (l3_vi & 31u)));
    }

    rng_states[idx % 4096] = rng;
}

/**
 * @brief Mip-map reduction: a coarser voxel is occupied iff any of its 8 finer children
 * is occupied. Pure bitfield logic — no MLP, no hash table, runs in microseconds.
 *
 * The caller must cudaMemset coarser_bitfield to 0 before launching; this kernel only
 * ORs bits in, never clears them.
 */
__global__ void reduce_occupancy_kernel(
    int n_coarser_voxels,
    const uint32_t* __restrict__ finer_bitfield,
    uint32_t* coarser_bitfield
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_coarser_voxels) return;

    int3 c = invert_morton3D((uint32_t)idx);

    uint32_t any = 0;
    for (int cx = 0; cx < 2; cx++)
    for (int cy = 0; cy < 2; cy++)
    for (int cz = 0; cz < 2; cz++) {
        uint32_t child_vi = (uint32_t)get_index_morton(c.x*2+cx, c.y*2+cy, c.z*2+cz);
        any |= (finer_bitfield[child_vi >> 5] >> (child_vi & 31u)) & 1u;
    }

    if (any)
        atomicOr(&coarser_bitfield[idx >> 5], 1u << (idx & 31u));
}

// =========================================================================================
// =================================== HOST UPDATE FUNC ====================================
// =========================================================================================

void OccupancyGrid::update(
    cublasHandle_t handle,
    cudaStream_t stream,
    const DeviceHashTableAccessor* table_acc, 
    const MLP* mlp, 
    int step,
    bool is_warmup
) {
    const int threads = 256; 
    
    if (!m_rng_initialized) {
        this->m_rng_states.resize(this->n_voxels);
        dim3 init_grid((this->n_voxels + 255) / 256);
        init_grid_rng_kernel<<<init_grid, 256, 0, stream>>>(
            this->n_voxels, this->m_rng_states.get(), 1234ULL
        );
        m_rng_initialized = true;
    }

    int M = is_warmup ? this->n_voxels : (this->n_voxels / 2);
    this->d_cell_indices_to_update.resize(M);
    
    static std::vector<unsigned int> h_indices;
    if (is_warmup) {
        if(h_indices.size() != (size_t)this->n_voxels) {
            h_indices.resize(this->n_voxels);
            std::iota(h_indices.begin(), h_indices.end(), 0);
        }
        std::shuffle(h_indices.begin(), h_indices.end(), std::mt19937{std::random_device{}()});
        CHECK_CUDA_THROW(cudaMemcpyAsync(this->d_cell_indices_to_update.get(), h_indices.data(), M * sizeof(unsigned int), cudaMemcpyHostToDevice, stream));
    } else {
        int m_half = M / 2;
        int m_exploit = M - m_half;
        int n_occ = *this->n_occupied_cells.get();
        if (n_occ == 0) { m_exploit = 0; m_half = M; }

        if(h_indices.size() != (size_t)this->n_voxels) {
            h_indices.resize(this->n_voxels);
            std::iota(h_indices.begin(), h_indices.end(), 0);
        }
        std::shuffle(h_indices.begin(), h_indices.end(), std::mt19937{std::random_device{}()});
        CHECK_CUDA_THROW(cudaMemcpyAsync(this->d_cell_indices_to_update.get(), h_indices.data(), m_half * sizeof(unsigned int), cudaMemcpyHostToDevice, stream));

        if (n_occ > 0 && m_exploit > 0) {
            sample_from_occupied_kernel<<<(m_exploit + threads - 1) / threads, threads, 0, stream>>>(
                m_exploit,
                (unsigned int*)this->d_occupied_indices.get(),
                n_occ,
                this->d_cell_indices_to_update.get() + m_half,
                this->m_rng_states.get()
            );
        }
    }

    float current_decay = is_warmup ? 1.0f : this->decay;
    float hard_cutoff = 0.00001f;
    decay_grid_kernel<<<(this->n_voxels + threads - 1) / threads, threads, 0, stream>>>(
        this->n_voxels, this->m_density_grid.get(), current_decay, hard_cutoff
    );

    // Process in chunks to reduce peak GPU memory (~300 MB vs ~5 GB).
    // Without chunking, 256^3 voxels require ~5 GB of temporary buffers
    // which OOMs under cuda-gdb or on smaller GPUs.
    constexpr int CHUNK_SIZE = 1 << 20;  // 1M voxels per chunk
    int max_chunk = std::min(M, CHUNK_SIZE);

    // Persistent temp buffers — avoid repeated cudaMalloc/cudaFree which
    // fragments GPU memory and eventually causes OOM after many grid updates.
    static CudaDeviceBuffer<float3> d_temp_positions;
    static CudaDeviceBuffer<__half> d_temp_features;
    static CudaDeviceBuffer<__half> d_temp_densities;
    if (d_temp_positions.size() != (size_t)max_chunk) {
        d_temp_positions.resize(max_chunk);
        d_temp_features.resize(max_chunk * MLP::D_in);
        d_temp_densities.resize(max_chunk);
    }

    for (int offset = 0; offset < M; offset += CHUNK_SIZE) {
        int chunk_m = std::min(CHUNK_SIZE, M - offset);

        prepare_grid_samples_kernel<<<(chunk_m + threads - 1)/threads, threads, 0, stream>>>(
            chunk_m,
            this->d_cell_indices_to_update.get() + offset,
            this->resolution,
            d_temp_positions.get(),
            this->m_rng_states.get()
        );

        encode_grid_samples_kernel<<<(chunk_m + threads - 1)/threads, threads, 0, stream>>>(
            chunk_m,
            d_temp_positions.get(),
            table_acc,
            d_temp_features.get()
        );

        mlp->forward_density(
            handle,
            stream,
            chunk_m,
            d_temp_features.get(),
            d_temp_densities.get()
        );

        update_grid_from_densities_kernel<<<(chunk_m + threads - 1)/threads, threads, 0, stream>>>(
            chunk_m,
            this->d_cell_indices_to_update.get() + offset,
            this,
            d_temp_densities.get()
        );
    }

    CHECK_CUDA_THROW(cudaMemsetAsync(this->m_bitfield[0].get(), 0, this->m_bitfield[0].nbytes(), stream));
    CHECK_CUDA_THROW(cudaMemsetAsync(this->d_n_occupied_cells_device.get(), 0, sizeof(int), stream));
    if(this->d_occupied_indices.size() < (size_t)this->n_voxels) this->d_occupied_indices.resize(this->n_voxels);

    float current_threshold = is_warmup ? 0.00001f : this->threshold;
    finalize_bitfield_and_compact_kernel<<<(this->n_voxels + threads - 1)/threads, threads, 0, stream>>>(
        this->n_voxels,
        this->m_density_grid.get(),
        current_threshold,
        this->m_bitfield[0].get(),
        (unsigned int*)this->d_occupied_indices.get(),
        this->d_n_occupied_cells_device.get()
    );

    CHECK_CUDA_THROW(cudaMemcpyAsync(this->n_occupied_cells.get(), this->d_n_occupied_cells_device.get(), sizeof(int), cudaMemcpyDeviceToHost, stream));

    // --- Top-down cascade update ---
    // Step 1: Evaluate MLP only at L3 (finest), sampling 8 random sub-voxels per occupied
    //         L0 voxel (~880K MLP evals total — same order as the L0 update itself).
    // Step 2: Reduce L3 → L2 → L1 via pure bitwise OR (no MLP, no hash lookups).
    // L0 bitfield is left as-is from finalize_bitfield_and_compact_kernel above.
    if (!is_warmup) {
        int n_occ = *this->n_occupied_cells.get();  // count from previous update() call
        if (n_occ > 0) {
            update_l3_from_l0_occupied_kernel<<<(n_occ + threads - 1) / threads, threads, 0, stream>>>(
                n_occ,
                (unsigned int*)this->d_occupied_indices.get(),
                m_bitfield[3].get(),
                table_acc, mlp, current_threshold,
                this->m_rng_states.get()
            );

            // L3 → L2 reduction (512³ threads, pure bitfield reads, ~10ms)
            int n_l2 = CASCADE_RES[2] * CASCADE_RES[2] * CASCADE_RES[2];
            CHECK_CUDA_THROW(cudaMemsetAsync(m_bitfield[2].get(), 0, m_bitfield[2].nbytes(), stream));
            reduce_occupancy_kernel<<<(n_l2 + threads - 1) / threads, threads, 0, stream>>>(
                n_l2, m_bitfield[3].get(), m_bitfield[2].get()
            );

            // L2 → L1 reduction (256³ threads)
            int n_l1 = CASCADE_RES[1] * CASCADE_RES[1] * CASCADE_RES[1];
            CHECK_CUDA_THROW(cudaMemsetAsync(m_bitfield[1].get(), 0, m_bitfield[1].nbytes(), stream));
            reduce_occupancy_kernel<<<(n_l1 + threads - 1) / threads, threads, 0, stream>>>(
                n_l1, m_bitfield[2].get(), m_bitfield[1].get()
            );
        }
    }
}
