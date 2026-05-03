

#include "../../include/nerf/mlp.cuh"
#include "../../include/nerf/renderer.cuh"
#include "../../include/common/math_utils.h"
#include "../../include/common/distortion_loss.h"
#include "../../include/nerf/renderer_workspace.cuh"
#include "../../include/nerf/nerf_config.cuh"
#include "../../include/dataset/vec3.h"

#include <cooperative_groups.h>
#include <cmath>
#include <alloca.h>
namespace cg = cooperative_groups;




// Wrapper for the Renderer module to update the unified bounds.
// With rdc=true, this updates the exact same symbols as occupancy_grid's setter.
void renderer_set_bounds(float3 min, float3 max) {
    update_constants_locally(min, max);
}

RendererWorkspace::RendererWorkspace() : max_samples(0) {}


inline size_t align_to(size_t size, size_t alignment) {
    return (size + alignment - 1) & (~(alignment - 1));
}

void RendererWorkspace::allocate(int batch_size, int n_coarse_samples, int n_fine_samples, cudaStream_t stream) {
    const int max_samples_per_stage = max(n_coarse_samples, n_fine_samples);
    max_samples = batch_size * (n_coarse_samples + n_fine_samples);
    const size_t alignment = 128; // Standard alignment for performance

    // --- Step 1: Calculate the size and offset for every single buffer ---
    size_t current_offset = 0;

    // Helper lambda to reduce boilerplate
    auto add_buffer = [&](size_t count, size_t type_size) {
        size_t offset = current_offset;
        current_offset += align_to(count * type_size, alignment);
        return offset;
    };

    // Calculate all offsets
    size_t sample_counter_offset = add_buffer(1, sizeof(int));
    size_t rng_states_offset = add_buffer(batch_size, sizeof(curandState));
    size_t all_sample_positions_offset = add_buffer(max_samples, sizeof(float3));
    size_t ray_indices_offset = add_buffer(max_samples, sizeof(uint32_t));
    size_t sorted_indices_offset = add_buffer(max_samples, sizeof(uint32_t));
    size_t all_hash_features_offset = add_buffer(max_samples * MLP::D_in, sizeof(__half));
    size_t all_sh_features_offset = add_buffer(max_samples * SH_COEFS, sizeof(__half));
    size_t all_raw_densities_offset = add_buffer(max_samples, sizeof(__half));
    size_t all_raw_colors_offset = add_buffer(max_samples * 3, sizeof(__half));
    size_t coarse_ray_info_offset = add_buffer(batch_size, sizeof(RayCompactInfo));
    size_t fine_ray_info_offset = add_buffer(batch_size, sizeof(RayCompactInfo));
    size_t ray_info_offset = add_buffer(batch_size, sizeof(RayCompactInfo));
    size_t all_sample_ts_offset = add_buffer(max_samples, sizeof(float));
    size_t all_sample_dts_offset = add_buffer(max_samples, sizeof(float));
    size_t all_weights_offset = add_buffer(max_samples, sizeof(float));
    size_t all_alphas_offset = add_buffer(max_samples, sizeof(float));
    size_t mlp_hidden1_offset = add_buffer(max_samples * MLP::D_hidden, sizeof(__half));
    size_t mlp_density_out_full_offset = add_buffer(max_samples * MLP::D_density_out, sizeof(__half));
    size_t mlp_color_net_input_offset = add_buffer(max_samples * MLP::D_color_in, sizeof(__half));
    size_t mlp_color_hidden1_offset = add_buffer(max_samples * MLP::D_color_hidden, sizeof(__half));
    size_t mlp_color_hidden2_offset = add_buffer(max_samples * MLP::D_color_hidden, sizeof(__half));
    size_t mlp_rgb_out_offset = add_buffer(max_samples * MLP::D_color_out, sizeof(__half));
    size_t dL_d_density_offset = add_buffer(max_samples, sizeof(float));
    size_t dL_d_color_offset = add_buffer(max_samples * 3, sizeof(float));
    size_t dL_d_hash_features_offset = add_buffer(max_samples * MLP::D_in, sizeof(float));
    size_t dL_d_sh_features_offset = add_buffer(max_samples * SH_COEFS, sizeof(float));
    size_t grad_rgb_out_offset = add_buffer(max_samples * MLP::D_color_out, sizeof(float));
    size_t grad_hidden2_offset = add_buffer(max_samples * MLP::D_color_hidden, sizeof(float));
    size_t grad_hidden1_color_offset = add_buffer(max_samples * MLP::D_color_hidden, sizeof(float));
    size_t grad_color_input_offset = add_buffer(max_samples * MLP::D_color_in, sizeof(float));
    size_t grad_density_out_offset = add_buffer(max_samples * MLP::D_density_out, sizeof(float));
    size_t grad_density_hidden_offset = add_buffer(max_samples * MLP::D_hidden, sizeof(float));
    size_t p_color_w3_f_offset = add_buffer(MLP::D_color_hidden * MLP::D_color_out, sizeof(float));
    size_t d_hidden2_color_f_offset = add_buffer(max_samples * MLP::D_color_hidden, sizeof(float));
    size_t p_color_w2_f_offset = add_buffer(MLP::D_color_hidden * MLP::D_color_hidden, sizeof(float));
    size_t d_hidden1_color_f_offset = add_buffer(max_samples * MLP::D_color_hidden, sizeof(float));
    size_t p_color_w1_f_offset = add_buffer(MLP::D_color_in * MLP::D_color_hidden, sizeof(float));
    size_t d_color_net_input_f_offset = add_buffer(max_samples * MLP::D_color_in, sizeof(float));
    size_t p_density_w2_f_offset = add_buffer(MLP::D_hidden * MLP::D_density_out, sizeof(float));
    size_t d_hidden1_density_f_offset = add_buffer(max_samples * MLP::D_hidden, sizeof(float));
    size_t p_density_w1_f_offset = add_buffer(MLP::D_in * MLP::D_hidden, sizeof(float));
    size_t d_input_hash_features_f_offset = add_buffer(max_samples * MLP::D_in, sizeof(float));
    size_t ray_sample_counter_offset = add_buffer(batch_size, sizeof(int));
    size_t temp_sample_ts_offset = add_buffer(batch_size * max_samples_per_stage, sizeof(float));
    size_t temp_ray_indices_offset = add_buffer(batch_size * max_samples_per_stage, sizeof(uint32_t));
    size_t compacted_sample_offsets_offset = add_buffer(batch_size, sizeof(int));
    // --- ADD ALLOCATION FOR THE TWO NEW BUFFERS ---
    size_t total_samples_per_ray_offset = add_buffer(batch_size, sizeof(int));
    size_t final_ray_offsets_offset = add_buffer(batch_size, sizeof(int));
    size_t final_sorted_tpairs_offset = add_buffer(max_samples, sizeof(TIndexPair));

    size_t near_bounds_offset = add_buffer(batch_size, sizeof(float));
    size_t far_bounds_offset = add_buffer(batch_size, sizeof(float));

    size_t total_size = current_offset;

    // --- Step 2: Make ONE allocation for the entire workspace ---
    m_workspace_buffer.resize(total_size);
    char* base_ptr = m_workspace_buffer.get();

    // --- Step 3: Assign the raw pointers to slices of the one big buffer ---
    d_sample_counter = (int*)(base_ptr + sample_counter_offset);
    d_rng_states = (curandState*)(base_ptr + rng_states_offset);
    d_all_sample_positions = (float3*)(base_ptr + all_sample_positions_offset);
    d_ray_indices = (uint32_t*)(base_ptr + ray_indices_offset);
    d_sorted_indices = (uint32_t*)(base_ptr + sorted_indices_offset);
    d_all_hash_features = (__half*)(base_ptr + all_hash_features_offset);
    d_all_sh_features = (__half*)(base_ptr + all_sh_features_offset);
    d_all_raw_densities = (__half*)(base_ptr + all_raw_densities_offset);
    d_all_raw_colors = (__half*)(base_ptr + all_raw_colors_offset);
    d_coarse_ray_info = (RayCompactInfo*)(base_ptr + coarse_ray_info_offset);
    d_fine_ray_info = (RayCompactInfo*)(base_ptr + fine_ray_info_offset);
    d_ray_info = (RayCompactInfo*)(base_ptr + ray_info_offset);
    d_all_sample_ts = (float*)(base_ptr + all_sample_ts_offset);
    d_all_sample_dts = (float*)(base_ptr + all_sample_dts_offset);
    d_all_weights = (float*)(base_ptr + all_weights_offset);
    d_all_alphas = (float*)(base_ptr + all_alphas_offset);
    d_mlp_hidden1 = (__half*)(base_ptr + mlp_hidden1_offset);
    d_mlp_density_out_full = (__half*)(base_ptr + mlp_density_out_full_offset);
    d_mlp_color_net_input = (__half*)(base_ptr + mlp_color_net_input_offset);
    d_mlp_color_hidden1 = (__half*)(base_ptr + mlp_color_hidden1_offset);
    d_mlp_color_hidden2 = (__half*)(base_ptr + mlp_color_hidden2_offset);
    d_mlp_rgb_out = (__half*)(base_ptr + mlp_rgb_out_offset);
    dL_d_density = (float*)(base_ptr + dL_d_density_offset);
    dL_d_color = (float*)(base_ptr + dL_d_color_offset);
    dL_d_hash_features = (float*)(base_ptr + dL_d_hash_features_offset);
    dL_d_sh_features = (float*)(base_ptr + dL_d_sh_features_offset);
    d_grad_rgb_out = (float*)(base_ptr + grad_rgb_out_offset);
    d_grad_hidden2 = (float*)(base_ptr + grad_hidden2_offset);
    d_grad_hidden1_color = (float*)(base_ptr + grad_hidden1_color_offset);
    d_grad_color_input = (float*)(base_ptr + grad_color_input_offset);
    d_grad_density_out = (float*)(base_ptr + grad_density_out_offset);
    d_grad_density_hidden = (float*)(base_ptr + grad_density_hidden_offset);
    p_color_w3_f = (float*)(base_ptr + p_color_w3_f_offset);
    d_hidden2_color_f = (float*)(base_ptr + d_hidden2_color_f_offset);
    p_color_w2_f = (float*)(base_ptr + p_color_w2_f_offset);
    d_hidden1_color_f = (float*)(base_ptr + d_hidden1_color_f_offset);
    p_color_w1_f = (float*)(base_ptr + p_color_w1_f_offset);
    d_color_net_input_f = (float*)(base_ptr + d_color_net_input_f_offset);
    p_density_w2_f = (float*)(base_ptr + p_density_w2_f_offset);
    d_hidden1_density_f = (float*)(base_ptr + d_hidden1_density_f_offset);
    p_density_w1_f = (float*)(base_ptr + p_density_w1_f_offset);
    d_input_hash_features_f = (float*)(base_ptr + d_input_hash_features_f_offset);
    d_ray_sample_counter = (int*)(base_ptr + ray_sample_counter_offset);
    d_temp_sample_ts = (float*)(base_ptr + temp_sample_ts_offset);
    d_temp_ray_indices = (uint32_t*)(base_ptr + temp_ray_indices_offset);
    d_compacted_sample_offsets = (int*)(base_ptr + compacted_sample_offsets_offset);
    // --- ASSIGN THE NEW POINTERS ---
    d_total_samples_per_ray = (int*)(base_ptr + total_samples_per_ray_offset);
    d_final_ray_offsets = (int*)(base_ptr + final_ray_offsets_offset);
    d_final_sorted_TPairs = (TIndexPair*)(base_ptr + final_sorted_tpairs_offset);

    d_calculated_near_bounds = (float*)(base_ptr + near_bounds_offset);
    d_calculated_far_bounds = (float*)(base_ptr + far_bounds_offset);
    // --- Step 4: Perform any necessary one-time initializations ---
    CHECK_CUDA_THROW(cudaMemsetAsync(d_sample_counter, 0, sizeof(int), stream));
    init_rng_kernel<<<(batch_size + 255) / 256, 256, 0, stream>>>(
        d_rng_states, batch_size, 12345ULL
    );
}


////////////////////////////////////////////////////////////////////////////////
// KERNEL IMPLEMENTATIONS
////////////////////////////////////////////////////////////////////////////////


__global__ void init_rng_kernel(curandState* states, int n, unsigned long long seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        curand_init(seed, idx, 0, &states[idx]);
    }
}


// --- Distance to Next Voxel Boundary ---

__device__ float get_dt_to_next_voxel(
    float3 pos, 
    float3 ray_d,
    float3 inv_ray_d,
    float3 aabb_mn,
    float3 aabb_mx,
    float3 grid_res
) {
    // Project position to Grid Coordinates [0, res]
    float3 p_grid = (pos - aabb_mn) / (aabb_mx - aabb_mn) * grid_res;
    
    // Calculate distance to next integer boundary in each dimension
    // We treat the grid as generic DDA
    float tx, ty, tz;

    // X-Axis
    if (ray_d.x > 0.0f) {
        tx = (floorf(p_grid.x + 1.0f) - p_grid.x) * fabsf(inv_ray_d.x);
    } else if (ray_d.x < 0.0f) {
        tx = (p_grid.x - ceilf(p_grid.x - 1.0f)) * fabsf(inv_ray_d.x);
    } else {
        tx = 1e9f; // Parallel to plane
    }

    // Y-Axis
    if (ray_d.y > 0.0f) {
        ty = (floorf(p_grid.y + 1.0f) - p_grid.y) * fabsf(inv_ray_d.y);
    } else if (ray_d.y < 0.0f) {
        ty = (p_grid.y - ceilf(p_grid.y - 1.0f)) * fabsf(inv_ray_d.y);
    } else {
        ty = 1e9f;
    }

    // Z-Axis
    if (ray_d.z > 0.0f) {
        tz = (floorf(p_grid.z + 1.0f) - p_grid.z) * fabsf(inv_ray_d.z);
    } else if (ray_d.z < 0.0f) {
        tz = (p_grid.z - ceilf(p_grid.z - 1.0f)) * fabsf(inv_ray_d.z);
    } else {
        tz = 1e9f;
    }

    // Scale back to World Units
    // The distances above are in "normalized ray parameter t" relative to grid units
    // We need to scale by the voxel size in world space.
    // Actually, simpler: The math above computes 'dt' in grid space.
    // If ray_d is normalized world direction, we just need to scale:
    
    float3 voxel_size_world = (aabb_mx - aabb_mn) / grid_res;
    tx *= voxel_size_world.x;
    ty *= voxel_size_world.y;
    tz *= voxel_size_world.z;

    float dt = fminf(tx, fminf(ty, tz));
    
    // Clamp to prevent tiny steps or stuck rays
    return fmaxf(dt, 1e-4f);

}




/**
 * @brief Step 1 (Forward): Generates sample points along rays, culls them
 * with the occupancy grid, and stores valid samples in global workspace buffers.
 * This version implements a coarse-to-fine sampling strategy.
 */
// In src/nerf/renderer.cu






__global__ void compact_samples_kernel(
    int n_rays,
    int max_samples_per_ray,
    const int* __restrict__ d_ray_sample_counter,
    const int* __restrict__ d_compacted_sample_offsets,
    const float* __restrict__ d_temp_all_sample_ts,
    const uint32_t* __restrict__ d_temp_ray_indices,
    const float4* __restrict__ d_ray_origins,
    const float4* __restrict__ d_ray_directions,
    // --- Final Global Outputs ---
    float3* d_all_sample_positions,
    float* d_all_sample_ts,
    uint32_t* d_ray_indices,
    RayCompactInfo* d_ray_info
) {
    const int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray_idx >= n_rays) return;

    const int n_samples_this_ray = d_ray_sample_counter[ray_idx];
    const int global_start_idx = d_compacted_sample_offsets[ray_idx];
    d_ray_info[ray_idx] = {global_start_idx, n_samples_this_ray};
    
    if (n_samples_this_ray == 0) return;

    float4 o4 = d_ray_origins[ray_idx];
    float4 d4 = d_ray_directions[ray_idx];

    const float3 origin = make_float3(o4.x, o4.y, o4.z);
    const float3 direction = make_float3(d4.x, d4.y, d4.z);

    float len = sqrtf(dot(direction, direction));
    float3 normed_directions = direction / len;
    

    for (int i = 0; i < n_samples_this_ray; ++i) {
        const int temp_idx = ray_idx * max_samples_per_ray + i;
        const int global_idx = global_start_idx + i;

        const float t = d_temp_all_sample_ts[temp_idx];
        d_all_sample_ts[global_idx] = t;
        d_ray_indices[global_idx] = d_temp_ray_indices[temp_idx];
        d_all_sample_positions[global_idx] = origin + t * direction;
    }
}



__global__ void get_total_sample_count_kernel(
    const int* d_compacted_sample_offsets,
    const int* d_ray_sample_counter,
    int* d_total_sample_counter,
    int n_rays
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (n_rays > 0) {
            d_total_sample_counter[0] = d_compacted_sample_offsets[n_rays - 1] + d_ray_sample_counter[n_rays - 1];
        } else {
            d_total_sample_counter[0] = 0;
        }
    }
}

__global__ void overwrite_with_sphere_kernel(int n, float3* pos, __half* density, __half* color) {
            int i = threadIdx.x + blockIdx.x * blockDim.x;
            if (i >= n) return;
            
            // Create a sphere at (0,0,0) radius 0.5
            float dist = sqrtf(dot(pos[i], pos[i])); 
            if (dist < 0.5f) {
                density[i] = __float2half(100.0f); // Solid
                color[i*3+0] = __float2half(1.0f); // Red
                color[i*3+1] = __float2half(1.0f); // White center
                color[i*3+2] = __float2half(1.0f); 
            } else {
                density[i] = __float2half(0.0f); // Empty
            }
        }





__global__ void generate_samples_kernel_temp(
    int n_rays,
    int max_samples_per_ray,
    float* __restrict__ d_in_near_bounds,
    float* __restrict__ d_in_far_bounds,
    float* __restrict__ d_out_near_bounds,
    float* __restrict__ d_out_far_bounds,
    const OccupancyGrid* grid,
    const float4* __restrict__ d_ray_origins,
    const float4* __restrict__ d_ray_directions,
    curandState* __restrict__ d_rng_states,
    int* d_ray_sample_counter,
    float* d_temp_all_sample_ts,
    uint32_t* d_temp_ray_indices,
    bool deterministic
) {
    const int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray_idx >= n_rays) return;

    d_ray_sample_counter[ray_idx] = 0;
    
    // 1. Ray Setup
    float4 o4 = d_ray_origins[ray_idx];
    float4 d4 = d_ray_directions[ray_idx];
    const float3 origins = make_float3(o4.x, o4.y, o4.z);
    const float3 directions = make_float3(d4.x, d4.y, d4.z);

    // 2. Intersection with Dynamic AABB
    // Note: We use the c_aabb_min/max from vec3.h (ensure they are visible)
    float t_near, t_far;
    bool hit = get_ray_aabb_intersection(
        origins, directions, 
        t_near, t_far
    );

    if (!hit) {
        d_out_near_bounds[ray_idx] = 1000.0f;
        d_out_far_bounds[ray_idx] = 0.0f;
        return; 
    }

    t_near = fmaxf(d_in_near_bounds[ray_idx], t_near);
    t_far = fminf(d_in_far_bounds[ray_idx], t_far);

    if (t_near >= t_far) {
        d_out_near_bounds[ray_idx] = 1000.0f;
        d_out_far_bounds[ray_idx] = 0.0f;
        return;
    }

    d_out_near_bounds[ray_idx] = t_near;
    d_out_far_bounds[ray_idx] = t_far;

    // 3. Sampling with Occupancy Grid Skipping
    // March along ray, only placing samples where the occupancy grid marks voxels
    // as occupied. This prevents fog in empty regions (critical with exp() density
    // activation where density is never exactly zero).
    curandState state = d_rng_states[ray_idx];
    float t = t_near;

    // Step size: one voxel of the occupancy grid along the ray.
    // AABB diagonal / grid resolution gives ~1 voxel step in world space.
    const float voxel_step = fmaxf(aabb_size.x, fmaxf(aabb_size.y, aabb_size.z)) / 128.0f;
    // Sample step: once inside an occupied region, place samples at this spacing
    const float sample_step = (t_far - t_near) / max_samples_per_ray;

    int samples_generated = 0;

    while (t < t_far && samples_generated < max_samples_per_ray) {
        // Compute position along ray
        float3 pos = make_float3(
            origins.x + t * directions.x,
            origins.y + t * directions.y,
            origins.z + t * directions.z
        );

        // Normalize to [0, 1] for occupancy grid lookup
        float3 norm_pos = make_float3(
            (pos.x - aabb_min.x) / aabb_size.x,
            (pos.y - aabb_min.y) / aabb_size.y,
            (pos.z - aabb_min.z) / aabb_size.z
        );

        if (grid != nullptr && !grid->is_occupied(norm_pos)) {
            // Skip through empty voxel
            t += voxel_step;
            continue;
        }

        // Occupied: place a sample here
        float t_jittered;
        if (deterministic) {
            t_jittered = t + 0.5f * sample_step;
        } else {
            t_jittered = t + curand_uniform(&state) * sample_step;
        }

        if (t_jittered < t_far) {
            const int local_idx = atomicAdd(&d_ray_sample_counter[ray_idx], 1);
            if (local_idx < max_samples_per_ray) {
                const int write_idx = ray_idx * max_samples_per_ray + local_idx;
                d_temp_all_sample_ts[write_idx] = t_jittered;
                d_temp_ray_indices[write_idx] = ray_idx;
                samples_generated++;
            } else {
                atomicSub(&d_ray_sample_counter[ray_idx], 1);
                break;
            }
        }
        t += sample_step;
    }
    d_rng_states[ray_idx] = state;
}



/**
 * @brief Step 3 (Forward): Performs volumetric composition.
 * This version uses a **one-block-per-ray** strategy to enable fast parallel sorting
 * of samples using a bitonic sort in shared memory. This is critical for correct
 * dt calculation and stable rendering.
 */
__global__ void composite_rays_kernel(
    int n_rays,
    int max_samples_per_ray,
    const float* __restrict__ d_near_bounds,
    const float* __restrict__ d_far_bounds, 
    const RayCompactInfo* __restrict__ d_ray_info,
    const float* __restrict__ d_all_sample_ts,
    float* __restrict__ d_all_sample_dts,
    const __half* __restrict__ d_all_densities,
    const __half* __restrict__ d_all_colors,
    float4* d_out_pixels, // Will be nullptr for the coarse pass
    float* d_all_weights,
    float* d_all_alphas,
    uint32_t* d_sorted_indices
) {
    const int ray_idx = blockIdx.x;
    if (ray_idx >= n_rays) return;
    
    const RayCompactInfo info = d_ray_info[ray_idx];
    if (info.n_samples <= 0) {
        if (d_out_pixels != nullptr) d_out_pixels[ray_idx] = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }

    extern __shared__ TValuePair s_data[];

    // Load samples into shared memory
    if (threadIdx.x < info.n_samples) {
        s_data[threadIdx.x].t = d_all_sample_ts[info.sample_start_idx + threadIdx.x];
        s_data[threadIdx.x].original_idx_offset = (int)threadIdx.x;
    } else {
        s_data[threadIdx.x].t = INFINITY;
        s_data[threadIdx.x].original_idx_offset = -1;
    }
    __syncthreads();

    // Perform bitonic sort on the samples in shared memory
    for (int k = 2; k <= max_samples_per_ray; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = threadIdx.x ^ j;
            if (ixj > threadIdx.x) {
                bool ascending = ((threadIdx.x & k) == 0);
                bitonic_sort_step(s_data, threadIdx.x, ixj, ascending);
            }
            __syncthreads();
        }
    }

    // --- FIX: Calculate Dynamic DT Limit ---
    const float near_p = d_near_bounds[ray_idx];
    const float far_p = d_far_bounds[ray_idx];
    // We allow the step to be slightly larger (e.g., 1.75x) than the average step
    // to account for jitter, but we cap it to prevent "Phantom Walls".
    const float dt_limit = ((far_p - near_p) / max_samples_per_ray) * 1.75f;
    
    const float ray_len = far_p - near_p;
    const float min_dt = fmaxf(ray_len / 512.0f, 1e-4f);
    // Let thread 0 perform composition
    if (threadIdx.x == 0) {
        float3 acc_color = make_float3(0.f, 0.f, 0.f);
        float acc_trans = 1.f;

        for (int i = 0; i < info.n_samples; ++i) {
            if (acc_trans < 1e-4f) break;

            const int original_offset = s_data[i].original_idx_offset;

            if (original_offset < 0 || original_offset >= info.n_samples) {
                continue;  // Skip invalid entries
            }
            const float t_curr = s_data[i].t;
            const int s_idx = info.sample_start_idx + original_offset;
            if (s_idx < info.sample_start_idx || s_idx >= info.sample_start_idx + info.n_samples) {
                continue;
            }

            d_sorted_indices[info.sample_start_idx + i] = s_idx;

            const float t_next = (i + 1 < info.n_samples) ? s_data[i + 1].t : d_far_bounds[ray_idx];
            const float raw_dt = t_next - t_curr;
            
            float dt = fmaxf(fminf(raw_dt, dt_limit), min_dt);

            d_all_sample_dts[s_idx] = dt; 

            // d_all_densities already has exp() applied by MLP's prepare_color_input_and_activate_density_kernel
            const float density = __half2float(d_all_densities[s_idx]);
            const float alpha = 1.f - expf(-density * dt);
            const float weight = acc_trans * alpha;

            const float3 color = make_float3(
                __half2float(d_all_colors[s_idx * 3 + 0]),
                __half2float(d_all_colors[s_idx * 3 + 1]),
                __half2float(d_all_colors[s_idx * 3 + 2])
            );

            acc_color += weight * color;
            acc_trans *= (1.f - alpha);

            d_all_weights[s_idx] = weight;
            d_all_alphas[s_idx] = alpha;
        }
        if (d_out_pixels != nullptr) {
            // --- START FIX: Composite onto a white background ---
            const float3 background_color = make_float3(1.f, 1.f, 1.f);

            // Blend the accumulated color with the background
            const float3 final_color = acc_color + acc_trans * background_color;

            // The final alpha is the total opacity of the ray
            const float final_alpha = 1.f - acc_trans;

            d_out_pixels[ray_idx] = make_float4(final_color.x, final_color.y, final_color.z, final_alpha);
            // --- END FIX ---
        }
    }
}






__global__ void minimal_composite_debug_kernel(
    int n_rays,
    const RayCompactInfo* d_final_ray_info,
    const TIndexPair* d_final_sorted_tpairs
) {
    const int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray_idx >= n_rays) return;

    // We will only debug ray 64, since we know it's problematic
    if (ray_idx == 64) {
        const RayCompactInfo info = d_final_ray_info[ray_idx];
        // if (threadIdx.x == 0) { // Have only one thread print the header
        //     printf("--- Minimal Kernel Debug for Ray 64 (n_samples=%d) ---\n", info.n_samples);
        // }

        for (int i = 0; i < info.n_samples; ++i) {
            const int s_idx = info.sample_start_idx + i;
            
            // The single most important operation we need to test: the read.
            const uint32_t original_s_idx = d_final_sorted_tpairs[s_idx].original_idx;
            
            // If the program runs long enough to print this, the read was successful.
            // if (i % 20 == 0) { // Print every 20th sample to reduce spam
            //     printf("minimal_kernel[ray=64, sample=%d]: read original_s_idx=%u\n", i, original_s_idx);
            // }
        }
    }
}






__global__ void composite_final_rays_kernel(
    int n_rays,
    int total_samples,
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
) {

    //DEBUG
    // if (threadIdx.x == 0 && blockIdx.x == 0) {
    //     printf("DEBUG: Grid Dim: %d, Block Dim: %d, n_rays: %d\n", gridDim.x, blockDim.x, n_rays);
    // }
    //DEBUG
    const int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray_idx >= n_rays) return;

    const RayCompactInfo info = d_final_ray_info[ray_idx];
    if (info.n_samples <= 0) {
        if (d_out_pixels != nullptr) d_out_pixels[ray_idx] = make_float4(
            background_color.x, 
            background_color.y,
            background_color.z, 
            0.f
        );
        return;
    }


    // --- START DEBUG BLOCK FOR RAY 64 ---
    // if (ray_idx == 64) {
    //     printf("--- Debugging Ray 64 ---\n");
    //     printf("  n_samples for this ray: %d\n", info.n_samples);
    //     printf("  Global start index for sorted data: %d\n", info.sample_start_idx);
    // }
    // --- END DEBUG BLOCK ---

    // --- FIX: Calculate Dynamic DT Limit ---
    // Note: Since total_samples is a batch max, we can approximate the 
    // expected step size using the ray info count or the configured parameters.
    // Ideally, pass 'int configured_total_samples' (coarse + fine) to this kernel.
    // Assuming 'total_samples' passed here is actually the max buffer size, 
    // let's rely on the ray's bounds.
    
    // A safe heuristic for final gather is to assume the finest resolution:
    const float near_p = d_near_bounds[ray_idx]; // <--- Use the new arg
    const float far_p = d_far_bounds[ray_idx];
    
    // We calculate step size based on the actual samples found, or the target resolution.
    // Using info.n_samples is safer for the final pass.
    const float dt_limit = ((far_p - near_p) / (info.n_samples + 1e-5f)) * 2.0f;

    const float ray_len = far_p - near_p;
    const float min_dt = fmaxf(ray_len / 512.0f, 1e-4f);

    float3 acc_color = make_float3(0.f, 0.f, 0.f);
    float acc_trans = 1.f;

    for (int i = 0; i < info.n_samples; ++i) {
        if (acc_trans < 1e-4f) break;

        const int s_idx = info.sample_start_idx + i;
        const float t_curr = d_final_sorted_tpairs[s_idx].t;
        const uint32_t original_s_idx = d_final_sorted_tpairs[s_idx].original_idx;

        // --- START DEBUG BLOCK FOR RAY 64 ---
        // if (ray_idx == 64) {
        //     // This will print the index used to read from the sorted buffer
        //     // and the original_s_idx that was read from it.
        //     printf("  i=%d, s_idx=%d -> read original_s_idx=%u\n", i, s_idx, original_s_idx);
        // }
        // --- END DEBUG BLOCK ---

        if (original_s_idx == UINT32_MAX || original_s_idx >= total_samples) {
            //if (ray_idx == 64) printf("  SKIPPING: i=%d, invalid original_s_idx=%u\n", i, original_s_idx);
            continue;  // Skip invalid entries
        }
        
        const float t_next = (i + 1 < info.n_samples) ? d_final_sorted_tpairs[s_idx + 1].t : d_far_bounds[ray_idx];
        float raw_dt = t_next - t_curr;

        float dt = fmaxf(fminf(raw_dt, dt_limit), min_dt);
        if (dt <= 0.0f) continue; // Safety check

        // d_all_densities already has exp() applied by MLP's prepare_color_input_and_activate_density_kernel
        const float density = __half2float(d_all_densities[original_s_idx]);
        const float alpha = 1.f - expf(-density * dt);
        const float weight = acc_trans * alpha;

        const float3 color = make_float3(
            __half2float(d_all_colors[original_s_idx * 3 + 0]),
            __half2float(d_all_colors[original_s_idx * 3 + 1]),
            __half2float(d_all_colors[original_s_idx * 3 + 2])
        );

        acc_color += weight * color;
        acc_trans *= (1.f - alpha);

        if (d_all_sample_dts) d_all_sample_dts[original_s_idx] = dt;
        if (d_all_weights) d_all_weights[original_s_idx] = weight;
        if (d_all_alphas) d_all_alphas[original_s_idx] = alpha;
    }

    if (d_out_pixels != nullptr) {

        // Blend the accumulated color with the background
        const float3 final_color = acc_color + acc_trans * background_color;

        // The final alpha is the total opacity of the ray
        const float final_alpha = 1.f - acc_trans;

        d_out_pixels[ray_idx] = make_float4(final_color.x, final_color.y, final_color.z, final_alpha);

    }
}




/**
 * @brief Step 4 (Backward): Computes initial gradients.
 * Now uses the correctly calculated and stored dt values.
 */
__global__ void compute_backward_initial_grads_kernel(
    int n_rays,
    const float3* __restrict__ dL_d_predicted_rgb,
    const float4* __restrict__ d_gt_colors,   // gt RGBA — .w is silhouette alpha
    float mask_weight,                          // 0.1 * rgb_grad_scale
    const RayCompactInfo* __restrict__ d_ray_info,
    const TIndexPair* __restrict__ d_final_sorted_pairs,
    const float* __restrict__ d_all_sample_dts,
    const __half* __restrict__ d_all_colors,
    const float* __restrict__ d_all_weights,
    const float* __restrict__ d_all_alphas,
    // OUTPUTS
    float* dL_d_density,
    float* dL_d_color
) {
    if (n_rays == 0) return;
    const int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray_idx >= n_rays) return;

    const RayCompactInfo info = d_ray_info[ray_idx];
    if (info.n_samples <= 0) return;

    const float3 dL_d_pixel = dL_d_predicted_rgb[ray_idx];

    // --- Alpha Supervision pre-pass: compute O_r = 1 - T_final ---
    float acc_trans = 1.f;
    for (int i = 0; i < info.n_samples; ++i) {
        const uint32_t s_idx = d_final_sorted_pairs[info.sample_start_idx + i].original_idx;
        if (s_idx == 0xFFFFFFFF) continue;
        acc_trans *= (1.f - d_all_alphas[s_idx]);
    }
    const float O_r      = 1.f - acc_trans;
    const float gt_alpha = d_gt_colors[ray_idx].w;

    // Run 74 fix: remove (1-O_r) term — it vanished to zero at O_r=0.999,
    // killing the gradient exactly when the concrete block needed resisting.
    // Direct signal: positive for over-dense background, negative for under-dense foreground.
    const float mask_T_factor = mask_weight * (O_r - gt_alpha);

    // --- Backward ray-marching: RGB MSE + alpha supervision ---
    float dL_d_transmittance_i = 0.f;
    for (int i = info.n_samples - 1; i >= 0; --i) {
        const uint32_t s_idx = d_final_sorted_pairs[info.sample_start_idx + i].original_idx;
        if (s_idx == 0xFFFFFFFF) continue;

        const float weight_i = d_all_weights[s_idx];
        const float alpha_i  = d_all_alphas[s_idx];
        const float3 color_i = make_float3(
            __half2float(d_all_colors[s_idx * 3 + 0]),
            __half2float(d_all_colors[s_idx * 3 + 1]),
            __half2float(d_all_colors[s_idx * 3 + 2])
        );
        const float dt_i = d_all_sample_dts[s_idx];

        const float dL_d_weight_times_color   = dot(dL_d_pixel, color_i);
        const float dL_d_transmittance_i_prev = dL_d_transmittance_i * (1.f - alpha_i) + dL_d_weight_times_color * alpha_i;
        const float dL_d_alpha_i              = (dL_d_weight_times_color - dL_d_transmittance_i) * (weight_i / (alpha_i + 1e-10f));
        const float dL_d_sigma_i              = dL_d_alpha_i * (1.f - alpha_i) * dt_i;

        // Alpha supervision: constant-strength gradient regardless of O_r
        const float mask_grad = mask_T_factor * dt_i;

        dL_d_density[s_idx]       += dL_d_sigma_i + mask_grad;
        dL_d_color[s_idx * 3 + 0]  = dL_d_pixel.x * weight_i;
        dL_d_color[s_idx * 3 + 1]  = dL_d_pixel.y * weight_i;
        dL_d_color[s_idx * 3 + 2]  = dL_d_pixel.z * weight_i;

        dL_d_transmittance_i = dL_d_transmittance_i_prev;
    }
}


/**
 * @brief Step 5 (Backward): Wrapper kernel to call the hash grid gradient
 * accumulation function for all samples in the batch.
 */
__global__ void accumulate_hash_gradients_kernel(
    int n_total_samples,
    DeviceHashTableAccessor* table_acc,
    const float3* __restrict__ d_all_sample_positions,
    const float* __restrict__ dL_d_hash_features
) {
    const int sample_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample_idx >= n_total_samples) return;

    const float3 pos = d_all_sample_positions[sample_idx];

    if (isnan(pos.x) || isnan(pos.y) || isnan(pos.z) || 
        isinf(pos.x) || isinf(pos.y) || isinf(pos.z)) {
        return; 
    }

    float3 encoded_pos;
    encoded_pos.x = (pos.x - aabb_min.x) / aabb_size.x;
    encoded_pos.y = (pos.y - aabb_min.y) / aabb_size.y;
    encoded_pos.z = (pos.z - aabb_min.z) / aabb_size.z;

    const float EPS = 1e-6f;
    encoded_pos.x = fminf(fmaxf(encoded_pos.x, 0.0f), 1.0f - EPS);
    encoded_pos.y = fminf(fmaxf(encoded_pos.y, 0.0f), 1.0f - EPS);
    encoded_pos.z = fminf(fmaxf(encoded_pos.z, 0.0f), 1.0f - EPS);
    
    // Convert __half gradient to float for accumulation
    float dL_d_feat_float[MLP::D_in];
    const float* dL_d_feat = &dL_d_hash_features[sample_idx * MLP::D_in];

    float scaled_grad[MLP::D_in];
    for (int i = 0; i < MLP::D_in; i++) {
        scaled_grad[i] = HASH_GRAD_SCALE * dL_d_feat[i];
    }


    // Call the device function from hashing.cuh
    table_acc->add_grid_gradients(encoded_pos, scaled_grad);
}





__global__ void calculate_loss_kernel(
    const float4* predicted_pixels,
    const float4* ground_truth_pixels,
    const RayCompactInfo* d_ray_info,
    int n_rays,
    float3* dL_d_predicted_rgb,
    float* d_per_ray_mse_loss,
    float3 background_color,
    float gradient_scale_factor
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rays) return;

    float3 pred_rgb;
    if (d_ray_info[i].n_samples > 0) {
        pred_rgb = make_float3(predicted_pixels[i].x, predicted_pixels[i].y, predicted_pixels[i].z);
    } else {
        // Ray hit nothing -> Background Color
        pred_rgb = background_color;
    }

    float4 gt_pixel = ground_truth_pixels[i];
    float3 gt_rgb = make_float3(gt_pixel.x, gt_pixel.y, gt_pixel.z);
    float gt_alpha = gt_pixel.w;
    // Composite Ground Truth against background
    float3 gt_composite = gt_rgb + background_color * (1.0f - gt_alpha);
    
    // Calculate raw differences
    float diff_r = pred_rgb.x - gt_composite.x;
    float diff_g = pred_rgb.y - gt_composite.y;
    float diff_b = pred_rgb.z - gt_composite.z;
    // --- HUBER LOSS LOGIC ---
    // Delta: The point where we switch from Quadratic (MSE) to Linear (L1)
    // 0.1f is a robust standard for NeRF to prevent outliers from exploding.
    const float delta = 0.1f; 
    
    float grad_r, grad_g, grad_b;
    float loss_r, loss_g, loss_b;
    // RED CHANNEL
    float abs_r = fabsf(diff_r);
    if (abs_r <= delta) {
        loss_r = 0.5f * diff_r * diff_r;
        grad_r = diff_r; 
    } else {
        loss_r = delta * (abs_r - 0.5f * delta);
        grad_r = (diff_r > 0.0f) ? delta : -delta;
    }
    // GREEN CHANNEL
    float abs_g = fabsf(diff_g);
    if (abs_g <= delta) {
        loss_g = 0.5f * diff_g * diff_g;
        grad_g = diff_g; 
    } else {
        loss_g = delta * (abs_g - 0.5f * delta);
        grad_g = (diff_g > 0.0f) ? delta : -delta;
    }
    // BLUE CHANNEL
    float abs_b = fabsf(diff_b);
    if (abs_b <= delta) {
        loss_b = 0.5f * diff_b * diff_b;
        grad_b = diff_b; 
    } else {
        loss_b = delta * (abs_b - 0.5f * delta);
        grad_b = (diff_b > 0.0f) ? delta : -delta;
    }
    // Apply the global scale factor (e.g. 1/batch_size)
    dL_d_predicted_rgb[i] = make_float3(
        grad_r * gradient_scale_factor, 
        grad_g * gradient_scale_factor, 
        grad_b * gradient_scale_factor
    );

    d_per_ray_mse_loss[i] = diff_r * diff_r + diff_g * diff_g + diff_b * diff_b;

}




__global__ void calculate_loss_kernel_mse(
    const float4* predicted_pixels,
    const float4* ground_truth_pixels,
    const RayCompactInfo* d_ray_info,
    int n_rays,
    float3* dL_d_predicted_rgb,
    float* d_per_ray_mse_loss,
    float3 background_color,
    float gradient_scale_factor
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rays) return;

    // --- START DEBUG PRINT ---
    // Only print for the very first ray in the batch to avoid spamming the console
    //if (i == 0) {
    //    float4 pred = predicted_pixels[0];
    //    float3 gt = ground_truth_colors[0];
    //    printf("KERNEL_DEBUG: Ray 0 | Pred=(%.3f, %.3f, %.3f), GT=(%.3f, %.3f, %.3f)\n",
    //           pred.x, pred.y, pred.z, gt.x, gt.y, gt.z);
    //}
    // --- END DEBUG PRINT ---

    if (d_ray_info[i].n_samples > 0) {
        // --- Explicit MSE and Gradient Calculation ---
        float3 pred = make_float3(
            predicted_pixels[i].x, 
            predicted_pixels[i].y, 
            predicted_pixels[i].z
        );

        float4 gt_pixel = ground_truth_pixels[i];
        float3 gt_rgb = make_float3(gt_pixel.x, gt_pixel.y, gt_pixel.z);
        float gt_alpha = gt_pixel.w;

        // We mathematically simulate what the GT would look like if it were taken 
        // against the specific background color we chose for this step.
        // Formula: GT_Composite = GT_RGB + (1 - GT_Alpha) * Background
        
        // Note: Check if your dataset is pre-multiplied. 
        // If GT_RGB is already (Color * Alpha), use: gt_rgb + background_color * (1.0f - gt_alpha)
        // If GT_RGB is raw, use: gt_rgb * gt_alpha + background_color * (1.0f - gt_alpha)
        // Standard NeRF Blender data is usually pre-multiplied or black background.

        float3 gt_composite = gt_rgb + background_color * (1.0f - gt_alpha);
        // Calculate the difference for each component explicitly.
        float diff_r = pred.x - gt_composite.x;
        float diff_g = pred.y - gt_composite.y;
        float diff_b = pred.z - gt_composite.z;

        // Calculate the gradient explicitly.
        float grad_r = 2.f * diff_r * gradient_scale_factor;
        float grad_g = 2.f * diff_g * gradient_scale_factor;
        float grad_b = 2.f * diff_b * gradient_scale_factor;

        dL_d_predicted_rgb[i] = make_float3(grad_r, grad_g, grad_b);

        // Calculate the MSE loss explicitly.
        d_per_ray_mse_loss[i] = diff_r * diff_r + diff_g * diff_g + diff_b * diff_b;

    } else {
        // No samples for this ray - zero gradient and loss.
        dL_d_predicted_rgb[i] = make_float3(0.f, 0.f, 0.f);
        d_per_ray_mse_loss[i] = 0.f;
    }
}






__global__ void merge_ray_info_kernel(
    int n_rays,
    const RayCompactInfo* __restrict__ d_coarse_info,
    const RayCompactInfo* __restrict__ d_fine_info,
    RayCompactInfo* d_final_ray_info // Output
) {
    const int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray_idx >= n_rays) return;

    const RayCompactInfo coarse = d_coarse_info[ray_idx];
    const RayCompactInfo fine = d_fine_info[ray_idx];

    // The starting index is always the one from the coarse pass
    // (or the fine pass if no coarse samples existed).
    int final_start_idx = coarse.sample_start_idx;
    if (coarse.n_samples <= 0) {
        final_start_idx = fine.sample_start_idx;
    }

    // The total number of samples is simply the sum.
    int final_n_samples = coarse.n_samples + fine.n_samples;

    d_final_ray_info[ray_idx] = {final_start_idx, final_n_samples};
}





__global__ void calculate_total_samples_per_ray_kernel(
    int n_rays,
    const RayCompactInfo* d_coarse_ray_info,
    const RayCompactInfo* d_fine_ray_info,
    int* d_total_samples_per_ray // Output array
) {
    int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray_idx >= n_rays) return;

    // Read the sample counts for this specific ray
    const int n_coarse = d_coarse_ray_info[ray_idx].n_samples;
    const int n_fine = d_fine_ray_info[ray_idx].n_samples;

    // Write the sum to the per-ray output array
    d_total_samples_per_ray[ray_idx] = n_coarse + n_fine;
}



// Debug: Check sorting for a specific ray
__global__ void debug_sorted_ray_samples(
    int n_rays,
    RayCompactInfo* d_ray_info,
    TIndexPair* d_final_sorted_TPairs,  // The sorted pairs
    __half* d_all_raw_densities,         // Original density data
    __half* d_all_raw_colors              // Original color data
) {
    int ray_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray_id >= n_rays) return;
    
    // Only debug first few rays to avoid spam
    if (ray_id >= 5) return;
    
    RayCompactInfo info = d_ray_info[ray_id];
    
    printf("\n=== Ray %d Debug ===\n", ray_id);
    printf("Samples: %d, Start: %d\n", info.n_samples, info.sample_start_idx);
    
    // Check first 10 samples are sorted
    float prev_t = -1.0f;
    bool is_sorted = true;
    
    for (int i = 0; i < min(10, info.n_samples); i++) {
        TIndexPair pair = d_final_sorted_TPairs[info.sample_start_idx + i];
        
        printf("  Sample %d: t=%.4f, original_idx=%u", i, pair.t, pair.original_idx);
        
        // Verify sorting
        if (pair.t < prev_t) {
            printf(" <-- ERROR: NOT SORTED!");
            is_sorted = false;
        }
        
        // Also print the density at this sample
        if (pair.original_idx != UINT32_MAX) {
            float density = __half2float(d_all_raw_densities[pair.original_idx]);
            printf(", density=%.4f", density);
        }
        
        printf("\n");
        prev_t = pair.t;
    }
    
    if (is_sorted) {
        printf("✓ Ray %d samples are correctly sorted\n", ray_id);
    } else {
        printf("✗ Ray %d has sorting errors!\n", ray_id);
    }
}
////////////////////////////////////////////////////////////////////////////////
// RENDERER CLASS IMPLEMENTATIONS
////////////////////////////////////////////////////////////////////////////////


/**
 * 
 * 1. generate_coarse_samples_kernel -> Generates initial t values.

 * 2. Coarse Rendering Pass -> Queries the MLP to get weights for the coarse samples.

 * 3. generate_fine_samples_kernel -> Uses the coarse weights to generate more targeted, fine t values.

 * 4. prepare_and_sort_samples_kernel (NEW KERNEL) -> Gathers all coarse and fine t values for each ray, combines them, and sorts them into a final, clean list.

 * 5. volume_rendering_kernel (MODIFIED KERNEL) -> Takes the clean, sorted list from the new kernel and uses the robust dt calculation to render the final color.
 * 

 */



 // A generic kernel to print the first few values and count invalids
template<typename T>
__global__ void inspect_buffer_kernel(const T* data, int n_total, int* d_invalid_counter) {
    // Have all threads check for invalid values
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n_total; idx += gridDim.x * blockDim.x) {
        float val_f = (float)data[idx];
        if (isnan(val_f) || isinf(val_f)) {
            atomicAdd(d_invalid_counter, 1);
        }
    }

    // Have a single thread print the first few values
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        printf("  First 5 values: ");
        for (int i = 0; i < 5 && i < n_total; ++i) {
            printf("%.4f ", (float)data[i]);
        }
        printf("\n");
    }
}

// A helper function to easily launch the inspection kernel
template<typename T>
void inspect_buffer(cudaStream_t stream, const char* name, const T* d_buffer, int n_elements, int* d_invalid_counter) {
    if (n_elements == 0) return;
    printf("\n--- Inspecting Buffer: %s (Size: %d) ---\n", name, n_elements);

    CHECK_CUDA(cudaMemsetAsync(d_invalid_counter, 0, sizeof(int), stream));
    inspect_buffer_kernel<<<(n_elements + 255) / 256, 256, 0, stream>>>(d_buffer, n_elements, d_invalid_counter);

    int h_invalid_count = 0;
    CHECK_CUDA(cudaStreamSynchronize(stream)); // Sync to see prints and get the correct count
    CHECK_CUDA(cudaMemcpy(&h_invalid_count, d_invalid_counter, sizeof(int), cudaMemcpyDeviceToHost));

    if (h_invalid_count > 0) {
        printf("!!! ERROR: Found %d NaN/inf values in buffer '%s' !!!\n", h_invalid_count, name);
        // We should stop immediately once an error is found
        exit(1);
    } else {
        printf("--- Buffer '%s' is clean ---\n", name);
    }
}








// DEBUG KERNEL: Overrides MLP output to visualize World Space Coordinates
// R = X (mapped 0-1), G = Y (mapped 0-1), B = Z (mapped 0-1)
__global__ void debug_visualize_coords_kernel(
    int n_samples,
    const float3* positions,
    __half* densities,
    __half* colors
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_samples) return;

    float3 p = positions[i];

    // Map [-2.0, 2.0] range to [0.0, 1.0] for visualization
    // Adjust these constants if your aabb_min/max are different!
    float r = fminf(fmaxf((p.x + 2.0f) / 4.0f, 0.0f), 1.0f);
    float g = fminf(fmaxf((p.y + 2.0f) / 4.0f, 0.0f), 1.0f);
    float b = fminf(fmaxf((p.z + 2.0f) / 4.0f, 0.0f), 1.0f);

    // Force high density so we can see the "box"
    // If you see a solid cube of colors, your Rays are correct.
    // If you see black/empty, your Rays are missing the box.
    densities[i] = __float2half(10.0f); 

    colors[i*3 + 0] = __float2half(r);
    colors[i*3 + 1] = __float2half(g);
    colors[i*3 + 2] = __float2half(b);
}


int Renderer::render_forward(
    cublasHandle_t handle,
    cudaStream_t stream,
    DeviceHashTableAccessor* table_acc,
    const MLP* mlp,
    const OccupancyGrid* grid,
    int n_rays,
    const float4* d_ray_origins,
    const float4* d_ray_directions,
    float* d_near_bounds,
    float* d_far_bounds,
    int n_coarse_samples,
    int n_fine_samples,
    RendererWorkspace& ws,
    float4* d_out_pixels,
    const float4* d_ground_truth_colors,
    float3 bg_color,
    bool deterministic
) {
    if (n_rays == 0) return 0;

    const int threads = 256;
    dim3 grid_stride_config((n_rays + threads - 1) / threads);
    const dim3 grid_per_ray_config(n_rays, 1, 1);

    // 1. Coarse Sampling
    // Rendering accumulators
    CHECK_CUDA_THROW(cudaMemsetAsync(
        ws.d_sample_counter, 0, sizeof(int), stream));
    CHECK_CUDA_THROW(cudaMemsetAsync(
        ws.d_all_weights, 0, ws.max_samples * sizeof(float), stream));
    CHECK_CUDA_THROW(cudaMemsetAsync(
        ws.d_all_alphas, 0, ws.max_samples * sizeof(float), stream));

    // Gradient accumulators
    CHECK_CUDA_THROW(cudaMemsetAsync(
        ws.dL_d_density, 0, ws.max_samples * sizeof(float), stream));
    CHECK_CUDA_THROW(cudaMemsetAsync(
        ws.dL_d_color, 0, ws.max_samples * 3 * sizeof(float), stream));
    CHECK_CUDA_THROW(cudaMemsetAsync(
        ws.dL_d_hash_features, 0, ws.max_samples * MLP::D_in * sizeof(float), stream));
    CHECK_CUDA_THROW(cudaMemsetAsync(
        ws.dL_d_sh_features, 0, ws.max_samples * SH_COEFS * sizeof(float), stream));
    CHECK_CUDA_THROW(cudaMemsetAsync(
        ws.d_grad_rgb_out, 0, ws.max_samples * MLP::D_color_out * sizeof(float), stream));
    CHECK_CUDA_THROW(cudaMemsetAsync(
        ws.d_grad_hidden2, 0, ws.max_samples * MLP::D_color_hidden * sizeof(float), stream));
    CHECK_CUDA_THROW(cudaMemsetAsync(
        ws.d_grad_hidden1_color, 0, ws.max_samples * MLP::D_color_hidden * sizeof(float), stream));
    CHECK_CUDA_THROW(cudaMemsetAsync(
        ws.d_grad_color_input, 0, ws.max_samples * MLP::D_color_in * sizeof(float), stream));
    CHECK_CUDA_THROW(cudaMemsetAsync(
        ws.d_grad_density_out, 0, ws.max_samples * MLP::D_density_out * sizeof(float), stream));
    CHECK_CUDA_THROW(cudaMemsetAsync(
        ws.d_grad_density_hidden, 0, ws.max_samples * MLP::D_hidden * sizeof(float), stream));
    CHECK_CUDA_THROW(cudaMemsetAsync(
        ws.d_ray_sample_counter, 0, n_rays * sizeof(int), stream));
    

    generate_samples_kernel_temp<<<grid_stride_config, threads, 0, stream>>>(
        n_rays, n_coarse_samples, 
        d_near_bounds,
        d_far_bounds,
        ws.d_calculated_near_bounds, 
        ws.d_calculated_far_bounds, grid,
        d_ray_origins, d_ray_directions, 
        ws.d_rng_states,
        ws.d_ray_sample_counter, 
        ws.d_temp_sample_ts,
        ws.d_temp_ray_indices,
        deterministic
    );

    thrust::device_ptr<int> d_ray_counts_ptr(ws.d_ray_sample_counter);
    thrust::device_ptr<int> d_offsets_ptr(ws.d_compacted_sample_offsets);
    thrust::exclusive_scan(thrust::cuda::par.on(stream),
                           d_ray_counts_ptr, d_ray_counts_ptr + n_rays, d_offsets_ptr);

    
    get_total_sample_count_kernel<<<1, 1, 0, stream>>>(
        ws.d_compacted_sample_offsets,
        ws.d_ray_sample_counter,
        ws.d_sample_counter, // This is our final output for the total count
        n_rays
    );

    compact_samples_kernel<<<grid_stride_config, threads, 0, stream>>>(
        n_rays, n_coarse_samples, 
        ws.d_ray_sample_counter, 
        ws.d_compacted_sample_offsets,
        ws.d_temp_sample_ts, 
        ws.d_temp_ray_indices, 
        d_ray_origins, 
        d_ray_directions,
        ws.d_all_sample_positions, 
        ws.d_all_sample_ts, 
        ws.d_ray_indices, 
        ws.d_coarse_ray_info
    );

    // 2. Evaluate coarse samples
    int n_total_coarse_samples;
    CHECK_CUDA_THROW(
        cudaMemcpy(
        &n_total_coarse_samples, 
        ws.d_sample_counter, 
        sizeof(int), 
        cudaMemcpyDeviceToHost
    ));

    

    if (n_total_coarse_samples > 0) {
        dim3 grid_encode_coarse((n_total_coarse_samples + threads - 1) / threads);
        
        encode_features_kernel<<<grid_encode_coarse, threads, 0, stream>>>(
            n_total_coarse_samples,
            table_acc,
            ws.d_all_sample_positions,
            d_ray_directions,
            ws.d_ray_indices,
            ws.d_all_hash_features,
            ws.d_all_sh_features
        );

        mlp->forward_cublas(
            handle, stream, n_total_coarse_samples,
            ws.d_all_hash_features,
            ws.d_all_sh_features,
            ws.d_mlp_hidden1,
            ws.d_mlp_density_out_full,
            ws.d_mlp_color_net_input,
            ws.d_mlp_color_hidden1,
            ws.d_mlp_color_hidden2,
            ws.d_mlp_rgb_out,
            ws.d_all_raw_densities,
            ws.d_all_raw_colors
        );
    }

    // 3. Composite coarse rays
    const int coarse_max_samples_pow2 = 1 << static_cast<int>(ceil(log2(n_coarse_samples)));
    const size_t coarse_smem_size = coarse_max_samples_pow2 * sizeof(TValuePair);
    composite_rays_kernel<<<grid_per_ray_config, coarse_max_samples_pow2, coarse_smem_size, stream>>>(
        n_rays, n_coarse_samples, 
        ws.d_calculated_near_bounds, 
        ws.d_calculated_far_bounds, 
        ws.d_coarse_ray_info,
        ws.d_all_sample_ts, ws.d_all_sample_dts, ws.d_all_raw_densities,
        ws.d_all_raw_colors, nullptr, ws.d_all_weights, ws.d_all_alphas,
        ws.d_sorted_indices
    );
    
    // CHECK_CUDA_THROW(cudaMemsetAsync(ws.d_ray_sample_counter, 0, n_rays * sizeof(int), stream));
    // 4. Fine Sampling
    // param should be the same with fine samples number
    generate_fine_samples_kernel_cub_complete<256><<<grid_per_ray_config, 256, 0, stream>>>(
        n_rays, n_fine_samples, 
        ws.max_samples,
        ws.d_coarse_ray_info, 
        ws.d_all_sample_ts, 
        ws.d_all_weights,
        ws.d_calculated_far_bounds, 
        d_ray_origins, 
        d_ray_directions, 
        ws.d_rng_states,
        ws.d_sample_counter, 
        ws.d_all_sample_positions, 
        ws.d_all_sample_ts,
        ws.d_ray_indices, 
        ws.d_fine_ray_info,
        deterministic
    );
    CHECK_CUDA_THROW(cudaGetLastError());
    CHECK_CUDA_THROW(cudaDeviceSynchronize());


    
    int n_total_samples;
    
    CHECK_CUDA_THROW(cudaMemcpy( 
        &n_total_samples, 
        ws.d_sample_counter, 
        sizeof(int), 
        cudaMemcpyDeviceToHost
    ));

    // DEBUG
    if (n_total_samples <= 0) return 0;

    // =================================================================
    // <<< INSERT THIS FINAL CHECK >>>
    // printf("DEBUG CHECK: Generated n_total_samples = %d, Allocated max_samples = %d\n", 
    //        n_total_samples, ws.max_samples);
    // if (n_total_samples > ws.max_samples) {
    //     printf("!!!!!!!!!! FATAL ERROR: Sample count exceeds allocated buffer size !!!!!!!!!!\n");
    //     // It's better to stop here than to wait for the crash
    //     exit(1); 
    // }
    // =================================================================

    
    // 5. Re-evaluate all samples
    if (n_total_samples > 0) {
        dim3 grid_encode_all((ws.max_samples + threads - 1) / threads);
        encode_features_kernel<<<grid_encode_all, threads, 0, stream>>>(
            n_total_samples,
            table_acc,
            ws.d_all_sample_positions,
            d_ray_directions,
            ws.d_ray_indices,
            ws.d_all_hash_features,
            ws.d_all_sh_features
        );
            // =================================================================
            // <<< INSERT FINAL CHECK HERE >>>
            // Inspect the hash features right before they go into the MLP.
            // This will almost certainly fail, revealing the NaN values.
            //inspect_buffer(stream, "MLP Input (Hash Features)", ws.d_all_hash_features, 
            //               n_total_samples * MLP::D_in, ws.d_sample_counter);
            // =================================================================
        mlp->forward_cublas(
            handle, 
            stream, 
            n_total_samples,
            ws.d_all_hash_features,
            ws.d_all_sh_features,
            ws.d_mlp_hidden1,
            ws.d_mlp_density_out_full,
            ws.d_mlp_color_net_input,
            ws.d_mlp_color_hidden1,
            ws.d_mlp_color_hidden2,
            ws.d_mlp_rgb_out,
            ws.d_all_raw_densities,
            ws.d_all_raw_colors
        );



        // --- DEBUG: UNCOMMENT TO VISUALIZE COORDINATES ---
        
        // int threads_debug = 256;
        // int blocks_debug = (n_total_samples + threads_debug - 1) / threads_debug;
        // debug_visualize_coords_kernel<<<blocks_debug, threads_debug, 0, stream>>>(
        //     n_total_samples,
        //     ws.d_all_sample_positions,
        //     ws.d_all_raw_densities,
        //     ws.d_all_raw_colors
        // );
        
        // -------------------------------------------------
    }

    // 6. Final Composite
    // merge_ray_info_kernel<<<grid_gen_samples, threads, 0, stream>>>(
    //     n_rays, ws.d_coarse_ray_info, ws.d_fine_ray_info, ws.d_ray_info
    // );

    // --- START: Fix for Strided Output Bug ---

    // 1. Calculate the total (coarse + fine) samples for each ray.
    const dim3 grids((n_rays + threads - 1) / threads);
    calculate_total_samples_per_ray_kernel<<<grids, threads, 0, stream>>>(
        n_rays,
        ws.d_coarse_ray_info,
        ws.d_fine_ray_info,
        ws.d_total_samples_per_ray // Use the new workspace buffer
    );

    // 2. Use Thrust with device_ptr to wrap the raw pointers for the scan.
    thrust::device_ptr<int> per_ray_counts_ptr(ws.d_total_samples_per_ray);
    thrust::device_ptr<int> final_offsets_ptr(ws.d_final_ray_offsets);

    // 3. Run exclusive scan to get the compacted starting offsets for each ray.
    thrust::exclusive_scan(
        thrust::cuda::par.on(stream),
        per_ray_counts_ptr,
        per_ray_counts_ptr + n_rays,
        final_offsets_ptr
    );

    // --- END: Fix for Strided Output Bug ---


    // Before the sort:
    CHECK_CUDA_THROW(cudaMemsetAsync(ws.d_final_sorted_TPairs, 0, ws.max_samples * sizeof(TIndexPair), stream));

    int total_samples_configured = n_coarse_samples + n_fine_samples;
    int next_pow2 = 1;
    while(next_pow2 < total_samples_configured) next_pow2 <<= 1;


    const int SORT_BLOCK_SIZE = 256;
    
    if (next_pow2 <= SORT_BLOCK_SIZE) {
        // We always use the fixed block size. The kernel handles padding with INFINITY.
        // The shared memory size MUST match the block size's needs.
        const size_t sort_smem_size = SORT_BLOCK_SIZE * sizeof(TIndexPair);
        
        sort_ray_samples_kernel<SORT_BLOCK_SIZE><<<grid_per_ray_config, SORT_BLOCK_SIZE, sort_smem_size, stream>>>(
            n_rays,
            n_total_samples,
            ws.d_coarse_ray_info,
            ws.d_fine_ray_info,
            ws.d_all_sample_ts,
            ws.d_final_ray_offsets,
            ws.d_final_sorted_TPairs, 
            ws.d_ray_info
        );
        CHECK_CUDA_THROW(cudaGetLastError());
        CHECK_CUDA_THROW(cudaDeviceSynchronize());
    } else {
        printf("ERROR: Too many samples for the sorter! Configured: %d, Max Supported: %d\n", 
                total_samples_configured, SORT_BLOCK_SIZE);
        // Fallback or exit
    }
    CHECK_CUDA_THROW(cudaGetLastError());

    //// ✅ ADD THIS DEBUG KERNEL CALL HERE
    //debug_final_sorted_samples_kernel<<<grid_per_ray_config, final_max_samples_pow2, 0, stream>>>(
    //    n_rays,
    //    ws.d_ray_info,
    //    ws.d_sorted_indices,
    //    ws.d_all_sample_ts
    //);
    //CHECK_CUDA_THROW(cudaDeviceSynchronize());
    // ✅ ADD THIS DEBUG KERNEL CALL HERE
    


    // const int final_max_samples_pow2 = 1 << static_cast<int>(ceil(log2(n_coarse_samples + n_fine_samples)));
    // const size_t final_smem_size = next_pow2 * sizeof(TValuePair);
    composite_final_rays_kernel<<<grid_stride_config, threads, 0, stream>>>(
        n_rays, 
        n_total_samples,
        ws.d_calculated_near_bounds,
        ws.d_calculated_far_bounds, 
        ws.d_ray_info, 
        ws.d_final_sorted_TPairs,
        ws.d_all_raw_densities, 
        ws.d_all_raw_colors,
        d_out_pixels, 
        ws.d_all_sample_dts, 
        ws.d_all_weights,
        ws.d_all_alphas,
        d_ground_truth_colors,
        bg_color
    );

    // =================================================================
    // <<< INSERT FINAL CHECKS HERE >>>
    // This will inspect the final outputs of the forward pass right before
    // they are used by the backward pass.

    // Check 1: The direct density output from the MLP.
    //inspect_buffer(stream, "MLP Output (Densities)", ws.d_all_raw_densities,
    //               n_total_samples, ws.d_sample_counter);

    // Check 2: The alpha values computed by the composition kernel.
    //inspect_buffer(stream, "Forward Pass Alphas", ws.d_all_alphas,
    //               n_total_samples, ws.d_sample_counter);

    // Check 3: The weight values computed by the composition kernel.
    //inspect_buffer(stream, "Forward Pass Weights", ws.d_all_weights,
    //               n_total_samples, ws.d_sample_counter);
    // =================================================================

    // DEBUG
    //debug_merged_samples_kernel<<<(n_rays + 255)/256, 256, 0, stream>>>(
    //    n_rays, ws.d_ray_info, ws.d_all_sample_ts, ws.d_sorted_indices
    //);

    return n_total_samples;
}


__global__ void debug_data_alignment_kernel(
    int n_samples,
    const float3* sample_positions,
    const uint32_t* ray_indices,
    const float4* ray_origins,    // Note: Main.cu uses float4 for origins
    const float4* ray_directions
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_samples) return;

    // 1. Get the sample position (Point P)
    float3 P = sample_positions[i];
    
    // 2. Get the ray data (Origin O, Direction D)
    uint32_t ray_idx = ray_indices[i];
    float4 O4 = ray_origins[ray_idx];
    float4 D4 = ray_directions[ray_idx];
    
    float3 O = make_float3(O4.x, O4.y, O4.z);
    float3 D = make_float3(D4.x, D4.y, D4.z);

    // 3. Vector from Origin to Sample (V = P - O)
    float3 V;
    V.x = P.x - O.x;
    V.y = P.y - O.y;
    V.z = P.z - O.z;

    // 4. Calculate Cross Product (V x D) explicitly
    // This vector is perpendicular to both ray and sample vector.
    // If the sample lies ON the ray, this vector should be (0,0,0).
    float3 cross_prod;
    cross_prod.x = V.y * D.z - V.z * D.y;
    cross_prod.y = V.z * D.x - V.x * D.z;
    cross_prod.z = V.x * D.y - V.y * D.x;

    // 5. Calculate Magnitude Squared (Length^2)
    float cross_mag_sq = cross_prod.x*cross_prod.x + 
                         cross_prod.y*cross_prod.y + 
                         cross_prod.z*cross_prod.z;

    // 6. Check Error
    // If D is normalized, sqrt(cross_mag_sq) is the distance from Point to Line.
    // We use a small epsilon (1e-3) to account for floating point drift.
    if (cross_mag_sq > 1e-4f) { 
        printf("!!! ALIGNMENT ERROR at sample %d !!!\n"
               "  Ray Index: %u\n"
               "  Ray Origin: (%.3f, %.3f, %.3f)\n"
               "  Ray Dir:    (%.3f, %.3f, %.3f)\n"
               "  Sample Pos: (%.3f, %.3f, %.3f)\n"
               "  Distance Sq: %.6f\n", 
               i, ray_idx, 
               O.x, O.y, O.z, 
               D.x, D.y, D.z, 
               P.x, P.y, P.z, 
               cross_mag_sq);
    }
}


void Renderer::render_backward(
    cublasHandle_t handle,
    cudaStream_t stream,
    DeviceHashTableAccessor* table_acc,
    MLP* mlp,
    int n_rays,
    const float3* dL_d_predicted_rgb,
    const float4* d_gt_colors,
    float mask_weight,
    RendererWorkspace& ws,
    int n_total_samples,
    const float4* d_ray_origins,
    const float4* d_ray_directions,
    float distortion_weight
) {
    int safe_n_samples = std::min(n_total_samples, ws.max_samples);
    const int threads = 256;

    // static int bwd_call_count = 0;
    // if (bwd_call_count < 3) {
    //     printf("[Renderer::render_backward ENTRY] Call #%d: n_rays=%d, n_total_samples=%d, safe_n_samples=%d, max_samples=%d\n",
    //            bwd_call_count, n_rays, n_total_samples, safe_n_samples, ws.max_samples);
    //     fflush(stdout);
    //     bwd_call_count++;
    // }

    if (n_rays == 0 || safe_n_samples == 0) {
        // printf("[Renderer::render_backward] EARLY EXIT: n_rays=%d, safe_n_samples=%d\n", n_rays, safe_n_samples);
        // fflush(stdout);
        return;
    }

    // --- 1. Compute Initial Gradients from Pixel Loss ---
    dim3 grid_bwd_init((n_rays + threads - 1) / threads);
    
    compute_backward_initial_grads_kernel<<<grid_bwd_init, threads, 0, stream>>>(
        n_rays,
        dL_d_predicted_rgb,
        d_gt_colors,
        mask_weight,
        ws.d_ray_info,
        ws.d_final_sorted_TPairs,
        ws.d_all_sample_dts,
        ws.d_all_raw_colors,
        ws.d_all_weights,
        ws.d_all_alphas,
        ws.dL_d_density,
        ws.dL_d_color
    );

    // <<< FIX STEP 2a: Get the actual number of samples generated >>>
    // int n_total_samples;
    // We need to wait for the stream to finish before this copy is valid.
    // A synchronous copy is the simplest way to ensure this.
    // CHECK_CUDA_THROW(cudaMemcpy( 
    //     &n_total_samples, 
    //     ws.d_sample_counter, 
    //     sizeof(int), 
    //     cudaMemcpyDeviceToHost
    // ));

    if (n_total_samples == 0) return;


    int blocks = (safe_n_samples + 255) / 256;
    debug_data_alignment_kernel<<<blocks, 256, 0, stream>>>(
        safe_n_samples,
        ws.d_all_sample_positions,
        ws.d_ray_indices,
        d_ray_origins,     // You need to pass this into render_backward!
        d_ray_directions   // You need to pass this into render_backward!
    );
    cudaDeviceSynchronize();


    if (distortion_weight > 0.0f) {
        const int threads = 256;
        const int blocks = (n_rays + threads - 1) / threads;
        
        // You need to include distortion_loss.h in renderer.cu or forward declare the kernel
        distortion_loss_bwd_kernel_stable<<<blocks, threads, 0, stream>>>(
            n_rays, 
            ws.d_ray_info, 
            ws.d_final_sorted_TPairs,
            ws.d_all_sample_dts, 
            ws.d_all_weights, 
            ws.d_all_raw_densities, 
            distortion_weight, // Pass the scaled weight
            ws.dL_d_density
        );
    }


    // --- 2. Batched MLP Backward Pass ---
    // static int mlp_call_count = 0;
    // if (mlp_call_count < 3) {
    //     printf("[Renderer::render_backward] About to call MLP::backward_cublas #%d with safe_n_samples=%d\n",
    //            mlp_call_count, safe_n_samples);
    //     fflush(stdout);
    //     mlp_call_count++;
    // }

    mlp->backward_cublas(
        handle, stream, safe_n_samples,
        table_acc,
        ws.d_all_sample_positions,
        ws.dL_d_density, ws.dL_d_color,
        ws.d_all_hash_features, ws.d_all_sh_features,
        ws.d_mlp_hidden1, ws.d_mlp_density_out_full,
        ws.d_mlp_color_net_input,
        ws.d_mlp_color_hidden1,
        ws.d_mlp_color_hidden2,
        ws.d_mlp_rgb_out,
        ws,
        ws.dL_d_hash_features,
        ws.dL_d_sh_features
    );

    // if (mlp_call_count <= 3) {
    //     printf("[Renderer::render_backward] Returned from MLP::backward_cublas\n");
    //     fflush(stdout);
    // }

    // .............. ALREADY DID IN MLP BACKWARD ..................
    // --- 3. Accumulate Gradients into Hash Table ---
    
    //dim3 grid_accum_grads((safe_n_samples + threads - 1) / threads);
    // 
    //accumulate_hash_gradients_kernel<<<grid_accum_grads, threads, 0, stream>>>(
    //    safe_n_samples, table_acc,
    //    ws.d_all_sample_positions, ws.dL_d_hash_features
    //);

    // .............. ALREADY DID IN MLP BACKWARD ..................

    CUDA_CHECK(cudaGetLastError());
}