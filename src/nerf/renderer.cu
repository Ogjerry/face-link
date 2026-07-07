

#include "../../include/nerf/mlp.cuh"
#include "../../include/nerf/renderer.cuh"
#include "../../include/common/math_utils.h"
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
    size_t dL_d_color_offset   = add_buffer(max_samples * 3, sizeof(float));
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
    size_t distortion_loss_offset = add_buffer(1, sizeof(float));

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
    dL_d_color   = (float*)(base_ptr + dL_d_color_offset);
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
    d_distortion_loss = (float*)(base_ptr + distortion_loss_offset);
    // --- Step 4: Perform any necessary one-time initializations ---
    CHECK_CUDA_THROW(cudaMemsetAsync(d_sample_counter, 0, sizeof(int), stream));
    init_rng_kernel<<<(batch_size + 255) / 256, 256, 0, stream>>>(
        d_rng_states, batch_size, 12345ULL
    );
}


////////////////////////////////////////////////////////////////////////////////
// Run 76: ProposalRendererWorkspace allocator
////////////////////////////////////////////////////////////////////////////////

void ProposalRendererWorkspace::allocate(
    int batch_size, int n_prop_per_ray, int n_coarse_per_ray,
    int D_in_prop, int D_hidden_prop, cudaStream_t stream
) {
    max_prop_samples   = batch_size * n_prop_per_ray;
    max_coarse_samples = batch_size * n_coarse_per_ray;

    size_t cur = 0;
    const size_t align = 128;
    auto add = [&](size_t count, size_t tsz) -> size_t {
        size_t off = cur;
        cur += ((count * tsz + align - 1) & ~(align - 1));
        return off;
    };

    size_t off_ctr       = add(1,                       sizeof(int));
    size_t off_ray_ctr   = add(batch_size,              sizeof(int));
    size_t off_offsets   = add(batch_size,              sizeof(int));
    size_t off_temp_ts   = add(max_prop_samples,        sizeof(float));
    size_t off_temp_ri   = add(max_prop_samples,        sizeof(uint32_t));
    size_t off_pos       = add(max_prop_samples,        sizeof(float3));
    size_t off_ts        = add(max_prop_samples,        sizeof(float));
    size_t off_ridx      = add(max_prop_samples,        sizeof(uint32_t));
    size_t off_rinfo     = add(batch_size,              sizeof(RayCompactInfo));
    size_t off_hash      = add((size_t)max_prop_samples * D_in_prop,   sizeof(__half));
    size_t off_hidden    = add((size_t)max_prop_samples * D_hidden_prop, sizeof(__half));
    size_t off_densities = add(max_prop_samples,        sizeof(float));
    size_t off_weights   = add(max_prop_samples,        sizeof(float));

    size_t off_c_hash    = add((size_t)max_coarse_samples * D_in_prop,   sizeof(__half));
    size_t off_c_hidden  = add((size_t)max_coarse_samples * D_hidden_prop, sizeof(__half));
    size_t off_c_den     = add(max_coarse_samples,      sizeof(float));
    size_t off_dL_den    = add(max_coarse_samples,      sizeof(float));
    size_t off_dL_hash   = add((size_t)max_coarse_samples * D_in_prop,   sizeof(float));

    m_buf.resize(cur);
    char* b = m_buf.get();

    d_prop_sample_counter     = (int*)(b + off_ctr);
    d_prop_ray_sample_counter = (int*)(b + off_ray_ctr);
    d_prop_compacted_offsets  = (int*)(b + off_offsets);
    d_prop_temp_ts            = (float*)(b + off_temp_ts);
    d_prop_temp_ray_indices   = (uint32_t*)(b + off_temp_ri);
    d_prop_positions          = (float3*)(b + off_pos);
    d_prop_ts                 = (float*)(b + off_ts);
    d_prop_ray_indices        = (uint32_t*)(b + off_ridx);
    d_prop_ray_info           = (RayCompactInfo*)(b + off_rinfo);
    d_prop_hash               = (__half*)(b + off_hash);
    d_prop_hidden             = (__half*)(b + off_hidden);
    d_prop_densities          = (float*)(b + off_densities);
    d_prop_weights            = (float*)(b + off_weights);
    d_coarse_prop_hash        = (__half*)(b + off_c_hash);
    d_coarse_prop_hidden      = (__half*)(b + off_c_hidden);
    d_coarse_prop_densities   = (float*)(b + off_c_den);
    dL_d_prop_density         = (float*)(b + off_dL_den);
    dL_d_prop_hash            = (float*)(b + off_dL_hash);

    CHECK_CUDA_THROW(cudaMemsetAsync(b, 0, cur, stream));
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

    // Safe-step sizes per cascade level: half a voxel in world space to prevent overshoot.
    const float aabb_max = fmaxf(aabb_size.x, fmaxf(aabb_size.y, aabb_size.z));
    // Sample step: once inside a fully-occupied region, place samples at this spacing.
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

        if (grid != nullptr) {
            if (!grid->is_occupied_at_level(0, norm_pos)) {
                t += 0.5f * aabb_max / 128.f;
                continue;
            } else if (!grid->is_occupied_at_level(1, norm_pos)) {
                t += 0.5f * aabb_max / 256.f;
                continue;
            } else if (!grid->is_occupied_at_level(2, norm_pos)) {
                t += 0.5f * aabb_max / 512.f;
                continue;
            } else if (!grid->is_occupied_at_level(3, norm_pos)) {
                t += 0.5f * aabb_max / 1024.f;
                continue;
            }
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
        if (d_out_pixels != nullptr) d_out_pixels[ray_idx] = make_float4(1.f, 1.f, 1.f, 0.f);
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
// Run 94: Ray-Length Normalization — the final Tier 1 fix, zero empirical scalars.
//
// Dimensional mismatch diagnosis:
//   RGB gradient total over ray: O(rgb_grad_scale × color_error × 1.0)     [dimensionless]
//   Alpha gradient total over ray: mask_weight × rgb_grad_scale × opacity_error × L_ray  [physical length]
//
// Setting these equal: mask_weight = 1/L_ray. For Run 75 wide AABB L_ray≈3.33 → 0.30 ✓
// Run 91 tight AABB L_ray≈2.3 → optimal=0.43; Run 91 used 0.30 → 30% underpowered → occ=41.7%.
//
// Implementation: accumulate L_ray = Σdt_i in the same pre-pass that computes O_r.
// dynamic_mask_weight = 1/L_ray adapts to any AABB, any scene, zero tuning.
__global__ void compute_backward_initial_grads_kernel(
    int n_rays,
    const float3* __restrict__ dL_d_predicted_rgb,
    const float4* __restrict__ d_gt_colors,
    float rgb_grad_scale,                    // = 1/SUB_BATCH_SIZE
    const RayCompactInfo* __restrict__ d_ray_info,
    const TIndexPair* __restrict__ d_final_sorted_pairs,
    const float* __restrict__ d_all_sample_dts,
    const __half* __restrict__ d_all_colors,
    const float* __restrict__ d_all_weights,
    const float* __restrict__ d_all_alphas,
    // GBAA (Run 111)
    const float3* __restrict__ d_all_sample_positions,
    const OccupancyGrid* grid,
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

    // Pre-pass: compute O_r and L_ray.
    float acc_trans = 1.f;
    float L_ray     = 0.f;
    for (int i = 0; i < info.n_samples; ++i) {
        const uint32_t s_idx = d_final_sorted_pairs[info.sample_start_idx + i].original_idx;
        if (s_idx != 0xFFFFFFFF) {
            acc_trans *= (1.f - d_all_alphas[s_idx]);
            L_ray     += d_all_sample_dts[s_idx];
        }
    }
    const float O_r      = 1.f - acc_trans;
    const float gt_alpha = d_gt_colors[ray_idx].w;

    // Run 103: Depth-Invariant Opacity Blend — scale-invariant, depth-invariant.
    //
    // FOREGROUND (gt_alpha=1): blended distribution that always sums to L_ray.
    //   uniform_dist  = dt_i                         (sum = L_ray, depth-invariant bootstrap)
    //   focused_dist  = (w_i / (O_r+ε)) * L_ray     (sum = L_ray, surface-focused once opaque)
    //   blend_dist    = (1-O_r)*uniform_dist + O_r*focused_dist  (sum = L_ray always)
    //   mask_grad     = (1/L_ray)*rgb_grad_scale*(O_r-1)*blend_dist
    //
    //   Properties:
    //   (1) Scale-invariant: total gradient integral = rgb_grad_scale*(O_r-1) regardless of depth.
    //   (2) Bootstrap (O_r≈0): blend→uniform_dist → equal energy at all depths, no T_i bias.
    //   (3) Convergence (O_r→1): blend→focused_dist → concentrates gradient on surface, kills fog.
    //   (4) No dt^2 vanishing: w_i already contains dt_i; we do NOT multiply by dt_i again.
    //
    // BACKGROUND (gt_alpha=0): 1/L_ray uniform sweep.
    //   mask_grad = (1/L_ray)*rgb_grad_scale*O_r*dt_i  (pushes density down)
    const float lray_inv = 1.f / (L_ray + 1e-8f);
    const bool  is_bg    = (gt_alpha <= 0.5f);
    const float3 rgb_grad = dL_d_pixel;

    float dL_d_transmittance_i = 0.f;
    for (int i = info.n_samples - 1; i >= 0; --i) {
        const uint32_t s_idx = d_final_sorted_pairs[info.sample_start_idx + i].original_idx;
        if (s_idx == 0xFFFFFFFF) continue;

        const float wi   = d_all_weights[s_idx];
        const float ai   = d_all_alphas[s_idx];
        const float dt_i = d_all_sample_dts[s_idx];
        const float3 ci  = make_float3(
            __half2float(d_all_colors[s_idx * 3 + 0]),
            __half2float(d_all_colors[s_idx * 3 + 1]),
            __half2float(d_all_colors[s_idx * 3 + 2])
        );

        const float dL_wc = dot(rgb_grad, ci);
        const float dL_Ti = dL_d_transmittance_i * (1.f - ai) + dL_wc * ai;
        const float dL_ai = (dL_wc - dL_d_transmittance_i) * (wi / (ai + 1e-10f));

        // GBAA (Run 111): widen effective dt at occupancy-grid voxel boundaries.
        // 6 binary lookups detect boundary crossings in x/y/z. edge_softness ∈ [0,1]:
        // 0 for interior/empty samples, up to 1.0 at voxel faces/edges/corners.
        // anti_aliased_dt ∈ [dt_i, 2*dt_i], giving the optimizer a wider integration
        // window at detected edges to learn smooth density transitions.
        float anti_aliased_dt = dt_i;
        if (grid != nullptr) {
            const float3 wp = d_all_sample_positions[s_idx];
            const float3 np = make_float3(
                (wp.x - aabb_min.x) / aabb_size.x,
                (wp.y - aabb_min.y) / aabb_size.y,
                (wp.z - aabb_min.z) / aabb_size.z);
            const float E = 1.0f / 128.0f;  // one voxel in normalized [0,1] space
            float gx = (float)grid->is_occupied(make_float3(np.x+E, np.y,   np.z  ))
                     - (float)grid->is_occupied(make_float3(np.x-E, np.y,   np.z  ));
            float gy = (float)grid->is_occupied(make_float3(np.x,   np.y+E, np.z  ))
                     - (float)grid->is_occupied(make_float3(np.x,   np.y-E, np.z  ));
            float gz = (float)grid->is_occupied(make_float3(np.x,   np.y,   np.z+E))
                     - (float)grid->is_occupied(make_float3(np.x,   np.y,   np.z-E));
            // scale_factor * |grad_occ| / (2*E) simplifies: 2E cancels → sqrt(gx²+gy²+gz²)
            float edge_softness = fminf(sqrtf(gx*gx + gy*gy + gz*gz), 1.0f);
            anti_aliased_dt = dt_i * (1.0f + edge_softness);
        }
        const float dL_si = dL_ai * (1.f - ai) * anti_aliased_dt;

        // Depth-invariant opacity blend (fg only). Both distributions sum to L_ray.
        const float uniform_dist  = dt_i;
        const float focused_dist  = (wi / (O_r + 1e-8f)) * L_ray;     // w_i already has dt_i
        const float blend_dist    = (1.f - O_r) * uniform_dist + O_r * focused_dist;
        const float mask_grad = is_bg
            ? lray_inv * rgb_grad_scale * O_r         * dt_i           // bg: uniform sweep
            : lray_inv * rgb_grad_scale * (O_r - 1.f) * blend_dist;   // fg: opacity blend

        dL_d_density[s_idx]        += dL_si + mask_grad;
        dL_d_color[s_idx * 3 + 0]   = rgb_grad.x * wi;
        dL_d_color[s_idx * 3 + 1]   = rgb_grad.y * wi;
        dL_d_color[s_idx * 3 + 2]   = rgb_grad.z * wi;

        dL_d_transmittance_i = dL_Ti;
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


// Hash-only encoder for proposal network (density-only, no SH/direction needed).
__global__ void encode_hash_only_kernel(
    int n_samples,
    const DeviceHashTableAccessor* __restrict__ table_acc,
    const float3* __restrict__ d_positions,
    __half* d_hash_features_out   // [n_samples × N_LEVELS × F_val]
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_samples) return;

    float3 pos = d_positions[i];
    float3 ep;
    ep.x = (pos.x - aabb_min.x) / aabb_size.x;
    ep.y = (pos.y - aabb_min.y) / aabb_size.y;
    ep.z = (pos.z - aabb_min.z) / aabb_size.z;
    const float EPS = 1e-6f;
    ep.x = fminf(fmaxf(ep.x, 0.f), 1.f - EPS);
    ep.y = fminf(fmaxf(ep.y, 0.f), 1.f - EPS);
    ep.z = fminf(fmaxf(ep.z, 0.f), 1.f - EPS);

    table_acc->encode(ep, &d_hash_features_out[i * (N_LEVELS * F_val)]);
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
    bool deterministic,
    const ProposalNetwork*      proposal_net,
    DeviceHashTableAccessor*    proposal_acc,
    ProposalRendererWorkspace*  prop_ws,
    int                         n_proposal_samples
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

    // ================================================================
    // Run 76: Proposal forward pass (populates prop_ws for WDL backward)
    // Generates N_PROP_SAMPLES uniform samples per ray, runs proposal hash
    // + proposal MLP, computes proposal weights (CDF for future guided sampling).
    // Coarse sampling below remains uniform for this run.
    // ================================================================
    if (proposal_net != nullptr && proposal_acc != nullptr && prop_ws != nullptr) {
        const int n_prop = n_proposal_samples;

        // --- Reset proposal counters ---
        CHECK_CUDA_THROW(cudaMemsetAsync(prop_ws->d_prop_sample_counter,     0, sizeof(int),        stream));
        CHECK_CUDA_THROW(cudaMemsetAsync(prop_ws->d_prop_ray_sample_counter,  0, n_rays*sizeof(int), stream));

        // --- Uniform proposal sampling ---
        generate_samples_kernel_temp<<<grid_stride_config, threads, 0, stream>>>(
            n_rays, n_prop,
            d_near_bounds, d_far_bounds,
            ws.d_calculated_near_bounds, ws.d_calculated_far_bounds,
            grid,
            d_ray_origins, d_ray_directions,
            ws.d_rng_states,
            prop_ws->d_prop_ray_sample_counter,
            prop_ws->d_prop_temp_ts,
            prop_ws->d_prop_temp_ray_indices,
            deterministic
        );

        thrust::device_ptr<int> p_cnt(prop_ws->d_prop_ray_sample_counter);
        thrust::device_ptr<int> p_off(prop_ws->d_prop_compacted_offsets);
        thrust::exclusive_scan(thrust::cuda::par.on(stream), p_cnt, p_cnt + n_rays, p_off);

        get_total_sample_count_kernel<<<1, 1, 0, stream>>>(
            prop_ws->d_prop_compacted_offsets,
            prop_ws->d_prop_ray_sample_counter,
            prop_ws->d_prop_sample_counter,
            n_rays
        );

        compact_samples_kernel<<<grid_stride_config, threads, 0, stream>>>(
            n_rays, n_prop,
            prop_ws->d_prop_ray_sample_counter,
            prop_ws->d_prop_compacted_offsets,
            prop_ws->d_prop_temp_ts,
            prop_ws->d_prop_temp_ray_indices,
            d_ray_origins, d_ray_directions,
            prop_ws->d_prop_positions,
            prop_ws->d_prop_ts,
            prop_ws->d_prop_ray_indices,
            prop_ws->d_prop_ray_info
        );

        int n_prop_total = 0;
        CHECK_CUDA_THROW(cudaMemcpy(&n_prop_total, prop_ws->d_prop_sample_counter,
                                    sizeof(int), cudaMemcpyDeviceToHost));

        if (n_prop_total > 0) {
            dim3 g_pe((n_prop_total + threads - 1) / threads);

            // Hash encode with PROPOSAL hash (hash-only, density net)
            encode_hash_only_kernel<<<g_pe, threads, 0, stream>>>(
                n_prop_total,
                proposal_acc,
                prop_ws->d_prop_positions,
                prop_ws->d_prop_hash
            );
            CHECK_CUDA_THROW(cudaGetLastError());

            // Proposal MLP forward — saves hidden activations + FP32 densities
            proposal_net->forward_train(
                handle, stream,
                n_prop_total,
                prop_ws->d_prop_hash,
                prop_ws->d_prop_hidden,
                prop_ws->d_prop_densities
            );
            CHECK_CUDA_THROW(cudaGetLastError());

            // Compute proposal alpha weights: w_i = 1 - exp(-sigma_i * dt_i)
            // (Needed for building the proposal CDF used in future guided sampling.)
            // For Run 76 we just store the densities; CDF-based guidance is Run 77.
            // prop_ws.d_prop_weights is left at 0 since we don't use it for sampling yet.
        }
    }
    // ================================================================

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
            ws.d_all_sh_features,
            ws.d_all_sample_ts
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
            ws.d_all_sh_features,
            ws.d_all_sample_ts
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
    float rgb_grad_scale,
    RendererWorkspace& ws,
    int n_total_samples,
    const float4* d_ray_origins,
    const float4* d_ray_directions,
    const OccupancyGrid* grid,
    float dist_weight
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

    // --- 1. Compute initial gradients with margin-based deadzone (Run 88) ---
    dim3 grid_bwd_init((n_rays + threads - 1) / threads);
    compute_backward_initial_grads_kernel<<<grid_bwd_init, threads, 0, stream>>>(
        n_rays,
        dL_d_predicted_rgb,
        d_gt_colors,
        rgb_grad_scale,
        ws.d_ray_info,
        ws.d_final_sorted_TPairs,
        ws.d_all_sample_dts,
        ws.d_all_raw_colors,
        ws.d_all_weights,
        ws.d_all_alphas,
        ws.d_all_sample_positions,   // GBAA
        grid,                         // GBAA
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
        d_ray_origins,
        d_ray_directions
    );
    cudaDeviceSynchronize();

    // --- 1b. Distortion loss backward (Run 116) ---
    // dist_weight is provided by the three-phase state machine in main.cu:
    //   Phase 1 (0–10k): 0   Phase 2 (10k–plateau): 1e-4   Phase 3: 0
    if (dist_weight > 0.0f) {
        const int dist_threads = 256;
        const int dist_blocks  = (n_rays + dist_threads - 1) / dist_threads;
        CHECK_CUDA_THROW(cudaMemsetAsync(ws.d_distortion_loss, 0, sizeof(float), stream));
        distortion_loss_fwd_kernel_stable<<<dist_blocks, dist_threads, 0, stream>>>(
            n_rays,
            ws.d_ray_info,
            ws.d_final_sorted_TPairs,
            ws.d_all_sample_dts,
            ws.d_all_weights,
            ws.d_distortion_loss
        );
        distortion_loss_bwd_kernel_stable<<<dist_blocks, dist_threads, 0, stream>>>(
            n_rays,
            ws.d_ray_info,
            ws.d_final_sorted_TPairs,
            ws.d_all_sample_dts,
            ws.d_all_weights,
            ws.d_all_raw_densities,
            dist_weight,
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


////////////////////////////////////////////////////////////////////////////////
// Run 77: Direct Proposal Masking + WDL backward
////////////////////////////////////////////////////////////////////////////////

// Tier-1 fix: apply the same direct alpha supervision used on the main MLP
// directly to the proposal network.  Each ray accumulates prop_O_r from its
// coarse proposal densities (softplus), then injects:
//   dL/d_prop_density_i += mask_weight * (prop_O_r - gt_alpha) * dt_i
// This has no vanishing (1-O_r) term — constant-strength gradient at all
// density levels — so the proposal CDF immediately collapses onto the
// foreground silhouette without needing a large mask_weight on the main MLP.
__global__ void compute_proposal_alpha_supervision_kernel(
    int n_rays,
    const RayCompactInfo* __restrict__ d_coarse_ray_info,  // coarse sample ranges
    const float*  __restrict__ d_coarse_prop_densities,    // softplus prop density [n_coarse]
    const float*  __restrict__ d_all_sample_dts,           // dt per coarse sample [n_coarse]
    const float4* __restrict__ d_gt_colors,                // ground truth (w = gt_alpha)
    float         rgb_grad_scale,                          // pure derivative scale = 1/SUB_BATCH_SIZE
    float*        dL_d_prop_density                        // OUTPUT: accumulate mask grad
) {
    int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray_idx >= n_rays) return;

    const RayCompactInfo info = d_coarse_ray_info[ray_idx];
    if (info.n_samples == 0) return;

    const float gt_alpha = d_gt_colors[ray_idx].w;

    // Pre-pass: compute prop_O_r = 1 - T_final along this ray's coarse samples.
    // alpha_i = 1 - exp(-sigma_i * dt_i)
    float acc_trans = 1.f;
    for (int i = 0; i < info.n_samples; ++i) {
        int s = info.sample_start_idx + i;
        float alpha = 1.f - expf(-d_coarse_prop_densities[s] * d_all_sample_dts[s]);
        acc_trans *= (1.f - alpha);
    }
    const float prop_O_r = 1.f - acc_trans;

    // Direct alpha supervision — no (1-O_r) denominator.
    // Background (gt_alpha=0, prop_O_r>0): positive factor → pushes density DOWN.
    // Foreground (gt_alpha=1, prop_O_r<1): negative factor → pushes density UP.
    const float mask_factor = rgb_grad_scale * (prop_O_r - gt_alpha);

    // Distribute gradient to each coarse sample proportional to its dt.
    for (int i = 0; i < info.n_samples; ++i) {
        int s = info.sample_start_idx + i;
        atomicAdd(&dL_d_prop_density[s], mask_factor * d_all_sample_dts[s]);
    }
}

// Bounded WDL: train proposal to be an upper bound on main network density.
// L = max(0, sigma_main - sigma_proposal)^2
// dL/d_sigma_proposal = -2 * max(0, sigma_main - sigma_proposal) * wdl_scale
__global__ void compute_wdl_gradient_kernel(
    int n_samples,
    const __half* d_main_densities,     // main MLP exp(raw) densities at coarse positions
    const float*  d_prop_densities,     // proposal softplus densities at same positions
    float*        dL_d_prop_density,    // OUTPUT: WDL gradient w.r.t. proposal density
    float wdl_scale
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_samples) return;

    float sigma_main = __half2float(d_main_densities[i]);
    float sigma_prop = d_prop_densities[i];
    float diff = sigma_main - sigma_prop;
    dL_d_prop_density[i] = (diff > 0.f) ? -2.f * diff * wdl_scale : 0.f;
}

void Renderer::render_wdl_backward(
    cublasHandle_t handle,
    cudaStream_t stream,
    DeviceHashTableAccessor*   proposal_acc,
    ProposalNetwork*           proposal_net,
    const RendererWorkspace&   main_ws,
    ProposalRendererWorkspace& prop_ws,
    int n_rays,
    int n_coarse_samples,
    float wdl_grad_scale,
    const float4* d_gt_colors     // Run 78: pure derivative, wdl_grad_scale used directly
) {
    if (n_rays == 0 || proposal_net == nullptr || proposal_acc == nullptr) return;

    // 1. Determine how many coarse samples to process.
    // d_sample_counter holds TOTAL (coarse+fine) after render_forward.
    // Cap at max_coarse_samples so we only process the coarse portion.
    int n_total = 0;
    CHECK_CUDA_THROW(cudaMemcpy(&n_total, main_ws.d_sample_counter,
                                sizeof(int), cudaMemcpyDeviceToHost));
    int n_coarse_total = min(n_total, prop_ws.max_coarse_samples);
    if (n_coarse_total <= 0) return;

    const int threads = 256;

    // 2. Hash-encode coarse positions with PROPOSAL hash (hash-only, no SH)
    dim3 g_enc((n_coarse_total + threads - 1) / threads);
    encode_hash_only_kernel<<<g_enc, threads, 0, stream>>>(
        n_coarse_total,
        proposal_acc,
        main_ws.d_all_sample_positions,    // coarse positions
        prop_ws.d_coarse_prop_hash         // output: proposal hash features
    );
    CHECK_CUDA_THROW(cudaGetLastError());

    // 3. Proposal forward_train at coarse positions
    proposal_net->forward_train(
        handle, stream,
        n_coarse_total,
        prop_ws.d_coarse_prop_hash,
        prop_ws.d_coarse_prop_hidden,
        prop_ws.d_coarse_prop_densities
    );
    CHECK_CUDA_THROW(cudaGetLastError());

    // 3b. Run 77: Direct Proposal Alpha Supervision.
    // Injects mask_weight*(prop_O_r - gt_alpha) per ray into the proposal's
    // density gradients BEFORE the WDL kernel adds its own signal.
    // The kernel iterates over rays using d_coarse_ray_info (not n_coarse_total),
    // so it is immune to the coarse/fine count ambiguity in d_sample_counter.
    if (d_gt_colors != nullptr) {
        dim3 g_alpha((n_rays + threads - 1) / threads);
        compute_proposal_alpha_supervision_kernel<<<g_alpha, threads, 0, stream>>>(
            n_rays,
            main_ws.d_coarse_ray_info,
            prop_ws.d_coarse_prop_densities,
            main_ws.d_all_sample_dts,
            d_gt_colors,
            wdl_grad_scale,   // pure derivative — same normalization as RGB gradient
            prop_ws.dL_d_prop_density
        );
        CHECK_CUDA_THROW(cudaGetLastError());
    }

    // 4. Compute WDL gradient (accumulates on top of mask gradient)
    dim3 g_wdl((n_coarse_total + threads - 1) / threads);
    compute_wdl_gradient_kernel<<<g_wdl, threads, 0, stream>>>(
        n_coarse_total,
        main_ws.d_all_raw_densities,       // main sigma (exp(raw), already exponentiated)
        prop_ws.d_coarse_prop_densities,   // proposal sigma (softplus)
        prop_ws.dL_d_prop_density,
        wdl_grad_scale
    );
    CHECK_CUDA_THROW(cudaGetLastError());

    // 5. Proposal backward_wdl → gradients into proposal MLP params + hash features
    CHECK_CUDA_THROW(cudaMemsetAsync(prop_ws.dL_d_prop_hash, 0,
        (size_t)n_coarse_total * ProposalNetwork::D_in * sizeof(float), stream));

    proposal_net->backward_wdl(
        handle, stream,
        n_coarse_total,
        prop_ws.dL_d_prop_density,
        prop_ws.d_coarse_prop_hash,
        prop_ws.d_coarse_prop_hidden,
        prop_ws.d_coarse_prop_densities,
        prop_ws.dL_d_prop_hash
    );
    CHECK_CUDA_THROW(cudaGetLastError());

    // 6. Scatter hash gradients back into proposal hash table
    dim3 g_hash((n_coarse_total + threads - 1) / threads);
    accumulate_hash_gradients_kernel<<<g_hash, threads, 0, stream>>>(
        n_coarse_total,
        proposal_acc,
        main_ws.d_all_sample_positions,
        prop_ws.dL_d_prop_hash
    );
    CHECK_CUDA_THROW(cudaGetLastError());
}