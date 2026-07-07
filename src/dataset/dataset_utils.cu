
#include "../../include/dataset/dataset.cuh"
//#include <cublas_v2.h>
#include <curand_kernel.h>



__constant__ float3 aabb_min;
__constant__ float3 aabb_max;
__constant__ float3 aabb_size;
__constant__ float c_cone_pixel_spread;

void update_device_aabb(float3 min, float3 max) {
    float3 size = make_float3(max.x - min.x, max.y - min.y, max.z - min.z);
    
    // Copy to GPU Constant Memory
    cudaMemcpyToSymbol(aabb_min, &min, sizeof(float3));
    cudaMemcpyToSymbol(aabb_max, &max, sizeof(float3));
    cudaMemcpyToSymbol(aabb_size, &size, sizeof(float3));
    
    printf("--- AABB Updated on GPU ---\n");
    printf("Min: %.2f, %.2f, %.2f\n", min.x, min.y, min.z);
    printf("Max: %.2f, %.2f, %.2f\n", max.x, max.y, max.z);
}

void set_cone_pixel_spread(float val) {
    cudaMemcpyToSymbol(c_cone_pixel_spread, &val, sizeof(float));
    printf("--- Cone pixel spread set: %.6e (1/focal_length) ---\n", val);
}


__global__ void reset_bounds_kernel(
    int n_rays,
    float* d_near,
    float* d_far
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rays) return;

    // Set near > far. 
    // The renderer checks "if (near >= far) return;" so this culls the ray.
    d_near[idx] = 1.0f; 
    d_far[idx]  = -1.0f;
}


__global__ void calculate_ray_bounds_kernel(
    int n_rays,
    const float4* d_ray_origins,
    const float4* d_ray_directions,
    // FLATTENED ARGUMENTS
    float min_x, float min_y, float min_z,
    float max_x, float max_y, float max_z,
    float outer_bound_radius,
    float* d_near_bounds,
    float* d_far_bounds  
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rays) return;

    const float4 ro4 = d_ray_origins[idx];
    const float4 rd4 = d_ray_directions[idx];
    const float3 ro = make_float3(ro4.x, ro4.y, ro4.z);
    const float3 rd = make_float3(rd4.x, rd4.y, rd4.z);
    


    // --- SLAB METHOD LOGIC (Same as before) ---
    float3 inv_d = make_float3(1.0f / rd.x, 1.0f / rd.y, 1.0f / rd.z);
    
    float3 t0s = (aabb_min - ro) * inv_d;
    float3 t1s = (aabb_max - ro) * inv_d;

    float3 t_smaller = make_float3(fminf(t0s.x, t1s.x), fminf(t0s.y, t1s.y), fminf(t0s.z, t1s.z));
    float3 t_larger  = make_float3(fmaxf(t0s.x, t1s.x), fmaxf(t0s.y, t1s.y), fmaxf(t0s.z, t1s.z));

    float t_near = fmaxf(t_smaller.x, fmaxf(t_smaller.y, t_smaller.z));
    float t_far  = fminf(t_larger.x,  fminf(t_larger.y,  t_larger.z));

    if (t_far > t_near && t_far > 0.0f) {
        t_near = fmaxf(t_near, 0.0f);
        d_near_bounds[idx] = t_near;
        d_far_bounds[idx]  = t_far;

        // DEBUG: Print for the center pixel to prove we hit something
        //if (idx == n_rays / 2) {
        //     printf("[BOUNDS DEBUG] Center Ray Hit! t_near=%.4f, t_far=%.4f\n", t_near, t_far);
        //}
    } else {
        d_near_bounds[idx] = 1.0f;
        d_far_bounds[idx]  = -1.0f;

        // DEBUG: Print miss
        //if (idx == n_rays / 2) {
        //     printf("[BOUNDS DEBUG] Center Ray MISSED box.\n");
        //}
    }
};




__global__ void sanitize_bounds_kernel(
    int n_rays,
    float* d_near_bounds, 
    float* d_far_bounds,
    float min_near_distance,
    float max_far_distance 
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rays) return;
    
    float near = d_near_bounds[idx];
    float far = d_far_bounds[idx];
    
    // 1. Fix NaNs first (Keep this!)
    if (!isfinite(near) || !isfinite(far)) {
        near = min_near_distance; 
        far = max_far_distance; // Reset bad math to a safe default
    }

    // 2. Handle Missed Rays efficiently
    if (near >= far) {
        // Mark as invalid so the generation kernel skips it immediately
        d_near_bounds[idx] = 0.0f;
        d_far_bounds[idx] = 0.0f; 
    } else {
        // Write back sanitized values
        d_near_bounds[idx] = fmaxf(near, min_near_distance);
        d_far_bounds[idx] = fminf(far, max_far_distance);
    }
};



void calculate_ray_bounds(
    cublasHandle_t handle,
    int n_rays,
    const float4* d_ray_origins,
    const float4* d_ray_directions,
    const Vec3& aabb_min,
    const Vec3& aabb_max,
    float outer_bound_radius,
    float* d_near_bounds,
    float* d_far_bounds,
    cudaStream_t stream
) {


    // Use the template to launch with optimal occupancy
    launch_linear_kernel_auto(
        calculate_ray_bounds_kernel, // The kernel function pointer
        n_rays,                      // Total items (for grid calc)
        stream,                      // The stream
        // --- Kernel Arguments below ---
        n_rays,
        d_ray_origins,
        d_ray_directions,
        (float) aabb_min.x, (float) aabb_min.y, (float) aabb_min.z,
        (float) aabb_max.x, (float) aabb_max.y, (float) aabb_max.z,
        outer_bound_radius,
        d_near_bounds,
        d_far_bounds
    );
};





__global__ void generate_batch_from_camera_kernel(
    int cam_idx,
    int width,
    int height,
    const CameraParameters* __restrict__ d_camera_params,
    int batch_size,
    float4* __restrict__ out_batch_ray_origins,
    float4* __restrict__ out_batch_ray_directions,
    float4* __restrict__ out_batch_ray_colors,
    const float4* __restrict__ d_all_image_data,
    unsigned int seed
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch_size) return;
    curandState state;
    curand_init(seed + i, 0, 0, &state);
    int x = (int)(curand_uniform(&state) * width);
    int y = (int)(curand_uniform(&state) * height);
    if (x >= width)  x = width - 1;
    if (y >= height) y = height - 1;
    const CameraParameters& cam = d_camera_params[cam_idx];
    float4 origin, direction;
    cam.generate_ray(x, y, origin, direction);
    float3 d = make_float3(direction.x, direction.y, direction.z);
    float inv_norm = rsqrtf(d.x*d.x + d.y*d.y + d.z*d.z + 1e-10f);
    direction.x *= inv_norm; direction.y *= inv_norm; direction.z *= inv_norm;
    out_batch_ray_origins[i] = origin;
    out_batch_ray_directions[i] = direction;
    int pixel_offset = cam_idx * (width * height) + y * width + x;
    out_batch_ray_colors[i] = d_all_image_data[pixel_offset];
}


__global__ void generate_batch_on_the_fly_kernel(
    int n_images,
    int width,
    int height,
    const CameraParameters* __restrict__ d_camera_params,
    int batch_size,
    float4* __restrict__ out_batch_ray_origins,
    float4* __restrict__ out_batch_ray_directions,
    float4* __restrict__ out_batch_ray_colors,
    const float4* __restrict__ d_all_image_data,
    unsigned int seed
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch_size) return;

    curandState state;
    curand_init(seed + i, 0, 0, &state);

    int img_idx = (int) (curand_uniform(&state) * n_images);
    if (img_idx >= n_images) img_idx = n_images - 1;

    int x = (int) (curand_uniform(&state) * width);
    int y = (int) (curand_uniform(&state) * height);

    if (x >= width) x = width - 1;
    if (y >= height) y = height - 1;

    const CameraParameters& cam = d_camera_params[img_idx];
    float4 origin, direction;
    cam.generate_ray(x, y, origin, direction);

    // --- FIX: Force normalize the direction ---
    float3 d = make_float3(direction.x, direction.y, direction.z);
    float inv_norm = rsqrtf(d.x*d.x + d.y*d.y + d.z*d.z + 1e-10f);
    direction.x *= inv_norm;
    direction.y *= inv_norm;
    direction.z *= inv_norm;
    // ------------------------------------------

    out_batch_ray_origins[i] = origin;
    out_batch_ray_directions[i] = direction;

    int pixel_offset = img_idx * (width * height) + y * width + x;
    out_batch_ray_colors[i] = d_all_image_data[pixel_offset];
}





__global__ void debug_rays_kernel(CameraParameters* cameras, int num_rays, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_rays) return;
    
    CameraParameters* cam = &cameras[0];  // Test first camera
    
    // Generate ray for first few pixels
    int px = idx % width;
    int py = idx / width;
    
    float4 origin, direction;
    cam->generate_ray(px, py, origin, direction);
    
    printf("Ray %d (px=%d, py=%d):\n", idx, px, py);
    printf("  K matrix: fx=%.2f, fy=%.2f, cx=%.2f, cy=%.2f\n", 
           cam->K.m[0], cam->K.m[4], cam->K.m[2], cam->K.m[5]);
    printf("  Origin: (%.3f, %.3f, %.3f)\n", origin.x, origin.y, origin.z);
    printf("  Direction: (%.3f, %.3f, %.3f)\n", direction.x, direction.y, direction.z);
    
    // Check for NaN
    if (isnan(direction.x) || isnan(direction.y) || isnan(direction.z)) {
        printf("  ERROR: Direction has NaN!\n");
        printf("  c2w matrix first 4 values: %.3f, %.3f, %.3f, %.3f\n",
               cam->c2w.m[0], cam->c2w.m[1], cam->c2w.m[2], cam->c2w.m[3]);
    }
}