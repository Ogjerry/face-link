#include <iostream>
#include <vector>
#include <numeric>
#include <algorithm>
#include <cassert>

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/device_ptr.h>
#include <thrust/scan.h>
#include <curand_kernel.h>
#include <vector_types.h>



// ===================================================================================
//
// STEP 1: INCLUDE YOUR ACTUAL PROJECT HEADERS
// Adjust these paths to match your project structure.
//
// ===================================================================================

#include "../../include/common/math_utils.h"
#include "../../include/nerf/renderer.cuh"
#include "../../include/nerf/hashing.cuh"
#include "../../include/nerf/mlp.cuh"
#include "../../include/nerf/renderer_workspace.cuh"



// ... any other headers required by the functions we are testing.


// ===================================================================================
//
// STEP 2: THE TEST FUNCTION (Corrected)
//
// ===================================================================================

void test_hierarchical_sampling_pipeline() {
    std::cout << "--- Running Integration Test: Hierarchical Sampling, Sorting & Composition ---" << std::endl;
    
    // --- 1. Setup ---
    const int n_rays = 1;
    const int n_coarse = 4;
    const int n_fine = 4;
    const int total_samples = n_coarse + n_fine;
    const float far_bound_val = 5.0f;

    RendererWorkspace ws;
    ws.allocate(n_rays, n_coarse, n_fine, nullptr);
    CHECK_CUDA_THROW(cudaDeviceSynchronize());

    // Mock CPU data
    RayCompactInfo h_coarse_info = {0, n_coarse};
    RayCompactInfo h_fine_info = {n_coarse, n_fine};
    std::vector<float> h_all_ts(total_samples);
    h_all_ts[0] = 0.8f; h_all_ts[1] = 0.2f; h_all_ts[2] = 1.5f; h_all_ts[3] = 1.1f;
    h_all_ts[4] = 0.6f; h_all_ts[5] = 1.9f; h_all_ts[6] = 0.3f; h_all_ts[7] = 1.3f;

    std::vector<__half> h_densities(total_samples);
    std::vector<__half> h_colors(total_samples * 3);
    for(int i = 0; i < total_samples; ++i) {
        h_densities[i] = __float2half(1.0f);
        h_colors[i*3 + 0] = __float2half(1.0f); // R
        h_colors[i*3 + 1] = __float2half(0.5f); // G
        h_colors[i*3 + 2] = __float2half(0.0f); // B
    }
    
    CHECK_CUDA(cudaMemcpy(ws.d_coarse_ray_info, &h_coarse_info, sizeof(RayCompactInfo), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(ws.d_fine_ray_info, &h_fine_info, sizeof(RayCompactInfo), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(ws.d_all_sample_ts, h_all_ts.data(), total_samples * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(ws.d_all_raw_densities, h_densities.data(), total_samples * sizeof(__half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(ws.d_all_raw_colors, h_colors.data(), total_samples * 3 * sizeof(__half), cudaMemcpyHostToDevice));

    // --- 2. Execute the Sorting Stage ---
    calculate_total_samples_per_ray_kernel<<<(n_rays + 255) / 256, 256>>>(n_rays, ws.d_coarse_ray_info, ws.d_fine_ray_info, ws.d_total_samples_per_ray);
    thrust::exclusive_scan(thrust::cuda::par, thrust::device_pointer_cast(ws.d_total_samples_per_ray), thrust::device_pointer_cast(ws.d_total_samples_per_ray) + n_rays, thrust::device_pointer_cast(ws.d_final_ray_offsets));

    // FIX #1: The function call signature now matches your kernel definition
    const int samples_per_ray = n_coarse + n_fine;
    const int SORT_BLOCK_SIZE = 8;
    sort_ray_samples_kernel<SORT_BLOCK_SIZE><<<n_rays, SORT_BLOCK_SIZE>>>(
        n_rays,
        ws.d_coarse_ray_info,
        ws.d_fine_ray_info,
        ws.d_all_sample_ts, // Pointer to coarse T's
        ws.d_final_ray_offsets,
        ws.d_final_sorted_TPairs,
        ws.d_ray_info
    );

    // --- 3. Verify the Sort ---
    std::vector<TIndexPair> h_final_sorted_pairs(total_samples);
    CHECK_CUDA(cudaMemcpy(
        h_final_sorted_pairs.data(), 
        ws.d_final_sorted_TPairs, 
        total_samples * sizeof(TIndexPair), 
        cudaMemcpyDeviceToHost)
    );
    std::vector<float> h_expected_sorted = {0.2f, 0.3f, 0.6f, 0.8f, 1.1f, 1.3f, 1.5f, 1.9f};

    bool sort_passed = true;
    for(int i = 0; i < total_samples; ++i) {
        if (fabsf(h_final_sorted_pairs[i].t - h_expected_sorted[i]) > 1e-6) {
            sort_passed = false;
            printf("  [FAIL] Sort mismatch at index %d: Expected %.4f, Got %.4f\n", i, h_expected_sorted[i], h_final_sorted_pairs[i].t);
            break;
        }
    }
    assert(sort_passed);
    std::cout << "  [PASS] Samples were correctly merged and sorted." << std::endl;

    // --- 4. Execute the Composition Stage ---
    float *d_far_bounds;
    float4* d_pixels;
    CHECK_CUDA(cudaMallocManaged(&d_far_bounds, sizeof(float)));
    CHECK_CUDA(cudaMallocManaged(&d_pixels, sizeof(float4)));
    CHECK_CUDA(cudaMemcpy(d_far_bounds, &far_bound_val, sizeof(float), cudaMemcpyHostToDevice));

    // FIX #2: Added the missing final argument (nullptr is fine for this test)
    composite_final_rays_kernel<<<1, 1>>>(
        n_rays, d_far_bounds, ws.d_ray_info, ws.d_final_sorted_TPairs,
        ws.d_all_raw_densities, ws.d_all_raw_colors, d_pixels,
        nullptr, nullptr, nullptr, nullptr
    );
    CHECK_CUDA(cudaDeviceSynchronize());

    // --- 5. Verify the Composition ---
    float3 acc_color_cpu = {0,0,0};
    float acc_trans_cpu = 1.0f;
    for(int i = 0; i < total_samples; ++i) {
        float t_curr = h_expected_sorted[i];
        float t_next = (i + 1 < total_samples) ? h_expected_sorted[i+1] : far_bound_val;
        float dt = t_next - t_curr;
        float alpha = 1.0f - expf(-1.0f * dt);
        float weight = acc_trans_cpu * alpha;
        
        // FIX #3: Replaced float3 operators with component-wise CPU math
        acc_color_cpu.x += weight * 1.0f; // R
        acc_color_cpu.y += weight * 0.5f; // G
        acc_color_cpu.z += weight * 0.0f; // B
        
        acc_trans_cpu *= (1.0f - alpha);
    }
    // FIX #3 (continued)
    float3 final_color_cpu;
    final_color_cpu.x = acc_color_cpu.x + acc_trans_cpu * 1.0f;
    final_color_cpu.y = acc_color_cpu.y + acc_trans_cpu * 1.0f;
    final_color_cpu.z = acc_color_cpu.z + acc_trans_cpu * 1.0f;
    
    float4 h_pixel_result;
    CHECK_CUDA(cudaMemcpy(&h_pixel_result, d_pixels, sizeof(float4), cudaMemcpyDeviceToHost));
    
    assert(fabsf(h_pixel_result.x - final_color_cpu.x) < 1e-5);
    std::cout << "  [PASS] Volumetric composition math is correct." << std::endl;
    
    // --- Cleanup ---
    // FIX #4: Removed the call to the non-existent 'cleanup' method
    cudaFree(d_far_bounds);
    cudaFree(d_pixels);
}




void test_backward_initial_grads() {
    std::cout << "\n--- Running Unit Test: Backward Initial Gradients ---" << std::endl;

    // --- 1. SETUP (CPU) ---
    const int n_rays = 1;
    const int n_samples = 4;
    const float far_bound = 5.0f;

    // Mock data representing the output of the forward pass
    // NOTE: The original indices (3, 1, 0, 2) are intentionally scrambled
    std::vector<TIndexPair> h_sorted_pairs = {
        {0.2f, 3}, {0.5f, 1}, {0.8f, 0}, {1.2f, 2}
    };
    std::vector<float> h_densities(n_samples); // unsorted
    std::vector<float3> h_colors(n_samples);  // unsorted

    h_densities[0] = 1.0f; h_colors[0] = {1.0f, 0.0f, 0.0f}; // Red
    h_densities[1] = 2.0f; h_colors[1] = {0.0f, 1.0f, 0.0f}; // Green
    h_densities[2] = 0.5f; h_colors[2] = {0.0f, 0.0f, 1.0f}; // Blue
    h_densities[3] = 3.0f; h_colors[3] = {1.0f, 1.0f, 0.0f}; // Yellow

    // To get realistic inputs, we MUST calculate weights, alphas, and dts
    // using the same logic as the forward composition kernel.
    std::vector<float> h_weights(n_samples, 0.f);
    std::vector<float> h_alphas(n_samples, 0.f);
    std::vector<float> h_dts(n_samples, 0.f);
    
    float acc_trans = 1.0f;
    for (int i = 0; i < n_samples; ++i) {
        float t_curr = h_sorted_pairs[i].t;
        uint32_t s_idx = h_sorted_pairs[i].original_idx;
        
        float t_next = (i + 1 < n_samples) ? h_sorted_pairs[i+1].t : far_bound;
        float dt = t_next - t_curr;
        float density = h_densities[s_idx];
        float alpha = 1.0f - expf(-density * dt);
        float weight = acc_trans * alpha;

        h_dts[s_idx] = dt;
        h_alphas[s_idx] = alpha;
        h_weights[s_idx] = weight;
        
        acc_trans *= (1.0f - alpha);
    }
    
    // Initial gradient from the loss function
    float3 h_dL_d_pixel = {0.1f, -0.2f, 0.05f};
    RayCompactInfo h_ray_info = {0, n_samples};
    
    // --- 2. MEMORY TRANSFER (Host to Device) ---
    // Allocate device memory for all inputs and outputs
    RayCompactInfo* d_ray_info; cudaMalloc(&d_ray_info, sizeof(RayCompactInfo));
    TIndexPair* d_sorted_pairs; cudaMalloc(&d_sorted_pairs, n_samples * sizeof(TIndexPair));
    float* d_dts; cudaMalloc(&d_dts, n_samples * sizeof(float));
    float* d_weights; cudaMalloc(&d_weights, n_samples * sizeof(float));
    float* d_alphas; cudaMalloc(&d_alphas, n_samples * sizeof(float));
    __half* d_colors; cudaMalloc(&d_colors, n_samples * 3 * sizeof(__half));
    float3* d_dL_d_pixel; cudaMalloc(&d_dL_d_pixel, sizeof(float3));
    float* d_dL_d_density; cudaMalloc(&d_dL_d_density, n_samples * sizeof(float));
    float* d_dL_d_color; cudaMalloc(&d_dL_d_color, n_samples * 3 * sizeof(float));
    
    // Copy input data to device
    std::vector<__half> h_colors_half(n_samples * 3);
    for(int i=0; i<n_samples; ++i) {
        h_colors_half[i*3+0] = __float2half(h_colors[i].x);
        h_colors_half[i*3+1] = __float2half(h_colors[i].y);
        h_colors_half[i*3+2] = __float2half(h_colors[i].z);
    }

    cudaMemcpy(d_ray_info, &h_ray_info, sizeof(RayCompactInfo), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sorted_pairs, h_sorted_pairs.data(), n_samples * sizeof(TIndexPair), cudaMemcpyHostToDevice);
    cudaMemcpy(d_dts, h_dts.data(), n_samples * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_weights, h_weights.data(), n_samples * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_alphas, h_alphas.data(), n_samples * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_colors, h_colors_half.data(), n_samples * 3 * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_dL_d_pixel, &h_dL_d_pixel, sizeof(float3), cudaMemcpyHostToDevice);

    // --- 3. KERNEL EXECUTION ---
    compute_backward_initial_grads_kernel<<<1, 1>>>(
        n_rays, d_dL_d_pixel, d_ray_info, d_sorted_pairs, d_dts,
        d_colors, d_weights, d_alphas,
        d_dL_d_density, d_dL_d_color
    );
    cudaDeviceSynchronize();

    // --- 4. VERIFICATION ---
    // Copy results back to host
    std::vector<float> h_gpu_dL_d_density(n_samples);
    std::vector<float> h_gpu_dL_d_color(n_samples * 3);
    cudaMemcpy(h_gpu_dL_d_density.data(), d_dL_d_density, n_samples * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_gpu_dL_d_color.data(), d_dL_d_color, n_samples * 3 * sizeof(float), cudaMemcpyDeviceToHost);

    // Calculate expected results on CPU
    std::vector<float> h_cpu_dL_d_density(n_samples, 0.f);
    std::vector<float3> h_cpu_dL_d_color(n_samples, {0.f, 0.f, 0.f});
    float dL_d_transmittance_i = 0.f;

    for (int i = n_samples - 1; i >= 0; --i) {
        uint32_t s_idx = h_sorted_pairs[i].original_idx;
        
        const float weight_i = h_weights[s_idx];
        const float alpha_i = h_alphas[s_idx];
        const float3 color_i = h_colors[s_idx];
        const float dt_i = h_dts[s_idx];
        
        const float dL_d_weight_times_color = dot(h_dL_d_pixel, color_i);
        const float dL_d_transmittance_i_minus_1 = dL_d_transmittance_i * (1.f - alpha_i) - dL_d_weight_times_color * alpha_i;
        const float dL_d_alpha_i = (dL_d_weight_times_color - dL_d_transmittance_i) * (weight_i / (alpha_i + 1e-10f));
        const float dL_d_sigma_i = dL_d_alpha_i * (1.f - alpha_i) * dt_i;
        const float3 dL_d_c_i = h_dL_d_pixel * weight_i;
        
        h_cpu_dL_d_density[s_idx] = dL_d_sigma_i;
        h_cpu_dL_d_color[s_idx] = dL_d_c_i;
        
        dL_d_transmittance_i = dL_d_transmittance_i_minus_1;
    }

    // Compare results
    bool passed = true;
    for(int i = 0; i < n_samples; ++i) {
        if (fabsf(h_gpu_dL_d_density[i] - h_cpu_dL_d_density[i]) > 1e-5) {
            printf("  [FAIL] Density grad mismatch at index %d: GPU=%.6f, CPU=%.6f\n", i, h_gpu_dL_d_density[i], h_cpu_dL_d_density[i]);
            passed = false;
        }
        if (fabsf(h_gpu_dL_d_color[i*3+0] - h_cpu_dL_d_color[i].x) > 1e-5 ||
            fabsf(h_gpu_dL_d_color[i*3+1] - h_cpu_dL_d_color[i].y) > 1e-5 ||
            fabsf(h_gpu_dL_d_color[i*3+2] - h_cpu_dL_d_color[i].z) > 1e-5) {
            printf("  [FAIL] Color grad mismatch at index %d\n", i);
            passed = false;
        }
    }
    
    if(passed) {
        std::cout << "  [PASS] Backward initial grads kernel is numerically correct." << std::endl;
    }
    assert(passed);

    // --- Cleanup ---
    cudaFree(d_ray_info); cudaFree(d_sorted_pairs); cudaFree(d_dts);
    cudaFree(d_weights); cudaFree(d_alphas); cudaFree(d_colors);
    cudaFree(d_dL_d_pixel); cudaFree(d_dL_d_density); cudaFree(d_dL_d_color);
}


void test_forward_composition_instability() {
    std::cout << "\n--- Running Negative Test: Forward Composition Instability ---" << std::endl;

    // --- 1. SETUP ---
    // Create a scenario with one sample that has a large negative density.
    const int n_rays = 1;
    const int n_samples = 1;
    const float far_bound = 5.0f;

    // This TIndexPair just points to our single sample at index 0.
    TIndexPair h_sorted_pair = {1.0f, 0}; // t=1.0, original_idx=0

    // The key to this test: a large NEGATIVE density.
    __half h_density = __float2half(-1000.0f);
    
    // Other inputs can be simple dummy values.
    __half h_color[3] = {__float2half(1.f), __float2half(1.f), __float2half(1.f)};
    RayCompactInfo h_ray_info = {0, n_samples};
    float4 h_pixel_result = {0,0,0,0};

    // --- 2. MEMORY TRANSFER ---
    TIndexPair* d_sorted_pairs;     cudaMalloc(&d_sorted_pairs, sizeof(TIndexPair));
    __half* d_densities;            cudaMalloc(&d_densities, sizeof(__half));
    __half* d_colors;               cudaMalloc(&d_colors, 3 * sizeof(__half));
    RayCompactInfo* d_ray_info;     cudaMalloc(&d_ray_info, sizeof(RayCompactInfo));
    float* d_far_bounds;            cudaMalloc(&d_far_bounds, sizeof(float));
    float4* d_pixels;               cudaMalloc(&d_pixels, sizeof(float4));
    float* d_dts;                   cudaMalloc(&d_dts, sizeof(float));
    float* d_weights;               cudaMalloc(&d_weights, sizeof(float));
    float* d_alphas;                cudaMalloc(&d_alphas, sizeof(float));

    cudaMemcpy(d_sorted_pairs, &h_sorted_pair, sizeof(TIndexPair), cudaMemcpyHostToDevice);
    cudaMemcpy(d_densities, &h_density, sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_colors, &h_color, 3 * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ray_info, &h_ray_info, sizeof(RayCompactInfo), cudaMemcpyHostToDevice);
    cudaMemcpy(d_far_bounds, &far_bound, sizeof(float), cudaMemcpyHostToDevice);

    // --- 3. KERNEL EXECUTION ---
    // Call the forward composition kernel that we suspect is unstable.
    composite_final_rays_kernel<<<1, 1>>>(
        n_rays, d_far_bounds, d_ray_info, d_sorted_pairs,
        d_densities, d_colors, d_pixels,
        d_dts, d_weights, d_alphas, nullptr
    );
    cudaDeviceSynchronize();

    // --- 4. VERIFICATION ---
    // Check if the output alpha value is negative infinity.
    float h_alpha_result;
    cudaMemcpy(&h_alpha_result, d_alphas, sizeof(float), cudaMemcpyDeviceToHost);

    bool passed = std::isinf(h_alpha_result) && (h_alpha_result < 0);

    if (passed) {
        std::cout << "  [PASS] Kernel correctly produced negative infinity from negative density." << std::endl;
    } else {
        printf("  [FAIL] Expected negative infinity, but got %.6f\n", h_alpha_result);
    }
    assert(passed);

    // --- 5. CLEANUP ---
    cudaFree(d_sorted_pairs); cudaFree(d_densities); cudaFree(d_colors);
    cudaFree(d_ray_info); cudaFree(d_far_bounds); cudaFree(d_pixels);
    cudaFree(d_dts); cudaFree(d_weights); cudaFree(d_alphas);
}






// --- Main Test Runner ---
int main() {
    std::cout << "============================================" << std::endl;
    std::cout << "== Running NeRF Renderer Integration Test ==" << std::endl;
    std::cout << "============================================\n" << std::endl;

    test_hierarchical_sampling_pipeline();

    test_backward_initial_grads();

    test_forward_composition_instability();
    std::cout << "\n=======================================" << std::endl;
    std::cout << "==      All tests completed.         ==" << std::endl;
    std::cout << "=======================================" << std::endl;

    return 0;
}
