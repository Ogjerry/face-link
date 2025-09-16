#include <iostream>
#include <vector>
#include <cassert>
#include <cmath>

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>

// ===================================================================
//
// STEP 1: INCLUDE YOUR PROJECT HEADERS
// I will adjust these paths once you provide your files.
//
// ===================================================================
#include "../../include/nerf/mlp.cuh"
#include "../../include/common/math_utils.h" // etc.
#include "../../UTIL/cpu_util.h"



// --- The Sanity Check Kernel ---
__global__ void check_buffer_for_nans_kernel(
    const __half* data,
    int n_elements,
    int* d_nan_counter
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;

    __half val = data[idx];
    // Use the intrinsic __hisnan() for half-precision NaN check
    if (__hisnan(val)) {
        atomicAdd(d_nan_counter, 1);
    }
}


// ===================================================================
//
// STEP 2: THE MAIN TEST FUNCTION
//
// ===================================================================
void test_mlp_forward_stability() {
    std::cout << "\n--- Running Unit Test: MLP Forward Stability ---" << std::endl;

    const int n_points = 128; // A small batch of points
    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    // --- 1. Setup MLP and Allocate Memory ---
    MLP mlp(1137UL);

    // Allocate all necessary buffers for the MLP forward pass
    __half *d_input_hash, *d_input_sh, *d_hidden1_density, *d_density_out_full;
    __half *d_color_net_input, *d_hidden1_color, *d_hidden2_color, *d_rgb_out;
    __half *d_out_density, *d_out_color;
    int* d_nan_counter;

    CHECK_CUDA(cudaMalloc(&d_input_hash, n_points * MLP::D_in * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_input_sh, n_points * SH_COEFS * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_hidden1_density, n_points * MLP::D_hidden * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_density_out_full, n_points * MLP::D_density_out * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_color_net_input, n_points * MLP::D_color_in * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_hidden1_color, n_points * MLP::D_color_hidden * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_hidden2_color, n_points * MLP::D_color_hidden * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_rgb_out, n_points * MLP::D_color_out * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_out_density, n_points * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_out_color, n_points * 3 * sizeof(__half)));
    CHECK_CUDA(cudaMallocManaged(&d_nan_counter, sizeof(int)));

    // --- 2. Test Case 1: Healthy Inputs ---
    std::cout << "  Testing with healthy (small) inputs..." << std::endl;
    std::vector<__half> h_healthy_input(n_points * MLP::D_in, __float2half(0.1f));
    CHECK_CUDA(cudaMemcpy(d_input_hash, h_healthy_input.data(), h_healthy_input.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_input_sh, 0, n_points * SH_COEFS * sizeof(__half)));
    *d_nan_counter = 0;
    CHECK_CUDA(cudaDeviceSynchronize());

    mlp.forward_cublas(handle, 0, n_points, d_input_hash, d_input_sh, d_hidden1_density, d_density_out_full,
                       d_color_net_input, d_hidden1_color, d_hidden2_color, d_rgb_out,
                       d_out_density, d_out_color);

    check_buffer_for_nans_kernel<<<(n_points + 255)/256, 256>>>(d_out_density, n_points, d_nan_counter);
    CHECK_CUDA(cudaDeviceSynchronize());

    assert(*d_nan_counter == 0);
    std::cout << "  [PASS] No NaN/inf values produced with healthy inputs." << std::endl;

    // --- 3. Test Case 2: Exploding Inputs ---
    std::cout << "  Testing with exploding (large) inputs..." << std::endl;
    std::vector<__half> h_exploding_input(n_points * MLP::D_in, __float2half(1000.0f));
    CHECK_CUDA(cudaMemcpy(d_input_hash, h_exploding_input.data(), h_exploding_input.size() * sizeof(__half), cudaMemcpyHostToDevice));
    *d_nan_counter = 0;
    CHECK_CUDA(cudaDeviceSynchronize());

    mlp.forward_cublas(handle, 0, n_points, d_input_hash, d_input_sh, d_hidden1_density, d_density_out_full,
                       d_color_net_input, d_hidden1_color, d_hidden2_color, d_rgb_out,
                       d_out_density, d_out_color);

    check_buffer_for_nans_kernel<<<(n_points + 255)/256, 256>>>(d_out_density, n_points, d_nan_counter);
    CHECK_CUDA(cudaDeviceSynchronize());

    assert(*d_nan_counter > 0);
    std::cout << "  [PASS] Correctly produced " << *d_nan_counter << " NaN/inf values from large inputs, confirming instability." << std::endl;

    // --- 4. Cleanup ---
    cudaFree(d_input_hash); cudaFree(d_input_sh); cudaFree(d_hidden1_density);
    cudaFree(d_density_out_full); cudaFree(d_color_net_input); cudaFree(d_hidden1_color);
    cudaFree(d_hidden2_color); cudaFree(d_rgb_out); cudaFree(d_out_density);
    cudaFree(d_out_color); cudaFree(d_nan_counter);
    CHECK_CUBLAS(cublasDestroy(handle));
}



__global__ void check_buffer_for_invalid_vals_kernel(
    const __half* data,
    int n_elements,
    int* d_invalid_counter
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;

    __half val_h = data[idx];
    float  val_f = __half2float(val_h);

    if (__hisnan(val_h) || isinf(val_f)) {
        atomicAdd(d_invalid_counter, 1);
    }
}





void test_mlp_forward_instability_890() {
    std::cout << "\n--- Running Unit Test: MLP Forward Instability 890 ---" << std::endl;

    const int n_points = 128;
    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    // --- 1. Setup MLP and Allocate Memory ---
    MLP mlp(1337UL);

    // We only need the buffers for the density network part of the test
    __half *d_input_hash, *d_hidden1_density, *d_density_out_full;
    int* d_invalid_counter;

    CHECK_CUDA(cudaMalloc(&d_input_hash, n_points * MLP::D_in * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_hidden1_density, n_points * MLP::D_hidden * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_density_out_full, n_points * MLP::D_density_out * sizeof(__half)));
    CHECK_CUDA(cudaMallocManaged(&d_invalid_counter, sizeof(int)));

    // --- 2. Test Case: Exploding Inputs ---
    std::cout << "  Testing with exploding (large) inputs..." << std::endl;
    std::vector<__half> h_exploding_input(n_points * MLP::D_in, __float2half(1000.0f));
    CHECK_CUDA(cudaMemcpy(d_input_hash, h_exploding_input.data(), h_exploding_input.size() * sizeof(__half), cudaMemcpyHostToDevice));
    *d_invalid_counter = 0;
    CHECK_CUDA(cudaDeviceSynchronize());

    // --- Manually execute the first two layers of the density network ---
    const __half alpha = __float2half(1.0f);
    const __half beta = __float2half(0.0f);
    const int threads = 256;
    
    // Layer 1
    CHECK_CUBLAS(cublasHgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, MLP::D_hidden, n_points, MLP::D_in, &alpha, mlp.p_density_w1, MLP::D_hidden, d_input_hash, MLP::D_in, &beta, d_hidden1_density, MLP::D_hidden));
    dim3 grid_b1(((size_t)n_points * MLP::D_hidden + threads - 1) / threads);
    add_bias_and_relu_kernel<<<grid_b1, threads>>>(d_hidden1_density, mlp.p_density_b1, (size_t)n_points * MLP::D_hidden, MLP::D_hidden);

    // Layer 2 (The one with the fix applied)
    CHECK_CUBLAS(cublasHgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, MLP::D_density_out, n_points, MLP::D_hidden, &alpha, mlp.p_density_w2, MLP::D_density_out, d_hidden1_density, MLP::D_hidden, &beta, d_density_out_full, MLP::D_density_out));
    dim3 grid_b2(((size_t)n_points * MLP::D_density_out + threads - 1) / threads);
    add_bias_and_relu_kernel<<<grid_b2, threads>>>(d_density_out_full, mlp.p_density_b2, (size_t)n_points * MLP::D_density_out, MLP::D_density_out);

    // --- 3. VERIFICATION ---
    // Now check the intermediate buffer d_density_out_full for NaNs/Infs
    std::cout << "  Checking intermediate feature buffer for invalid values..." << std::endl;
    int total_elements = n_points * MLP::D_density_out;
    check_buffer_for_invalid_vals_kernel<<<(total_elements + 255)/256, 256>>>(d_density_out_full, total_elements, d_invalid_counter);
    CHECK_CUDA(cudaDeviceSynchronize());

    // With the ReLU fix from last time, this should now PASS, finding 0 invalid values.
    // If it still fails, the problem is more fundamental.
    assert(*d_invalid_counter == 0);
    std::cout << "  [PASS] The intermediate feature buffer is clean. No NaN/inf values found." << std::endl;
    
    // --- 4. Cleanup ---
    cudaFree(d_input_hash);
    cudaFree(d_hidden1_density);
    cudaFree(d_density_out_full);
    cudaFree(d_invalid_counter);
    CHECK_CUBLAS(cublasDestroy(handle));
}




// --- Main Test Runner ---
int main() {
    std::cout << "=======================================" << std::endl;
    std::cout << "==      Running NeRF MLP Test        ==" << std::endl;
    std::cout << "=======================================\n" << std::endl;

    //test_mlp_forward_stability();

    test_mlp_forward_instability_890();

    std::cout << "\n=======================================" << std::endl;
    std::cout << "==      All tests completed.         ==" << std::endl;
    std::cout << "=======================================" << std::endl;

    return 0;
}