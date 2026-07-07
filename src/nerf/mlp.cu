
#include <curand_kernel.h>
#include <random>
#include <iostream>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cub/cub.cuh>
#include <cutlass/cutlass.h>

#include "../../include/nerf/mlp.cuh"
#include "../../include/nerf/cutlass_gemm.cuh"
#include "../../include/nerf/hashing.cuh"
#include "../../include/nerf/renderer.cuh"
#include "../../include/nerf/renderer_workspace.cuh"



// Wrapper for the MLP module to update the unified bounds.
// With rdc=true, this updates the exact same symbols as occupancy_grid's setter.
void mlp_set_bounds(float3 min, float3 max) {
    update_constants_locally(min, max);
}

// ---------------------------
// ------- CUBLAS HLPER ------
// ---------------------------

__global__ void init_master_params_kernel(
    const __half* __restrict__ params_fp16,
    float* __restrict__ params_fp32,
    int n_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        params_fp32[idx] = __half2float(params_fp16[idx]);
    }
}

__global__ void add_bias_and_relu_kernel(
    __half* matrix, 
    const __half* bias, 
    int total_elements,
    int n_cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) { // Check against total elements
        int col_idx = idx % n_cols;
        matrix[idx] = hrelu(__hadd(matrix[idx], bias[col_idx]));
    }
};

__global__ void add_bias_kernel(
    __half* matrix, 
    const __half* bias, 
    int total_elements,
    int n_cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        int col_idx = idx % n_cols; 
        matrix[idx] = __hadd(matrix[idx], bias[col_idx]);
    }
};
// ---------------------------
// ------- CUBLAS HLPER ------
// ---------------------------








// Kernel to zero out a float buffer. This is a generic utility.
__global__ void zero_float_buffer_kernel(float* buffer, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        buffer[i] = 0.0f;
    }
}






__global__ void init_mlp_weights_kernel(
    __half* weights_ptr,       // Direct pointer to the weights to initialize
    int fan_in,                // The input dimension for the Kaiming init formula
    size_t n_elements,         // Total number of weights in this layer
    unsigned long long seed
) {
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n_elements) return;

    // Initialize the random number generator state for this thread
    curandState_t state;
    curand_init(seed, idx, 0, &state);

    // Kaiming initialization
    const float std_dev = sqrtf(2.0f / (float)fan_in);// * 1.5f;  // Scale up by 1.5x for softplus activation
    float random_val = curand_normal(&state) * std_dev;

    weights_ptr[idx] = __float2half(random_val);
};








__global__ void init_mlp_weights_with_bias_kernel(
    __half* weights_ptr,
    int fan_in,
    size_t n_elements,
    unsigned long long seed,
    float scale_factor,
    float bias_term  // Add small bias to weights
) {
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n_elements) return;

    curandState_t state;
    curand_init(seed, idx, 0, &state);

    const float std_dev = sqrtf(2.0f / (float)fan_in) * scale_factor;
    float random_val = curand_normal(&state) * std_dev + bias_term;

    weights_ptr[idx] = __float2half(random_val);
}



__global__ void init_mlp_biases_kernel(
    __half* biases,
    size_t n_elements,
    float val
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        biases[idx] = __float2half(val);
    }
}



/////////////////////////////////////////////////////////////
///////////////// ---------- MLP ---------- /////////////////
/////////////////////////////////////////////////////////////





__global__ void set_bias_kernel(__half* bias_ptr, float bias_value, int n_elements) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_elements) {
        bias_ptr[i] = __float2half(bias_value);
    }
}

__global__ void scale_weights_kernel(__half* weights, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float val = __half2float(weights[i]);
        weights[i] = __float2half(val * scale);
    }
}

MLP::MLP(unsigned long long seed) {
    printf("Constructing MLP with consolidated buffers...\n");

    // --- 1. Calculate Total Memory Sizes ---
    const size_t size_dw1 = D_in * D_hidden;
    const size_t size_db1 = D_hidden;
    const size_t size_dw2 = D_hidden * D_density_out;
    const size_t size_db2 = D_density_out;
    const size_t size_cw1 = D_color_in * D_color_hidden;
    const size_t size_cb1 = D_color_hidden;
    const size_t size_cw2 = D_color_hidden * D_color_hidden;
    const size_t size_cb2 = D_color_hidden;
    const size_t size_cw3 = D_color_hidden * D_color_out;
    const size_t size_cb3 = D_color_out;

    const size_t total_param_size = size_dw1 + size_db1 + size_dw2 + size_db2 +
                                    size_cw1 + size_cb1 + size_cw2 + size_cb2 +
                                    size_cw3 + size_cb3;
    const size_t total_grad_size = total_param_size;

    // --- 2. Allocate Single Contiguous Buffers ---
    m_params_buffer.resize(total_param_size);
    m_grads_buffer.resize(total_grad_size);
    m_optimizer_m_buffer.resize(total_grad_size);
    m_optimizer_v_buffer.resize(total_grad_size);
    m_master_params_buffer.resize(total_param_size);

    printf("  Allocated %.2f MB for params, %.2f MB for grads, %.2f MB for optimizer states (m+v).\n",
           m_params_buffer.nbytes() / (1024.f * 1024.f),
           m_grads_buffer.nbytes() / (1024.f * 1024.f),
           (m_optimizer_m_buffer.nbytes() + m_optimizer_v_buffer.nbytes()) / (1024.f * 1024.f));

    // --- 3. Slice Buffers by Assigning Pointers ---
    size_t offset = 0;
    
    // Slice Parameter Buffer (__half)
    __half* params_ptr = m_params_buffer.get();
    offset = 0;
    p_density_w1 = params_ptr + offset; offset += size_dw1;
    p_density_b1 = params_ptr + offset; offset += size_db1;
    p_density_w2 = params_ptr + offset; offset += size_dw2;
    p_density_b2 = params_ptr + offset; offset += size_db2;
    p_color_w1   = params_ptr + offset; offset += size_cw1;
    p_color_b1   = params_ptr + offset; offset += size_cb1;
    p_color_w2   = params_ptr + offset; offset += size_cw2;
    p_color_b2   = params_ptr + offset; offset += size_cb2;
    p_color_w3   = params_ptr + offset; offset += size_cw3;
    p_color_b3   = params_ptr + offset;

    // Slice Gradient Buffer (float)
    float* grads_ptr = m_grads_buffer.get();
    offset = 0;
    g_density_w1 = grads_ptr + offset; offset += size_dw1;
    g_density_b1 = grads_ptr + offset; offset += size_db1;
    g_density_w2 = grads_ptr + offset; offset += size_dw2;
    g_density_b2 = grads_ptr + offset; offset += size_db2;
    g_color_w1   = grads_ptr + offset; offset += size_cw1;
    g_color_b1   = grads_ptr + offset; offset += size_cb1;
    g_color_w2   = grads_ptr + offset; offset += size_cw2;
    g_color_b2   = grads_ptr + offset; offset += size_cb2;
    g_color_w3   = grads_ptr + offset; offset += size_cw3;
    g_color_b3   = grads_ptr + offset;

    // Slice Optimizer 'm' Buffer (float)
    float* m_ptr = m_optimizer_m_buffer.get();
    offset = 0;
    m_dw1_m = m_ptr + offset; offset += size_dw1;
    m_db1_m = m_ptr + offset; offset += size_db1;
    m_dw2_m = m_ptr + offset; offset += size_dw2;
    m_db2_m = m_ptr + offset; offset += size_db2;
    m_cw1_m = m_ptr + offset; offset += size_cw1;
    m_cb1_m = m_ptr + offset; offset += size_cb1;
    m_cw2_m = m_ptr + offset; offset += size_cw2;
    m_cb2_m = m_ptr + offset; offset += size_cb2;
    m_cw3_m = m_ptr + offset; offset += size_cw3;
    m_cb3_m = m_ptr + offset;

    // Slice Optimizer 'v' Buffer (float)
    float* v_ptr = m_optimizer_v_buffer.get();
    offset = 0;
    m_dw1_v = v_ptr + offset; offset += size_dw1;
    m_db1_v = v_ptr + offset; offset += size_db1;
    m_dw2_v = v_ptr + offset; offset += size_dw2;
    m_db2_v = v_ptr + offset; offset += size_db2;
    m_cw1_v = v_ptr + offset; offset += size_cw1;
    m_cb1_v = v_ptr + offset; offset += size_cb1;
    m_cw2_v = v_ptr + offset; offset += size_cw2;
    m_cb2_v = v_ptr + offset; offset += size_cb2;
    m_cw3_v = v_ptr + offset; offset += size_cw3;
    m_cb3_v = v_ptr + offset;

    // --- 4. Initialize Buffers ---
    // Zero out all gradient and optimizer state buffers efficiently.
    CHECK_CUDA_THROW(cudaMemset(m_grads_buffer.get(), 0, m_grads_buffer.nbytes()));
    CHECK_CUDA_THROW(cudaMemset(m_optimizer_m_buffer.get(), 0, m_optimizer_m_buffer.nbytes()));
    CHECK_CUDA_THROW(cudaMemset(m_optimizer_v_buffer.get(), 0, m_optimizer_v_buffer.nbytes()));

    printf("Initializing MLP weights and biases...\n");
    const int n_threads = 256;

    // --- 5. Initialize Weights using the New Pointers ---

    float initial_density_bias = 0.0f;
    
    /// --- Density Network Initialization ---
    init_mlp_weights_kernel<<< (size_dw1 + n_threads - 1) / n_threads, n_threads >>>(
        p_density_w1, D_in, size_dw1, seed);


    init_mlp_biases_kernel<<< (size_db1 + n_threads - 1) / n_threads, n_threads >>>(
        p_density_b1, size_db1, initial_density_bias);


    init_mlp_weights_kernel<<< (size_dw2 + n_threads - 1) / n_threads, n_threads >>>(
        p_density_w2, D_hidden, size_dw2, seed + 1);

    // Removed 0.1x scaling on density W2 — Kaiming init is sufficient,
    // extra scaling attenuated backward gradients reaching the hash table.

    init_mlp_biases_kernel<<< (size_db2 + n_threads - 1) / n_threads, n_threads >>>(
        p_density_b2, size_db2, initial_density_bias);

    printf("Applying initial negative bias to density output...\n");
    // Start with near-transparent scene: exp(-1.0) = 0.37 density.
    // With dt~0.05 per sample: alpha = 1-exp(-0.37*0.05) = 0.018
    // After 256 samples: transmittance = (1-0.018)^256 = 0.01 → some fog but visible.
    //
    // Previous +0.1 bias gave exp(0.1)=1.1 → alpha=0.05 → transmittance=2e-6
    // (completely opaque fog). The fog then OCCLUDED the bulldozer, preventing
    // any gradient from reaching the actual surface samples. This is why the
    // "bulldozer's density becomes zero" — the fog stole all learning signal.
    //
    // Note: The old comment about negative bias causing "no learning signal" was
    // wrong — that was caused by the transmittance sign bug (now fixed in renderer.cu).
    set_bias_kernel<<<1, 1>>>(
        p_density_b2,
        -1.0f, // Run 76: sparse start. exp(-1)=0.37, alpha=0.018 per sample.
               // Direct alpha supervision clears background; sparse start avoids fog trap
               // which is critical with the proposal network active.
        1
    );


    // --- Color Network Initialization ---
    init_mlp_weights_kernel<<< (size_cw1 + n_threads - 1) / n_threads, n_threads >>>(
        p_color_w1, D_color_in, size_cw1, seed + 2);

    init_mlp_biases_kernel<<< (size_cb1 + n_threads - 1) / n_threads, n_threads >>>(
        p_color_b1, size_cb1, 0.0f);

    init_mlp_weights_kernel<<< (size_cw2 + n_threads - 1) / n_threads, n_threads >>>(
        p_color_w2, D_color_hidden, size_cw2, seed + 3);

    init_mlp_biases_kernel<<< (size_cb2 + n_threads - 1) / n_threads, n_threads >>>(
        p_color_b2, size_cb2, 0.0f);

    init_mlp_weights_kernel<<< (size_cw3 + n_threads - 1) / n_threads, n_threads >>>(
        p_color_w3, D_color_hidden, size_cw3, seed + 4);

    // Removed 0.01x scaling on color W3 — was attenuating backward
    // gradients by ~100x, starving hash table of color-path gradient signal.

    init_mlp_biases_kernel<<< (size_cb3 + n_threads - 1) / n_threads, n_threads >>>(
        p_color_b3, size_cb3, 0.0f);

    
    CHECK_CUDA_THROW(cudaDeviceSynchronize());
    printf("MLP initialization complete.\n");


    // === Initialize Master Buffer from Initialized FP16 Params ===
    printf("Initializing FP32 Master Parameters from FP16...\n");
    const int block_size = 256;
    const int grid_size = (total_param_size + block_size - 1) / block_size;
    
    init_master_params_kernel<<<grid_size, block_size>>>(
        m_params_buffer.get(),       // Source (Initialized FP16)
        m_master_params_buffer.get(), // Dest (FP32 Master)
        total_param_size
    );
    CHECK_CUDA_THROW(cudaDeviceSynchronize());
    // ==================================================================


     
    CHECK_CUDA_THROW(cudaDeviceSynchronize());
};





__global__ void prepare_color_input_and_activate_density_kernel(
    int n_points,
    const __half* d_density_out_full,
    const __half* d_input_sh_features,
    __half* d_color_net_input,
    __half* d_out_density
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    // --- Density Activation ---
    if (d_out_density != nullptr) {
        float raw_density = __half2float(d_density_out_full[idx * MLP::D_density_out + 0]);
        // Calculate the exponential of the raw network logit.
        
        // Run 125: subtract density bias at the MLP class
        float density = expf(raw_density);

        // Apply the truncation (clamp) to prevent overflow, implementing trunc_exp.
        const float max_density = MLP::EXP_CLAMP_VAL;
        float write_density = fminf(density, max_density);
        d_out_density[idx] = __float2half(write_density);

    }




    // Only update color input if the buffer is provided
    if (d_color_net_input != nullptr && d_input_sh_features != nullptr) {
        for (int i = 0; i < MLP::D_geo_feat; i++) {
            d_color_net_input[idx * MLP::D_color_in + i] = 
                d_density_out_full[idx * MLP::D_density_out + (i + 1)];
        }
        
        for (int i = 0; i < SH_COEFS; i++) {
            d_color_net_input[idx * MLP::D_color_in + MLP::D_geo_feat + i] =
                d_input_sh_features[idx * SH_COEFS + i];
        }
        // Zero-fill the 7 alignment-padding slots (indices 41-47 of D_color_in=48)
        // Prevents color MLP from reading uninitialized VRAM garbage.
        for (int i = SH_COEFS; i < MLP::D_color_in - MLP::D_geo_feat; i++) {
            d_color_net_input[idx * MLP::D_color_in + MLP::D_geo_feat + i] = __float2half(0.0f);
        }
    }
}

__global__ void apply_sigmoid_kernel(
    int n_elements, 
    const __half* d_logits_rgb, 
    __half* d_output_color
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        d_output_color[idx] = hsigmoid(d_logits_rgb[idx]);
    }

}

// This kernel calls the helper functions to do the actual work.

__global__ void encode_features_kernel(
    const int n_points,
    const DeviceHashTableAccessor* table_acc,
    const float3* d_positions,
    const float4* d_view_dirs,
    const uint32_t* d_ray_indices,
    __half* d_hash_features_out,
    __half* d_sh_features_out,
    const float* d_sample_ts
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_points) return;

    const int ray_idx = d_ray_indices[i];
    float4 d4 = d_view_dirs[ray_idx];
    const float3 direction = make_float3(d4.x, d4.y, d4.z);

    // 1. Normalize Position for Hash Grid
    float3 pos = d_positions[i];
    float3 encoded_pos;

    // Transform World -> Unit Cube [0, 1]
    encoded_pos.x = (pos.x - aabb_min.x) / aabb_size.x;
    encoded_pos.y = (pos.y - aabb_min.y) / aabb_size.y;
    encoded_pos.z = (pos.z - aabb_min.z) / aabb_size.z;

    const float EPS = 1e-6f;
    encoded_pos.x = fminf(fmaxf(encoded_pos.x, 0.0f), 1.0f - EPS);
    encoded_pos.y = fminf(fmaxf(encoded_pos.y, 0.0f), 1.0f - EPS);
    encoded_pos.z = fminf(fmaxf(encoded_pos.z, 0.0f), 1.0f - EPS);

    float3 view_dirs = direction;
    float norm = rsqrtf(view_dirs.x * view_dirs.x + view_dirs.y * view_dirs.y + view_dirs.z * view_dirs.z);
    view_dirs.x *= norm;
    view_dirs.y *= norm;
    view_dirs.z *= norm;

    // Per-level cone: world_cone_r sets the sensor footprint; encode_cone internally
    // clamps each level to max(world_cone_r, 0.5/N_L) so mid/fine levels always
    // average across at least half a voxel, suppressing inter-level hash collisions.
    const float aabb_mean = (aabb_size.x + aabb_size.y + aabb_size.z) / 3.0f;
    const float t = d_sample_ts[i];
    const float cone_r = t * c_cone_pixel_spread / aabb_mean;

    __half* out = &d_hash_features_out[i * D_in];
    table_acc->encode_cone(encoded_pos, cone_r, out);

    sh_encode(view_dirs, &d_sh_features_out[i * SH_COEFS]);
}







void MLP::forward_cublas(
    cublasHandle_t handle,
    cudaStream_t stream,
    int n_points,
    __half* d_input_hash_features,
    __half* d_input_sh_features,
    __half* d_hidden1_density,
    __half* d_density_out_full,
    __half* d_color_net_input,
    __half* d_hidden1_color,
    __half* d_hidden2_color,
    __half* d_rgb_out,
    __half* d_out_density,
    __half* d_out_color
) const {

    if (n_points == 0) return;
    cublasSetStream(handle, stream);
    const __half alpha = __float2half(1.0f);
    const __half beta = __float2half(0.0f);
    const int threads = 256;




    // --- 1. Density Net Layer 1 ---
    // Fused GEMM + Bias + ReLU using CUTLASS
    // cuBLAS convention: C[M,N] = A[M,K] * B[K,N] where M=D_hidden, N=n_points, K=D_in
#ifdef USE_CUTLASS_GEMM
    // Track CUTLASS usage (first success message only)
    static bool cutlass_announced = false;

    cudaError_t cutlass_err = cutlass_gemm::fused_gemm_bias_relu(
        D_hidden, n_points, D_in,           // M, N, K
        p_density_w1, D_hidden,             // A (weights), lda
        d_input_hash_features, D_in,        // B (input), ldb
        p_density_b1,                       // bias
        d_hidden1_density, D_hidden,        // C (output), ldc
        stream
    );

    if (cutlass_err == cudaSuccess && !cutlass_announced) {
        printf("[CUTLASS] Fused GEMM+Bias+ReLU active for density layer 1 (N=%d)\n", n_points);
        cutlass_announced = true;
    }

    if (cutlass_err != cudaSuccess) {
        // Fallback to cuBLAS if CUTLASS fails (e.g., unsupported problem size)
        CHECK_CUBLAS(cublasHgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
            D_hidden, n_points, D_in, &alpha,
            p_density_w1, D_hidden, d_input_hash_features, D_in, &beta,
            d_hidden1_density, D_hidden));
        dim3 grid_b1(((size_t)n_points * D_hidden + threads - 1) / threads);
        add_bias_and_relu_kernel<<<grid_b1, threads, 0, stream>>>(
            d_hidden1_density, p_density_b1, (size_t)n_points * D_hidden, D_hidden);
    }
#else
    // Original cuBLAS + separate bias/relu kernel
    CHECK_CUBLAS(
    cublasHgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
        D_hidden, n_points, D_in,
        &alpha,
        p_density_w1, D_hidden,
        d_input_hash_features, D_in,
        &beta,
        d_hidden1_density, D_hidden
    ));
    dim3 grid_b1(((size_t)n_points * D_hidden + threads - 1) / threads);
    add_bias_and_relu_kernel<<<grid_b1, threads, 0, stream>>>(
        d_hidden1_density, p_density_b1, (size_t)n_points * D_hidden, D_hidden
    );
#endif

    // --- 2. Density Net Layer 2 ---
    CHECK_CUBLAS(
    cublasHgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
        D_density_out, n_points, D_hidden,
        &alpha,
        p_density_w2, D_density_out,
        d_hidden1_density, D_hidden,
        &beta,
        d_density_out_full, D_density_out
    ));

    dim3 grid_b2(((size_t)n_points * D_density_out + threads - 1) / threads);
    add_bias_kernel<<<grid_b2, threads, 0, stream>>>(
        d_density_out_full, p_density_b2, (size_t)n_points * D_density_out, D_density_out
    );

    // --- 3. Prepare Color Input & Activate Density ---
    dim3 grid_prep(((size_t)n_points + threads - 1) / threads);
    prepare_color_input_and_activate_density_kernel<<<grid_prep, threads, 0, stream>>>(
        n_points, d_density_out_full, d_input_sh_features,
        d_color_net_input, d_out_density
    );

    // --- 4. Color Net Layer 1 ---
#ifdef USE_CUTLASS_GEMM
    cutlass_err = cutlass_gemm::fused_gemm_bias_relu(
        D_color_hidden, n_points, D_color_in,
        p_color_w1, D_color_hidden,
        d_color_net_input, D_color_in,
        p_color_b1,
        d_hidden1_color, D_color_hidden,
        stream
    );
    if (cutlass_err != cudaSuccess) {
        // Silently fallback to cuBLAS (CUTLASS requires N >= 128 and aligned)
        CHECK_CUBLAS(cublasHgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
            D_color_hidden, n_points, D_color_in, &alpha,
            p_color_w1, D_color_hidden, d_color_net_input, D_color_in, &beta,
            d_hidden1_color, D_color_hidden));
        dim3 grid_b3(((size_t)n_points * D_color_hidden + threads - 1) / threads);
        add_bias_and_relu_kernel<<<grid_b3, threads, 0, stream>>>(
            d_hidden1_color, p_color_b1, (size_t)n_points * D_color_hidden, D_color_hidden);
    }
#else
    CHECK_CUBLAS(
    cublasHgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
        D_color_hidden, n_points, D_color_in,
        &alpha,
        p_color_w1, D_color_hidden,
        d_color_net_input, D_color_in,
        &beta,
        d_hidden1_color, D_color_hidden
    ));
    dim3 grid_b3(((size_t)n_points * D_color_hidden + threads - 1) / threads);
    add_bias_and_relu_kernel<<<grid_b3, threads, 0, stream>>>(
        d_hidden1_color, p_color_b1, (size_t)n_points * D_color_hidden, D_color_hidden
    );
#endif

    // --- 5. Color Net Layer 2 ---
#ifdef USE_CUTLASS_GEMM
    cutlass_err = cutlass_gemm::fused_gemm_bias_relu(
        D_color_hidden, n_points, D_color_hidden,
        p_color_w2, D_color_hidden,
        d_hidden1_color, D_color_hidden,
        p_color_b2,
        d_hidden2_color, D_color_hidden,
        stream
    );
    if (cutlass_err != cudaSuccess) {
        CHECK_CUBLAS(cublasHgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
            D_color_hidden, n_points, D_color_hidden, &alpha,
            p_color_w2, D_color_hidden, d_hidden1_color, D_color_hidden, &beta,
            d_hidden2_color, D_color_hidden));
        dim3 grid_b4(((size_t)n_points * D_color_hidden + threads - 1) / threads);
        add_bias_and_relu_kernel<<<grid_b4, threads, 0, stream>>>(
            d_hidden2_color, p_color_b2, (size_t)n_points * D_color_hidden, D_color_hidden);
    }
#else
    CHECK_CUBLAS(
    cublasHgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
        D_color_hidden, n_points, D_color_hidden,
        &alpha,
        p_color_w2, D_color_hidden,
        d_hidden1_color, D_color_hidden,
        &beta,
        d_hidden2_color, D_color_hidden
    ));
    dim3 grid_b4(((size_t)n_points * D_color_hidden + threads - 1) / threads);
    add_bias_and_relu_kernel<<<grid_b4, threads, 0, stream>>>(
        d_hidden2_color, p_color_b2, (size_t)n_points * D_color_hidden, D_color_hidden
    );
#endif


    // --- 6. Color Net Layer 3 (Output)
    CHECK_CUBLAS(
    cublasHgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
        D_color_out, n_points, D_color_hidden,
        &alpha,
        p_color_w3, D_color_out,
        d_hidden2_color, D_color_hidden,
        &beta,
        d_rgb_out, D_color_out
    ));



    dim3 grid_b5(((size_t)n_points * D_color_out + threads - 1) / threads);
    add_bias_kernel<<<grid_b5, threads, 0, stream>>>(
        d_rgb_out, p_color_b3, (size_t)n_points * D_color_out, D_color_out
    );

    // --- 7. Final Color Activation ---
    dim3 grid_sigmoid(((size_t)n_points * D_color_out + threads - 1) / threads);
    apply_sigmoid_kernel<<<grid_sigmoid, threads, 0, stream>>>(
        (size_t)n_points * D_color_out, d_rgb_out, d_out_color
    );
}




__global__ void activate_density_kernel(int n_points, const __half* d_density_out_full, __half* d_out_density) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;
        // --- Density Activation ---
    if (d_out_density != nullptr) {
        float raw_density = __half2float(d_density_out_full[idx * MLP::D_density_out + 0]);
        // Calculate the exponential of the raw network logit.
        
        // Run 125: subtract density bias at the MLP class
        float density = expf(raw_density);

        // Apply the truncation (clamp) to prevent overflow, implementing trunc_exp.
        const float max_density = MLP::EXP_CLAMP_VAL;
        float write_density = fminf(density, max_density);
        d_out_density[idx] = __float2half(write_density);

        // DEBUG: Sample first few density values to verify they're not uniform
        // if (idx < 5) {
        //     printf("[Density] idx=%d: raw=%.6f, activated=%.6f\n", idx, raw_density, write_density);
        // }
    }
}


void MLP::forward_density(
    cublasHandle_t handle,
    cudaStream_t stream,
    int n_points,
    const __half* d_input_hash_features,
    __half* d_out_density
) const {
    if (n_points == 0) return;
    cublasSetStream(handle, stream);
    const __half alpha = __float2half(1.0f);
    const __half beta = __float2half(0.0f);
    const int threads = 256;

    // Allocate temporary buffers needed for this pass
    CudaDeviceBuffer<__half> d_hidden1(n_points * MLP::D_hidden);
    CudaDeviceBuffer<__half> d_density_out_full(n_points * MLP::D_density_out);

    // --- 1. Density Net Layer 1 ---
    CHECK_CUBLAS(
    cublasHgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
        D_hidden, n_points, D_in,
        &alpha,
        p_density_w1, D_hidden,
        d_input_hash_features, D_in,
        &beta,
        d_hidden1.get(), D_hidden));

    dim3 grid_b1(((size_t)n_points * D_hidden + threads - 1) / threads);
    add_bias_and_relu_kernel<<<grid_b1, threads, 0, stream>>>(
        d_hidden1.get(), p_density_b1, (size_t)n_points * D_hidden, D_hidden);

    // --- 2. Density Net Layer 2 ---
    CHECK_CUBLAS(
    cublasHgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
        D_density_out, n_points, D_hidden,
        &alpha,
        p_density_w2, D_density_out,
        d_hidden1.get(), D_hidden,
        &beta,
        d_density_out_full.get(), D_density_out));

    dim3 grid_b2(((size_t)n_points * D_density_out + threads - 1) / threads);
    add_bias_kernel<<<grid_b2, threads, 0, stream>>>(
        d_density_out_full.get(), p_density_b2, (size_t)n_points * D_density_out, D_density_out);

    // --- 3. Final Density Activation ---
    // A simplified kernel is needed to just get the density
    // This is a variation of prepare_color_input_and_activate_density_kernel
    const int n_elements = n_points;
    const dim3 grid_size((n_elements + threads - 1) / threads);
    
    activate_density_kernel<<<grid_size, threads, 0, stream>>>(
        n_points, d_density_out_full.get(), d_out_density
    );
}


// ---------------------------
// ------- FORWARD HLP -------
// ---------------------------




// ---------------------------
// ------- BACKWARD HLP ------
// ---------------------------

__global__ void backprop_relu_kernel(
    float* grad_in_out, 
    const __half* activations, 
    size_t n_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        if (__hle(activations[idx], __float2half(0.0f))) {
            grad_in_out[idx] = 0.0f;
        }
    }
};




/**
 * @brief High-performance kernel to sum the gradients for each bias (column).
 *
 * This kernel performs a parallel reduction within each thread block.
 * Each block is responsible for calculating the sum of a single column.
 * Threads within the block cooperate by first summing partial results from
 * global memory, storing them in fast shared memory, and then performing

 * a final reduction on the shared memory array.
 *
 * @param d_output_grads The input matrix of gradients [n_points, n_cols].
 * @param d_bias_grads The output vector for the sums [n_cols].
 * @param n_points The number of rows in the input matrix.
 * @param n_cols The number of columns, which is also the number of thread blocks.
 */
__global__ void sum_bias_gradients_kernel(
    const float* d_output_grads,
    float* d_bias_grads,
    int n_points,
    int n_cols
) {
    // Shared memory for the partial sums of each thread in the block.
    // One element per thread.
    extern __shared__ float s_partials[];

    // This block is responsible for column 'blockIdx.x'.
    const int col = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;

    // Each thread calculates a partial sum for its portion of the column.
    float my_sum = 0.0f;
    for (int i = tid; i < n_points; i += block_size) {
        my_sum += d_output_grads[i * n_cols + col];
    }
    s_partials[tid] = my_sum;
    __syncthreads(); // Wait for all threads to finish their partial sums.

    // Now, perform a parallel reduction on the shared memory array.
    // This is much faster than doing it all in one thread.
    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_partials[tid] += s_partials[tid + stride];
        }
        __syncthreads();
    }

    // The first thread in the block holds the final sum for this column.
    // It writes the result to global memory. No atomic needed since each
    // block writes to a unique memory location.
    if (tid == 0) {
        // Use an accumulating add, as the gradient buffer may have prior values
        // from weight gradient calculations.
        atomicAdd(&d_bias_grads[col], s_partials[0]);
    }
}





__global__ void backprop_output_activations_kernel(
    int n_points,
    const float* dL_d_density,       // from loss function
    const float* dL_d_color,         // from loss function
    const __half* d_raw_density_out,  // raw output from density net (before softplus)
    const __half* d_raw_rgb_out,      // raw output from color net (before sigmoid)
    float* d_grad_density,           // output grad for density net
    float* d_grad_color              // output grad for color net
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    // ======================= FINAL DEBUG PRINT =======================
    // Print the upstream gradients for the very first sample in the batch
    // if (idx == 0) {
    //     printf("[TRACE B] Upstream Grads: dL_d_density=%.6f, dL_d_color=[%.6f, %.6f, %.6f]\n",
    //         dL_d_density[0], dL_d_color[0], dL_d_color[1], dL_d_color[2]);
    // }
    // =================================================================

    // --- Density Gradient Calculation ---
    float logit_d = __half2float(d_raw_density_out[idx * MLP::D_density_out]);
    float grad_d = dL_d_density[idx];
    float grad_activation;

    // Calculate the unclamped exponential value.

    // Run 125: subtract density bias at the 
    float unclamped_exp = expf(logit_d);

    // This is the derivative of trunc_exp(x):
    // If exp(x) < CLAMP_VALUE, derivative is exp(x).
    // If exp(x) >= CLAMP_VALUE, derivative is 0.
    if (unclamped_exp < MLP::EXP_CLAMP_VAL) {
        grad_activation = unclamped_exp;
    } else {
        grad_activation = 0.0f;
    }
    float final_grad = grad_d * grad_activation;
    d_grad_density[idx * MLP::D_density_out] = final_grad;

    // <<< INSERT THIS DEBUG BLOCK >>>
    // if (idx < 5) {
    //     printf("[BWD_PASS DEBUG] Point %d: upstream_grad=%.4f * grad_activation=%.4f -> final_grad=%.4f (unclamped_exp=%.2f)\n",
    //         idx,
    //         grad_d,
    //         grad_activation,
    //         final_grad,
    //         unclamped_exp
    //     );
    // }
    // <<< END OF DEBUG BLOCK >>>

    for (int i = 0; i < 3; i++) {
        int grad_idx = idx * 3 + i;
        float logit_c = __half2float(d_raw_rgb_out[grad_idx]);
        float grad_c = dL_d_color[grad_idx];
        float sig_c = sigmoid(logit_c); // half precision notice
        d_grad_color[grad_idx] = grad_c * sig_c * (1.0f - sig_c);
    }
};





__global__ void split_and_add_grads_kernel(
    int n_points,
    const float* d_grad_color_input, // Gradient coming back from the color network
    float* d_grad_density_output,    // Gradient for the density network's output (additive)
    float* d_grad_sh_features        // Gradient for the SH features
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    for (int i = 0; i < MLP::D_geo_feat; i++) {
        int density_idx = idx * MLP::D_density_out + (i + 1);
        int color_idx = idx * MLP::D_color_in + i;
        atomicAdd(&d_grad_density_output[density_idx], d_grad_color_input[color_idx]);
    }

    for (int i = 0; i < SH_COEFS; ++i) {
        int sh_idx = idx * SH_COEFS + i;
        int color_idx = idx * MLP::D_color_in + MLP::D_geo_feat + i;
        d_grad_sh_features[sh_idx] = d_grad_color_input[color_idx];
    }
};




// ---------------------------
// ------- BACKWARD HLP ------
// ---------------------------

__global__ void convert_half_to_float_kernel(const __half* in, float* out, int n_elements) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_elements) {
        out[i] = __half2float(in[i]);
    }
}


__global__ void convert_float_to_half_kernel(const float* in, __half* out, size_t n_elements) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_elements) {
        out[i] = __float2half(in[i]);
    }
}





__global__ void add_hash_grid_gradients_kernel(
    const int n_points,
    const DeviceHashTableAccessor* table_acc,
    const float3* __restrict__ d_positions,
    const float* __restrict__ d_grad_hash_features, // Input from cuBLAS
    const float* __restrict__ d_sample_ts
) {

    // --- DEBUG PRINT START ---
    // Only let one single thread print this, or your terminal will flood
    // if (blockIdx.x == 0 && threadIdx.x == 0) {
    //     printf("DEBUG [mlp.cu]: AABB Min: (%.2f, %.2f, %.2f), Size: (%.2f, %.2f, %.2f)\n",
    //            aabb_min.x, aabb_min.y, aabb_min.z,
    //            aabb_size.x, aabb_size.y, aabb_size.z);
    // }
    // --- DEBUG PRINT END ---
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_points) return;

    // --- DEBUG: Check if gradients are non-zero ---
    // if (i == 0) {
    //     const float* check_grads = &d_grad_hash_features[0];
    //     float grad_sum = 0.0f;
    //     for (int f = 0; f < D_in; ++f) {
    //         grad_sum += fabsf(check_grads[f]);
    //     }
    //     printf("DEBUG [kernel sample 0]: grad_sum=%.9f, first_grad=%.9f, HASH_GRAD_SCALE=%.1f\n",
    //            grad_sum, check_grads[0], HASH_GRAD_SCALE);
    // }

    // --- Normalize World Space -> [0, 1] ---
    float3 pos = d_positions[i];
    float3 encoded_pos;


    encoded_pos.x = (pos.x - aabb_min.x) / aabb_size.x;
    encoded_pos.y = (pos.y - aabb_min.y) / aabb_size.y;
    encoded_pos.z = (pos.z - aabb_min.z) / aabb_size.z;
    // Safety Clamp (Match the epsilon logic from encode_features_kernel)
    const float EPS = 1e-6f;
    encoded_pos.x = fminf(fmaxf(encoded_pos.x, 0.0f), 1.0f - EPS);
    encoded_pos.y = fminf(fmaxf(encoded_pos.y, 0.0f), 1.0f - EPS);
    encoded_pos.z = fminf(fmaxf(encoded_pos.z, 0.0f), 1.0f - EPS);
    // --- END ---

    const float* raw_grads = &d_grad_hash_features[i * D_in];

    float scaled_grads[D_in];
    for (int f = 0; f < D_in; ++f) {
        scaled_grads[f] = raw_grads[f] * HASH_GRAD_SCALE;
    }

    const float aabb_mean = (aabb_size.x + aabb_size.y + aabb_size.z) / 3.0f;
    const float t = d_sample_ts[i];
    const float cone_r = t * c_cone_pixel_spread / aabb_mean;
    table_acc->add_grid_gradients_cone(encoded_pos, cone_r, scaled_grads);
};



__global__ void check_max_grad_kernel(const float* grads, int n, float* max_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Atomic Max on floats (hacky but works for debug positive magnitude)
        atomicMax((int*)max_val, __float_as_int(fabsf(grads[idx])));
    }
}


__global__ void fill_n_kernel(float* buffer, int n, float value) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = idx; i < n; i += stride) {
        buffer[i] = value;
    }
}






void MLP::backward_cublas(
    cublasHandle_t handle,
    cudaStream_t stream,
    int n_points,
    DeviceHashTableAccessor* table_acc,
    const float3* d_positions,
    const float* dL_d_density,
    const float* dL_d_color,
    const __half* d_input_hash_features,
    const __half* d_input_sh_features,
    const __half* d_hidden1_density,
    const __half* d_density_out_full,
    const __half* d_color_net_input,
    const __half* d_hidden1_color,
    const __half* d_hidden2_color,
    const __half* d_rgb_out,
    RendererWorkspace& ws,
    float* d_grad_hash_features, // Final output
    float* d_grad_sh_features   // Final output
) {
    // static int call_count = 0;
    // if (call_count < 3) {
    //     printf("[MLP::backward_cublas ENTRY] Call #%d: n_points=%d, table_acc=%p\n", call_count, n_points, (void*)table_acc);
    //     fflush(stdout);
    //     call_count++;
    // }

    if (n_points == 0) {
        // printf("[MLP::backward_cublas] EARLY EXIT: n_points=0\n");
        fflush(stdout);
        return;
    }
    cublasSetStream(handle, stream);
    const float alpha_fp32 = 1.0f;
    const float beta_fp32_accumulate = 1.0f;
    const float beta_fp32_zero = 0.0f;
    const int threads = 256;

    // --- Workspace buffers for intermediate gradients (float) ---
    // --- NO MORE MALLOC/FREE ---
    // Use pointers from the pre-allocated workspace instead.
    float *d_grad_rgb_out         = ws.d_grad_rgb_out;
    float *d_grad_hidden2         = ws.d_grad_hidden2;
    float *d_grad_hidden1_color   = ws.d_grad_hidden1_color;
    float *d_grad_color_input     = ws.d_grad_color_input;
    float *d_grad_density_out     = ws.d_grad_density_out;
    float *d_grad_density_hidden  = ws.d_grad_density_hidden;
    
    float *p_color_w3_f           = ws.p_color_w3_f;
    float *d_hidden2_color_f      = ws.d_hidden2_color_f;
    float *p_color_w2_f           = ws.p_color_w2_f;
    float *d_hidden1_color_f      = ws.d_hidden1_color_f;
    float *p_color_w1_f           = ws.p_color_w1_f;
    float *d_color_net_input_f    = ws.d_color_net_input_f;
    float *p_density_w2_f         = ws.p_density_w2_f;
    float *d_hidden1_density_f    = ws.d_hidden1_density_f;
    float *p_density_w1_f         = ws.p_density_w1_f;
    float *d_input_hash_features_f = ws.d_input_hash_features_f;

    // ============================= FIX =============================
    // Zero out the gradient buffer before accumulating into it.
    CHECK_CUDA_THROW(cudaMemsetAsync(
        d_grad_density_out, 
        0, 
        (size_t)n_points * D_density_out * sizeof(float), 
        stream
    ));
    // ===============================================================

    // --- 1. Backprop through final activations ---
    dim3 grid_out(((size_t)n_points + threads - 1) / threads);
    backprop_output_activations_kernel<<<grid_out, threads, 0, stream>>>(
        n_points, dL_d_density, dL_d_color, d_density_out_full, d_rgb_out,
        d_grad_density_out, d_grad_rgb_out
    );




    // --- 2. Backprop Color Layer 3 ---
    convert_half_to_float_kernel<<<((size_t)n_points * D_color_hidden + threads - 1)/threads, threads, 0, stream>>>(d_hidden2_color, d_hidden2_color_f, (size_t)n_points * D_color_hidden);
    CHECK_CUBLAS(
    cublasGemmEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_T, 
        D_color_out, D_color_hidden, n_points, 
        &alpha_fp32,
        d_grad_rgb_out, CUDA_R_32F, D_color_out, 
        d_hidden2_color_f, CUDA_R_32F, D_color_hidden,
        &beta_fp32_accumulate, 
        g_color_w3, CUDA_R_32F, D_color_out, 
        CUDA_R_32F, CUBLAS_GEMM_DEFAULT));
    
    sum_bias_gradients_kernel<<<D_color_out, threads, sizeof(float) * threads, stream>>>(d_grad_rgb_out, g_color_b3, n_points, D_color_out);

    convert_half_to_float_kernel<<<((size_t)D_color_hidden * D_color_out + threads - 1)/threads, threads, 0, stream>>>(p_color_w3, p_color_w3_f, (size_t)D_color_hidden * D_color_out);
    CHECK_CUBLAS(
    cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, 
        D_color_hidden, n_points, D_color_out, 
        &alpha_fp32,
        p_color_w3_f, CUDA_R_32F, D_color_out, 
        d_grad_rgb_out, CUDA_R_32F, D_color_out,
        &beta_fp32_zero, 
        d_grad_hidden2, CUDA_R_32F, D_color_hidden, 
        CUDA_R_32F, CUBLAS_GEMM_DEFAULT));

    // --- 3. Backprop Color Layer 2 ---
    dim3 grid_h2(((size_t)n_points * D_color_hidden + threads - 1) / threads);
    backprop_relu_kernel<<<grid_h2, threads, 0, stream>>>(d_grad_hidden2, d_hidden2_color, (size_t)n_points * D_color_hidden);
    
    convert_half_to_float_kernel<<<grid_h2, threads, 0, stream>>>(d_hidden1_color, d_hidden1_color_f, (size_t)n_points * D_color_hidden);
    CHECK_CUBLAS(
    cublasGemmEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_T, 
        D_color_hidden, D_color_hidden, n_points, 
        &alpha_fp32,
        d_grad_hidden2, CUDA_R_32F, D_color_hidden, 
        d_hidden1_color_f, CUDA_R_32F, D_color_hidden,
        &beta_fp32_accumulate, 
        g_color_w2, CUDA_R_32F, D_color_hidden, 
        CUDA_R_32F, CUBLAS_GEMM_DEFAULT));

    sum_bias_gradients_kernel<<<D_color_hidden, threads, sizeof(float) * threads, stream>>>(d_grad_hidden2, g_color_b2, n_points, D_color_hidden);
    
    convert_half_to_float_kernel<<<((size_t)D_color_hidden * D_color_hidden + threads - 1)/threads, threads, 0, stream>>>(p_color_w2, p_color_w2_f, (size_t)D_color_hidden * D_color_hidden);
    CHECK_CUBLAS(
    cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, 
        D_color_hidden, n_points, D_color_hidden, 
        &alpha_fp32,
        p_color_w2_f, CUDA_R_32F, D_color_hidden, 
        d_grad_hidden2, CUDA_R_32F, D_color_hidden,
        &beta_fp32_zero, 
        d_grad_hidden1_color, CUDA_R_32F, D_color_hidden, 
        CUDA_R_32F, CUBLAS_GEMM_DEFAULT));

    // --- 4. Backprop Color Layer 1 ---
    backprop_relu_kernel<<<grid_h2, threads, 0, stream>>>(d_grad_hidden1_color, d_hidden1_color, (size_t)n_points * D_color_hidden);

    convert_half_to_float_kernel<<<((size_t)n_points * D_color_in + threads - 1)/threads, threads, 0, stream>>>(d_color_net_input, d_color_net_input_f, (size_t)n_points * D_color_in);
    CHECK_CUBLAS(
    cublasGemmEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_T, 
        D_color_hidden, D_color_in, n_points, 
        &alpha_fp32,
        d_grad_hidden1_color, CUDA_R_32F, D_color_hidden, 
        d_color_net_input_f, CUDA_R_32F, D_color_in,
        &beta_fp32_accumulate, 
        g_color_w1, CUDA_R_32F, D_color_hidden, 
        CUDA_R_32F, CUBLAS_GEMM_DEFAULT));

    sum_bias_gradients_kernel<<<D_color_hidden, threads, sizeof(float) * threads, stream>>>(d_grad_hidden1_color, g_color_b1, n_points, D_color_hidden);

    convert_half_to_float_kernel<<<((size_t)D_color_in * D_color_hidden + threads - 1)/threads, threads, 0, stream>>>(p_color_w1, p_color_w1_f, (size_t)D_color_in * D_color_hidden);
    CHECK_CUBLAS(
    cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, 
        D_color_in, n_points, D_color_hidden, 
        &alpha_fp32,
        p_color_w1_f, CUDA_R_32F, D_color_hidden, 
        d_grad_hidden1_color, CUDA_R_32F, D_color_hidden,
        &beta_fp32_zero, 
        d_grad_color_input, CUDA_R_32F, D_color_in, 
        CUDA_R_32F, CUBLAS_GEMM_DEFAULT));

    // --- 5. Backprop through Concatenation ---
    split_and_add_grads_kernel<<<grid_out, threads, 0, stream>>>(
        n_points, d_grad_color_input, d_grad_density_out, d_grad_sh_features);

    // --- 6. Backprop Density Layer 2 ---
    dim3 grid_h1_density(((size_t)n_points * D_hidden + threads - 1) / threads);
    convert_half_to_float_kernel<<<grid_h1_density, threads, 0, stream>>>(d_hidden1_density, d_hidden1_density_f, (size_t)n_points * D_hidden);
    CHECK_CUBLAS(
    cublasGemmEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_T, 
        D_density_out, D_hidden, n_points, 
        &alpha_fp32,
        d_grad_density_out, CUDA_R_32F, D_density_out, 
        d_hidden1_density_f, CUDA_R_32F, D_hidden,
        &beta_fp32_accumulate, 
        g_density_w2, CUDA_R_32F, D_density_out, 
        CUDA_R_32F, CUBLAS_GEMM_DEFAULT));

    sum_bias_gradients_kernel<<<D_density_out, threads, sizeof(float) * threads, stream>>>(d_grad_density_out, g_density_b2, n_points, D_density_out);

    convert_half_to_float_kernel<<<((size_t)D_hidden * D_density_out + threads - 1)/threads, threads, 0, stream>>>(p_density_w2, p_density_w2_f, (size_t)D_hidden * D_density_out);
    CHECK_CUBLAS(
    cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, 
        D_hidden, n_points, D_density_out, 
        &alpha_fp32,
        p_density_w2_f, CUDA_R_32F, D_density_out, 
        d_grad_density_out, CUDA_R_32F, D_density_out,
        &beta_fp32_zero, 
        d_grad_density_hidden, CUDA_R_32F, D_hidden, 
        CUDA_R_32F, CUBLAS_GEMM_DEFAULT));

    // --- 7. Backprop Density Layer 1 ---
    backprop_relu_kernel<<<grid_h1_density, threads, 0, stream>>>(
        d_grad_density_hidden, 
        d_hidden1_density, 
        (size_t)n_points * D_hidden
    );


    
    convert_half_to_float_kernel<<<((size_t)n_points * D_in + threads - 1)/threads, threads, 0, stream>>>(d_input_hash_features, d_input_hash_features_f, (size_t)n_points * D_in);
    CHECK_CUBLAS(
    cublasGemmEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_T, 
        D_hidden, D_in, n_points, 
        &alpha_fp32,
        d_grad_density_hidden, CUDA_R_32F, D_hidden, 
        d_input_hash_features_f, CUDA_R_32F, D_in,
        &beta_fp32_accumulate, 
        g_density_w1, CUDA_R_32F, D_hidden, 
        CUDA_R_32F, CUBLAS_GEMM_DEFAULT));

    const size_t smem_size = threads * sizeof(float);
    sum_bias_gradients_kernel<<<D_hidden, threads, smem_size, stream>>>(d_grad_density_hidden, g_density_b1, n_points, D_hidden);

    convert_half_to_float_kernel<<<((size_t)D_in * D_hidden + threads - 1)/threads, threads, 0, stream>>>(
        p_density_w1, 
        p_density_w1_f, 
        (size_t)D_in * D_hidden
    );


    CHECK_CUBLAS(
    cublasGemmEx(
        handle, 
        CUBLAS_OP_T, 
        CUBLAS_OP_N, 
        D_in, 
        n_points, 
        D_hidden, 
        &alpha_fp32,
        p_density_w1_f, 
        CUDA_R_32F, 
        D_hidden, 
        d_grad_density_hidden, 
        CUDA_R_32F, 
        D_hidden,
        &beta_fp32_zero, 
        d_grad_hash_features, 
        CUDA_R_32F, 
        D_in, 
        CUDA_R_32F, 
        CUBLAS_GEMM_DEFAULT)
    );



    // --- 7b. NEW KERNEL: Update the Hash Grid using the gradients from cuBLAS ---

    // static int kernel_launch_count = 0;
    // if (kernel_launch_count < 3) {
    //     printf("[MLP::backward_cublas] About to launch add_hash_grid_gradients_kernel #%d: n_points=%d, grid_size=%d\n",
    //            kernel_launch_count, n_points, (int)(((size_t)n_points + threads - 1) / threads));
    //     fflush(stdout);
    //     kernel_launch_count++;
    // }

    dim3 grid_hash_update(((size_t)n_points + threads - 1) / threads);
    add_hash_grid_gradients_kernel<<<grid_hash_update, threads, 0, stream>>>(
        n_points,
        table_acc,
        d_positions,
        d_grad_hash_features,
        ws.d_all_sample_ts
    );

    cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        printf("[MLP::backward_cublas ERROR] Kernel launch failed: %s\n", cudaGetErrorString(launch_err));
        fflush(stdout);
    }
    // else if (kernel_launch_count <= 3) {
    //     printf("[MLP::backward_cublas] Kernel launched successfully\n");
    //     fflush(stdout);
    // }

}







// ========================================
// =========== MLP ADAM UPDATE ============
// ========================================



// Adam optimizer kernel specifically for the MLP's parameters.
// It handles FP16 weights (params) and FP32 gradients and momentum buffers.
__global__ void mlp_adam_update_kernel(
    float* __restrict__ master_params,  // FP32 Master
    __half* __restrict__ params,        // Network parameters in FP16
    float* __restrict__ grads,          // Gradients in FP32
    float* __restrict__ m,              // 1st moment (Adam) in FP32
    float* __restrict__ v,              // 2nd moment (Adam) in FP32
    int n_elements,
    float lr,
    float beta1,
    float beta2,
    float epsilon,
    int t,
    float l2_reg_weight,
    float batch_size
) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= n_elements) return;

    // **DEBUG: Print first few parameters (only first thread)**
    #ifdef DEBUG
    if (i < 2 && blockIdx.x == 0) {
        float p_before = __half2float(params[i]);
        float grad_val = grads[i] / batch_size;
        printf("MLP ADAM DEBUG [step=%d, idx=%d]:\n", t, i);
        printf("  p_before: %.6f\n", p_before);
        printf("  grad: %.6f\n", grad_val);
    };
    #endif

    // Normalize gradient by batch size to get AVERAGE gradient per sample
    // This prevents gradient explosion and keeps Adam momentum/variance stable
    // Division in double precision to avoid underflow
    float grad = (float)((double)grads[i] / (double)batch_size);

    float p = master_params[i];
    float old_p_debug = p;

    // --- L2 Regularization (Weight Decay) ---
    if (l2_reg_weight > 0.0f) {
        grad += l2_reg_weight * p;
    }
    // --- End of L2 Regularization ---

    if (isnan(grad) || isinf(grad)) {
        grad = 0.0f;
    }

    if (isnan(p) || isinf(p)) p = 0.0f;
    if (isnan(m[i]) || isinf(m[i])) m[i] = 0.0f;
    if (isnan(v[i]) || isinf(v[i])) v[i] = 0.0f;


    m[i] = beta1 * m[i] + (1.0f - beta1) * grad;
    v[i] = beta2 * v[i] + (1.0f - beta2) * grad * grad;


    // Bias correction
    float m_hat = m[i] / (1.0f - powf(beta1, t));
    float v_hat = v[i] / (1.0f - powf(beta2, t));


    if (isnan(m_hat) || isinf(m_hat)) m_hat = 0.0f;
    if (isnan(v_hat) || isinf(v_hat)) v_hat = epsilon;


    float update = 0.0f;
    if (v_hat > 0.f) { // a small safe-guard
        update = lr * m_hat / (sqrtf(v_hat) + epsilon);
    }

    p -= update;
    master_params[i] = p;

    params[i] = __float2half(p);

    // **DEBUG: Print after update**
    #ifdef DEBUG
    if (i < 2 && blockIdx.x == 0) {
        printf("  p_after: %.6f\n", p);
        printf("  update: %.6f\n", update);
    }
    #endif


    // ======================= DEBUGGING CODE =======================
    // Check for NaN/Inf after all calculations are done.
    // This will tell us if this kernel produced a bad value.
    if (isnan(p) || isinf(p)) {
        printf(
            "!!!!!!!! KERNEL ERROR (thread %d) !!!!!!!!\n"
            "PARAM_IDX: %d\n"
            "  - grad:    %f\n"
            "  - m_hat:   %f\n"
            "  - v_hat:   %f\n"
            "  - update:  %f\n"
            "  - old_p:   %f\n"
            "  - new_p:   %f\n"
            "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n",
            i, i, grad, m_hat, v_hat, update, old_p_debug, p
        );
    }
    // =============================================================
}


void MLP::adam_update(
    float lr, 
    float beta1, 
    float beta2, 
    float epsilon, 
    int step,
    float l2_reg_weight,
    int batch_size,
    cudaStream_t stream
) {
    // Update the ENTIRE parameter buffer in one kernel launch
    const int n_elements = m_params_buffer.size();
    if (n_elements == 0) return;
    
    const int block_size = 256;
    const int grid_size = (n_elements + block_size - 1) / block_size;

    mlp_adam_update_kernel<<< grid_size, block_size, 0, stream >>>(
        m_master_params_buffer.get(),  // All master parameters (FP32)
        m_params_buffer.get(),         // All parameters (FP16)
        m_grads_buffer.get(),          // All gradients (FP32)
        m_optimizer_m_buffer.get(),    // All 'm' states (FP32)
        m_optimizer_v_buffer.get(),    // All 'v' states (FP32)
        n_elements,
        lr,
        beta1,
        beta2,
        epsilon,
        step,
        l2_reg_weight,
        batch_size
    );

}

// ========================================
// =========== MLP ADAM UPDATE ============
// ========================================



void MLP::zero_grad(cudaStream_t stream) {
    auto zero_out_buffer = [&](CudaManagedBuffer<float>& buf){
        if (buf.size() > 0) {
            const int block_size = 256;
            const int grid_size = (buf.size() + block_size - 1) / block_size;
            zero_float_buffer_kernel<<<grid_size, block_size, 0, stream>>>(buf.get(), buf.size());
        }
    };
    zero_out_buffer(m_grads_buffer);
}


void MLP::release_optimizer_states() {
    printf("Releasing MLP optimizer states and gradient buffers...\n");

    auto safe_free_buffer = [](auto& buffer) {
        // Check if buffer is actually allocated (assuming .size() or .data() is available)
        // Adjust 'buffer.size() > 0' to 'buffer.data() != nullptr' if your class uses raw pointers.
        if (buffer.size() > 0) {
            buffer.free();
            
            // CRITICAL STEP:
            // If your CudaManagedBuffer::free() does NOT automatically set its 
            // internal pointer to nullptr, you must find a way to "reset" the object here.
            // Ideally, your buffer class should handle this, but if not:
            // buffer.reset(); // or buffer.resize(0);
        }
    };

    // 2. Execute safe release
    safe_free_buffer(m_grads_buffer);
    safe_free_buffer(m_optimizer_m_buffer);
    safe_free_buffer(m_optimizer_v_buffer);
    safe_free_buffer(m_master_params_buffer);

    // 3. Synchronization
    // Ensure the free operations complete before the destructors of other objects
    // (like the HashTable) attempt to run.
    CHECK_CUDA_THROW(cudaDeviceSynchronize());
}




////////////////////////////////////////////////////////////////////////
/////////////////////// ---------- MLP ---------- //////////////////////
////////////////////////////////////////////////////////////////////////



// ===================================================================
// ================= PROPOSAL NETWORK IMPLEMENTATION =================
// ===================================================================



__global__ void init_proposal_weights_kernel(__half* weights, int fan_in, int fan_out, unsigned long long seed) {
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= fan_in * fan_out) return;

    curandState_t state;
    curand_init(seed, idx, 0, &state);

    const float std_dev = sqrtf(2.0f / (float)fan_in);
    float val = curand_normal(&state) * std_dev;
    weights[idx] = __float2half(val);
}




ProposalNetwork::ProposalNetwork(unsigned long long seed) :
    m_weights1(D_in * D_hidden), m_biases1(D_hidden),
    m_weights2(D_hidden * D_out), m_biases2(D_out),
    m_weights1_master(D_in * D_hidden), m_biases1_master(D_hidden),
    m_weights2_master(D_hidden * D_out), m_biases2_master(D_out),
    m_weights1_grad(D_in * D_hidden), m_biases1_grad(D_hidden),
    m_weights2_grad(D_hidden * D_out), m_biases2_grad(D_out),
    m_w1_m(D_in * D_hidden), m_w1_v(D_in * D_hidden),
    m_b1_m(D_hidden), m_b1_v(D_hidden),
    m_w2_m(D_hidden * D_out), m_w2_v(D_hidden * D_out),
    m_b2_m(D_out), m_b2_v(D_out)
{
    printf("Proposal Network constructed.\n");

    auto zero_out = [](CudaManagedBuffer<float>& buf) {
        if (buf.size() > 0) cudaMemset(buf.get(), 0, buf.nbytes());
    };

    // Zero out all gradient and optimizer state buffers
    zero_out(m_weights1_grad); zero_out(m_biases1_grad);
    zero_out(m_weights2_grad); zero_out(m_biases2_grad);
    zero_out(m_w1_m); zero_out(m_w1_v);
    zero_out(m_b1_m); zero_out(m_b1_v);
    zero_out(m_w2_m); zero_out(m_w2_v);
    zero_out(m_b2_m); zero_out(m_b2_v);

    printf("Initializing Proposal Network weights and biases...\n");
    const int n_threads = 256;
    
    // Init Layer 1
    dim3 grid_dim_w1((D_in * D_hidden + n_threads - 1) / n_threads);
    init_proposal_weights_kernel<<<grid_dim_w1, n_threads>>>(m_weights1.get(), D_in, D_hidden, seed);
    cudaMemset(m_biases1.get(), 0, m_biases1.nbytes());

    // Init Layer 2
    dim3 grid_dim_w2((D_hidden * D_out + n_threads - 1) / n_threads);
    init_proposal_weights_kernel<<<grid_dim_w2, n_threads>>>(m_weights2.get(), D_hidden, D_out, seed + 1);
    cudaMemset(m_biases2.get(), 0, m_biases2.nbytes());

    // Layer 1 Weights
    init_master_params_kernel<<<grid_dim_w1, n_threads>>>(m_weights1.get(), m_weights1_master.get(), m_weights1.size());
    // Layer 1 Biases
    init_master_params_kernel<<<1, n_threads>>>(m_biases1.get(), m_biases1_master.get(), m_biases1.size());
    // Layer 2 Weights
    init_master_params_kernel<<<grid_dim_w2, n_threads>>>(m_weights2.get(), m_weights2_master.get(), m_weights2.size());
    // Layer 2 Biases
    init_master_params_kernel<<<1, n_threads>>>(m_biases2.get(), m_biases2_master.get(), m_biases2.size());

    CHECK_CUDA_THROW(cudaDeviceSynchronize());
    printf("Proposal Network initialization complete.\n");
}

void ProposalNetwork::adam_update_and_zero_grad(
    float lr, 
    float beta1, float beta2, 
    float epsilon, int step, float l2_reg_weight, float grad_unscaler, cudaStream_t stream
) {
    auto update_buf = [&]( CudaManagedBuffer<float>& master_params,
                           CudaManagedBuffer<__half>& params, 
                           CudaManagedBuffer<float>& grads,
                           CudaManagedBuffer<float>& m, 
                           CudaManagedBuffer<float>& v
                        ) {
        if (params.size() == 0) return;
        const int n_threads = 256;
        const int grid_size = (params.size() + n_threads - 1) / n_threads;
        mlp_adam_update_kernel<<<grid_size, n_threads, 0, stream>>>(
            master_params.get(), params.get(), grads.get(), m.get(), v.get(),
            params.size(), lr, beta1, beta2, epsilon, step, l2_reg_weight, grad_unscaler
        );
    };

    update_buf(m_weights1_master, m_weights1, m_weights1_grad, m_w1_m, m_w1_v);
    update_buf(m_biases1_master, m_biases1, m_biases1_grad, m_b1_m, m_b1_v);  // Bug 20 fix
    update_buf(m_weights2_master, m_weights2, m_weights2_grad, m_w2_m, m_w2_v);
    update_buf(m_biases2_master, m_biases2, m_biases2_grad, m_b2_m, m_b2_v);  // Bug 20 fix
}


__global__ void forwardprop_softplus_kernel(int n_elements, __half* d_in_out)
 {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        d_in_out[idx] = hsoftplus(d_in_out[idx]);
    }
};



// In mlp.cu
void ProposalNetwork::forward(
    cublasHandle_t handle,
    cudaStream_t stream,
    int n_points,
    const __half* d_inputs,
    __half* d_outputs
) const {
    cublasSetStream(handle, stream);
    const __half alpha = __float2half(1.0f);
    const __half beta = __float2half(0.0f);
    const int threads = 256;

    // Temporary buffer for hidden layer activations
    CudaDeviceBuffer<__half> d_hidden(n_points * D_hidden);

    // --- Layer 1: C[n_points, D_hidden] = A[n_points, D_in] * B[D_in, D_hidden] ---
    cublasHgemm(handle, CUBLAS_OP_T, CUBLAS_OP_T,
                D_hidden, n_points, D_in,
                &alpha,
                m_weights1.get(), D_hidden,
                d_inputs, D_in,
                &beta,
                d_hidden.get(), D_hidden);


    // Add bias and apply ReLU
    dim3 grid_b1(((size_t)n_points * D_hidden + threads - 1) / threads);
    add_bias_and_relu_kernel<<<grid_b1, threads, 0, stream>>>(
        d_hidden.get(), m_biases1.get(), (size_t)n_points * D_hidden, D_hidden
    );

    // --- Layer 2: C[n_points, D_out] = A[n_points, D_hidden] * B[D_hidden, D_out] ---
    cublasHgemm(handle, CUBLAS_OP_T, CUBLAS_OP_T,
                D_out, n_points, D_hidden,
                &alpha,
                m_weights2.get(), D_out,
                d_hidden.get(), D_hidden,
                &beta,
                d_outputs, D_out);

    dim3 grid_b2(((size_t)n_points * D_out + threads - 1) / threads);
    add_bias_kernel<<<grid_b2, threads, 0, stream>>>(
        d_outputs, m_biases2.get(), (size_t)n_points * D_out, D_out
    );

    // --- Final Activation ---
    dim3 grid_act(((size_t)n_points * D_out + threads - 1) / threads);
    forwardprop_softplus_kernel<<<grid_act, threads, 0, stream>>>(
        (size_t)n_points * D_out, 
        d_outputs
    );
}



__global__ void backprop_softplus_kernel(
    int n_elements,
    const __half* d_incoming_grad, // dL/dy
    const __half* d_raw_logits,    // x (input to softplus)
    float* d_output_grad          // dL/dx
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        // Derivative of softplus(x) is sigmoid(x).
        // dL/dx = dL/dy * sigmoid(x)
        d_output_grad[idx] = __half2float(__hmul(d_incoming_grad[idx], hsigmoid(d_raw_logits[idx])));
    }
}


// In mlp.cu

void ProposalNetwork::backward(
    cublasHandle_t handle,
    cudaStream_t stream,
    int n_points,
    const __half* dL_d_density,
    const __half* d_inputs,
    const __half* d_hidden_activations,
    const __half* d_output_logits,
    float* d_grad_hash_features
) {
    // --- Setup ---
    cublasSetStream(handle, stream);
    const float alpha_fp32 = 1.0f;
    const float beta_fp32 = 1.0f; // Accumulate gradients
    const __half alpha_h = __float2half(1.0f);
    const __half beta_h_zero = __float2half(0.0f);
    const int threads = 256;

    // --- Temporary buffers ---
    CudaDeviceBuffer<float> d_grad_output_logits(n_points * D_out);
    CudaDeviceBuffer<float> d_grad_hidden(n_points * D_hidden);

    // --- 1. Backpropagate through final Softplus Activation ---
    dim3 grid_act(((size_t)n_points * D_out + threads - 1) / threads);
    backprop_softplus_kernel<<<grid_act, threads, 0, stream>>>(
        (size_t)n_points * D_out, dL_d_density, d_output_logits,
        d_grad_output_logits.get()
    );

    // --- 2. Backpropagate Layer 2 ---
    // C[D_hidden, D_out] = A[n_points, D_hidden]^T * B[n_points, D_out]
    cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        D_hidden, D_out, n_points,
        &alpha_fp32,
        d_hidden_activations, CUDA_R_16F, D_hidden,
        d_grad_output_logits.get(), CUDA_R_16F, D_out,
        &beta_fp32,
        m_weights2_grad.get(), CUDA_R_32F, D_out,       // FIX: Correct ldc
        CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );

    dim3 grid_b2((D_out + threads - 1) / threads);
    sum_bias_gradients_kernel<<<grid_b2, threads, 0, stream>>>(
        d_grad_output_logits.get(), m_biases2_grad.get(), n_points, D_out
    );

    // dL/d_hidden = dL/d_logits * weights2^T
    // C[n_points, D_hidden] = A[n_points, D_out] * B[D_hidden, D_out]^T
    cublasGemmEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_T,
        n_points, D_hidden, D_out,
        &alpha_h,
        d_grad_output_logits.get(), CUDA_R_16F, D_out,
        m_weights2.get(), CUDA_R_32F, D_out, // FIX: Correct ldb
        &beta_h_zero,
        d_grad_hidden.get(), CUDA_R_32F, D_hidden,
        CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );

    // --- 3. Backpropagate through Layer 1 Activation (ReLU) ---
    dim3 grid_relu_bwd(((size_t)n_points * D_hidden + threads - 1) / threads);
    backprop_relu_kernel<<<grid_relu_bwd, threads, 0, stream>>>(
        d_grad_hidden.get(), d_hidden_activations, (size_t)n_points * D_hidden
    );

    // --- 4. Backpropagate Layer 1 ---
    // C[D_in, D_hidden] = A[n_points, D_in]^T * B[n_points, D_hidden]
    cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        D_in, D_hidden, n_points,
        &alpha_fp32,
        d_inputs, CUDA_R_16F, D_in,
        d_grad_hidden.get(), CUDA_R_16F, D_hidden,
        &beta_fp32,
        m_weights1_grad.get(), CUDA_R_32F, D_hidden,           // FIX: Correct ldc
        CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );

    dim3 grid_b1((D_hidden + threads - 1) / threads);
    sum_bias_gradients_kernel<<<grid_b1, threads, 0, stream>>>(
        d_grad_hidden.get(), m_biases1_grad.get(), n_points, D_hidden
    );
    // dL/d_inputs = dL/d_hidden * weights1^T
    // C[n_points, D_in] = A[n_points, D_hidden] * B[D_in, D_hidden]^T
    cublasGemmEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_T,
        n_points, D_in, D_hidden,
        &alpha_fp32,
        d_grad_hidden.get(), CUDA_R_16F, D_hidden,
        m_weights1.get(), CUDA_R_32F, D_hidden, // FIX: Correct ldb
        &beta_h_zero,
        d_grad_hash_features, CUDA_R_32F, D_in,
        CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
}

// ===================================================================
// ================= PROPOSAL NETWORK — NEW METHODS (Run 76) =======
// ===================================================================

// Convert __half → float
static __global__ void half_to_float_kernel_prop(int n, const __half* src, float* dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

// WDL softplus gradient: dL/d_logit = dL/d_density * (1 - exp(-density))
static __global__ void wdl_softplus_grad_kernel(
    int n, const float* dL_d_density, const float* density, float* dL_d_logit
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dL_d_logit[i] = dL_d_density[i] * (1.f - expf(-density[i]));
}

// forward_train: like forward() but saves hidden activations and FP32 densities.
void ProposalNetwork::forward_train(
    cublasHandle_t handle,
    cudaStream_t stream,
    int n_points,
    const __half* d_inputs,
    __half* d_save_hidden,
    float*  d_densities_out
) const {
    cublasSetStream(handle, stream);
    const __half alpha = __float2half(1.0f);
    const __half beta  = __float2half(0.0f);
    const int threads  = 256;

    // Layer 1: hidden[n×D_h] = X[n×D_in] × W1[D_in×D_h]
    // Row-major → cuBLAS column-major: swap A↔B, swap m↔n.
    // lda = D_hidden (W1's row stride), ldb = D_in (X's row stride)  ← param 8 & 10 fixed
    cublasHgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                D_hidden, n_points, D_in,
                &alpha,
                m_weights1.get(), D_hidden,  // A = W1  (lda = D_hidden ≥ D_hidden ✓)
                d_inputs,         D_in,       // B = X   (ldb = D_in    ≥ D_in    ✓)
                &beta, d_save_hidden, D_hidden);

    dim3 g_h(((size_t)n_points * D_hidden + threads - 1) / threads);
    add_bias_and_relu_kernel<<<g_h, threads, 0, stream>>>(
        d_save_hidden, m_biases1.get(), (size_t)n_points * D_hidden, D_hidden
    );

    // Layer 2: logits[n×D_out] = hidden[n×D_h] × W2[D_h×D_out]
    // lda = D_out (W2's row stride), ldb = D_hidden (hidden's row stride)
    CudaDeviceBuffer<__half> d_logits(n_points * D_out);
    cublasHgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                D_out, n_points, D_hidden,
                &alpha,
                m_weights2.get(),  D_out,    // A = W2     (lda = D_out    ≥ D_out    ✓)
                d_save_hidden,     D_hidden,  // B = hidden (ldb = D_hidden ≥ D_hidden ✓)
                &beta, d_logits.get(), D_out);

    dim3 g_b2(((size_t)n_points * D_out + threads - 1) / threads);
    add_bias_kernel<<<g_b2, threads, 0, stream>>>(
        d_logits.get(), m_biases2.get(), (size_t)n_points * D_out, D_out
    );
    forwardprop_softplus_kernel<<<g_b2, threads, 0, stream>>>(
        (size_t)n_points * D_out, d_logits.get()
    );

    // Copy softplus outputs to FP32
    half_to_float_kernel_prop<<<g_b2, threads, 0, stream>>>(
        n_points * D_out, d_logits.get(), d_densities_out
    );
}

// backward_wdl: WDL backward using FP32 master weights (Bug 20 fix).
// Does NOT require raw pre-softplus logits — uses 1-exp(-density) identity.
void ProposalNetwork::backward_wdl(
    cublasHandle_t handle,
    cudaStream_t stream,
    int n_points,
    const float*  dL_d_density_fp32,
    const __half* d_inputs,
    const __half* d_hidden,
    const float*  d_densities,
    float*        d_grad_hash_features
) {
    cublasSetStream(handle, stream);
    const float alpha = 1.0f, beta_acc = 1.0f, beta_z = 0.0f;
    const int threads = 256;

    // 1. Softplus chain-rule: dL/d_logit = dL/d_density * (1 - exp(-density))
    CudaDeviceBuffer<float> d_grad_logit(n_points * D_out);
    dim3 g_l((n_points * D_out + threads - 1) / threads);
    wdl_softplus_grad_kernel<<<g_l, threads, 0, stream>>>(
        n_points * D_out, dL_d_density_fp32, d_densities, d_grad_logit.get()
    );

    // FP16→FP32 for uniform compute type in GemmEx (FP16×FP32 not supported).
    CudaDeviceBuffer<float> d_hidden_f32((size_t)n_points * D_hidden);
    CudaDeviceBuffer<float> d_inputs_f32((size_t)n_points * D_in);
    half_to_float_kernel_prop<<<((size_t)n_points*D_hidden+threads-1)/threads, threads,0,stream>>>(
        n_points*D_hidden, d_hidden, d_hidden_f32.get());
    half_to_float_kernel_prop<<<((size_t)n_points*D_in+threads-1)/threads, threads,0,stream>>>(
        n_points*D_in, d_inputs, d_inputs_f32.get());

    // All GemmEx calls use the identity: row-major M[R×C] = column-major M^T[C×R] lda=C.
    // For C_rm[M×N] = A_rm[M×K] × B_rm[K×N], cuBLAS computes:
    //   CUBLAS_OP_N, CUBLAS_OP_N, m=N, n=M, k=K, A=B_ptr lda=N, B=A_ptr ldb=K, C ldc=N

    // 2. dW2[D_h×D_out] += hidden^T[D_h×n] × grad_logit[n×D_out]
    //    → cuBLAS: m=D_out, n=D_h, k=n;
    //      A=grad_logit_cm[D_out×n] OP_N lda=D_out;
    //      B=hidden_cm[D_h×n]      OP_T ldb=D_h  (OP_T: stored as [D_h rows×n cols], ldb≥D_h ✓)
    //      C=dW2_cm[D_out×D_h]           ldc=D_out
    cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                 D_out, D_hidden, n_points, &alpha,
                 d_grad_logit.get(),        CUDA_R_32F, D_out,    // A, lda=D_out ✓
                 d_hidden_f32.get(),        CUDA_R_32F, D_hidden,  // B, ldb=D_h  ✓
                 &beta_acc,
                 m_weights2_grad.get(), CUDA_R_32F, D_out,
                 CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    dim3 g_b2((D_out + threads - 1) / threads);
    sum_bias_gradients_kernel<<<g_b2, threads, 0, stream>>>(
        d_grad_logit.get(), m_biases2_grad.get(), n_points, D_out
    );

    // 3. dL/d_hidden[n×D_h] = grad_logit[n×D_out] × W2_master^T[D_out×D_h]
    //    → cuBLAS: m=D_h, n=n, k=D_out;
    //      A=W2_master_cm[D_out×D_h] OP_T lda=D_out  (op=T gives [D_h×D_out]^T=[D_out×D_h]? NO)
    //    Actually: W2_master row-major[D_h×D_out] = cm[D_out×D_h] lda=D_out.
    //      OP_T on cm[D_out×D_h]: op(A)=[D_h×D_out] which is [m×k]=[D_h×D_out]✓
    //      lda must be ≥ k=D_out ✓
    //      B=grad_logit_cm[D_out×n] OP_N ldb=D_out ≥ k=D_out ✓
    //      C=grad_hidden_cm[D_h×n] ldc=D_h
    CudaDeviceBuffer<float> d_grad_hidden((size_t)n_points * D_hidden);
    cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                 D_hidden, n_points, D_out, &alpha,
                 m_weights2_master.get(), CUDA_R_32F, D_out,   // A, lda=D_out ✓
                 d_grad_logit.get(),      CUDA_R_32F, D_out,   // B, ldb=D_out ✓
                 &beta_z,
                 d_grad_hidden.get(), CUDA_R_32F, D_hidden,
                 CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // 4. ReLU backward
    dim3 g_r(((size_t)n_points * D_hidden + threads - 1) / threads);
    backprop_relu_kernel<<<g_r, threads, 0, stream>>>(
        d_grad_hidden.get(), d_hidden, (size_t)n_points * D_hidden
    );

    // 5. dW1[D_in×D_h] += inputs^T[D_in×n] × grad_hidden[n×D_h]
    //    → cuBLAS: m=D_h, n=D_in, k=n;
    //      A=grad_hidden_cm[D_h×n] OP_N lda=D_h  ✓
    //      B=inputs_cm[D_in×n]     OP_T ldb=D_in ≥ D_in ✓
    //      C=dW1_cm[D_h×D_in] ldc=D_h
    cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                 D_hidden, D_in, n_points, &alpha,
                 d_grad_hidden.get(), CUDA_R_32F, D_hidden,   // A, lda=D_h  ✓
                 d_inputs_f32.get(),  CUDA_R_32F, D_in,       // B, ldb=D_in ✓
                 &beta_acc,
                 m_weights1_grad.get(), CUDA_R_32F, D_hidden,
                 CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    dim3 g_b1((D_hidden + threads - 1) / threads);
    sum_bias_gradients_kernel<<<g_b1, threads, 0, stream>>>(
        d_grad_hidden.get(), m_biases1_grad.get(), n_points, D_hidden
    );

    // 6. dL/d_inputs[n×D_in] = grad_hidden[n×D_h] × W1_master^T[D_h×D_in]
    //    → cuBLAS: m=D_in, n=n, k=D_h;
    //      A=W1_master_cm[D_h×D_in] OP_T lda=D_h  ≥ k=D_h ✓
    //      B=grad_hidden_cm[D_h×n]  OP_N ldb=D_h  ≥ k=D_h ✓
    //      C=inputs_grad_cm[D_in×n] ldc=D_in
    cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                 D_in, n_points, D_hidden, &alpha,
                 m_weights1_master.get(), CUDA_R_32F, D_hidden,  // A, lda=D_h ✓
                 d_grad_hidden.get(),     CUDA_R_32F, D_hidden,  // B, ldb=D_h ✓
                 &beta_z,
                 d_grad_hash_features, CUDA_R_32F, D_in,
                 CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

// ===================================================================
// ================= PROPOSAL NETWORK IMPLEMENTATION =================
// ===================================================================