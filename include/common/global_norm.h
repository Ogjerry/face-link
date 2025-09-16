#ifndef GLOBAL_NORM_H
#define GLOBAL_NORM_H

#include <thrust/transform_reduce.h>
#include <thrust/functional.h>
#include <thrust/device_ptr.h>
#include <thrust/transform.h>
#include <cublas_v2.h>

#include "../nerf/mlp.cuh"
#include "../nerf/hashing.cuh"
#include <cub/cub.cuh> 

template <typename T>
struct square {
    __host__ __device__ T operator() (const T& x) const {
        return x * x;
    }
};

// Generic kernel to apply a calculated scale factor to any buffer
template <typename T>
__global__ void scale_gradients_kernel(T* grads, size_t num_elements, const float* d_scale_factor) {
    float scale = *d_scale_factor;
    // Optimization: If scale is 1.0 (no clipping), we could skip, but multiplication is fast.
    // If scale is 0.0 (NaN detected), this safely zeros the gradients.
    
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        grads[idx] *= scale;
    }
};

// Computes the single global scale factor based on combined norms
__global__ void calculate_global_scale_kernel(
    const float* d_mlp_sum_sq, 
    const float* d_hash_sum_sq, 
    float* d_scale_factor, 
    float clip_threshold
) {
    float mlp_sq = *d_mlp_sum_sq;
    float hash_sq = *d_hash_sum_sq;
    float total_norm = sqrtf(mlp_sq + hash_sq);

    // Debug: Print norms to track explosion
    static int print_counter = 0;
    if (threadIdx.x == 0 && (++print_counter % 50 == 0)) {
        printf("DEBUG: Total Norm: %.2f (MLP: %.2f, Hash: %.2f) | Threshold: %.2f | Scale: %.4f\n",
               total_norm, sqrtf(mlp_sq), sqrtf(hash_sq), clip_threshold,
               (total_norm > clip_threshold) ? (clip_threshold / (total_norm + 1e-6f)) : 1.0f);
    }

    // 1. NaN/Inf Safety Check
    if (isnan(total_norm) || isinf(total_norm)) {
        printf("!!! WARNING: Gradient Norm is NaN/Inf. Zeroing gradients to save training.\n");
        *d_scale_factor = 0.0f;
        return;
    }

    // 2. Global Clipping Logic
    if (total_norm > clip_threshold) {
        *d_scale_factor = clip_threshold / (total_norm + 1e-6f);
    } else {
        *d_scale_factor = 1.0f;
    }
};

struct GradClippingWorkspace {
    float* d_mlp_sum_sq = nullptr;
    float* d_hash_sum_sq = nullptr;
    float* d_scale_factor = nullptr;
    void* d_temp_storage = nullptr;
    size_t temp_storage_bytes = 0;
};

inline void allocate_grad_clipping_workspace(
    MLP* mlp, 
    HashTable* hash_table, 
    GradClippingWorkspace& workspace, 
    cudaStream_t stream
) {
    CHECK_CUDA_THROW(cudaMalloc(&workspace.d_mlp_sum_sq, sizeof(float)));
    CHECK_CUDA_THROW(cudaMalloc(&workspace.d_hash_sum_sq, sizeof(float)));
    CHECK_CUDA_THROW(cudaMalloc(&workspace.d_scale_factor, sizeof(float)));

    size_t n_mlp = mlp->all_gradients_size_in_elements();
    size_t n_hash = hash_table->gradients_count_floats();

    // Determine temporary storage size for CUB reductions
    size_t mlp_bytes = 0;
    size_t hash_bytes = 0;
    cub::DeviceReduce::Reduce(nullptr, mlp_bytes, (float*)nullptr, (float*)nullptr, n_mlp, thrust::plus<float>(), 0.0f, stream);
    cub::DeviceReduce::Reduce(nullptr, hash_bytes, (float*)nullptr, (float*)nullptr, n_hash, thrust::plus<float>(), 0.0f, stream);
    
    workspace.temp_storage_bytes = std::max(mlp_bytes, hash_bytes);
    CHECK_CUDA_THROW(cudaMalloc(&workspace.d_temp_storage, workspace.temp_storage_bytes));
}

inline void free_grad_clipping_workspace(GradClippingWorkspace& workspace) {
    if (workspace.d_mlp_sum_sq) cudaFree(workspace.d_mlp_sum_sq);
    if (workspace.d_hash_sum_sq) cudaFree(workspace.d_hash_sum_sq);
    if (workspace.d_scale_factor) cudaFree(workspace.d_scale_factor);
    if (workspace.d_temp_storage) cudaFree(workspace.d_temp_storage);
}

inline void clip_gradients_by_global_norm(
    MLP* mlp,
    HashTable* hash_table,
    float clip_threshold,
    cudaStream_t stream,
    GradClippingWorkspace& workspace,
    cublasHandle_t cublas_handle
) {
    // 1. Setup Pointers
    float* d_mlp_grads = mlp->all_gradients_ptr();
    size_t n_mlp = mlp->all_gradients_size_in_elements();

    // Hash table stores float2, but we treat it as float array for norm calculation
    float* d_hash_grads = (float*)hash_table->gradients();
    size_t n_hash = hash_table->gradients_count_floats();

    // 2. Set cuBLAS to use our stream
    cublasSetStream(cublas_handle, stream);

    // 3. Compute L2 norms using cuBLAS (much more reliable than CUB transform iterators)
    float h_mlp_norm = 0.0f;
    float h_hash_norm = 0.0f;

    if (n_mlp > 0) {
        cublasSnrm2(cublas_handle, n_mlp, d_mlp_grads, 1, &h_mlp_norm);
    }

    if (n_hash > 0) {
        cublasSnrm2(cublas_handle, n_hash, d_hash_grads, 1, &h_hash_norm);
    }

    // cublasSnrm2 returns result to host synchronously, so we can use it immediately
    float total_norm = sqrtf(h_mlp_norm * h_mlp_norm + h_hash_norm * h_hash_norm);

    // Debug: Print norms to track explosion
    static int print_counter = 0;
    if (++print_counter % 50 == 0) {
        printf("DEBUG: Total Norm: %.2f (MLP: %.2f, Hash: %.2f) | Threshold: %.2f | Scale: %.4f\n",
               total_norm, h_mlp_norm, h_hash_norm, clip_threshold,
               (total_norm > clip_threshold) ? (clip_threshold / (total_norm + 1e-6f)) : 1.0f);
    }

    // 4. Calculate scale factor on CPU (simpler and more reliable)
    float scale_factor = 1.0f;

    // NaN/Inf Safety Check
    if (isnan(total_norm) || isinf(total_norm)) {
        printf("!!! WARNING: Gradient Norm is NaN/Inf. Zeroing gradients to save training.\n");
        scale_factor = 0.0f;
    } else if (total_norm > clip_threshold) {
        scale_factor = clip_threshold / (total_norm + 1e-6f);
    }

    // 5. Copy scale factor to device
    cudaMemcpyAsync(workspace.d_scale_factor, &scale_factor, sizeof(float), cudaMemcpyHostToDevice, stream);

    // 6. Apply Scale to MLP
    if (n_mlp > 0) {
        const int threads = 256;
        int mlp_blocks = (n_mlp + threads - 1) / threads;
        scale_gradients_kernel<<<mlp_blocks, threads, 0, stream>>>(
            d_mlp_grads, n_mlp, workspace.d_scale_factor
        );
    }

    // 7. Apply Scale to Hash
    if (n_hash > 0) {
        const int threads = 256;
        int hash_blocks = (n_hash + threads - 1) / threads;
        scale_gradients_kernel<<<hash_blocks, threads, 0, stream>>>(
            d_hash_grads, n_hash, workspace.d_scale_factor
        );
    }
}

#endif // GLOBAL_NORM_H