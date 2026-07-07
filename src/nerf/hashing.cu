#include "../../include/nerf/hashing.cuh"
#include "../../include/nerf/occupancy_grid.cuh"

#include <cuda_fp16.h>

// =============================================================================
// REMOVED: Run 82-84 Hash-Level TV Regularisation kernels (tv_read_level,
// tv_scatter_level, accumulate_tv_gradients_kernel). Disabled after Run 84 —
// TV at levels 12-15 caused 55% occ equilibrium vs. 18% without TV.
// Run 118: Spatial position-space TV also removed — smoothed hash features
// but MLP compensated with large Jacobian; popcorn artifact persisted.
// =============================================================================




void HashTable::release_optimizer_states() {
    printf("Releasing HashTable optimizer states and gradient buffers...\n");

    // Release the Adam optimizer state buffers
    // all_momentum.free();
    // all_variance.free();

    // Release the buffers for gradients and other training-only helpers
    // all_sum_grads.free();
    // all_counts.free();
    // all_locks.free();
}



__global__ void initialize_hash_entries_kernel(
    __half2* table, size_t n_elements, 
    unsigned long long seed
) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_half_elements = n_elements * 4;

    if (idx >= n_elements) return;


    // Initialize cuRAND state for each thread
    curandState_t state;
    curand_init(seed, idx, 0, &state);

    // Uniform distribution
    // CRITICAL FIX: Increased from 1e-4f to 1e-2f
    // 1e-4 caused hash features to be too small (~1e-5 after trilinear interpolation)
    // This made gradients back to hash table tiny (0.1 vs 37 for MLP)
    // Instant-NGP paper uses 1e-2 for hash table initialization
    const float scale = 1e-2f;
    float val1 = (curand_uniform(&state) * 2.0f - 1.0f) * scale;
    float val2 = (curand_uniform(&state) * 2.0f - 1.0f) * scale;
    

    // Store as half-precision float
    table[idx] = __floats2half2_rn(val1, val2);
}


__global__ void copy_half2_to_float2_kernel(
    const __half2* src, float2* dst, size_t n
){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float2 val = __half22float2(src[idx]);
        dst[idx] = val;
    }
};







__global__ void adam_update_kernel(
    DeviceHashTableAccessor* table,
    float lr,
    float beta1,
    float beta2,
    float epsilon,
    int step,
    float grad_unscaler
) {
    const int buffer_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int level_idx = blockIdx.y;

    if (level_idx >= table->L) return;
    
    hash_level* level = &(table->d_levels_array[level_idx]);
    const int total_float2s_in_level = level->T * (F_val / 2);

    if (buffer_idx >= total_float2s_in_level) return;

    // Normalize gradients by batch size to get AVERAGE gradient per sample
    // This prevents hash collision artifacts and keeps Adam momentum/variance stable
    // Division happens in double precision to avoid underflow (grad ~1e-6, batch ~262k)
    float2 grad;
    grad.x = (float)((double)level->sum_grad[buffer_idx].x / (double)grad_unscaler);
    grad.y = (float)((double)level->sum_grad[buffer_idx].y / (double)grad_unscaler);

    // Per-entry gradient clamp: prevents catastrophic spikes on individual
    // hash entries (observed hash norm jumping 40× in one step at step 3480).
    // Normal accumulated gradients are ~1e-5 to 1e-3; spikes reach 0.01-1.0.
    // Clamp at 1e-2 per component to pass normal gradients but block spikes.
    constexpr float MAX_GRAD = 1e-2f;
    grad.x = fmaxf(fminf(grad.x, MAX_GRAD), -MAX_GRAD);
    grad.y = fmaxf(fminf(grad.y, MAX_GRAD), -MAX_GRAD);

    float2 p_curr = level->master[buffer_idx];

    float2 m_prev = level->momentum[buffer_idx];
    float2 v_prev = level->variance[buffer_idx];

    float2 m_new = beta1 * m_prev + (1.f - beta1) * grad;
    float2 v_new = beta2 * v_prev + (1.f - beta2) * (grad * grad);

    level->momentum[buffer_idx] = m_new;
    level->variance[buffer_idx] = v_new;

    float t = (float) step;
    float m_hat_x = m_new.x / (1.f - powf(beta1, t));
    float m_hat_y = m_new.y / (1.f - powf(beta1, t));
    float v_hat_x = v_new.x / (1.f - powf(beta2, t));
    float v_hat_y = v_new.y / (1.f - powf(beta2, t));

    float2 update_step = make_float2(
        lr * m_hat_x / (sqrtf(v_hat_x) + epsilon),
        lr * m_hat_y / (sqrtf(v_hat_y) + epsilon)
    );

    p_curr.x -= update_step.x;
    p_curr.y -= update_step.y;
    
    level->master[buffer_idx] = p_curr;
    level->entries[buffer_idx] = __floats2half2_rn(p_curr.x, p_curr.y);
}







__global__ void zero_hash_gradients_kernel(DeviceHashTableAccessor* table) {
    // DEBUG
    // if (threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0) {
    //     printf("zero_grad kernel: T=%d, zeroing sum_grad at %p, entries at %p\n",
    //         table->d_levels_array[0].T,
    //         table->d_levels_array[0].sum_grad,
    //         table->d_levels_array[0].entries);
    // }
    // DEBUG
    const int entry_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int level_idx = blockIdx.y;
    if (level_idx >= table->L) return;
    hash_level* level = &(table->d_levels_array[level_idx]);
    if (entry_idx >= level->T) return;

    const int n_float2_per_entry = F_val / 2;
    for (int i = 0; i < n_float2_per_entry; ++i) {
        int buffer_idx = entry_idx * n_float2_per_entry + i;
        level->sum_grad[buffer_idx] = make_float2(0.0f, 0.0f);
    }
}




__global__ void l2_regularization_grad_kernel(
    size_t n_elements_float2,   // Total number of float2 parameters
    const float2* master_params,  // The master FP32 weights to regularize
    float2* sum_grads,            // The gradient buffer to add to
    float weight                  // The l2_reg_weight
) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements_float2) return;

    // Read the master parameter
    const float2 p = master_params[idx];

    // The gradient of (weight * ||p||^2) w.r.t. p is (2 * weight * p).
    // So for each component p_i, the gradient is 2 * weight * p_i.
    const float grad_x = 2.0f * weight * p.x;
    const float grad_y = 2.0f * weight * p.y;
    
    // Atomically add the regularization gradient to the existing gradient buffer.
    // This is safe even if other kernels are writing to sum_grads.
    atomicAdd(&sum_grads[idx].x, grad_x);
    atomicAdd(&sum_grads[idx].y, grad_y);
}


void HashTable::adam_update(
    DeviceHashTableAccessor* table_acc, // Note: This isn't strictly needed for L2 reg, but is for the Adam kernel
    float lr, 
    float beta1, 
    float beta2, float epsilon,
    int step, float l2_reg_weight,
    cudaStream_t stream,
    int batch_size
) {
    // --- L2 Regularization Step ---
    // Only apply regularization if the weight is positive.
    if (l2_reg_weight > 0.0f) {
        // The total number of float2 parameters is the size of the master parameter buffer.
        const size_t n_params_float2 = this->all_master_params.size();
        if (n_params_float2 == 0) return; // Nothing to do

        // Standard CUDA launch configuration
        const int threads = 256;
        const int blocks = (n_params_float2 + threads - 1) / threads;

        // Launch the L2 regularization kernel.
        // It directly adds its gradient contribution to the `all_sum_grads` buffer.
        l2_regularization_grad_kernel<<<blocks, threads, 0, stream>>>(
            n_params_float2,
            this->all_master_params.get(), // Pointer to the FP32 master weights
            this->all_sum_grads.get(),     // Pointer to the FP32 gradients
            l2_reg_weight
        );
    }
    // Launch the main Adam update kernel as before.
    dim3 block_dim_adam(256);
    const int n_float2s_per_level = this->T_per_level * (F_val / 2);
    dim3 grid_dim_adam(
        (n_float2s_per_level + block_dim_adam.x - 1) / block_dim_adam.x,
        this->L // One grid block in Y dimension for each level
    );

    float grad_unscaler = (float)batch_size;
    adam_update_kernel<<<grid_dim_adam, block_dim_adam, 0, stream>>>(
        table_acc,
        lr, beta1, beta2, epsilon, step, grad_unscaler
    );

    CHECK_CUDA_THROW(cudaGetLastError());
}


void HashTable::zero_grad(cudaStream_t stream) {
    CHECK_CUDA_THROW(cudaMemsetAsync(
        this->all_sum_grads.get(), 
        0, 
        this->all_sum_grads.nbytes(), 
        stream
    ));
    CHECK_CUDA_THROW(cudaGetLastError());
}








