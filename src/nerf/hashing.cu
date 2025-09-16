#include "../../include/nerf/hashing.cuh"
#include "../../include/nerf/occupancy_grid.cuh"

#include <curand_kernel.h>
#include <cuda_fp16.h>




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
    const float scale = 1e-4f; // * sqrtf(static_cast<float>(F_val))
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



// =====================================================
//      TV LOSS KERNELS
// =====================================================


__global__ void calculate_density_tv_loss_kernel(
    const float* density_grid,  // 3D density grid
    int3 resolution,
    float* tv_loss
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (x >= resolution.x - 1 || y >= resolution.y - 1 || z >= resolution.z - 1) return;
    
    int idx = x + y * resolution.x + z * resolution.x * resolution.y;
    
    float d_curr = density_grid[idx];
    float d_x = density_grid[idx + 1];
    float d_y = density_grid[idx + resolution.x];
    float d_z = density_grid[idx + resolution.x * resolution.y];
    
    float tv = pow(d_curr - d_x, 2) + pow(d_curr - d_y, 2) + pow(d_curr - d_z, 2);
    atomicAdd(tv_loss, tv);
}

// Helper function to convert __half array to float array inside the kernel
__device__ inline void h2_to_f_array(const __half2* src, float* dest, int n_half2) {
    for (int i = 0; i < n_half2; ++i) {
        float2 f = __half22float2(src[i]);
        dest[i * 2 + 0] = f.x;
        dest[i * 2 + 1] = f.y;
    }
}

__global__ void calculate_tv_grad_kernel(
    DeviceHashTableAccessor* table,
    int level_idx,
    int res, // Grid resolution for this level
    float tv_loss_weight,
    float* d_total_tv_loss
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_elements = res * res * res;
    if (idx >= n_elements) return;

    // Decode 1D index to 3D grid coordinate
    const int x = idx % res;
    const int y = (idx / res) % res;
    const int z = idx / (res * res);
    const float3 pos_self = make_float3((float)x, (float)y, (float)z);

    // Temp buffers for features and gradients
    __half features_h[F_val];
    float features_self[F_val];
    float features_neighbor[F_val];
    float grad_buffer[F_val];

    // Get features for the current point
    table->encode(pos_self, features_h);
    h2_to_f_array(reinterpret_cast<__half2*>(features_h), features_self, F_val / 2);

    float total_loss_for_thread = 0.0f;

    // --- Neighbor in +X dimension ---
    if (x + 1 < res) {
        const float3 pos_neighbor = make_float3((float)(x + 1), (float)y, (float)z);
        table->encode(pos_neighbor, features_h);
        h2_to_f_array(reinterpret_cast<__half2*>(features_h), features_neighbor, F_val / 2);

        for (int i = 0; i < F_val; ++i) {
            float diff = features_self[i] - features_neighbor[i];
            total_loss_for_thread += diff * diff;
            grad_buffer[i] = tv_loss_weight * 2.0f * diff;
        }
        table->add_grid_gradients(pos_self, grad_buffer);

        for (int i = 0; i < F_val; ++i) grad_buffer[i] = -grad_buffer[i];
        table->add_grid_gradients(pos_neighbor, grad_buffer);
    }

    // --- Neighbor in +Y dimension ---
    if (y + 1 < res) {
        const float3 pos_neighbor = make_float3((float)x, (float)(y + 1), (float)z);
        table->encode(pos_neighbor, features_h);
        h2_to_f_array(reinterpret_cast<__half2*>(features_h), features_neighbor, F_val / 2);

        for (int i = 0; i < F_val; ++i) {
            float diff = features_self[i] - features_neighbor[i];
            total_loss_for_thread += diff * diff;
            grad_buffer[i] = tv_loss_weight * 2.0f * diff;
        }
        table->add_grid_gradients(pos_self, grad_buffer);
        
        for (int i = 0; i < F_val; ++i) grad_buffer[i] = -grad_buffer[i];
        table->add_grid_gradients(pos_neighbor, grad_buffer);
    }

    // --- Neighbor in +Z dimension ---
    if (z + 1 < res) {
        const float3 pos_neighbor = make_float3((float)x, (float)y, (float)(z + 1));
        table->encode(pos_neighbor, features_h);
        h2_to_f_array(reinterpret_cast<__half2*>(features_h), features_neighbor, F_val / 2);
        
        for (int i = 0; i < F_val; ++i) {
            float diff = features_self[i] - features_neighbor[i];
            total_loss_for_thread += diff * diff;
            grad_buffer[i] = tv_loss_weight * 2.0f * diff;
        }
        table->add_grid_gradients(pos_self, grad_buffer);

        for (int i = 0; i < F_val; ++i) grad_buffer[i] = -grad_buffer[i];
        table->add_grid_gradients(pos_neighbor, grad_buffer);
    }

    if (total_loss_for_thread > 0.f) {
        atomicAdd(d_total_tv_loss, total_loss_for_thread);
    }
}

__global__ void calculate_tv_grad_kernel_(
    DeviceHashTableAccessor* table,
    float tv_loss_weight,
    float* d_total_tv_loss
) {
    // This idx now correctly represents a unique float2 feature pair in the grid
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int level_idx = blockIdx.y;

    if (level_idx >= table->L) {
        return;
    }

    hash_level* level = &(table->d_levels_array[level_idx]);
    const int n_float2_per_entry = F_val / 2; // F_val is likely 2, making this 1.
    const int total_float2_in_level = level->T * n_float2_per_entry;
    
    // Boundary check to prevent reading past the end of the array
    if (idx >= total_float2_in_level - 1) {
        return;
    }
    
    if (tv_loss_weight > 0.0f) {
        // MODIFICATION: The incorrect 'for' loop has been removed.
        // Each thread now executes this logic only once for its assigned feature pair.

        // Fetch the current feature vector's values (from the FP32 master parameters)
        float2 p_curr = level->master[idx];
        float2 p_next = level->master[idx + 1];

        float2 diff = p_curr - p_next;

        // MODIFICATION: Use a much smaller, more conservative clipping value to start.
        // This prevents explosive gradients. Tune this value as needed.
        const float max_tv_grad = 0.001f;
        diff.x = fmaxf(-max_tv_grad, fminf(max_tv_grad, diff.x));
        diff.y = fmaxf(-max_tv_grad, fminf(max_tv_grad, diff.y));
        
        float loss = diff.x * diff.x + diff.y * diff.y;

        if (loss > 0.f) {
            atomicAdd(d_total_tv_loss, loss);
        }

        // The weight is applied AFTER clipping the gradient direction
        const float2 grad_update = make_float2(tv_loss_weight * diff.x, tv_loss_weight * diff.y);

        // Add the gradient of the TV loss to the rendering loss gradient
        atomicAdd(&level->sum_grad[idx].x, grad_update.x);
        atomicAdd(&level->sum_grad[idx].y, grad_update.y);

        // The neighbor gets the opposite gradient
        atomicAdd(&level->sum_grad[idx + 1].x, -grad_update.x);
        atomicAdd(&level->sum_grad[idx + 1].y, -grad_update.y);
    }
}


// =====================================================
//      TV LOSS KERNELS
// =====================================================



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

    // In adam_update_kernel, before the threshold check:
    if (buffer_idx == 0 && level_idx == 0 && step <= 3) {
        printf("\n=== HASH GRADIENT ACCUMULATION [step=%d] ===\n", step);
        for (int i = 0; i < 10; i++) {
            float2 g = level->sum_grad[i];
            printf("  Entry[%d]: raw_grad=(%.9f, %.9f), unscaled=(%.9f, %.9f)\n", 
                   i, g.x, g.y, g.x/grad_unscaler, g.y/grad_unscaler);
        }
        printf("=================================================\n\n");
    }

    // ========== NEW: Find first non-zero gradient ==========
    // Only first thread of first block does this search
    if (buffer_idx == 0 && level_idx == 0 && step <= 3) {
        printf("\n=== HASH GRADIENT SEARCH [step=%d, level=%d] ===\n", step, level_idx);
        int found_count = 0;
        for (int i = 0; i < 1000 && found_count < 5; i++) {
            if (i >= total_float2s_in_level) break;
            
            float2 test_grad = level->sum_grad[i] / grad_unscaler;
            float grad_mag = sqrtf(test_grad.x * test_grad.x + test_grad.y * test_grad.y);
            
            if (grad_mag > 1e-6f) {
                float2 test_p = level->master[i];
                printf("  Entry[%d]: grad=(%.6f, %.6f), mag=%.6f, param=(%.6f, %.6f)\n", 
                       i, test_grad.x, test_grad.y, grad_mag, test_p.x, test_p.y);
                found_count++;
            }
        }
        if (found_count == 0) {
            printf("  WARNING: No non-zero gradients found in first 1000 entries!\n");
        }
        printf("=================================================\n\n");
    }
    // ========== END NEW CODE ==========

    // Original update logic
    // CRITICAL FIX: DO NOT divide by grad_unscaler (batch_size) - gradients already per-ray averaged
    // Dividing here makes gradients 1000x too small, causing training instability
    float2 grad = level->sum_grad[buffer_idx];
    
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

    float2 p_curr = level->master[buffer_idx];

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








