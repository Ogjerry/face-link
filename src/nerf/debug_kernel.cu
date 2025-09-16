// ============================================================================
// INSTANT-NGP DEBUGGING VISUALIZATION SYSTEM
// Add this to a new file: src/nerf/debug_kernels.cu
// ============================================================================

#include "../../include/nerf/debug_kernels.cuh"
#include "../../include/nerf/mlp.cuh"
#include "../../include/nerf/hashing.cuh"
#include "../../include/nerf/renderer.cuh"
#include "../../include/dataset/dataset.cuh"
#include <stdio.h>

// ============================================================================
// 1. HASH ENCODING SPATIAL VARIATION CHECK
// ============================================================================

__global__ void debug_hash_spatial_variation_kernel(
    DeviceHashTableAccessor table_acc,
    float3* test_positions,
    int n_positions
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_positions) return;
    
    __half features[MLP::D_in];
    table_acc.encode(test_positions[idx], features);
    
    // Calculate feature statistics
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int i = 0; i < MLP::D_in; i++) {
        float f = __half2float(features[i]);
        sum += f;
        sum_sq += f * f;
    }
    float mean = sum / MLP::D_in;
    float variance = (sum_sq / MLP::D_in) - (mean * mean);
    
    printf("Position %d: (%.3f, %.3f, %.3f) -> mean=%.6f, std=%.6f, first_4=[%.6f, %.6f, %.6f, %.6f]\n",
           idx,
           test_positions[idx].x, test_positions[idx].y, test_positions[idx].z,
           mean, sqrtf(variance),
           __half2float(features[0]), __half2float(features[1]),
           __half2float(features[2]), __half2float(features[3]));
}

void check_hash_encoding_spatial_variation(cudaStream_t stream, HashTable* host_hash_table) {
    printf("\n=== HASH ENCODING SPATIAL VARIATION TEST ===\n");
    float3 h_positions[5] = {
        {0.0f, 0.0f, 0.0f}, {0.5f, 0.5f, 0.5f}, {-0.5f, -0.5f, -0.5f},
        {0.1f, 0.2f, 0.3f}, {-0.3f, 0.4f, -0.2f}
    };
    CudaDeviceBuffer<float3> d_positions(5);
    CHECK_CUDA_THROW(cudaMemcpyAsync(
        d_positions.get(), 
        h_positions, 
        5 * sizeof(float3), 
        cudaMemcpyHostToDevice, 
        stream
    ));

    DeviceHashTableAccessor* d_accessor_ptr = host_hash_table->get_device_accessor();
    DeviceHashTableAccessor h_accessor;
    cudaMemcpy(&h_accessor, d_accessor_ptr, sizeof(DeviceHashTableAccessor), cudaMemcpyDeviceToHost);
    
    debug_hash_spatial_variation_kernel<<<1, 5, 0, stream>>>(h_accessor, d_positions.get(), 5);

    cudaStreamSynchronize(stream);
    printf("===========================================\n\n");
}

// ============================================================================
// 2. MLP GRADIENT FLOW VISUALIZATION (SORT-AWARE VERSION)
// ============================================================================
__global__ void debug_gradient_flow_kernel(
    const RayCompactInfo* d_ray_info,
    const TIndexPair* d_final_sorted_tpairs,
    const float* dL_d_density,
    const float* dL_d_color,
    const float* dL_d_hash_features,
    const __half* d_all_raw_densities
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    printf("\n=== GRADIENT FLOW CHECK (First 10 Sorted Samples of Ray 0) ===\n");
    
    RayCompactInfo info = d_ray_info[0];
    if (info.n_samples == 0) {
        printf("  Ray 0 has no samples.\n");
        return;
    }

    for (int i = 0; i < min(10, info.n_samples); i++) {
        const int sorted_idx = info.sample_start_idx + i;
        const uint32_t original_idx = d_final_sorted_tpairs[sorted_idx].original_idx;

        printf("Sorted Sample %d (original_idx=%u):\n", i, original_idx);
        printf("  Raw density: %.6f\n", __half2float(d_all_raw_densities[original_idx]));
        printf("  dL/d_density: %.6f\n", dL_d_density[original_idx]);
        
        float hash_grad_norm = 0.0f;
        for (int j = 0; j < MLP::D_in; j++) {
            hash_grad_norm += powf(dL_d_hash_features[original_idx * MLP::D_in + j], 2.f);
        }
        printf("  Hash grad L2 norm: %.6f\n", sqrtf(hash_grad_norm));
    }
    printf("===============================================================\n\n");
}

// ============================================================================
// 3. MLP ACTIVATION STATISTICS (UNCHANGED GLOBAL VERSION)
// ============================================================================
__global__ void debug_mlp_activations_kernel(
    int n_points,
    const __half* d_input_features,
    const __half* d_hidden1,
    const __half* d_density_out,
    const __half* d_color_out // This can be nullptr if not needed
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    
    printf("\n=== MLP ACTIVATION STATISTICS (Global Batch) ===\n");
    
    // Check input diversity from the start of the global buffer
    float input_min = 1e10f, input_max = -1e10f;
    for (int i = 0; i < min(100, n_points * MLP::D_in); i++) {
        float val = __half2float(d_input_features[i]);
        input_min = fminf(input_min, val);
        input_max = fmaxf(input_max, val);
    }
    printf("Input features: min=%.6f, max=%.6f, range=%.6f\n", 
           input_min, input_max, input_max - input_min);
    
    // Check hidden layer diversity from the start of the global buffer
    float h1_min = 1e10f, h1_max = -1e10f;
    int h1_zeros = 0;
    for (int i = 0; i < min(100, n_points * MLP::D_hidden); i++) {
        float val = __half2float(d_hidden1[i]);
        h1_min = fminf(h1_min, val);
        h1_max = fmaxf(h1_max, val);
        if (val == 0.0f) h1_zeros++;
    }
    printf("Hidden layer 1: min=%.6f, max=%.6f, zeros=%d/100, active=%.1f%%\n",
           h1_min, h1_max, h1_zeros, 100.0f * (100 - h1_zeros) / 100.0f);

    printf("============================================\n\n");
}

// ============================================================================
// 4. HASH TABLE ENTRY STATISTICS
// ============================================================================

__global__ void debug_hash_table_stats_kernel(
    DeviceHashTableAccessor table_acc,
    int level_idx
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    
    const hash_level& level = table_acc.d_levels_array[level_idx];
    
    printf("\n=== HASH TABLE LEVEL %d STATISTICS ===\n", level_idx);
    printf("Resolution N_l: %d\n", level.N_l);
    printf("Table size T: %d\n", level.T);
    printf("Feature dim F: %d\n", level.F);
    
    // Sample first 20 entries
    float min_val = 1e10f, max_val = -1e10f;
    float sum = 0.0f;
    int n_sampled = min(20, level.T);
    
    for (int i = 0; i < n_sampled; i++) {
        float2 val = __half22float2(level.entries[i]);
        min_val = fminf(min_val, fminf(val.x, val.y));
        max_val = fmaxf(max_val, fmaxf(val.x, val.y));
        sum += val.x + val.y;
    }
    
    printf("First %d entries: min=%.6f, max=%.6f, mean=%.6f\n",
           n_sampled, min_val, max_val, sum / (n_sampled * 2));
    
    // Print first 5 entries explicitly
    printf("First 5 entries:\n");
    for (int i = 0; i < min(5, level.T); i++) {
        float2 val = __half22float2(level.entries[i]);
        printf("  [%d]: (%.6f, %.6f)\n", i, val.x, val.y);
    }
    
    printf("======================================\n\n");
}



void DebugVisualizer::run_all_checks(
    cudaStream_t stream,
    DeviceHashTableAccessor* table_acc,
    HashTable* host_hash_table,
    int n_total_samples,
    const RendererWorkspace* ws
)
     {
        printf("\n");
        printf("╔════════════════════════════════════════════════════════╗\n");
        printf("║     INSTANT-NGP DEBUG VISUALIZATION SUITE              ║\n");
        printf("╚════════════════════════════════════════════════════════╝\n");
        
        DeviceHashTableAccessor h_accessor;
        cudaMemcpy(&h_accessor, table_acc, sizeof(DeviceHashTableAccessor), cudaMemcpyDeviceToHost);
        for (int l = 0; l < 3; l++) {
            debug_hash_table_stats_kernel<<<1, 1, 0, stream>>>(h_accessor, l);
            cudaStreamSynchronize(stream);
        }
        check_hash_encoding_spatial_variation(stream, host_hash_table);

        // Check 3: MLP activations (Calls the global version you wanted)
        debug_mlp_activations_kernel<<<1, 1, 0, stream>>>(
            n_total_samples,
            ws->d_all_hash_features,
            ws->d_mlp_hidden1,
            ws->d_all_raw_densities,
            nullptr // color_out not needed for this check
        );
        cudaStreamSynchronize(stream);

        // Check 4: Gradient flow (Calls the sort-aware version)
        debug_gradient_flow_kernel<<<1, 1, 0, stream>>>(
            ws->d_ray_info,
            ws->d_final_sorted_TPairs,
            ws->dL_d_density,
            ws->dL_d_color,
            ws->dL_d_hash_features,
            ws->d_all_raw_densities
        );
        cudaStreamSynchronize(stream);
        printf("\n");
    }


// ===========================================================================


__global__ void debug_merged_samples_kernel(
    int n_rays,
    const RayCompactInfo* d_ray_info,
    const float* d_all_sample_ts,
    const uint32_t* d_sorted_indices
) {
    int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray_idx >= n_rays || ray_idx >= 10) return; // Check first 10 rays
    
    RayCompactInfo info = d_ray_info[ray_idx];
    if (info.n_samples <= 0) return;
    
    //printf("Ray %d: start_idx=%d, n_samples=%d\n", 
    //       ray_idx, info.sample_start_idx, info.n_samples);
    
    // Check if samples are actually sorted
    float prev_t = -1.0f;
    for (int i = 0; i < min(info.n_samples, 5); i++) { // First 5 samples
        int sorted_idx = d_sorted_indices[info.sample_start_idx + i];
        float t = d_all_sample_ts[sorted_idx];
        
        //printf("  Sample %d: sorted_idx=%d, t=%.4f %s\n", 
        //       i, sorted_idx, t, (t < prev_t) ? "ERROR: OUT OF ORDER!" : "");
        
        if (sorted_idx < 0 || sorted_idx >= info.sample_start_idx + info.n_samples) {
            printf("  ERROR: sorted_idx %d out of range [%d, %d)\n", 
                   sorted_idx, info.sample_start_idx, 
                   info.sample_start_idx + info.n_samples);
        }
        prev_t = t;
    }
}


__global__ void debug_fine_sampling_kernel(
    int n_rays,
    const RayCompactInfo* d_coarse_info,
    const RayCompactInfo* d_fine_info,
    const float* d_all_sample_ts,
    const float* d_all_weights
) {
    int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray_idx >= n_rays || ray_idx >= 5) return; // First 5 rays
    
    RayCompactInfo coarse = d_coarse_info[ray_idx];
    RayCompactInfo fine = d_fine_info[ray_idx];
    
    if (coarse.n_samples <= 0 || fine.n_samples <= 0) return;
    
    // Find the highest weight coarse sample
    float max_weight = 0.0f;
    float max_weight_t = 0.0f;
    for (int i = 0; i < coarse.n_samples; i++) {
        float w = d_all_weights[coarse.sample_start_idx + i];
        float t = d_all_sample_ts[coarse.sample_start_idx + i];
        if (w > max_weight) {
            max_weight = w;
            max_weight_t = t;
        }
    }
    
    // Check how many fine samples are near the max weight region
    int near_count = 0;
    for (int i = 0; i < min(fine.n_samples, 10); i++) {
        float t = d_all_sample_ts[fine.sample_start_idx + i];
        if (fabsf(t - max_weight_t) < 0.1f) { // Within 0.1 units
            near_count++;
        }
    }
    
    printf("Ray %d: max_weight=%.4f at t=%.4f, %d/%d fine samples nearby\n",
           ray_idx, max_weight, max_weight_t, near_count, min(fine.n_samples, 10));
}


// Replace your old debug kernel with this corrected version
__global__ void debug_final_sorted_samples_kernel(
    int n_rays,
    const RayCompactInfo* d_ray_info,
    const uint32_t* d_sorted_indices,
    const float* d_all_sample_ts
) {
    const int ray_idx = blockIdx.x;
    if (ray_idx >= n_rays || ray_idx > 3) return; // Print for first 4 rays

    const RayCompactInfo info = d_ray_info[ray_idx];
    if (info.n_samples == 0) return;

    if (threadIdx.x == 0) {
        printf("--- DEBUG Ray %d: n_samples=%d ---\n", ray_idx, info.n_samples);
        
        for (int i = 0; i < min(10, info.n_samples); ++i) {
            // ✅ CORRECTED LOGIC: Use the start_idx from the info struct.
            int sorted_lookup_idx = info.sample_start_idx + i; 
            
            uint32_t sample_g_idx = d_sorted_indices[sorted_lookup_idx];
            float t = d_all_sample_ts[sample_g_idx];
            
            printf("  Sample %d -> global_idx=%u, t=%.4f\n", i, sample_g_idx, t);
        }
    }
}

__global__ void dump_sorter_output_kernel(
    int n_rays,
    const RayCompactInfo* d_ray_info,
    const uint32_t* d_sorted_indices
) {
    const int ray_idx = blockIdx.x;
    if (ray_idx >= n_rays || ray_idx > 3) return; // Only print for first 4 rays

    if (threadIdx.x == 0) {
        const RayCompactInfo info = d_ray_info[ray_idx];
        //printf("[Ray %d] n_samples=%d, start_idx=%u\n",
        //       ray_idx, info.n_samples, info.sample_start_idx);

        // Print the first few sorted indices for this ray
        for (int i = 0; i < min(5, info.n_samples); ++i) {
            uint32_t sorted_idx_offset = info.sample_start_idx + i;
            uint32_t global_sample_idx = d_sorted_indices[sorted_idx_offset];
            //printf("  sorted_indices[%u] = %u\n", sorted_idx_offset, global_sample_idx);
        }
    }
}

__global__ void debug_pre_sort_data_kernel(
    int n_rays,
    const RayCompactInfo* d_coarse_ray_info,
    const RayCompactInfo* d_fine_ray_info,
    const float* d_all_sample_ts
) {
    const int ray_idx = blockIdx.x;
    if (ray_idx >= n_rays || ray_idx > 3) return; // Only print first 4 rays

    const int thread_idx = threadIdx.x;
    extern __shared__ TIndexPair s_samples[];

    // --- Perform the exact same loading logic as the real kernel ---
    const RayCompactInfo coarse_info = d_coarse_ray_info[ray_idx];
    const RayCompactInfo fine_info = d_fine_ray_info[ray_idx];
    const int n_total_samples = coarse_info.n_samples + fine_info.n_samples;

    // Load coarse samples
    if (thread_idx < coarse_info.n_samples) {
        const int sample_g_idx = coarse_info.sample_start_idx + thread_idx;
        s_samples[thread_idx].t = d_all_sample_ts[sample_g_idx];
        s_samples[thread_idx].original_idx = sample_g_idx;
    }
    // Load fine samples
    const int fine_sample_local_idx = thread_idx - coarse_info.n_samples;
    if (thread_idx >= coarse_info.n_samples && fine_sample_local_idx < fine_info.n_samples) {
        const int sample_g_idx = fine_info.sample_start_idx + fine_sample_local_idx;
        s_samples[thread_idx].t = d_all_sample_ts[sample_g_idx];
        s_samples[thread_idx].original_idx = sample_g_idx;
    }
    __syncthreads();

    // --- Instead of sorting, just print the first few values ---
    if (thread_idx == 0) {
        printf("--- Pre-Sort Data for Ray %d ---\n", ray_idx);
        for (int i = 0; i < min(10, n_total_samples); ++i) {
            printf("  s_samples[%d] = { t: %f, idx: %u }\n",
                   i, s_samples[i].t, s_samples[i].original_idx);
        }
    }
}



// In: main.cu (add this at the top with your other kernels)

// This global kernel allows us to easily launch a test for a single point.
__global__ void run_hash_encode_unit_test_kernel(
    const float3 test_pos,
    const DeviceHashTableAccessor d_table_acc, // Pass by value
    __half* d_output_features
) {
    // This kernel simply calls your existing device function with the test data.
    hash_encode_kernel(test_pos, &d_table_acc, d_output_features);
};



// In: main.cu (add this as a new function)









// IN: main.cu (add this at the top)

__global__ void inspect_single_ray_pipeline(
    const RendererWorkspace* ws,
    const float3* d_gt_color,
    const float4* d_pred_pixel,
    const float3* dL_d_predicted_rgb
) {
    // This kernel is launched with one thread, so we can use printf freely.
    printf("\n--- SINGLE RAY PIPELINE INSPECTION ---\n");

    // --- 1. Forward Pass Outputs ---
    int n_samples = ws->d_ray_info[0].n_samples;
    printf("[FORWARD PASS] Ray generated %d total samples.\n", n_samples);

    float last_weight = 0.0f;
    for (int i = 0; i < n_samples && i < 10; ++i) { // Print first 10 samples
        float density = __half2float(ws->d_all_raw_densities[i]);
        float alpha = ws->d_all_alphas[i];
        float weight = ws->d_all_weights[i];
        last_weight = weight;
        printf("  Sample %2d: density=%.4f, alpha=%.4f, weight=%.4f\n", i, density, alpha, weight);
    }
    if (n_samples > 10) printf("  ... (rest of samples omitted)\n");

    float4 pred = d_pred_pixel[0];
    float3 gt = d_gt_color[0];
    printf("[FINAL COLOR] Predicted: (%.3f, %.3f, %.3f), GT: (%.3f, %.3f, %.3f)\n", pred.x, pred.y, pred.z, gt.x, gt.y, gt.z);
    if (isnan(pred.x) || isinf(pred.x)) {
        printf("  🔴 FAILURE: Predicted color contains NaN/Inf!\n");
        return; // Stop if forward pass already failed
    }

    // --- 2. Backward Pass Inputs ---
    printf("\n[BACKWARD PASS] Initial Gradients (dL/dColor):\n");
    printf("  dL/dRGB = (%.4f, %.4f, %.4f)\n", dL_d_predicted_rgb[0], dL_d_predicted_rgb[1], dL_d_predicted_rgb[2]);

    // --- 3. Backward Pass Intermediate Gradients ---
    printf("\n[BACKWARD PASS] Intermediate Gradients (dL/dFeature) for first sample:\n");
    float grad_sum = 0.0f;
    for (int i = 0; i < MLP::D_in; ++i) {
        grad_sum += fabsf(ws->dL_d_hash_features[i]);
    }
    printf("  Sum of absolute gradients for Sample 0: %.6f\n", grad_sum);
    if (isnan(grad_sum) || isinf(grad_sum)) {
        printf("  🔴 FAILURE: Gradients flowing back to the MLP contain NaN/Inf!\n");
    } else if (grad_sum == 0.0f) {
        printf("  🟡 WARNING: Gradients are all zero. The network may not be learning.\n");
    } else {
        printf("  ✅ SUCCESS: Gradients appear to be valid.\n");
    }
    printf("---------------------------------------\n\n");
}




// IN: main.cu (add this as a new function)


void run_mlp_consistency_check(
    cublasHandle_t handle,
    const MLP* mlp,
    cudaStream_t stream
) {
    printf("\n--- Running MLP Consistency Check ---\n");

    const int feature_dims = MLP::D_in;
    const int n_points = 1; // Test with a single point

    // 1. Create identical random input features on the CPU
    std::vector<__half> h_input(feature_dims);
    for(int i = 0; i < feature_dims; ++i) {
        h_input[i] = __float2half((rand() / (float)RAND_MAX) * 2.0f - 1.0f);
    }

    // 2. Allocate buffers and copy input to GPU
    CudaDeviceBuffer<__half> d_input(feature_dims);
    CudaDeviceBuffer<__half> d_output_cublas(1);
    CudaDeviceBuffer<__half> d_output_manual(1);
    CHECK_CUDA_THROW(cudaMemcpyAsync(d_input.get(), h_input.data(), feature_dims * sizeof(__half), cudaMemcpyHostToDevice, stream));

    // 3. --- Run the main cuBLAS version ---
    // We need temporary workspace buffers for the forward pass
    CudaDeviceBuffer<__half> d_hidden1(n_points * MLP::D_hidden);
    CudaDeviceBuffer<__half> d_density_out_full(n_points * MLP::D_density_out);
    CudaDeviceBuffer<__half> d_color_in(n_points * MLP::D_color_in);
    CudaDeviceBuffer<__half> d_color_h1(n_points * MLP::D_color_hidden);
    CudaDeviceBuffer<__half> d_color_h2(n_points * MLP::D_color_hidden);
    CudaDeviceBuffer<__half> d_rgb_out(n_points * MLP::D_color_out);
    CudaDeviceBuffer<__half> d_color_final(n_points * MLP::D_color_out);

    mlp->forward_cublas(
        handle, stream, n_points,
        d_input.get(), nullptr, // No SH features needed
        d_hidden1.get(), d_density_out_full.get(), d_color_in.get(),
        d_color_h1.get(), d_color_h2.get(), d_rgb_out.get(),
        d_output_cublas.get(), d_color_final.get()
    );

    // 4. --- Run the manual __device__ version ---
    // We need a simple kernel to call the __device__ function
    forward_density_single_kernel<<<1, 1, 0, stream>>>(
        mlp, d_input.get(), d_output_manual.get()
    );

    // 5. Copy results back and compare
    __half h_output_cublas, h_output_manual;
    CHECK_CUDA_THROW(cudaStreamSynchronize(stream));
    CHECK_CUDA_THROW(cudaMemcpy(&h_output_cublas, d_output_cublas.get(), sizeof(__half), cudaMemcpyDeviceToHost));
    CHECK_CUDA_THROW(cudaMemcpy(&h_output_manual, d_output_manual.get(), sizeof(__half), cudaMemcpyDeviceToHost));

    float val_cublas = __half2float(h_output_cublas);
    float val_manual = __half2float(h_output_manual);
    float diff = fabsf(val_cublas - val_manual);

    printf("cuBLAS Version Output:  %f\n", val_cublas);
    printf("Manual Version Output:  %f\n", val_manual);
    printf("Difference:             %f\n", diff);

    // 6. Analyze
    printf("\n--- Analysis ---\n");
    if (diff > 1e-3) { // Allow for tiny floating point differences
        printf("🔴 TEST FAILED: The manual MLP logic in the occupancy grid does NOT match the main cuBLAS logic.\n");
    } else {
        printf("✅ TEST PASSED: Both MLP implementations are consistent.\n");
    }
    printf("----------------------------------------\n\n");
};



void run_single_ray_end_to_end_test(
    Renderer* renderer,
    cublasHandle_t handle,
    cudaStream_t stream,
    DeviceHashTableAccessor* table_acc,
    MLP* mlp,
    OccupancyGrid* grid,
    const DatasetLoader& dataset_loader
) {
    printf("\n--- Running Corrected Single Ray End-to-End Test ---\n");

    const int N_COARSE_SAMPLES = 64;
    const int N_FINE_SAMPLES = 128;
    const int n_rays = 1;

    // --- 1. Setup Buffers ---
    CudaDeviceBuffer<float4> d_ray_o(n_rays), d_ray_d(n_rays);
    CudaDeviceBuffer<float4> d_gt_c(n_rays);
    CudaDeviceBuffer<float> d_near(n_rays), d_far(n_rays);
    CudaDeviceBuffer<float4> d_pred_p(n_rays);
    CudaDeviceBuffer<float3> dL_d_rgb(n_rays);
    CudaDeviceBuffer<float> d_loss(n_rays);

    // --- 2. Generate Ray and Copy to GPU ---
    float4 h_o, h_d;
    float4 h_c;
    dataset_loader.camera_params[0].generate_ray(400, 400, h_o, h_d);
    int pixel_offset = 400 * 800 + 400;
    CHECK_CUDA_THROW(cudaMemcpy(&h_c, dataset_loader.d_all_image_data.get() + pixel_offset, sizeof(float3), cudaMemcpyDeviceToHost));
    float h_n = 2.0f, h_f = 6.0f;

    CHECK_CUDA_THROW(cudaMemcpy(d_ray_o.get(), &h_o, sizeof(float4), cudaMemcpyHostToDevice));
    CHECK_CUDA_THROW(cudaMemcpy(d_ray_d.get(), &h_d, sizeof(float4), cudaMemcpyHostToDevice));
    CHECK_CUDA_THROW(cudaMemcpy(d_gt_c.get(), &h_c, sizeof(float4), cudaMemcpyHostToDevice));
    CHECK_CUDA_THROW(cudaMemcpy(d_near.get(), &h_n, sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_THROW(cudaMemcpy(d_far.get(), &h_f, sizeof(float), cudaMemcpyHostToDevice));

    // --- 3. Render and Calculate Loss ---
    RendererWorkspace ws;
    ws.allocate(n_rays, N_COARSE_SAMPLES, N_FINE_SAMPLES, stream);

    float3 bg_color = make_float3(0.0f, 0.0f, 0.0f); 

    int n_samples = renderer->render_forward(
        handle, stream, table_acc, mlp, grid, n_rays,
        d_ray_o.get(), d_ray_d.get(), d_near.get(), d_far.get(),
        N_COARSE_SAMPLES, N_FINE_SAMPLES, ws,
        d_pred_p.get(),nullptr, bg_color
    );

    calculate_loss_kernel<<<1, 1, 0, stream>>>(
        d_pred_p.get(), d_gt_c.get(), ws.d_ray_info, n_rays,
        dL_d_rgb.get(), d_loss.get(), bg_color, 1.0f
    );

    // Synchronize to ensure all GPU work is done before we copy back.
    CHECK_CUDA_THROW(cudaStreamSynchronize(stream));

    // --- 4. RELIABLE INSPECTION: Copy results back to CPU for printing ---
    printf("\n--- SINGLE RAY PIPELINE INSPECTION (Corrected) ---\n");

    // --- Forward Pass Outputs ---
    RayCompactInfo h_ray_info;
    CHECK_CUDA_THROW(cudaMemcpy(&h_ray_info, ws.d_ray_info, sizeof(RayCompactInfo), cudaMemcpyDeviceToHost));
    printf("[FORWARD PASS] Ray generated %d total samples.\n", h_ray_info.n_samples);

    if (h_ray_info.n_samples > 0) {
        const int samples_to_print = std::min(10, h_ray_info.n_samples);
        std::vector<__half> h_densities(samples_to_print);
        std::vector<float> h_alphas(samples_to_print);
        std::vector<float> h_weights(samples_to_print);

        CHECK_CUDA_THROW(cudaMemcpy(h_densities.data(), ws.d_all_raw_densities, samples_to_print * sizeof(__half), cudaMemcpyDeviceToHost));
        CHECK_CUDA_THROW(cudaMemcpy(h_alphas.data(), ws.d_all_alphas, samples_to_print * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA_THROW(cudaMemcpy(h_weights.data(), ws.d_all_weights, samples_to_print * sizeof(float), cudaMemcpyDeviceToHost));

        for (int i = 0; i < samples_to_print; ++i) {
            printf("  Sample %2d: density=%.4f, alpha=%.4f, weight=%.4f\n", i, __half2float(h_densities[i]), h_alphas[i], h_weights[i]);
        }
    }

    float4 h_pred_pixel;
    CHECK_CUDA_THROW(cudaMemcpy(&h_pred_pixel, d_pred_p.get(), sizeof(float4), cudaMemcpyDeviceToHost));
    printf("[FINAL COLOR] Predicted: (%.3f, %.3f, %.3f), GT: (%.3f, %.3f, %.3f)\n", h_pred_pixel.x, h_pred_pixel.y, h_pred_pixel.z, h_c.x, h_c.y, h_c.z);
    
    // --- Backward Pass Inputs ---
    float3 h_L_d_rgb;
    CHECK_CUDA_THROW(cudaMemcpy(&h_L_d_rgb, dL_d_rgb.get(), sizeof(float3), cudaMemcpyDeviceToHost));
    
    printf("\n[BACKWARD PASS] Initial Gradients (dL/dColor):\n");
    printf("  dL/dRGB = (%.4f, %.4f, %.4f)\n", h_L_d_rgb.x, h_L_d_rgb.y, h_L_d_rgb.z);
    printf("--------------------------------------------------\n\n");

    // You can now re-enable render_backward and trust the tracer prints inside it.
};




void run_hash_encoder_sanity_check(
    HashTable* host_hash_table,
    cudaStream_t stream
) {
    printf("\n--- Running Hash Encoder Sanity Check ---\n");

    const float3 test_pos = {0.5f, -1.2f, 2.3f};
    const int feature_dims = N_LEVELS * F_val;
    CudaDeviceBuffer<__half> d_output_features(feature_dims);

    // =========================== START: THE FIX ===========================

    // 1. Get the DEVICE POINTER to the accessor struct. DO NOT dereference it.
    DeviceHashTableAccessor* d_accessor_ptr = host_hash_table->get_device_accessor();

    // 2. Create a HOST-SIDE copy of the struct.
    DeviceHashTableAccessor h_accessor;

    // 3. Copy the struct's DATA from the GPU back to the CPU.
    CHECK_CUDA_THROW(cudaMemcpyAsync(
        &h_accessor,               // Destination: host struct
        d_accessor_ptr,            // Source: device pointer
        sizeof(DeviceHashTableAccessor),
        cudaMemcpyDeviceToHost,
        stream
    ));
    CHECK_CUDA_THROW(cudaStreamSynchronize(stream)); // Wait for the copy to finish

    // Now, h_accessor is a valid struct on the CPU whose internal pointers
    // (like d_levels_array) point to valid locations on the GPU.

    // 4. Launch the kernel, passing our HOST-SIDE struct BY VALUE.
    // The CUDA driver will correctly copy its contents to the kernel.
    run_hash_encode_unit_test_kernel<<<1, 1, 0, stream>>>(
        test_pos,
        h_accessor, // Pass the host-side copy
        d_output_features.get()
    );

    // ============================ END: THE FIX ============================


    // The rest of the function remains the same.
    std::vector<__half> h_output_features(feature_dims);
    CHECK_CUDA_THROW(cudaStreamSynchronize(stream));
    CHECK_CUDA_THROW(cudaMemcpy(h_output_features.data(), d_output_features.get(), feature_dims * sizeof(__half), cudaMemcpyDeviceToHost));

    printf("Test Position: (%.3f, %.3f, %.3f)\n", test_pos.x, test_pos.y, test_pos.z);
    printf("Output Feature Vector (first 16 dims):\n");
    bool all_zeros = true;
    bool has_nan_inf = false;
    for (int i = 0; i < 16; ++i) {
        float val = __half2float(h_output_features[i]);
        printf("  [%2d]: %f\n", i, val);
        if (val != 0.0f) all_zeros = false;
        if (isnan(val) || isinf(val)) has_nan_inf = true;
    }

    printf("\n--- Analysis ---\n");
    if (has_nan_inf) {
        printf("🔴 TEST FAILED: The hash encoder produced NaN or Infinity.\n");
    } else if (all_zeros) {
        // NOTE: An all-zero vector MIGHT be correct right after initialization
        // if the hash table entries are initialized to zero. This is not necessarily a failure.
        printf("🟡 TEST INFO: The hash encoder produced an all-zero vector. Verify this is expected at initialization.\n");
    } else {
        printf("✅ TEST PASSED: The hash encoder produced a valid, non-zero feature vector.\n");
    }
    printf("----------------------------------------\n\n");
};
