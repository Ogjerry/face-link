#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h> // <--- FIX: Required for cublasHandle_t

// --- Forward Declarations ---
// These tell the compiler "these classes exist" without needing the full headers,
// which prevents circular dependency errors.
class Renderer;
class MLP;
class OccupancyGrid;
class HashTable;
class DatasetLoader;
struct DeviceHashTableAccessor;
struct RendererWorkspace;
struct RayCompactInfo;
struct TIndexPair;

// --- Host Helper Declarations ---

void check_hash_encoding_spatial_variation(
    cudaStream_t stream, 
    HashTable* host_hash_table
);

void run_mlp_consistency_check(
    cublasHandle_t handle,
    const MLP* mlp,
    cudaStream_t stream
);

void run_single_ray_end_to_end_test(
    Renderer* renderer,          // <--- Now compiler knows 'Renderer' exists
    cublasHandle_t handle,       // <--- Now compiler knows 'cublasHandle_t'
    cudaStream_t stream,
    DeviceHashTableAccessor* table_acc,
    MLP* mlp,
    OccupancyGrid* grid,
    const DatasetLoader& dataset_loader
);

void run_hash_encoder_sanity_check(
    HashTable* host_hash_table,
    cudaStream_t stream
);

// --- Kernel Declarations ---

__global__ void debug_gradient_flow_kernel(
    const RayCompactInfo* d_ray_info,
    const TIndexPair* d_final_sorted_tpairs,
    const float* dL_d_density,
    const float* dL_d_color,
    const float* dL_d_hash_features,
    const __half* d_all_raw_densities
);

__global__ void debug_mlp_activations_kernel(
    int n_points,
    const __half* d_input_features,
    const __half* d_hidden1,
    const __half* d_density_out,
    const __half* d_color_out
);

__global__ void debug_hash_table_stats_kernel(
    DeviceHashTableAccessor table_acc,
    int level_idx
);

// Class Declaration for the Visualizer
class DebugVisualizer {
public:
    static void run_all_checks(
        cudaStream_t stream,
        DeviceHashTableAccessor* table_acc,
        HashTable* host_hash_table,
        int n_total_samples,
        const RendererWorkspace* ws 
    );
};

__global__ void run_hash_encode_unit_test_kernel(
    const float3 test_pos,
    const DeviceHashTableAccessor d_table_acc, 
    __half* d_output_features
);