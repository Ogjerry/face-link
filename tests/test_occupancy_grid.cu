#include <cuda_runtime.h>
#include <stdio.h>
#include <assert.h>
#include <cmath>
#include "../include/nerf/occupancy_grid.cuh"
#include "../include/common/cuda_wrappers.h"

// Define stub constants required by occupancy_grid.cu
// These are normally defined in mlp.cu
__constant__ float3 aabb_min = {-1.0f, -1.0f, -1.0f};
__constant__ float3 aabb_size = {2.0f, 2.0f, 2.0f};

// Helper macro for test assertions
#define TEST_ASSERT(condition, message) \
    if (!(condition)) { \
        printf("❌ TEST FAILED: %s\n   at %s:%d\n", message, __FILE__, __LINE__); \
        return false; \
    }

#define TEST_ASSERT_NEAR(val1, val2, epsilon, message) \
    if (fabsf((val1) - (val2)) > (epsilon)) { \
        printf("❌ TEST FAILED: %s\n   Expected: %.6f, Got: %.6f (diff: %.6f)\n   at %s:%d\n", \
               message, (float)(val2), (float)(val1), fabsf((val1) - (val2)), __FILE__, __LINE__); \
        return false; \
    }

// =============================================================================
// Test Kernels
// =============================================================================

__global__ void test_is_occupied_kernel(
    const OccupancyGrid* grid,
    const float3* test_positions,
    bool* results,
    int n_tests
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_tests) {
        results[idx] = grid->is_occupied(test_positions[idx]);
    }
}

__global__ void set_density_values_kernel(
    OccupancyGrid* grid,
    const int* indices,
    const float* values,
    int n_values
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_values) {
        grid->density_grid_data()[indices[idx]] = values[idx];
    }
}

// =============================================================================
// Test 1: Grid Construction and Initialization
// =============================================================================

bool test_grid_construction() {
    printf("\n=== Test 1: Grid Construction and Initialization ===\n");

    int3 resolution = make_int3(128, 128, 128);
    float decay = 0.95f;
    float threshold = 0.01f;

    OccupancyGrid* grid;
    CHECK_CUDA_THROW(cudaMallocManaged(&grid, sizeof(OccupancyGrid)));
    new (grid) OccupancyGrid(resolution, decay, threshold);

    // Test: Resolution is correctly set
    TEST_ASSERT(grid->resolution.x == 128 && grid->resolution.y == 128 && grid->resolution.z == 128,
                "Grid resolution should be 128x128x128");

    // Test: Total voxel count is correct
    int expected_voxels = 128 * 128 * 128;
    TEST_ASSERT(grid->n_voxels == expected_voxels,
                "Grid should have 128³ = 2,097,152 voxels");

    // Test: Voxel size is computed correctly
    float expected_voxel_size = 1.0f / 128.0f;
    TEST_ASSERT_NEAR(grid->voxel_size, expected_voxel_size, 1e-6f,
                     "Voxel size should be 1/128");

    // Test: Decay and threshold are set correctly
    TEST_ASSERT_NEAR(grid->decay, decay, 1e-6f, "Decay should match constructor parameter");
    TEST_ASSERT_NEAR(grid->threshold, threshold, 1e-6f, "Threshold should match constructor parameter");

    // Test: Density grid is initialized to zero
    float* density_data = grid->density_grid_data_host();
    bool all_zero = true;
    for (int i = 0; i < 100; i++) {  // Sample first 100 cells
        if (density_data[i] != 0.0f) {
            all_zero = false;
            break;
        }
    }
    TEST_ASSERT(all_zero, "Density grid should be initialized to zero");

    // Cleanup
    grid->~OccupancyGrid();
    CHECK_CUDA_THROW(cudaFree(grid));

    printf("✅ Test 1 PASSED: Grid construction and initialization works correctly\n");
    return true;
}

// =============================================================================
// Test 2: Linearization and Index Conversion
// =============================================================================

bool test_linearization() {
    printf("\n=== Test 2: Linearization and Index Conversion ===\n");

    int3 resolution = make_int3(8, 8, 8);

    // Test: Known index calculations
    int3 coord1 = make_int3(0, 0, 0);
    int idx1 = linearize3D(coord1, resolution);
    TEST_ASSERT(idx1 == 0, "Coordinate (0,0,0) should linearize to index 0");

    int3 coord2 = make_int3(1, 0, 0);
    int idx2 = linearize3D(coord2, resolution);
    TEST_ASSERT(idx2 == 1, "Coordinate (1,0,0) should linearize to index 1");

    int3 coord3 = make_int3(0, 1, 0);
    int idx3 = linearize3D(coord3, resolution);
    TEST_ASSERT(idx3 == 8, "Coordinate (0,1,0) should linearize to index 8 (width)");

    int3 coord4 = make_int3(0, 0, 1);
    int idx4 = linearize3D(coord4, resolution);
    TEST_ASSERT(idx4 == 64, "Coordinate (0,0,1) should linearize to index 64 (width*height)");

    int3 coord5 = make_int3(7, 7, 7);
    int idx5 = linearize3D(coord5, resolution);
    int expected = 7 * 64 + 7 * 8 + 7;  // 7*z + 7*y + 7*x
    TEST_ASSERT(idx5 == expected, "Coordinate (7,7,7) should linearize to index 511");

    printf("✅ Test 2 PASSED: Linearization works correctly\n");
    return true;
}

// =============================================================================
// Test 3: Occupancy Query
// =============================================================================

bool test_occupancy_query() {
    printf("\n=== Test 3: Occupancy Query ===\n");

    int3 resolution = make_int3(16, 16, 16);
    OccupancyGrid* grid;
    CHECK_CUDA_THROW(cudaMallocManaged(&grid, sizeof(OccupancyGrid)));
    new (grid) OccupancyGrid(resolution, 0.95f, 0.01f);

    // Initially, all cells should be marked as occupied (bitfield initialized to 0xFF)
    // Create test positions in different parts of the grid
    const int n_tests = 8;
    float3 h_positions[n_tests] = {
        make_float3(0.0f, 0.0f, 0.0f),       // Corner 1
        make_float3(0.9999f, 0.9999f, 0.9999f), // Corner 2
        make_float3(0.5f, 0.5f, 0.5f),       // Center
        make_float3(0.25f, 0.25f, 0.25f),    // Quadrant 1
        make_float3(0.75f, 0.75f, 0.75f),    // Quadrant 2
        make_float3(-0.1f, 0.5f, 0.5f),      // Out of bounds (negative x)
        make_float3(0.5f, 1.1f, 0.5f),       // Out of bounds (y > 1)
        make_float3(0.5f, 0.5f, 1.5f)        // Out of bounds (z > 1)
    };

    float3* d_positions;
    bool* d_results;
    CHECK_CUDA_THROW(cudaMalloc(&d_positions, n_tests * sizeof(float3)));
    CHECK_CUDA_THROW(cudaMalloc(&d_results, n_tests * sizeof(bool)));
    CHECK_CUDA_THROW(cudaMemcpy(d_positions, h_positions, n_tests * sizeof(float3), cudaMemcpyHostToDevice));

    // Launch kernel
    test_is_occupied_kernel<<<1, n_tests>>>(grid, d_positions, d_results, n_tests);
    CHECK_CUDA_THROW(cudaDeviceSynchronize());

    // Copy results back
    bool h_results[n_tests];
    CHECK_CUDA_THROW(cudaMemcpy(h_results, d_results, n_tests * sizeof(bool), cudaMemcpyDeviceToHost));

    // Test: In-bounds positions should be occupied (initially all 1s)
    for (int i = 0; i < 5; i++) {
        TEST_ASSERT(h_results[i] == true, "In-bounds positions should be occupied initially");
    }

    // Test: Out-of-bounds positions should return false
    for (int i = 5; i < n_tests; i++) {
        TEST_ASSERT(h_results[i] == false, "Out-of-bounds positions should return false");
    }

    // Cleanup
    CHECK_CUDA_THROW(cudaFree(d_positions));
    CHECK_CUDA_THROW(cudaFree(d_results));
    grid->~OccupancyGrid();
    CHECK_CUDA_THROW(cudaFree(grid));

    printf("✅ Test 3 PASSED: Occupancy query works correctly\n");
    return true;
}

// =============================================================================
// Test 4: Density Grid Updates
// =============================================================================

bool test_density_updates() {
    printf("\n=== Test 4: Density Grid Updates ===\n");

    int3 resolution = make_int3(16, 16, 16);
    OccupancyGrid* grid;
    CHECK_CUDA_THROW(cudaMallocManaged(&grid, sizeof(OccupancyGrid)));
    new (grid) OccupancyGrid(resolution, 0.95f, 0.01f);

    // Set specific density values
    const int n_values = 5;
    int h_indices[n_values] = {0, 100, 500, 1000, 4095};
    float h_densities[n_values] = {0.1f, 0.5f, 1.0f, 2.0f, 10.0f};

    int* d_indices;
    float* d_densities;
    CHECK_CUDA_THROW(cudaMalloc(&d_indices, n_values * sizeof(int)));
    CHECK_CUDA_THROW(cudaMalloc(&d_densities, n_values * sizeof(float)));
    CHECK_CUDA_THROW(cudaMemcpy(d_indices, h_indices, n_values * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA_THROW(cudaMemcpy(d_densities, h_densities, n_values * sizeof(float), cudaMemcpyHostToDevice));

    // Set density values
    set_density_values_kernel<<<1, n_values>>>(grid, d_indices, d_densities, n_values);
    CHECK_CUDA_THROW(cudaDeviceSynchronize());

    // Verify density values were set correctly
    float* density_data = grid->density_grid_data_host();
    for (int i = 0; i < n_values; i++) {
        float actual = density_data[h_indices[i]];
        TEST_ASSERT_NEAR(actual, h_densities[i], 1e-6f,
                        "Density value should match what was set");
    }

    // Cleanup
    CHECK_CUDA_THROW(cudaFree(d_indices));
    CHECK_CUDA_THROW(cudaFree(d_densities));
    grid->~OccupancyGrid();
    CHECK_CUDA_THROW(cudaFree(grid));

    printf("✅ Test 4 PASSED: Density grid updates work correctly\n");
    return true;
}

// =============================================================================
// Test 5: Grid Resolution Scaling
// =============================================================================

bool test_grid_resolution_scaling() {
    printf("\n=== Test 5: Grid Resolution Scaling ===\n");

    // Test different resolutions
    int3 resolutions[] = {
        make_int3(32, 32, 32),
        make_int3(64, 64, 64),
        make_int3(128, 128, 128),
        make_int3(256, 256, 256)
    };

    for (int i = 0; i < 4; i++) {
        int3 res = resolutions[i];
        OccupancyGrid* grid;
        CHECK_CUDA_THROW(cudaMallocManaged(&grid, sizeof(OccupancyGrid)));
        new (grid) OccupancyGrid(res, 0.95f, 0.01f);

        // Test: Voxel count matches resolution
        int expected = res.x * res.y * res.z;
        TEST_ASSERT(grid->n_voxels == expected,
                    "Voxel count should match resolution");

        // Test: Voxel size is inversely proportional to resolution
        float expected_size = 1.0f / res.x;
        TEST_ASSERT_NEAR(grid->voxel_size, expected_size, 1e-6f,
                        "Voxel size should be 1/resolution");

        grid->~OccupancyGrid();
        CHECK_CUDA_THROW(cudaFree(grid));
    }

    printf("✅ Test 5 PASSED: Grid resolution scaling works correctly\n");
    return true;
}

// =============================================================================
// Test 6: Boundary Conditions
// =============================================================================

bool test_boundary_conditions() {
    printf("\n=== Test 6: Boundary Conditions ===\n");

    int3 resolution = make_int3(16, 16, 16);
    OccupancyGrid* grid;
    CHECK_CUDA_THROW(cudaMallocManaged(&grid, sizeof(OccupancyGrid)));
    new (grid) OccupancyGrid(resolution, 0.95f, 0.01f);

    // Test positions at exact boundaries
    const int n_tests = 12;
    float3 h_positions[n_tests] = {
        // Valid boundary positions (just inside [0, 1))
        make_float3(0.0f, 0.5f, 0.5f),
        make_float3(0.999f, 0.5f, 0.5f),
        make_float3(0.5f, 0.0f, 0.5f),
        make_float3(0.5f, 0.999f, 0.5f),
        make_float3(0.5f, 0.5f, 0.0f),
        make_float3(0.5f, 0.5f, 0.999f),
        // Invalid boundary positions (outside [0, 1))
        make_float3(-0.001f, 0.5f, 0.5f),
        make_float3(1.001f, 0.5f, 0.5f),
        make_float3(0.5f, -0.001f, 0.5f),
        make_float3(0.5f, 1.001f, 0.5f),
        make_float3(0.5f, 0.5f, -0.001f),
        make_float3(0.5f, 0.5f, 1.001f)
    };

    float3* d_positions;
    bool* d_results;
    CHECK_CUDA_THROW(cudaMalloc(&d_positions, n_tests * sizeof(float3)));
    CHECK_CUDA_THROW(cudaMalloc(&d_results, n_tests * sizeof(bool)));
    CHECK_CUDA_THROW(cudaMemcpy(d_positions, h_positions, n_tests * sizeof(float3), cudaMemcpyHostToDevice));

    test_is_occupied_kernel<<<1, n_tests>>>(grid, d_positions, d_results, n_tests);
    CHECK_CUDA_THROW(cudaDeviceSynchronize());

    bool h_results[n_tests];
    CHECK_CUDA_THROW(cudaMemcpy(h_results, d_results, n_tests * sizeof(bool), cudaMemcpyDeviceToHost));

    // Test: Valid boundary positions should work
    for (int i = 0; i < 6; i++) {
        TEST_ASSERT(h_results[i] == true, "Valid boundary positions should be accessible");
    }

    // Test: Invalid boundary positions should return false
    for (int i = 6; i < n_tests; i++) {
        TEST_ASSERT(h_results[i] == false, "Invalid boundary positions should return false");
    }

    // Cleanup
    CHECK_CUDA_THROW(cudaFree(d_positions));
    CHECK_CUDA_THROW(cudaFree(d_results));
    grid->~OccupancyGrid();
    CHECK_CUDA_THROW(cudaFree(grid));

    printf("✅ Test 6 PASSED: Boundary conditions handled correctly\n");
    return true;
}

// =============================================================================
// Main Test Runner
// =============================================================================

int main() {
    printf("\n");
    printf("╔════════════════════════════════════════════════════════╗\n");
    printf("║     OCCUPANCY GRID UNIT TESTS                          ║\n");
    printf("╚════════════════════════════════════════════════════════╝\n");

    int passed = 0;
    int total = 6;

    if (test_grid_construction()) passed++;
    if (test_linearization()) passed++;
    if (test_occupancy_query()) passed++;
    if (test_density_updates()) passed++;
    if (test_grid_resolution_scaling()) passed++;
    if (test_boundary_conditions()) passed++;

    printf("\n");
    printf("════════════════════════════════════════════════════════\n");
    printf("Test Results: %d/%d tests passed\n", passed, total);
    printf("════════════════════════════════════════════════════════\n");

    if (passed == total) {
        printf("✅ ALL TESTS PASSED!\n\n");
        return 0;
    } else {
        printf("❌ SOME TESTS FAILED!\n\n");
        return 1;
    }
}
