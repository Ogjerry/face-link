#include <cuda_runtime.h>
#include <stdio.h>
#include <cmath>
#include "../include/common/cuda_wrappers.h"

// =============================================================================
// Simplified Occupancy Grid for Testing
// =============================================================================

// Test linearization function (copied from occupancy_grid.cuh)
__device__ __host__ inline int linearize3D(int3 coord, int3 grid_resolution) {
    return coord.z * grid_resolution.y * grid_resolution.x
           + coord.y * grid_resolution.x
           + coord.x;
}

// =============================================================================
// Test Macros
// =============================================================================

#define TEST_ASSERT(condition, message) \
    if (!(condition)) { \
        printf("❌ TEST FAILED: %s\n   at %s:%d\n", message, __FILE__, __LINE__); \
        return false; \
    }

#define TEST_ASSERT_NEAR(val1, val2, epsilon, message) \
    if (fabsf((val1) - (val2)) > (epsilon)) { \
        printf("❌ TEST FAILED: %s\n   Expected: %.6f, Got: %.6f (diff: %.6f)\n", \
               message, (float)(val2), (float)(val1), fabsf((val1) - (val2))); \
        return false; \
    }

// =============================================================================
// Test 1: Linearization
// =============================================================================

bool test_linearization() {
    printf("\n=== Test 1: 3D Coordinate Linearization ===\n");

    int3 resolution = make_int3(8, 8, 8);

    // Test corner cases
    TEST_ASSERT(linearize3D(make_int3(0, 0, 0), resolution) == 0,
                "(0,0,0) should map to index 0");

    TEST_ASSERT(linearize3D(make_int3(1, 0, 0), resolution) == 1,
                "(1,0,0) should map to index 1");

    TEST_ASSERT(linearize3D(make_int3(0, 1, 0), resolution) == 8,
                "(0,1,0) should map to index 8");

    TEST_ASSERT(linearize3D(make_int3(0, 0, 1), resolution) == 64,
                "(0,0,1) should map to index 64");

    TEST_ASSERT(linearize3D(make_int3(7, 7, 7), resolution) == 511,
                "(7,7,7) should map to index 511");

    // Test some middle values
    TEST_ASSERT(linearize3D(make_int3(4, 4, 4), resolution) == 4*64 + 4*8 + 4,
                "(4,4,4) should map to correct index");

    printf("✅ Test 1 PASSED: Linearization works correctly\n");
    return true;
}

// =============================================================================
// Test 2: Bitfield Operations
// =============================================================================

__global__ void test_bitfield_kernel(uint32_t* bitfield, int n_cells, bool* results) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_cells) return;

    int word_idx = idx / 32;
    int bit_idx = idx % 32;

    // Test: Check if bit is set (should be all 1s initially)
    uint32_t mask = (1U << bit_idx);
    bool is_set = (bitfield[word_idx] & mask) != 0;
    results[idx] = is_set;
}

bool test_bitfield_operations() {
    printf("\n=== Test 2: Bitfield Operations ===\n");

    const int n_cells = 256;
    const int bitfield_size = (n_cells + 31) / 32;  // 8 words

    uint32_t* d_bitfield;
    bool* d_results;
    CHECK_CUDA_THROW(cudaMalloc(&d_bitfield, bitfield_size * sizeof(uint32_t)));
    CHECK_CUDA_THROW(cudaMalloc(&d_results, n_cells * sizeof(bool)));

    // Initialize bitfield to all 1s
    CHECK_CUDA_THROW(cudaMemset(d_bitfield, 0xFF, bitfield_size * sizeof(uint32_t)));

    // Test reading bits
    test_bitfield_kernel<<<(n_cells + 255) / 256, 256>>>(d_bitfield, n_cells, d_results);
    CHECK_CUDA_THROW(cudaDeviceSynchronize());

    // Copy results back
    bool* h_results = new bool[n_cells];
    CHECK_CUDA_THROW(cudaMemcpy(h_results, d_results, n_cells * sizeof(bool), cudaMemcpyDeviceToHost));

    // All bits should be set
    for (int i = 0; i < n_cells; i++) {
        TEST_ASSERT(h_results[i] == true, "All bits should be set initially");
    }

    // Now test clearing some bits
    uint32_t* h_bitfield = new uint32_t[bitfield_size];
    CHECK_CUDA_THROW(cudaMemcpy(h_bitfield, d_bitfield, bitfield_size * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    // Clear bit for cell 100
    int word_idx = 100 / 32;
    int bit_idx = 100 % 32;
    h_bitfield[word_idx] &= ~(1U << bit_idx);

    // Copy back and test
    CHECK_CUDA_THROW(cudaMemcpy(d_bitfield, h_bitfield, bitfield_size * sizeof(uint32_t), cudaMemcpyHostToDevice));
    test_bitfield_kernel<<<(n_cells + 255) / 256, 256>>>(d_bitfield, n_cells, d_results);
    CHECK_CUDA_THROW(cudaDeviceSynchronize());
    CHECK_CUDA_THROW(cudaMemcpy(h_results, d_results, n_cells * sizeof(bool), cudaMemcpyDeviceToHost));

    TEST_ASSERT(h_results[100] == false, "Bit 100 should be cleared");
    TEST_ASSERT(h_results[99] == true, "Bit 99 should still be set");
    TEST_ASSERT(h_results[101] == true, "Bit 101 should still be set");

    // Cleanup
    delete[] h_results;
    delete[] h_bitfield;
    CHECK_CUDA_THROW(cudaFree(d_bitfield));
    CHECK_CUDA_THROW(cudaFree(d_results));

    printf("✅ Test 2 PASSED: Bitfield operations work correctly\n");
    return true;
}

// =============================================================================
// Test 3: Grid Resolution Scaling
// =============================================================================

bool test_resolution_scaling() {
    printf("\n=== Test 3: Grid Resolution Scaling ===\n");

    struct TestCase {
        int3 resolution;
        float expected_voxel_size;
        int expected_n_voxels;
    };

    TestCase cases[] = {
        {make_int3(32, 32, 32), 1.0f / 32.0f, 32 * 32 * 32},
        {make_int3(64, 64, 64), 1.0f / 64.0f, 64 * 64 * 64},
        {make_int3(128, 128, 128), 1.0f / 128.0f, 128 * 128 * 128},
        {make_int3(256, 256, 256), 1.0f / 256.0f, 256 * 256 * 256}
    };

    for (int i = 0; i < 4; i++) {
        int3 res = cases[i].resolution;
        float voxel_size = 1.0f / res.x;
        int n_voxels = res.x * res.y * res.z;

        TEST_ASSERT_NEAR(voxel_size, cases[i].expected_voxel_size, 1e-6f,
                        "Voxel size should match expected value");

        TEST_ASSERT(n_voxels == cases[i].expected_n_voxels,
                    "Number of voxels should match expected value");
    }

    printf("✅ Test 3 PASSED: Grid resolution scaling works correctly\n");
    return true;
}

// =============================================================================
// Test 4: Coordinate to Grid Conversion
// =============================================================================

__global__ void coord_to_grid_kernel(
    const float3* positions,
    int3 resolution,
    int3* grid_coords,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float3 pos = positions[idx];
    grid_coords[idx] = make_int3(
        floor(pos.x * resolution.x),
        floor(pos.y * resolution.y),
        floor(pos.z * resolution.z)
    );
}

bool test_coord_to_grid_conversion() {
    printf("\n=== Test 4: Coordinate to Grid Conversion ===\n");

    int3 resolution = make_int3(16, 16, 16);

    // Test positions in [0, 1) space
    const int n = 6;
    float3 h_positions[n] = {
        make_float3(0.0f, 0.0f, 0.0f),
        make_float3(0.5f, 0.5f, 0.5f),
        make_float3(0.999f, 0.999f, 0.999f),
        make_float3(0.0625f, 0.0625f, 0.0625f),  // 1/16
        make_float3(0.1875f, 0.1875f, 0.1875f),  // 3/16
        make_float3(0.9375f, 0.9375f, 0.9375f)   // 15/16
    };

    int3 expected_coords[n] = {
        make_int3(0, 0, 0),
        make_int3(8, 8, 8),
        make_int3(15, 15, 15),
        make_int3(1, 1, 1),
        make_int3(3, 3, 3),
        make_int3(15, 15, 15)
    };

    float3* d_positions;
    int3* d_coords;
    CHECK_CUDA_THROW(cudaMalloc(&d_positions, n * sizeof(float3)));
    CHECK_CUDA_THROW(cudaMalloc(&d_coords, n * sizeof(int3)));
    CHECK_CUDA_THROW(cudaMemcpy(d_positions, h_positions, n * sizeof(float3), cudaMemcpyHostToDevice));

    coord_to_grid_kernel<<<1, n>>>(d_positions, resolution, d_coords, n);
    CHECK_CUDA_THROW(cudaDeviceSynchronize());

    int3* h_coords = new int3[n];
    CHECK_CUDA_THROW(cudaMemcpy(h_coords, d_coords, n * sizeof(int3), cudaMemcpyDeviceToHost));

    for (int i = 0; i < n; i++) {
        TEST_ASSERT(h_coords[i].x == expected_coords[i].x &&
                   h_coords[i].y == expected_coords[i].y &&
                   h_coords[i].z == expected_coords[i].z,
                   "Grid coordinates should match expected values");
    }

    delete[] h_coords;
    CHECK_CUDA_THROW(cudaFree(d_positions));
    CHECK_CUDA_THROW(cudaFree(d_coords));

    printf("✅ Test 4 PASSED: Coordinate to grid conversion works correctly\n");
    return true;
}

// =============================================================================
// Main
// =============================================================================

int main() {
    printf("\n");
    printf("╔════════════════════════════════════════════════════════╗\n");
    printf("║   OCCUPANCY GRID UNIT TESTS (Simplified)              ║\n");
    printf("╚════════════════════════════════════════════════════════╝\n");

    int passed = 0;
    int total = 4;

    if (test_linearization()) passed++;
    if (test_bitfield_operations()) passed++;
    if (test_resolution_scaling()) passed++;
    if (test_coord_to_grid_conversion()) passed++;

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
