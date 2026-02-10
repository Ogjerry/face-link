#include <cuda_runtime.h>
#include <stdio.h>
#include <cmath>
#include "../include/common/cuda_wrappers.h"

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
// Hash Encoding Components
// =============================================================================

// Spatial hash function (from Instant-NGP)
__device__ __host__ inline unsigned int spatial_hash(
    int x, int y, int z,
    unsigned int p1, unsigned int p2, unsigned int p3,
    unsigned int table_size
) {
    unsigned int hash = 0;
    hash ^= x * p1;
    hash ^= y * p2;
    hash ^= z * p3;
    return hash % table_size;
}

// Trilinear interpolation weight calculation
__device__ __host__ inline float trilinear_weight(
    float3 fract,
    int corner_idx
) {
    float wx = (corner_idx & 1) ? fract.x : (1.0f - fract.x);
    float wy = (corner_idx & 2) ? fract.y : (1.0f - fract.y);
    float wz = (corner_idx & 4) ? fract.z : (1.0f - fract.z);
    return wx * wy * wz;
}

// =============================================================================
// Test 1: Spatial Hash Function
// =============================================================================

bool test_spatial_hash_function() {
    printf("\n=== Test 1: Spatial Hash Function ===\n");

    // Standard primes used in Instant-NGP
    unsigned int p1 = 1;
    unsigned int p2 = 2654435761u;
    unsigned int p3 = 805459861u;
    unsigned int table_size = 1 << 20;  // 1M entries

    // Test: Hash should always be within table bounds
    for (int x = 0; x < 10; x++) {
        for (int y = 0; y < 10; y++) {
            for (int z = 0; z < 10; z++) {
                unsigned int hash = spatial_hash(x, y, z, p1, p2, p3, table_size);
                TEST_ASSERT(hash < table_size, "Hash value should be within table bounds");
            }
        }
    }

    // Test: Same position produces same hash
    unsigned int hash1 = spatial_hash(5, 10, 15, p1, p2, p3, table_size);
    unsigned int hash2 = spatial_hash(5, 10, 15, p1, p2, p3, table_size);
    TEST_ASSERT(hash1 == hash2, "Same position should produce same hash");

    // Test: Different positions should generally produce different hashes
    unsigned int hash_a = spatial_hash(0, 0, 0, p1, p2, p3, table_size);
    unsigned int hash_b = spatial_hash(1, 0, 0, p1, p2, p3, table_size);
    unsigned int hash_c = spatial_hash(0, 1, 0, p1, p2, p3, table_size);
    TEST_ASSERT(hash_a != hash_b || hash_b != hash_c,
                "Different positions should generally produce different hashes");

    // Test: Hash distribution (shouldn't all map to same bucket)
    int n_samples = 100;
    int n_unique = 0;
    unsigned int prev_hashes[100];
    for (int i = 0; i < n_samples; i++) {
        unsigned int h = spatial_hash(i, i*2, i*3, p1, p2, p3, table_size);

        bool is_unique = true;
        for (int j = 0; j < i; j++) {
            if (prev_hashes[j] == h) {
                is_unique = false;
                break;
            }
        }
        if (is_unique) n_unique++;
        prev_hashes[i] = h;
    }
    TEST_ASSERT(n_unique > n_samples * 0.9f,
                "Hash function should have good distribution (>90% unique)");

    printf("✅ Test 1 PASSED: Spatial hash function works correctly\n");
    return true;
}

// =============================================================================
// Test 2: Trilinear Interpolation Weights
// =============================================================================

bool test_trilinear_weights() {
    printf("\n=== Test 2: Trilinear Interpolation Weights ===\n");

    // Test positions with different fractional parts
    float3 test_fracts[] = {
        make_float3(0.0f, 0.0f, 0.0f),    // At corner
        make_float3(0.5f, 0.5f, 0.5f),    // At center
        make_float3(1.0f, 1.0f, 1.0f),    // At opposite corner
        make_float3(0.25f, 0.75f, 0.5f),  // Arbitrary position
        make_float3(0.1f, 0.9f, 0.3f)     // Another position
    };

    for (int t = 0; t < 5; t++) {
        float3 fract = test_fracts[t];
        float weight_sum = 0.0f;

        // Calculate weights for all 8 corners
        float weights[8];
        for (int corner = 0; corner < 8; corner++) {
            weights[corner] = trilinear_weight(fract, corner);
            weight_sum += weights[corner];

            // Test: Each weight should be in [0, 1]
            TEST_ASSERT(weights[corner] >= 0.0f && weights[corner] <= 1.0f,
                       "Individual weight should be in [0, 1]");
        }

        // Test: Weights should sum to 1
        TEST_ASSERT_NEAR(weight_sum, 1.0f, 1e-5f,
                        "Trilinear weights should sum to 1.0");

        // Test: Corner (0,0,0) weight should match (1-fx)(1-fy)(1-fz)
        float expected_w0 = (1.0f - fract.x) * (1.0f - fract.y) * (1.0f - fract.z);
        TEST_ASSERT_NEAR(weights[0], expected_w0, 1e-5f,
                        "Corner 0 weight should match manual calculation");

        // Test: Corner (1,1,1) weight should match fx*fy*fz
        float expected_w7 = fract.x * fract.y * fract.z;
        TEST_ASSERT_NEAR(weights[7], expected_w7, 1e-5f,
                        "Corner 7 weight should match manual calculation");
    }

    // Test: At exact corner (0,0,0), only that corner should have weight 1
    float3 fract_corner = make_float3(0.0f, 0.0f, 0.0f);
    float w_corner0 = trilinear_weight(fract_corner, 0);
    TEST_ASSERT_NEAR(w_corner0, 1.0f, 1e-5f,
                    "At corner (0,0,0), corner 0 should have weight 1");

    for (int corner = 1; corner < 8; corner++) {
        float w = trilinear_weight(fract_corner, corner);
        TEST_ASSERT_NEAR(w, 0.0f, 1e-5f,
                        "At corner (0,0,0), other corners should have weight 0");
    }

    printf("✅ Test 2 PASSED: Trilinear interpolation weights are correct\n");
    return true;
}

// =============================================================================
// Test 3: Multi-Resolution Level Configuration
// =============================================================================

bool test_multi_resolution_levels() {
    printf("\n=== Test 3: Multi-Resolution Level Configuration ===\n");

    // Instant-NGP standard parameters
    const int L = 16;                  // Number of levels
    const int N_min = 16;              // Coarsest resolution
    const int N_max = 2048;            // Finest resolution
    const int T = 1 << 22;             // 4M entries per level

    // Calculate growth factor
    float b = expf((logf((float)N_max) - logf((float)N_min)) / (float)(L - 1));

    // Test growth factor is reasonable (should be around 1.35-1.5 for NGP standard params)
    TEST_ASSERT(b > 1.3f && b < 1.6f,
                "Growth factor should be reasonable (between 1.3 and 1.6)");

    // Test resolution progression
    int resolutions[L];
    for (int level = 0; level < L; level++) {
        float N_l = N_min * powf(b, (float)level);
        resolutions[level] = (int)floorf(N_l);

        // Test: Resolution should be within bounds
        TEST_ASSERT(resolutions[level] >= N_min && resolutions[level] <= N_max,
                   "Resolution should be within [N_min, N_max]");

        // Test: Resolution should increase monotonically
        if (level > 0) {
            TEST_ASSERT(resolutions[level] >= resolutions[level-1],
                       "Resolution should increase with level");
        }
    }

    // Test: First level should be N_min
    TEST_ASSERT(resolutions[0] == N_min,
                "First level should have resolution N_min");

    // Test: Last level should be close to N_max
    TEST_ASSERT(resolutions[L-1] >= N_max * 0.95f && resolutions[L-1] <= N_max,
                "Last level should be close to N_max");

    // Test: Feature vector size calculation
    int F_per_level = 2;  // 2 features per level (stored as half2)
    int total_features = L * F_per_level;
    TEST_ASSERT(total_features == 32,
                "Total features should be 16 levels × 2 features = 32");

    printf("✅ Test 3 PASSED: Multi-resolution level configuration is correct\n");
    return true;
}

// =============================================================================
// Test 4: Coordinate Scaling and Voxel Calculation
// =============================================================================

__global__ void test_coord_scaling_kernel(
    const float3* positions,
    int* resolutions,
    int3* voxel_coords,
    float3* voxel_fracts,
    int n_positions,
    int n_levels
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_positions * n_levels) return;

    int pos_idx = idx / n_levels;
    int level = idx % n_levels;

    float3 pos = positions[pos_idx];
    int N_l = resolutions[level];

    // Scale position to grid resolution
    float3 scaled = make_float3(pos.x * N_l, pos.y * N_l, pos.z * N_l);

    // Floor to get voxel coordinates
    int3 voxel = make_int3((int)floorf(scaled.x),
                          (int)floorf(scaled.y),
                          (int)floorf(scaled.z));

    // Fractional part for interpolation
    float3 fract = make_float3(scaled.x - voxel.x,
                              scaled.y - voxel.y,
                              scaled.z - voxel.z);

    voxel_coords[idx] = voxel;
    voxel_fracts[idx] = fract;
}

bool test_coordinate_scaling() {
    printf("\n=== Test 4: Coordinate Scaling and Voxel Calculation ===\n");

    const int n_positions = 4;
    const int n_levels = 3;

    // Test positions in [0, 1) space
    float3 h_positions[n_positions] = {
        make_float3(0.0f, 0.0f, 0.0f),
        make_float3(0.5f, 0.5f, 0.5f),
        make_float3(0.25f, 0.75f, 0.5f),
        make_float3(0.999f, 0.999f, 0.999f)
    };

    int h_resolutions[n_levels] = {16, 64, 256};

    // Allocate device memory
    float3* d_positions;
    int* d_resolutions;
    int3* d_voxel_coords;
    float3* d_voxel_fracts;

    CHECK_CUDA_THROW(cudaMalloc(&d_positions, n_positions * sizeof(float3)));
    CHECK_CUDA_THROW(cudaMalloc(&d_resolutions, n_levels * sizeof(int)));
    CHECK_CUDA_THROW(cudaMalloc(&d_voxel_coords, n_positions * n_levels * sizeof(int3)));
    CHECK_CUDA_THROW(cudaMalloc(&d_voxel_fracts, n_positions * n_levels * sizeof(float3)));

    CHECK_CUDA_THROW(cudaMemcpy(d_positions, h_positions, n_positions * sizeof(float3), cudaMemcpyHostToDevice));
    CHECK_CUDA_THROW(cudaMemcpy(d_resolutions, h_resolutions, n_levels * sizeof(int), cudaMemcpyHostToDevice));

    // Launch kernel
    int total_work = n_positions * n_levels;
    test_coord_scaling_kernel<<<(total_work + 255) / 256, 256>>>(
        d_positions, d_resolutions, d_voxel_coords, d_voxel_fracts,
        n_positions, n_levels
    );
    CHECK_CUDA_THROW(cudaDeviceSynchronize());

    // Copy results back
    int3* h_voxel_coords = new int3[n_positions * n_levels];
    float3* h_voxel_fracts = new float3[n_positions * n_levels];
    CHECK_CUDA_THROW(cudaMemcpy(h_voxel_coords, d_voxel_coords, n_positions * n_levels * sizeof(int3), cudaMemcpyDeviceToHost));
    CHECK_CUDA_THROW(cudaMemcpy(h_voxel_fracts, d_voxel_fracts, n_positions * n_levels * sizeof(float3), cudaMemcpyDeviceToHost));

    // Verify results
    for (int p = 0; p < n_positions; p++) {
        for (int l = 0; l < n_levels; l++) {
            int idx = p * n_levels + l;
            int3 voxel = h_voxel_coords[idx];
            float3 fract = h_voxel_fracts[idx];
            int N_l = h_resolutions[l];

            // Test: Voxel coordinates should be within grid bounds
            TEST_ASSERT(voxel.x >= 0 && voxel.x < N_l &&
                       voxel.y >= 0 && voxel.y < N_l &&
                       voxel.z >= 0 && voxel.z < N_l,
                       "Voxel coordinates should be within grid bounds");

            // Test: Fractional parts should be in [0, 1)
            TEST_ASSERT(fract.x >= 0.0f && fract.x < 1.0f &&
                       fract.y >= 0.0f && fract.y < 1.0f &&
                       fract.z >= 0.0f && fract.z < 1.0f,
                       "Fractional parts should be in [0, 1)");
        }
    }

    // Test specific case: center position at resolution 16 should give voxel (8,8,8)
    int center_idx = 1 * n_levels + 0;  // Position 1 (0.5,0.5,0.5), level 0 (res=16)
    TEST_ASSERT(h_voxel_coords[center_idx].x == 8 &&
               h_voxel_coords[center_idx].y == 8 &&
               h_voxel_coords[center_idx].z == 8,
               "Center position (0.5,0.5,0.5) at res=16 should give voxel (8,8,8)");

    // Cleanup
    delete[] h_voxel_coords;
    delete[] h_voxel_fracts;
    CHECK_CUDA_THROW(cudaFree(d_positions));
    CHECK_CUDA_THROW(cudaFree(d_resolutions));
    CHECK_CUDA_THROW(cudaFree(d_voxel_coords));
    CHECK_CUDA_THROW(cudaFree(d_voxel_fracts));

    printf("✅ Test 4 PASSED: Coordinate scaling and voxel calculation work correctly\n");
    return true;
}

// =============================================================================
// Test 5: Gradient Distribution (Backward Pass)
// =============================================================================

__global__ void test_gradient_distribution_kernel(
    float* gradients,
    const float3* positions,
    int resolution,
    int table_size,
    float gradient_value
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) return;  // Single position test

    float3 pos = positions[0];

    // Scale to grid
    float3 scaled = make_float3(pos.x * resolution, pos.y * resolution, pos.z * resolution);
    int3 voxel = make_int3((int)floorf(scaled.x), (int)floorf(scaled.y), (int)floorf(scaled.z));
    float3 fract = make_float3(scaled.x - voxel.x, scaled.y - voxel.y, scaled.z - voxel.z);

    // Primes for hashing
    unsigned int p1 = 1, p2 = 2654435761u, p3 = 805459861u;

    // Distribute gradient to 8 corners
    for (int corner = 0; corner < 8; corner++) {
        int dx = (corner & 1) ? 1 : 0;
        int dy = (corner & 2) ? 1 : 0;
        int dz = (corner & 4) ? 1 : 0;

        int3 corner_voxel = make_int3(voxel.x + dx, voxel.y + dy, voxel.z + dz);

        // Hash the corner
        unsigned int hash = spatial_hash(corner_voxel.x, corner_voxel.y, corner_voxel.z,
                                        p1, p2, p3, table_size);

        // Calculate weight
        float wx = dx ? fract.x : (1.0f - fract.x);
        float wy = dy ? fract.y : (1.0f - fract.y);
        float wz = dz ? fract.z : (1.0f - fract.z);
        float weight = wx * wy * wz;

        // Accumulate gradient
        atomicAdd(&gradients[hash], gradient_value * weight);
    }
}

bool test_gradient_distribution() {
    printf("\n=== Test 5: Gradient Distribution (Backward Pass) ===\n");

    const int resolution = 16;
    const int table_size = 1 << 20;  // 1M entries to avoid collisions
    const float gradient_value = 1.0f;

    // Test position at center of voxel (should distribute equally to 8 corners)
    float3 h_position = make_float3(0.5f, 0.5f, 0.5f);

    float3* d_position;
    float* d_gradients;
    CHECK_CUDA_THROW(cudaMalloc(&d_position, sizeof(float3)));
    CHECK_CUDA_THROW(cudaMalloc(&d_gradients, table_size * sizeof(float)));
    CHECK_CUDA_THROW(cudaMemset(d_gradients, 0, table_size * sizeof(float)));
    CHECK_CUDA_THROW(cudaMemcpy(d_position, &h_position, sizeof(float3), cudaMemcpyHostToDevice));

    // Distribute gradients
    test_gradient_distribution_kernel<<<1, 1>>>(
        d_gradients, d_position, resolution, table_size, gradient_value
    );
    CHECK_CUDA_THROW(cudaDeviceSynchronize());

    // Copy gradients back
    float* h_gradients = new float[table_size];
    CHECK_CUDA_THROW(cudaMemcpy(h_gradients, d_gradients, table_size * sizeof(float), cudaMemcpyDeviceToHost));

    // Test: Total gradient should equal input gradient
    float total_grad = 0.0f;
    int n_nonzero = 0;
    for (int i = 0; i < table_size; i++) {
        total_grad += h_gradients[i];
        if (h_gradients[i] > 0.0f) n_nonzero++;
    }
    TEST_ASSERT_NEAR(total_grad, gradient_value, 1e-5f,
                    "Total distributed gradient should equal input gradient");

    // Test: At most 8 entries should be non-zero (8 corners, may have collisions)
    TEST_ASSERT(n_nonzero > 0 && n_nonzero <= 8,
                "Should have 1-8 non-zero entries (8 corners, possibly with collisions)");

    // Test: If no collisions (8 entries), each should be ~1/8
    // If collisions, accumulated weights should still be reasonable
    if (n_nonzero == 8) {
        float expected_per_corner = gradient_value / 8.0f;
        for (int i = 0; i < table_size; i++) {
            if (h_gradients[i] > 0.0f) {
                TEST_ASSERT_NEAR(h_gradients[i], expected_per_corner, 1e-4f,
                               "At voxel center with no collisions, each corner should receive 1/8 of gradient");
            }
        }
    } else {
        // With collisions, just verify weights are in reasonable range
        for (int i = 0; i < table_size; i++) {
            if (h_gradients[i] > 0.0f) {
                TEST_ASSERT(h_gradients[i] > 0.0f && h_gradients[i] <= gradient_value,
                           "Gradient weights should be positive and <= total gradient");
            }
        }
    }

    // Cleanup
    delete[] h_gradients;
    CHECK_CUDA_THROW(cudaFree(d_position));
    CHECK_CUDA_THROW(cudaFree(d_gradients));

    printf("✅ Test 5 PASSED: Gradient distribution works correctly\n");
    return true;
}

// =============================================================================
// Test 6: Hash Collision Handling
// =============================================================================

bool test_hash_collision_handling() {
    printf("\n=== Test 6: Hash Collision Handling ===\n");

    const int table_size = 128;  // Small table to force collisions
    const int n_positions = 1000;

    unsigned int p1 = 1, p2 = 2654435761u, p3 = 805459861u;

    // Generate many hashes and count collisions
    int collision_count = 0;
    unsigned int hash_counts[128] = {0};

    for (int i = 0; i < n_positions; i++) {
        int x = i % 32;
        int y = (i / 32) % 32;
        int z = (i / 1024) % 32;

        unsigned int hash = spatial_hash(x, y, z, p1, p2, p3, table_size);
        hash_counts[hash]++;
    }

    // Count how many buckets have collisions
    for (int i = 0; i < table_size; i++) {
        if (hash_counts[i] > 1) {
            collision_count++;
        }
    }

    // Test: Some collisions should occur (since table is smaller than n_positions)
    TEST_ASSERT(collision_count > 0,
                "With small table, collisions should occur");

    // Test: But not everything should hash to same bucket
    int max_count = 0;
    for (int i = 0; i < table_size; i++) {
        if (hash_counts[i] > max_count) max_count = hash_counts[i];
    }
    TEST_ASSERT(max_count < n_positions * 0.5f,
                "Hash function should distribute entries (no bucket should have >50% of entries)");

    // Test: Most buckets should have some entries
    int non_empty_buckets = 0;
    for (int i = 0; i < table_size; i++) {
        if (hash_counts[i] > 0) non_empty_buckets++;
    }
    TEST_ASSERT(non_empty_buckets > table_size * 0.7f,
                "Most buckets (>70%) should have at least one entry");

    printf("✅ Test 6 PASSED: Hash collision handling verified\n");
    return true;
}

// =============================================================================
// Main Test Runner
// =============================================================================

int main() {
    printf("\n");
    printf("╔════════════════════════════════════════════════════════╗\n");
    printf("║     HASH ENCODING UNIT TESTS                           ║\n");
    printf("╚════════════════════════════════════════════════════════╝\n");

    int passed = 0;
    int total = 6;

    if (test_spatial_hash_function()) passed++;
    if (test_trilinear_weights()) passed++;
    if (test_multi_resolution_levels()) passed++;
    if (test_coordinate_scaling()) passed++;
    if (test_gradient_distribution()) passed++;
    if (test_hash_collision_handling()) passed++;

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
