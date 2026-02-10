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
// Helper Functions
// =============================================================================

__device__ __host__ inline float3 operator+(const float3& a, const float3& b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __host__ inline float3 operator-(const float3& a, const float3& b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __host__ inline float3 operator*(const float3& a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}

__device__ __host__ inline float dot(const float3& a, const float3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __host__ inline float length(const float3& v) {
    return sqrtf(dot(v, v));
}

__device__ __host__ inline float3 normalize(const float3& v) {
    float len = length(v);
    return make_float3(v.x / len, v.y / len, v.z / len);
}

// =============================================================================
// Ray-AABB Intersection
// =============================================================================

__device__ __host__ inline bool ray_aabb_intersection(
    const float3& ray_o,
    const float3& ray_d,
    const float3& aabb_min,
    const float3& aabb_max,
    float& t_near,
    float& t_far
) {
    float3 inv_d = make_float3(1.0f / ray_d.x, 1.0f / ray_d.y, 1.0f / ray_d.z);

    float3 t_min = make_float3(
        (aabb_min.x - ray_o.x) * inv_d.x,
        (aabb_min.y - ray_o.y) * inv_d.y,
        (aabb_min.z - ray_o.z) * inv_d.z
    );

    float3 t_max = make_float3(
        (aabb_max.x - ray_o.x) * inv_d.x,
        (aabb_max.y - ray_o.y) * inv_d.y,
        (aabb_max.z - ray_o.z) * inv_d.z
    );

    float3 t1 = make_float3(
        fminf(t_min.x, t_max.x),
        fminf(t_min.y, t_max.y),
        fminf(t_min.z, t_max.z)
    );

    float3 t2 = make_float3(
        fmaxf(t_min.x, t_max.x),
        fmaxf(t_min.y, t_max.y),
        fmaxf(t_min.z, t_max.z)
    );

    t_near = fmaxf(fmaxf(t1.x, t1.y), t1.z);
    t_far = fminf(fminf(t2.x, t2.y), t2.z);

    return t_near <= t_far && t_far >= 0.0f;
}

// =============================================================================
// Volume Rendering Functions
// =============================================================================

__device__ __host__ inline float compute_alpha(float density, float dt) {
    return 1.0f - expf(-density * dt);
}

__device__ __host__ inline float compute_transmittance(float accumulated_density) {
    return expf(-accumulated_density);
}

// =============================================================================
// Test 1: Ray-AABB Intersection
// =============================================================================

bool test_ray_aabb_intersection() {
    printf("\n=== Test 1: Ray-AABB Intersection ===\n");

    float3 aabb_min = make_float3(-1.0f, -1.0f, -1.0f);
    float3 aabb_max = make_float3(1.0f, 1.0f, 1.0f);

    // Test: Ray from outside pointing into box
    float3 ray_o1 = make_float3(0.0f, 0.0f, -5.0f);
    float3 ray_d1 = make_float3(0.0f, 0.0f, 1.0f);
    float t_near1, t_far1;
    bool hit1 = ray_aabb_intersection(ray_o1, ray_d1, aabb_min, aabb_max, t_near1, t_far1);
    TEST_ASSERT(hit1, "Ray pointing into box should intersect");
    TEST_ASSERT_NEAR(t_near1, 4.0f, 1e-5f, "Near intersection should be at t=4");
    TEST_ASSERT_NEAR(t_far1, 6.0f, 1e-5f, "Far intersection should be at t=6");

    // Test: Ray from inside box
    float3 ray_o2 = make_float3(0.0f, 0.0f, 0.0f);
    float3 ray_d2 = make_float3(1.0f, 0.0f, 0.0f);
    float t_near2, t_far2;
    bool hit2 = ray_aabb_intersection(ray_o2, ray_d2, aabb_min, aabb_max, t_near2, t_far2);
    TEST_ASSERT(hit2, "Ray from inside should intersect");
    TEST_ASSERT(t_near2 < 0.0f, "Near intersection should be negative (behind ray origin)");
    TEST_ASSERT_NEAR(t_far2, 1.0f, 1e-5f, "Far intersection should be at t=1");

    // Test: Ray pointing away from box
    float3 ray_o3 = make_float3(0.0f, 0.0f, -5.0f);
    float3 ray_d3 = make_float3(0.0f, 0.0f, -1.0f);
    float t_near3, t_far3;
    bool hit3 = ray_aabb_intersection(ray_o3, ray_d3, aabb_min, aabb_max, t_near3, t_far3);
    TEST_ASSERT(!hit3, "Ray pointing away from box should not intersect");

    // Test: Ray parallel to box (misses)
    float3 ray_o4 = make_float3(0.0f, 5.0f, 0.0f);
    float3 ray_d4 = make_float3(1.0f, 0.0f, 0.0f);
    float t_near4, t_far4;
    bool hit4 = ray_aabb_intersection(ray_o4, ray_d4, aabb_min, aabb_max, t_near4, t_far4);
    TEST_ASSERT(!hit4, "Ray parallel and outside box should not intersect");

    // Test: Ray at box corner (edge case)
    float3 ray_o5 = make_float3(-2.0f, -2.0f, -2.0f);
    float3 ray_d5 = normalize(make_float3(1.0f, 1.0f, 1.0f));
    float t_near5, t_far5;
    bool hit5 = ray_aabb_intersection(ray_o5, ray_d5, aabb_min, aabb_max, t_near5, t_far5);
    TEST_ASSERT(hit5, "Ray through box corner should intersect");

    printf("✅ Test 1 PASSED: Ray-AABB intersection works correctly\n");
    return true;
}

// =============================================================================
// Test 2: Alpha and Transmittance Computation
// =============================================================================

bool test_alpha_transmittance() {
    printf("\n=== Test 2: Alpha and Transmittance Computation ===\n");

    // Test alpha = 1 - exp(-density * dt)
    float density1 = 1.0f;
    float dt1 = 1.0f;
    float alpha1 = compute_alpha(density1, dt1);
    float expected_alpha1 = 1.0f - expf(-1.0f);  // ~0.632
    TEST_ASSERT_NEAR(alpha1, expected_alpha1, 1e-5f,
                    "Alpha should equal 1 - exp(-density*dt)");

    // Test alpha approaches 1 for large density
    float alpha_large = compute_alpha(100.0f, 1.0f);
    TEST_ASSERT(alpha_large > 0.99f, "Alpha should approach 1 for large density");

    // Test alpha approaches 0 for small density
    float alpha_small = compute_alpha(0.001f, 0.001f);
    TEST_ASSERT(alpha_small < 0.002f, "Alpha should be very small for tiny density");

    // Test transmittance = exp(-accumulated_density)
    float transmittance1 = compute_transmittance(1.0f);
    TEST_ASSERT_NEAR(transmittance1, expf(-1.0f), 1e-5f,
                    "Transmittance should equal exp(-accumulated_density)");

    // Test transmittance at zero accumulated density
    float transmittance_zero = compute_transmittance(0.0f);
    TEST_ASSERT_NEAR(transmittance_zero, 1.0f, 1e-6f,
                    "Transmittance should be 1.0 with no accumulated density");

    // Test transmittance decreases with accumulated density
    TEST_ASSERT(compute_transmittance(0.5f) > compute_transmittance(1.0f),
                "Transmittance should decrease with accumulated density");
    TEST_ASSERT(compute_transmittance(1.0f) > compute_transmittance(2.0f),
                "Transmittance should decrease monotonically");

    printf("✅ Test 2 PASSED: Alpha and transmittance computation work correctly\n");
    return true;
}

// =============================================================================
// Test 3: Volume Rendering - Single Sample
// =============================================================================

bool test_volume_rendering_single_sample() {
    printf("\n=== Test 3: Volume Rendering - Single Sample ===\n");

    // Single sample at transmittance T=1.0, density=1.0, dt=1.0, color=(1,0,0)
    float T = 1.0f;
    float density = 1.0f;
    float dt = 1.0f;
    float3 color = make_float3(1.0f, 0.0f, 0.0f);

    float alpha = compute_alpha(density, dt);
    float weight = T * alpha;
    float3 accumulated_color = color * weight;

    // Expected: weight = 1.0 * (1 - exp(-1)) = 0.632
    TEST_ASSERT_NEAR(weight, 1.0f - expf(-1.0f), 1e-5f,
                    "Weight should be T * (1 - exp(-density*dt))");

    // Accumulated color should match weight * color
    TEST_ASSERT_NEAR(accumulated_color.x, weight, 1e-5f,
                    "Red channel should equal weight");
    TEST_ASSERT_NEAR(accumulated_color.y, 0.0f, 1e-6f,
                    "Green channel should be 0");
    TEST_ASSERT_NEAR(accumulated_color.z, 0.0f, 1e-6f,
                    "Blue channel should be 0");

    printf("✅ Test 3 PASSED: Single sample volume rendering works correctly\n");
    return true;
}

// =============================================================================
// Test 4: Volume Rendering - Multiple Samples
// =============================================================================

__global__ void test_multi_sample_rendering_kernel(
    const float* densities,
    const float3* colors,
    float dt,
    int n_samples,
    float3* output_color
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    float3 accum_color = make_float3(0.0f, 0.0f, 0.0f);
    float T = 1.0f;

    for (int i = 0; i < n_samples; i++) {
        float density = densities[i];
        float3 color = colors[i];

        float alpha = compute_alpha(density, dt);
        float weight = T * alpha;

        accum_color = accum_color + color * weight;

        T *= (1.0f - alpha);

        // Early ray termination
        if (T < 1e-4f) break;
    }

    *output_color = accum_color;
}

bool test_volume_rendering_multi_sample() {
    printf("\n=== Test 4: Volume Rendering - Multiple Samples ===\n");

    const int n_samples = 3;
    const float dt = 1.0f;

    // Three samples with different densities and colors
    float h_densities[n_samples] = {1.0f, 2.0f, 3.0f};
    float3 h_colors[n_samples] = {
        make_float3(1.0f, 0.0f, 0.0f),  // Red
        make_float3(0.0f, 1.0f, 0.0f),  // Green
        make_float3(0.0f, 0.0f, 1.0f)   // Blue
    };

    float* d_densities;
    float3* d_colors;
    float3* d_output;

    CHECK_CUDA_THROW(cudaMalloc(&d_densities, n_samples * sizeof(float)));
    CHECK_CUDA_THROW(cudaMalloc(&d_colors, n_samples * sizeof(float3)));
    CHECK_CUDA_THROW(cudaMalloc(&d_output, sizeof(float3)));

    CHECK_CUDA_THROW(cudaMemcpy(d_densities, h_densities, n_samples * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_THROW(cudaMemcpy(d_colors, h_colors, n_samples * sizeof(float3), cudaMemcpyHostToDevice));

    test_multi_sample_rendering_kernel<<<1, 1>>>(
        d_densities, d_colors, dt, n_samples, d_output
    );
    CHECK_CUDA_THROW(cudaDeviceSynchronize());

    float3 h_output;
    CHECK_CUDA_THROW(cudaMemcpy(&h_output, d_output, sizeof(float3), cudaMemcpyDeviceToHost));

    // Test: Output color should be a blend of all colors
    // First sample contributes most (T=1.0), subsequent samples contribute less
    TEST_ASSERT(h_output.x > 0.0f, "Should have red component from first sample");
    TEST_ASSERT(h_output.y > 0.0f, "Should have green component from second sample");
    TEST_ASSERT(h_output.z > 0.0f, "Should have blue component from third sample");

    // Test: Red should contribute most (earliest sample)
    TEST_ASSERT(h_output.x > h_output.y && h_output.x > h_output.z,
                "Red (first sample) should contribute most");

    // Test: Total color intensity should be reasonable
    float total_intensity = h_output.x + h_output.y + h_output.z;
    TEST_ASSERT(total_intensity > 0.0f && total_intensity <= 3.0f,
                "Total intensity should be in reasonable range");

    // Cleanup
    CHECK_CUDA_THROW(cudaFree(d_densities));
    CHECK_CUDA_THROW(cudaFree(d_colors));
    CHECK_CUDA_THROW(cudaFree(d_output));

    printf("✅ Test 4 PASSED: Multi-sample volume rendering works correctly\n");
    return true;
}

// =============================================================================
// Test 5: Ray Direction Normalization
// =============================================================================

bool test_ray_direction_normalization() {
    printf("\n=== Test 5: Ray Direction Normalization ===\n");

    // Test various ray directions
    float3 directions[] = {
        make_float3(1.0f, 0.0f, 0.0f),
        make_float3(0.0f, 1.0f, 0.0f),
        make_float3(0.0f, 0.0f, 1.0f),
        make_float3(1.0f, 1.0f, 0.0f),
        make_float3(1.0f, 1.0f, 1.0f),
        make_float3(3.0f, 4.0f, 0.0f)
    };

    for (int i = 0; i < 6; i++) {
        float3 normalized = normalize(directions[i]);
        float len = length(normalized);

        TEST_ASSERT_NEAR(len, 1.0f, 1e-5f, "Normalized direction should have length 1.0");

        // Test: Direction should be proportional to original
        float original_len = length(directions[i]);
        float3 expected = make_float3(
            directions[i].x / original_len,
            directions[i].y / original_len,
            directions[i].z / original_len
        );

        TEST_ASSERT_NEAR(normalized.x, expected.x, 1e-5f, "X component should match");
        TEST_ASSERT_NEAR(normalized.y, expected.y, 1e-5f, "Y component should match");
        TEST_ASSERT_NEAR(normalized.z, expected.z, 1e-5f, "Z component should match");
    }

    printf("✅ Test 5 PASSED: Ray direction normalization works correctly\n");
    return true;
}

// =============================================================================
// Test 6: Depth Sorting
// =============================================================================

__global__ void test_depth_sorting_kernel(
    float* depths,
    int* indices,
    int n
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    // Simple bubble sort for testing
    for (int i = 0; i < n - 1; i++) {
        for (int j = 0; j < n - i - 1; j++) {
            if (depths[indices[j]] > depths[indices[j + 1]]) {
                int temp = indices[j];
                indices[j] = indices[j + 1];
                indices[j + 1] = temp;
            }
        }
    }
}

bool test_depth_sorting() {
    printf("\n=== Test 6: Depth Sorting ===\n");

    const int n = 5;
    float h_depths[n] = {3.5f, 1.2f, 4.8f, 0.3f, 2.7f};
    int h_indices[n] = {0, 1, 2, 3, 4};

    float* d_depths;
    int* d_indices;

    CHECK_CUDA_THROW(cudaMalloc(&d_depths, n * sizeof(float)));
    CHECK_CUDA_THROW(cudaMalloc(&d_indices, n * sizeof(int)));

    CHECK_CUDA_THROW(cudaMemcpy(d_depths, h_depths, n * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_THROW(cudaMemcpy(d_indices, h_indices, n * sizeof(int), cudaMemcpyHostToDevice));

    test_depth_sorting_kernel<<<1, 1>>>(d_depths, d_indices, n);
    CHECK_CUDA_THROW(cudaDeviceSynchronize());

    int h_sorted_indices[n];
    CHECK_CUDA_THROW(cudaMemcpy(h_sorted_indices, d_indices, n * sizeof(int), cudaMemcpyDeviceToHost));

    // Verify sorted order: 0.3, 1.2, 2.7, 3.5, 4.8
    // Indices should be: 3, 1, 4, 0, 2
    TEST_ASSERT(h_sorted_indices[0] == 3, "First should be index 3 (depth 0.3)");
    TEST_ASSERT(h_sorted_indices[1] == 1, "Second should be index 1 (depth 1.2)");
    TEST_ASSERT(h_sorted_indices[2] == 4, "Third should be index 4 (depth 2.7)");
    TEST_ASSERT(h_sorted_indices[3] == 0, "Fourth should be index 0 (depth 3.5)");
    TEST_ASSERT(h_sorted_indices[4] == 2, "Fifth should be index 2 (depth 4.8)");

    // Verify depths are in ascending order
    for (int i = 0; i < n - 1; i++) {
        float depth_i = h_depths[h_sorted_indices[i]];
        float depth_next = h_depths[h_sorted_indices[i + 1]];
        TEST_ASSERT(depth_i <= depth_next, "Depths should be in ascending order");
    }

    // Cleanup
    CHECK_CUDA_THROW(cudaFree(d_depths));
    CHECK_CUDA_THROW(cudaFree(d_indices));

    printf("✅ Test 6 PASSED: Depth sorting works correctly\n");
    return true;
}

// =============================================================================
// Main Test Runner
// =============================================================================

int main() {
    printf("\n");
    printf("╔════════════════════════════════════════════════════════╗\n");
    printf("║     RENDERER UNIT TESTS                                ║\n");
    printf("╚════════════════════════════════════════════════════════╝\n");

    int passed = 0;
    int total = 6;

    if (test_ray_aabb_intersection()) passed++;
    if (test_alpha_transmittance()) passed++;
    if (test_volume_rendering_single_sample()) passed++;
    if (test_volume_rendering_multi_sample()) passed++;
    if (test_ray_direction_normalization()) passed++;
    if (test_depth_sorting()) passed++;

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
