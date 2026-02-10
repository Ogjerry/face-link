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
// Activation Functions
// =============================================================================

__device__ __host__ inline float relu(float x) {
    return fmaxf(0.0f, x);
}

__device__ __host__ inline float relu_derivative(float x) {
    return x > 0.0f ? 1.0f : 0.0f;
}

__device__ __host__ inline float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __host__ inline float sigmoid_derivative(float x) {
    float s = sigmoid(x);
    return s * (1.0f - s);
}

__device__ __host__ inline float density_activation(float x) {
    return expf(x);
}

__device__ __host__ inline float density_activation_derivative(float x) {
    return expf(x);  // d/dx exp(x) = exp(x)
}

// =============================================================================
// Test 1: ReLU Activation
// =============================================================================

bool test_relu_activation() {
    printf("\n=== Test 1: ReLU Activation ===\n");

    // Test positive values
    TEST_ASSERT_NEAR(relu(1.0f), 1.0f, 1e-6f, "ReLU(1.0) should be 1.0");
    TEST_ASSERT_NEAR(relu(5.0f), 5.0f, 1e-6f, "ReLU(5.0) should be 5.0");

    // Test zero
    TEST_ASSERT_NEAR(relu(0.0f), 0.0f, 1e-6f, "ReLU(0.0) should be 0.0");

    // Test negative values
    TEST_ASSERT_NEAR(relu(-1.0f), 0.0f, 1e-6f, "ReLU(-1.0) should be 0.0");
    TEST_ASSERT_NEAR(relu(-5.0f), 0.0f, 1e-6f, "ReLU(-5.0) should be 0.0");

    // Test derivative
    TEST_ASSERT_NEAR(relu_derivative(1.0f), 1.0f, 1e-6f, "ReLU'(positive) should be 1.0");
    TEST_ASSERT_NEAR(relu_derivative(-1.0f), 0.0f, 1e-6f, "ReLU'(negative) should be 0.0");

    printf("✅ Test 1 PASSED: ReLU activation works correctly\n");
    return true;
}

// =============================================================================
// Test 2: Sigmoid Activation
// =============================================================================

bool test_sigmoid_activation() {
    printf("\n=== Test 2: Sigmoid Activation ===\n");

    // Test zero
    TEST_ASSERT_NEAR(sigmoid(0.0f), 0.5f, 1e-6f, "sigmoid(0) should be 0.5");

    // Test large positive
    TEST_ASSERT_NEAR(sigmoid(10.0f), 1.0f, 1e-3f, "sigmoid(large positive) should approach 1.0");

    // Test large negative
    TEST_ASSERT_NEAR(sigmoid(-10.0f), 0.0f, 1e-3f, "sigmoid(large negative) should approach 0.0");

    // Test output range [0, 1]
    for (float x = -5.0f; x <= 5.0f; x += 0.5f) {
        float s = sigmoid(x);
        TEST_ASSERT(s >= 0.0f && s <= 1.0f, "Sigmoid output should be in [0, 1]");
    }

    // Test derivative at zero (should be 0.25)
    float deriv_at_zero = sigmoid_derivative(0.0f);
    TEST_ASSERT_NEAR(deriv_at_zero, 0.25f, 1e-6f, "sigmoid'(0) should be 0.25");

    printf("✅ Test 2 PASSED: Sigmoid activation works correctly\n");
    return true;
}

// =============================================================================
// Test 3: Density Activation (Exponential)
// =============================================================================

bool test_density_activation() {
    printf("\n=== Test 3: Density Activation (Exponential) ===\n");

    // Test zero
    TEST_ASSERT_NEAR(density_activation(0.0f), 1.0f, 1e-6f, "exp(0) should be 1.0");

    // Test positive values
    TEST_ASSERT_NEAR(density_activation(1.0f), expf(1.0f), 1e-5f, "exp(1) should match std::exp(1)");
    TEST_ASSERT_NEAR(density_activation(2.0f), expf(2.0f), 1e-5f, "exp(2) should match std::exp(2)");

    // Test negative values (density can be < 1 for empty space)
    TEST_ASSERT_NEAR(density_activation(-1.0f), expf(-1.0f), 1e-6f, "exp(-1) should be ~0.368");
    TEST_ASSERT_NEAR(density_activation(-2.0f), expf(-2.0f), 1e-6f, "exp(-2) should be ~0.135");

    // Test derivative equals function value
    for (float x = -2.0f; x <= 2.0f; x += 0.5f) {
        float val = density_activation(x);
        float deriv = density_activation_derivative(x);
        TEST_ASSERT_NEAR(val, deriv, 1e-5f, "exp'(x) should equal exp(x)");
    }

    // Test always positive
    for (float x = -10.0f; x <= 10.0f; x += 1.0f) {
        TEST_ASSERT(density_activation(x) > 0.0f, "Exponential should always be positive");
    }

    printf("✅ Test 3 PASSED: Density activation works correctly\n");
    return true;
}

// =============================================================================
// Test 4: Forward Pass - Single Layer
// =============================================================================

__global__ void test_single_layer_forward_kernel(
    const float* input,
    const float* weights,
    const float* bias,
    float* output,
    int input_dim,
    int output_dim,
    int n_samples
) {
    int sample_idx = blockIdx.x;
    int out_idx = threadIdx.x;

    if (sample_idx >= n_samples || out_idx >= output_dim) return;

    // Compute: output = ReLU(W * input + bias)
    float sum = bias[out_idx];
    for (int i = 0; i < input_dim; i++) {
        sum += weights[out_idx * input_dim + i] * input[sample_idx * input_dim + i];
    }
    output[sample_idx * output_dim + out_idx] = relu(sum);
}

bool test_forward_pass_single_layer() {
    printf("\n=== Test 4: Forward Pass - Single Layer ===\n");

    const int n_samples = 2;
    const int input_dim = 3;
    const int output_dim = 2;

    // Simple test data
    float h_input[n_samples * input_dim] = {
        1.0f, 2.0f, 3.0f,   // Sample 1
        0.5f, 1.5f, 2.5f    // Sample 2
    };

    // Identity-like weights for easier verification
    float h_weights[output_dim * input_dim] = {
        1.0f, 0.0f, 0.0f,  // Output 0 = input[0]
        0.0f, 1.0f, 0.0f   // Output 1 = input[1]
    };

    float h_bias[output_dim] = {0.0f, 0.0f};

    // Allocate device memory
    float *d_input, *d_weights, *d_bias, *d_output;
    CHECK_CUDA_THROW(cudaMalloc(&d_input, n_samples * input_dim * sizeof(float)));
    CHECK_CUDA_THROW(cudaMalloc(&d_weights, output_dim * input_dim * sizeof(float)));
    CHECK_CUDA_THROW(cudaMalloc(&d_bias, output_dim * sizeof(float)));
    CHECK_CUDA_THROW(cudaMalloc(&d_output, n_samples * output_dim * sizeof(float)));

    CHECK_CUDA_THROW(cudaMemcpy(d_input, h_input, n_samples * input_dim * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_THROW(cudaMemcpy(d_weights, h_weights, output_dim * input_dim * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_THROW(cudaMemcpy(d_bias, h_bias, output_dim * sizeof(float), cudaMemcpyHostToDevice));

    // Run forward pass
    test_single_layer_forward_kernel<<<n_samples, output_dim>>>(
        d_input, d_weights, d_bias, d_output,
        input_dim, output_dim, n_samples
    );
    CHECK_CUDA_THROW(cudaDeviceSynchronize());

    // Copy results back
    float h_output[n_samples * output_dim];
    CHECK_CUDA_THROW(cudaMemcpy(h_output, d_output, n_samples * output_dim * sizeof(float), cudaMemcpyDeviceToHost));

    // Verify results
    // Sample 1: output[0] = relu(1.0 + 0.0 + 0.0) = 1.0, output[1] = relu(0.0 + 2.0 + 0.0) = 2.0
    TEST_ASSERT_NEAR(h_output[0], 1.0f, 1e-5f, "Sample 1, output 0 should be 1.0");
    TEST_ASSERT_NEAR(h_output[1], 2.0f, 1e-5f, "Sample 1, output 1 should be 2.0");

    // Sample 2: output[0] = relu(0.5 + 0.0 + 0.0) = 0.5, output[1] = relu(0.0 + 1.5 + 0.0) = 1.5
    TEST_ASSERT_NEAR(h_output[2], 0.5f, 1e-5f, "Sample 2, output 0 should be 0.5");
    TEST_ASSERT_NEAR(h_output[3], 1.5f, 1e-5f, "Sample 2, output 1 should be 1.5");

    // Cleanup
    CHECK_CUDA_THROW(cudaFree(d_input));
    CHECK_CUDA_THROW(cudaFree(d_weights));
    CHECK_CUDA_THROW(cudaFree(d_bias));
    CHECK_CUDA_THROW(cudaFree(d_output));

    printf("✅ Test 4 PASSED: Forward pass single layer works correctly\n");
    return true;
}

// =============================================================================
// Test 5: Backward Pass - Gradient Flow
// =============================================================================

__global__ void test_backward_relu_kernel(
    const float* upstream_grad,
    const float* forward_output,
    float* output_grad,
    int n_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;

    // Gradient through ReLU: grad_input = grad_output if output > 0, else 0
    output_grad[idx] = forward_output[idx] > 0.0f ? upstream_grad[idx] : 0.0f;
}

bool test_backward_pass_relu() {
    printf("\n=== Test 5: Backward Pass - ReLU Gradient ===\n");

    const int n_elements = 6;

    // Forward outputs (some positive, some zero/negative)
    float h_forward_output[n_elements] = {1.0f, 0.0f, -1.0f, 2.5f, 0.0f, 3.0f};

    // Upstream gradients
    float h_upstream_grad[n_elements] = {1.0f, 1.0f, 1.0f, 0.5f, 2.0f, 1.5f};

    float *d_upstream_grad, *d_forward_output, *d_output_grad;
    CHECK_CUDA_THROW(cudaMalloc(&d_upstream_grad, n_elements * sizeof(float)));
    CHECK_CUDA_THROW(cudaMalloc(&d_forward_output, n_elements * sizeof(float)));
    CHECK_CUDA_THROW(cudaMalloc(&d_output_grad, n_elements * sizeof(float)));

    CHECK_CUDA_THROW(cudaMemcpy(d_upstream_grad, h_upstream_grad, n_elements * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_THROW(cudaMemcpy(d_forward_output, h_forward_output, n_elements * sizeof(float), cudaMemcpyHostToDevice));

    // Run backward pass
    test_backward_relu_kernel<<<(n_elements + 255) / 256, 256>>>(
        d_upstream_grad, d_forward_output, d_output_grad, n_elements
    );
    CHECK_CUDA_THROW(cudaDeviceSynchronize());

    // Copy results
    float h_output_grad[n_elements];
    CHECK_CUDA_THROW(cudaMemcpy(h_output_grad, d_output_grad, n_elements * sizeof(float), cudaMemcpyDeviceToHost));

    // Verify: gradient passes through for positive values, blocked for non-positive
    TEST_ASSERT_NEAR(h_output_grad[0], 1.0f, 1e-6f, "Gradient should pass for positive value");
    TEST_ASSERT_NEAR(h_output_grad[1], 0.0f, 1e-6f, "Gradient should be zero for zero value");
    TEST_ASSERT_NEAR(h_output_grad[2], 0.0f, 1e-6f, "Gradient should be zero for negative value");
    TEST_ASSERT_NEAR(h_output_grad[3], 0.5f, 1e-6f, "Gradient should pass for positive value");
    TEST_ASSERT_NEAR(h_output_grad[4], 0.0f, 1e-6f, "Gradient should be zero for zero value");
    TEST_ASSERT_NEAR(h_output_grad[5], 1.5f, 1e-6f, "Gradient should pass for positive value");

    // Cleanup
    CHECK_CUDA_THROW(cudaFree(d_upstream_grad));
    CHECK_CUDA_THROW(cudaFree(d_forward_output));
    CHECK_CUDA_THROW(cudaFree(d_output_grad));

    printf("✅ Test 5 PASSED: Backward pass ReLU gradient works correctly\n");
    return true;
}

// =============================================================================
// Test 6: Gradient Numerical Stability
// =============================================================================

bool test_gradient_numerical_stability() {
    printf("\n=== Test 6: Gradient Numerical Stability ===\n");

    // Test very small values
    float small_val = 1e-10f;
    float grad = relu_derivative(small_val);
    TEST_ASSERT_NEAR(grad, 1.0f, 1e-6f, "Small positive value should have gradient 1.0");

    // Test very large values
    float large_val = 1e10f;
    grad = relu_derivative(large_val);
    TEST_ASSERT_NEAR(grad, 1.0f, 1e-6f, "Large positive value should have gradient 1.0");

    // Test sigmoid doesn't produce NaN or Inf
    for (float x = -20.0f; x <= 20.0f; x += 1.0f) {
        float s = sigmoid(x);
        float ds = sigmoid_derivative(x);
        TEST_ASSERT(!isnan(s) && !isinf(s), "Sigmoid should not produce NaN or Inf");
        TEST_ASSERT(!isnan(ds) && !isinf(ds), "Sigmoid derivative should not produce NaN or Inf");
    }

    // Test exponential doesn't overflow for reasonable range
    for (float x = -10.0f; x <= 10.0f; x += 1.0f) {
        float exp_val = density_activation(x);
        TEST_ASSERT(!isnan(exp_val) && !isinf(exp_val), "Exponential should not produce NaN or Inf in reasonable range");
    }

    printf("✅ Test 6 PASSED: Gradients are numerically stable\n");
    return true;
}

// =============================================================================
// Main Test Runner
// =============================================================================

int main() {
    printf("\n");
    printf("╔════════════════════════════════════════════════════════╗\n");
    printf("║     MLP FORWARD/BACKWARD UNIT TESTS                    ║\n");
    printf("╚════════════════════════════════════════════════════════╝\n");

    int passed = 0;
    int total = 6;

    if (test_relu_activation()) passed++;
    if (test_sigmoid_activation()) passed++;
    if (test_density_activation()) passed++;
    if (test_forward_pass_single_layer()) passed++;
    if (test_backward_pass_relu()) passed++;
    if (test_gradient_numerical_stability()) passed++;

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
