#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

// CUTLASS includes
#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/epilogue/thread/linear_combination_relu.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/layout/matrix.h>
#include <cutlass/numeric_types.h>

namespace cutlass_gemm {

// ============================================================================
// Type aliases for FP16 computation with FP32 accumulation
// ============================================================================
using ElementInput = cutlass::half_t;
using ElementOutput = cutlass::half_t;
using ElementAccumulator = float;
using ElementCompute = float;

// ============================================================================
// Epilogue for GEMM + Bias + ReLU fusion
// The epilogue computes: D = max(0, alpha * A*B + beta * C)
// Where C contains the bias (broadcast across columns in col-major)
// ============================================================================
using EpilogueBiasRelu = cutlass::epilogue::thread::LinearCombinationRelu<
    ElementOutput,                                           // Output type
    128 / cutlass::sizeof_bits<ElementOutput>::value,        // Elements per access (8 for FP16)
    ElementAccumulator,                                      // Accumulator type
    ElementCompute,                                          // Compute type
    cutlass::epilogue::thread::ScaleType::NoBetaScaling     // Beta scaling mode
>;

// Standard epilogue without ReLU (for output layers)
using EpilogueBias = cutlass::epilogue::thread::LinearCombination<
    ElementOutput,
    128 / cutlass::sizeof_bits<ElementOutput>::value,
    ElementAccumulator,
    ElementCompute
>;

// ============================================================================
// GEMM kernel types matching cuBLAS column-major convention
//
// cuBLAS computes: C[M,N] = A[M,K] * B[K,N] (all column-major)
//
// For the MLP forward pass:
//   cublasHgemm(CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, ...)
//   where M = output_features, N = n_points, K = input_features
//
// This CUTLASS kernel matches that exact convention.
// ============================================================================

// Optimized for Ampere (SM80+) with Tensor Cores
using GemmBiasRelu_SM80 = cutlass::gemm::device::Gemm<
    ElementInput,                          // Element A
    cutlass::layout::ColumnMajor,          // Layout A (Weights)
    ElementInput,                          // Element B
    cutlass::layout::ColumnMajor,          // Layout B (Input)
    ElementOutput,                         // Element C
    cutlass::layout::ColumnMajor,          // Layout C (Output)
    ElementAccumulator,                    // Accumulator
    cutlass::arch::OpClassTensorOp,        // Use Tensor Cores
    cutlass::arch::Sm80,                   // Target SM80 (Ampere)
    cutlass::gemm::GemmShape<64, 128, 32>,  // Threadblock tile
    cutlass::gemm::GemmShape<32, 64, 32>,   // Warp tile
    cutlass::gemm::GemmShape<16, 8, 16>,    // Instruction shape (Tensor Core)
    EpilogueBiasRelu,                       // Fused Bias + ReLU
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, // Swizzle
    3                                       // Stages
>;

// Version without ReLU for output layers
using GemmBias_SM80 = cutlass::gemm::device::Gemm<
    ElementInput,
    cutlass::layout::ColumnMajor,
    ElementInput,
    cutlass::layout::ColumnMajor,
    ElementOutput,
    cutlass::layout::ColumnMajor,
    ElementAccumulator,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<64, 128, 32>,
    cutlass::gemm::GemmShape<32, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    EpilogueBias,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    3
>;

// ============================================================================
// Wrapper function for fused GEMM + Bias + ReLU
//
// Matches cuBLAS convention exactly:
//   C[M,N] = ReLU(A[M,K] * B[K,N] + bias[M])
//
// Parameters match cublasHgemm(CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, ...):
//   M: output features (e.g., D_hidden)
//   N: batch size (n_points)
//   K: input features (e.g., D_in)
//   A: weight matrix [M, K] column-major, lda = M
//   B: input matrix [K, N] column-major, ldb = K
//   bias: bias vector [M] (broadcast across N columns)
//   C: output matrix [M, N] column-major, ldc = M
// ============================================================================
// Alignment requirements for TensorOp kernel
// N must be >= threadblock tile N (128) and divisible by 8
// K must be divisible by threadblock tile K (32) for TensorCore alignment
// M must be >= threadblock tile M (64)
constexpr int TILE_M = 64;
constexpr int TILE_N = 128;
constexpr int TILE_K = 32;
constexpr int ALIGN_K = 8;  // Minimum K alignment for FP16 TensorCore

inline bool check_alignment(int M, int N, int K) {
    // TensorOp kernels have alignment requirements:
    // - N must be >= 128 for sufficient parallelism (threadblock tile N)
    // - K must be divisible by 8 (FP16 vector load alignment for MMA)
    // - M must be >= 64 for tile coverage
    // Note: We don't require N % 8 == 0 here - CUTLASS's can_implement()
    // will handle edge cases with partial tiles. Only K alignment is critical.
    return (N >= TILE_N) && (K % ALIGN_K == 0) && (M >= TILE_M);
}

inline cudaError_t fused_gemm_bias_relu(
    int M, int N, int K,
    const __half* A,        // Weights [M, K], lda = M
    int lda,
    const __half* B,        // Input [K, N], ldb = K
    int ldb,
    const __half* bias,     // Bias [M]
    __half* C,              // Output [M, N], ldc = M
    int ldc,
    cudaStream_t stream = nullptr
) {
    // Early exit if problem size doesn't meet alignment requirements
    if (!check_alignment(M, N, K)) {
        return cudaErrorInvalidConfiguration;
    }

    using Gemm = GemmBiasRelu_SM80;

    // Problem size
    cutlass::gemm::GemmCoord problem_size(M, N, K);

    // Epilogue parameters: alpha = 1.0, beta = 1.0 (to add bias)
    typename Gemm::EpilogueOutputOp::Params epilogue_params(
        ElementCompute(1.0f),  // alpha
        ElementCompute(1.0f)   // beta (for bias addition)
    );

    // GEMM arguments
    // Note: For bias broadcast, we use stride=0 which repeats the bias vector
    // But CUTLASS expects C to be the same shape as D for addition
    // We'll use a trick: pass bias with ldc=0 to broadcast across columns
    typename Gemm::Arguments args(
        problem_size,
        {reinterpret_cast<const ElementInput*>(A), lda},      // A (weights)
        {reinterpret_cast<const ElementInput*>(B), ldb},      // B (input)
        {reinterpret_cast<const ElementInput*>(bias), 0},     // C (bias with stride 0)
        {reinterpret_cast<ElementOutput*>(C), ldc},           // D (output)
        epilogue_params
    );

    // Instantiate GEMM
    Gemm gemm_op;

    // Check if arguments are supported
    cutlass::Status status = gemm_op.can_implement(args);
    if (status != cutlass::Status::kSuccess) {
        return cudaErrorInvalidConfiguration;
    }

    // Initialize (no workspace needed for this configuration)
    status = gemm_op.initialize(args, nullptr, stream);
    if (status != cutlass::Status::kSuccess) {
        return cudaErrorInvalidConfiguration;
    }

    // Run the GEMM
    status = gemm_op(stream);

    return (status == cutlass::Status::kSuccess) ? cudaSuccess : cudaErrorUnknown;
}

// ============================================================================
// Wrapper for GEMM + Bias (no ReLU) - for output layers
// ============================================================================
inline cudaError_t fused_gemm_bias(
    int M, int N, int K,
    const __half* A,
    int lda,
    const __half* B,
    int ldb,
    const __half* bias,
    __half* C,
    int ldc,
    cudaStream_t stream = nullptr
) {
    // Early exit if problem size doesn't meet alignment requirements
    if (!check_alignment(M, N, K)) {
        return cudaErrorInvalidConfiguration;
    }

    using Gemm = GemmBias_SM80;

    cutlass::gemm::GemmCoord problem_size(M, N, K);

    typename Gemm::EpilogueOutputOp::Params epilogue_params(
        ElementCompute(1.0f),
        ElementCompute(1.0f)
    );

    typename Gemm::Arguments args(
        problem_size,
        {reinterpret_cast<const ElementInput*>(A), lda},
        {reinterpret_cast<const ElementInput*>(B), ldb},
        {reinterpret_cast<const ElementInput*>(bias), 0},
        {reinterpret_cast<ElementOutput*>(C), ldc},
        epilogue_params
    );

    Gemm gemm_op;

    cutlass::Status status = gemm_op.can_implement(args);
    if (status != cutlass::Status::kSuccess) {
        return cudaErrorInvalidConfiguration;
    }

    status = gemm_op.initialize(args, nullptr, stream);
    if (status != cutlass::Status::kSuccess) {
        return cudaErrorInvalidConfiguration;
    }

    status = gemm_op(stream);

    return (status == cutlass::Status::kSuccess) ? cudaSuccess : cudaErrorUnknown;
}

} // namespace cutlass_gemm
