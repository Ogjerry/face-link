#define CPU_UTIL
#ifdef  CPU_UTIL

#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <cuda_runtime.h>
#include <cassert>


#define CHECK(call)                                                          \
{                                                                                 \
    const cudaError_t error = call;                                               \
    if (error != cudaSuccess)                                                     \
    {                                                                             \
        printf("Error: %s:%d, ", __FILE__, __LINE__);                             \
        printf("code: %d, reason: %s\n", error, cudaGetErrorString(error));       \
        exit(1);                                                                  \
    }                                                                             \
}

#define ASSERT_PTR_VALID(ptr) \
{ \
    if ((ptr) == nullptr) { \
        fprintf(stderr, "FATAL ERROR: Pointer check failed for '%s' (%s:%d)\n", \
                #ptr, __FILE__, __LINE__); /*'#' sign will extract the variable name for print */ \
        abort(); \
    } else { \
        /* Print pointer value on success for debugging */ \
        printf("Debug: Pointer '%s' is valid at %p (%s:%d)\n", #ptr, (void*)(ptr), __FILE__, __LINE__); \
    } \
}

#define CHECK_CUSOLVER(call)                              \
    {                                                     \
        cusolverStatus_t status = (call);                 \
        if (status != CUSOLVER_STATUS_SUCCESS) {          \
            fprintf(stderr, "cuSOLVER error at %s:%d: %d\n" ,__FILE__, __LINE__, status);       \
            exit(EXIT_FAILURE);                           \
        }                                                 \
    }


#define CHECK_CUBLAS(call)                                \
    {                                                     \
        cublasStatus_t status = (call);                   \
        if (status != CUBLAS_STATUS_SUCCESS) {            \
            fprintf(stderr, "cuBLAS error at %s:%d: %d \n", __FILE__, __LINE__, status);         \
            exit(EXIT_FAILURE);                           \
        }                                                 \
    }



#define CUDA_CHECK(val) { gpu_check((val), #val, __FILE__, __LINE__); }
inline void gpu_check(cudaError_t code, const char* const func, const char* const file, int const line) {
    if (code != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s:%d code=%d(%s) \"%s\" \n", file, line, static_cast<unsigned int>(code), cudaGetErrorName(code), cudaGetErrorString(code));
        // cuda-gdb will break here if you run with --break-on-error-assert
        assert(code == cudaSuccess);
    }
}






#endif
