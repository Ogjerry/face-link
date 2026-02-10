#pragma once

#ifndef  MLP_H
#define  MLP_H

#include <cuda_fp16.h>
#include <cublas_v2.h>
#include "nerf_config.cuh"

#include <string>
#include "../common/cuda_wrappers.h"
//#include "hashing.cuh"
#include "occupancy_grid.cuh"
#include <curand_kernel.h>
#include "../common/math_utils.h"

/////////////////////////////////////////////////////////////////////////
// ------------- Multiple Layer Perceptron ------------- //
/////////////////////////////////////////////////////////////////////////


#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA Error in %s at line %d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
}



class MLP;
struct RendererWorkspace;
struct DeviceHashTableAccessor;


__global__ void init_mlp_biases_kernel(
    float* biases,
    size_t n_elements,
    float val
);

__global__ void init_mlp_weights_kernel(
    MLP* d_mlp,         // device mlp pointer
    int layer_ind, 
    unsigned long long seed
);


// --- Spherical Harmonics for View-Direction Encoding ---
const int SH_DEGREE = 3;
const int SH_COEFS = (SH_DEGREE + 1) * (SH_DEGREE + 1);


static __device__ inline void sh_encode(const float3& dir_in, __half* out_features) {
    // 1. Create a local copy to allow normalization
    float3 d = dir_in;

    // 2. Safe Normalization
    // We must normalize 'd' first, otherwise the SH math explodes on large rays
    float len_sq = d.x * d.x + d.y * d.y + d.z * d.z;
    if (len_sq > 1e-6f) {
        float inv_len = rsqrtf(len_sq);
        d.x *= inv_len;
        d.y *= inv_len;
        d.z *= inv_len;
    } else {
        // Fallback for zero-length rays to prevent NaN
        d = make_float3(1.0f, 0.0f, 0.0f);
    }

    // 3. Extract components AFTER normalization
    float x = d.x;
    float y = d.y;
    float z = d.z;

    // 4. Pre-calculate common powers and products
    float xx = x * x, yy = y * y, zz = z * z;
    float xy = x * y, yz = y * z, xz = x * z;

    // 5. Cast output to __half2 for vectorized 32-bit writes (2x faster than writing individual halves)
    __half2* out_features_h2 = reinterpret_cast<__half2*>(out_features);

    // --- Band 0 (1 coeff) & Band 1 (3 coeffs) ---
    // Index 0: (C0, -C1*y)
    out_features_h2[0] = __floats2half2_rn(0.2820947917f, -0.4886025119f * y);
    // Index 1: (C1*z, -C1*x)
    out_features_h2[1] = __floats2half2_rn(0.4886025119f * z, -0.4886025119f * x);

    // --- Band 2 (5 coeffs) ---
    // Index 2: (C2*xy, -C2*yz)
    out_features_h2[2] = __floats2half2_rn(1.0925484306f * xy, -1.0925484306f * yz);
    // Index 3: (C3*(3z^2 - 1), -C2*xz)
    out_features_h2[3] = __floats2half2_rn(0.3153915652f * (3.0f * zz - 1.0f), -1.0925484306f * xz);
    
    // --- Band 3 (7 coeffs) & remainder of Band 2 ---
    // Index 4: (C2*(x^2 - y^2), -C4*y*(3x^2 - y^2))
    out_features_h2[4] = __floats2half2_rn(0.5462742153f * (xx - yy), -0.5900435899f * y * (3.0f * xx - yy));
    // Index 5: (C5*xy*z, -C6*y*(5z^2 - 1))
    out_features_h2[5] = __floats2half2_rn(2.8906114426f * xy * z, -0.4570457995f * y * (5.0f * zz - 1.0f));
    // Index 6: (C7*z*(5z^2 - 3), -C6*x*(5z^2 - 1))
    out_features_h2[6] = __floats2half2_rn(0.3731763326f * z * (5.0f * zz - 3.0f), -0.4570457995f * x * (5.0f * zz - 1.0f));
    // Index 7: (C8*z*(x^2 - y^2), -C4*x*(x^2 - 3y^2))
    out_features_h2[7] = __floats2half2_rn(1.4453057213f * z * (xx - yy), -0.5900435899f * x * (xx - 3.0f * yy));
}
// --- Spherical Harmonics for View-Direction Encoding ---


// ---------------------------
// ------- CUBLAS HLPER ------
// ---------------------------

__device__ __forceinline__ __half hrelu(const __half& x) {
    // Return the maximum of x and 0. This is the ReLU function.
    return __hmax(x, __float2half(0.0f));
};

__global__ void add_bias_and_relu_kernel(
    __half* matrix, 
    const __half* bias, 
    int m,
    int n
);

__global__ void add_bias_kernel(
    __half* matrix, 
    const __half* bias, 
    int num_elements,
    int n_cols
);
// ---------------------------
// ------- CUBLAS HLPER ------
// ---------------------------


// ---------------------------
// ------- BACKWARD HLP ------
// ---------------------------

__global__ void encode_features_kernel(
    const int n_points,
    const DeviceHashTableAccessor* table_acc,
    const float3* d_positions,
    const float4* d_view_dirs,
    const uint32_t* d_ray_indices,
    __half* d_hash_features_out,
    __half* d_sh_features_out
);

__global__ void backprop_relu_kernel(
    float* grad_in_out, 
    const __half* activations, 
    size_t n_elements
);


__global__ void mlp_adam_update_kernel(
    __half* __restrict__ params,      // Network parameters in FP16
    float* __restrict__ grads,// Gradients in FP32
    float* __restrict__ m,          // 1st moment (Adam) in FP32
    float* __restrict__ v,          // 2nd moment (Adam) in FP32
    int n_elements,
    float lr,
    float beta1,
    float beta2,
    float epsilon,
    int t,
    float l2_reg_weight,
    float grad_unscaler
);


__global__ void sum_bias_gradients_kernel(
    const float* d_output_grads, // Incoming gradients [n_points, n_cols]
    float* d_bias_grads,          // Output bias gradients [n_cols]
    int n_points, 
    int n_cols
);

__global__ void backprop_output_activations_kernel(
    int n_points,
    const float* dL_d_density,       // from loss function
    const float* dL_d_color,         // from loss function
    const __half* d_raw_density_out,  // raw output from density net (before softplus)
    const __half* d_raw_rgb_out,      // raw output from color net (before sigmoid)
    float* d_grad_density,           // output grad for density net
    float* d_grad_color              // output grad for color net
);

__global__ void split_and_add_grads_kernel(
    int n_points,
    const float* d_grad_color_input, // Gradient coming back from the color network
    float* d_grad_density_output,    // Gradient for the density network's output (additive)
    float* d_grad_sh_features        // Gradient for the SH features
);


// ---------------------------
// ------- BACKWARD HLP ------
// ---------------------------





// ---------------------------
// ------- FUSED KERNELS ------
// ---------------------------
__global__ void fused_forward_fully_connected_kernel(
    const __half* __restrict__ input,
    const __half* __restrict__ weights,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    int M, int N, int K,
    bool has_relu
);

__global__ void fused_backward_fully_connected_kernel(
    const __half* __restrict__ grad_output,
    const __half* __restrict__ input,
    const __half* __restrict__ weights,
    const __half* __restrict__ activations, // The output of the forward layer (before activation for ReLU)
    __half* __restrict__ grad_input,
    float* __restrict__ grad_weights,
    float* __restrict__ grad_bias,
    int M, int N, int K,
    bool has_relu
);
// ---------------------------
// ------- FUSED KERNELS ------
// ---------------------------




class MLP {
public:
        // --- Network Dimensions ---
    static constexpr int D_in = N_LEVELS * F_val;
    static constexpr int D_hidden = 64;
    static constexpr int D_geo_feat = 16; // Geometric features to pass to color network (padded from 15 to 16 for CUTLASS alignment)
    static constexpr int D_density_out = 1 + D_geo_feat; // 1 for density, 16 for features
    static constexpr int D_color_in = D_geo_feat + SH_COEFS;
    static constexpr int D_color_hidden = 64;
    static constexpr int D_color_out = 3; // RGB

    static constexpr float EXP_CLAMP_VAL = 1e+4f;


private:
    // --- PARAMETER BUFFERS (FP16 + FP32 COPY) ---
    CudaManagedBuffer<__half> m_params_buffer;
    CudaManagedBuffer<float>  m_master_params_buffer;

    // --- GRADIENT BUFFERS (FP32) ---
    CudaManagedBuffer<float>  m_grads_buffer;

    // --- ADAM OPTIMIZER STATE BUFFERS (FP32) ---
    CudaManagedBuffer<float>  m_optimizer_m_buffer; // For Adam 'm' state
    CudaManagedBuffer<float>  m_optimizer_v_buffer; // For Adam 'v' state


    // Helper for backprop
    __device__ float dot_product(int N, const float* a, const float* b, int stride_b=1) const {
        float accum = 0;
        for(int i=0; i<N; ++i) accum += a[i] * (b[i*stride_b]);
        return accum;
    }
     __device__ float dot_product(int N, const float* a, float b_val) const {
        float accum = 0;
        for(int i=0; i<N; ++i) accum += a[i] * b_val;
        return accum;
    }

public:
    // --- Public Methods ---
    MLP(unsigned long long seed);


    // --- SLICE BUFFER POINTER ---
    __half *p_density_w1, *p_density_b1;
    __half *p_density_w2, *p_density_b2;
    __half *p_color_w1,   *p_color_b1;
    __half *p_color_w2,   *p_color_b2;
    __half *p_color_w3,   *p_color_b3;

    // Gradient Pointers
    float *g_density_w1, *g_density_b1;
    float *g_density_w2, *g_density_b2;
    float *g_color_w1,   *g_color_b1;
    float *g_color_w2,   *g_color_b2;
    float *g_color_w3,   *g_color_b3;

    // Optimizer Pointers
    // 1st moment (m)
    float* m_dw1_m, *m_db1_m;
    float* m_dw2_m, *m_db2_m;
    float* m_cw1_m, *m_cb1_m;
    float* m_cw2_m, *m_cb2_m;
    float* m_cw3_m, *m_cb3_m;
    // 2nd moment (v)
    float* m_dw1_v, *m_db1_v;
    float* m_dw2_v, *m_db2_v;
    float* m_cw1_v, *m_cb1_v;
    float* m_cw2_v, *m_cb2_v;
    float* m_cw3_v, *m_cb3_v;


    // --- MULTI-GPU: Add accessors for each GRADIENT buffer ---
    float* all_gradients_ptr() { return m_grads_buffer.get(); }
    size_t all_gradients_size_in_elements() { return m_grads_buffer.size(); }
    size_t all_gradients_size_in_bytes() { return m_grads_buffer.nbytes(); }


    /**
     * The key concept is that density (σ) is a property of the 3D point 
     * in space and should not change based on your viewing angle. 
     * However, color (RGB) should change with the viewing angle to
     * model effects like reflections and shininess.
     * 
     *         [ 3D Position 'x' ]                     [ View Direction 'd' ]
                       |                                         |
                       |                                         |
                       v                                         v
            +---------------------+                   +--------------------------+
            | Multi-Res Hash      |                   | Spherical Harmonics (SH) |
            | Encoder             |                   | Encoder                  |
            +---------------------+                   +--------------------------+
                       |                                         |
                       |                                         |
           [ 32D Hash Features ]                                 |
                       |                                         |
                       v                                         |
      +----------------------------------+                       |
      |      DENSITY NETWORK             |                       |
      |----------------------------------|                       |
      |   Layer 1: (32 -> 64) + ReLU     |                       |
      |              |                   |                       |
      |              v                   |                       |
      |   Layer 2: (64 -> 16)            |                       |
      +----------------------------------+                       |
                       |                                         |
      (The 16 outputs from this network are split into two parts)|
                       |                                         |
           +-----------+-----------+                             |
           |                       |                             |
           v                       v                             |
    [ Final Density σ ]  [ 15D Geometric Features ]     [ 4D SH Features ]
    (Output #1)              |                                 |
                             |                                 |
                             +---------------+-----------------+
                                             |
                                             v
                                 +---------------------+
                                 |    Concatenate      |
                                 +---------------------+
                                             |
                                             v
                                [ 19D Combined Features ]
                                             |
                                             v
                        +------------------------------------+
                        |         COLOR NETWORK              |
                        |------------------------------------|
                        |   Layer 1: (19 -> 64) + ReLU       |
                        |                 |                  |
                        |                 v                  |
                        |   Layer 2: (64 -> 64) + ReLU       |
                        |                 |                  |
                        |                 v                  |
                        |   Layer 3: (64 -> 3) + Sigmoid     |
                        +------------------------------------+
                                          |
                                          v
                                   [ Final RGB Color ]
                                      (Output #2)
     *
    */

    void forward_density(
        cublasHandle_t handle,
        cudaStream_t stream,
        int n_points,
        const __half* d_input_hash_features,
        __half* d_out_density
    ) const;



    // --- FORWARD PASS (Corrected and Flexible Version) ---
    void forward(
    cublasHandle_t handle,
    cudaStream_t stream,
    const int* n_points,
    const __half* d_input_hash_features,
    const __half* d_input_sh_features,
    __half* d_hidden1_density,
    __half* d_density_out_full,
    __half* d_color_net_input,
    __half* d_hidden1_color,
    __half* d_hidden2_color,
    __half* d_rgb_out,
    __half* d_out_density,
    __half* d_out_color
    ) const;

    void forward_cublas(
        cublasHandle_t handle,
        cudaStream_t stream,
        int n_points,
        __half* d_input_hash_features,
        __half* d_input_sh_features,
        __half* d_hidden1_density,
        __half* d_density_out_full,
        __half* d_color_net_input,
        __half* d_hidden1_color,
        __half* d_hidden2_color,
        __half* d_rgb_out,
        __half* d_out_density,
        __half* d_out_color
    ) const;



    __device__ inline void safe_atomic_add(float* address, float val) {

        if (!isnan(val) && !isinf(val)) {
            atomicAdd(address, val);
        }

    }

    // ... (rest of the file, class MLP, etc.)
    // --- BACKWARD PASS (Numerically Stable Version) ---
    void backward(
    cublasHandle_t handle,
    cudaStream_t stream,
    int n_points,
    const __half* dL_d_density,
    const __half* dL_d_color,
    const __half* d_input_hash_features,
    const __half* d_input_sh_features,
    const __half* d_hidden1_density,
    const __half* d_density_out_full,
    const __half* d_color_net_input,
    const __half* d_hidden1_color,
    const __half* d_hidden2_color,
    const __half* d_rgb_out,
    __half* d_grad_hash_features,
    __half* d_grad_sh_features
    );



    void backward_cublas(
        cublasHandle_t handle,
        cudaStream_t stream,
        int n_points,
        DeviceHashTableAccessor* table_acc,
        const float3* d_positions,
        const float* dL_d_density,
        const float* dL_d_color,
        const __half* d_input_hash_features,
        const __half* d_input_sh_features,
        const __half* d_hidden1_density,
        const __half* d_density_out_full,
        const __half* d_color_net_input,
        const __half* d_hidden1_color,
        const __half* d_hidden2_color,
        const __half* d_rgb_out,
        RendererWorkspace& ws,
        float* d_grad_hash_features,
        float* d_grad_sh_features
    );



    void adam_update(
        float lr, 
        float beta1, 
        float beta2, 
        float epsilon, 
        int step, 
        float l2_reg_weight,
        int batch_size, 
        cudaStream_t stream
    );

    void zero_grad(cudaStream_t stream);


    // --- Device-side Accessors ---
    __host__ __device__ const __half* density_weights1() const { return p_density_w1; }
    __host__ __device__ const __half* density_biases1()  const { return p_density_b1; }
    __host__ __device__ const __half* density_weights2() const { return p_density_w2; }
    __host__ __device__ const __half* density_biases2()  const { return p_density_b2; }
    __host__ __device__ const __half* color_weights1()   const { return p_color_w1; }
    __host__ __device__ const __half* color_biases1()    const { return p_color_b1; }
    __host__ __device__ const __half* color_weights2()   const { return p_color_w2; }
    __host__ __device__ const __half* color_biases2()    const { return p_color_b2; }
    __host__ __device__ const __half* color_weights3()   const { return p_color_w3; }
    __host__ __device__ const __half* color_biases3()    const { return p_color_b3; }

    void release_optimizer_states();
};





/////////////////////////////////////////////////////////////////////////
// ------------- Multiple Layer Perceptron ------------- //
/////////////////////////////////////////////////////////////////////////



// ===================================================================
// =================== PROPOSAL NETWORK DEFINITION ===================
// ===================================================================

__global__ void forwardprop_softplus_kernel(
    int n_elements, 
    __half* d_in_out
);

__global__ void backprop_softplus_kernel(
    int n_elements,
    const __half* d_incming_grad,
    const __half* d_raw_logits,
    __half* d_output_grad
);

// It has no color head and fewer layers.
class ProposalNetwork {
public:
    // --- Network Dimensions ---
    // Note: D_in is the same as the main MLP, as it also uses the hash grid.
    static constexpr int D_in = 16 * F_val;
    static constexpr int D_hidden = 64;
    static constexpr int D_out = 1; // Only one output: density

private:
    // --- PARAMETER BUFFERS (FP16 + FP32 COPY) ---
    CudaManagedBuffer<__half> m_weights1, m_biases1;
    CudaManagedBuffer<__half> m_weights2, m_biases2;

    CudaManagedBuffer<float> m_weights1_master, m_biases1_master;
    CudaManagedBuffer<float> m_weights2_master, m_biases2_master;

    // --- GRADIENT BUFFERS ---
    CudaManagedBuffer<float> m_weights1_grad, m_biases1_grad;
    CudaManagedBuffer<float> m_weights2_grad, m_biases2_grad;


    // --- ADAM OPTIMIZER STATE BUFFERS ---
    CudaManagedBuffer<float> m_w1_m, m_w1_v;
    CudaManagedBuffer<float> m_b1_m, m_b1_v;
    CudaManagedBuffer<float> m_w2_m, m_w2_v;
    CudaManagedBuffer<float> m_b2_m, m_b2_v;

public:
    // --- Public Methods ---
    ProposalNetwork(unsigned long long seed);
    void adam_update_and_zero_grad(float lr, float beta1, float beta2, float epsilon, int step, float l2_reg_weight, float grad_unscaler, cudaStream_t stream);


    // --- MULTI-GPU: Add accessors for each gradient buffer ---
    float* weights1_grad_ptr() { return m_weights1_grad.get(); }
    size_t weights1_grad_size() { return m_weights1_grad.size(); }

    float* biases1_grad_ptr() { return m_biases1_grad.get(); }
    size_t biases1_grad_size() { return m_biases1_grad.size(); }

    float* weights2_grad_ptr() { return m_weights2_grad.get(); }
    size_t weights2_grad_size() { return m_weights2_grad.size(); }

    float* biases2_grad_ptr() { return m_biases2_grad.get(); }
    size_t biases2_grad_size() { return m_biases2_grad.size(); }
    // --- End of new accessors ---


    void forward(
         cublasHandle_t handle,
        cudaStream_t stream,
        int n_points,
        const __half* d_inputs,
        __half* d_outputs
    ) const;

     void backward(
        cublasHandle_t handle,
        cudaStream_t stream,
        int n_points,
        const __half* dL_d_density,       // Incoming gradient from the loss
        const __half* d_inputs,           // The original hash features from the forward pass
        const __half* d_hidden_activations, // The hidden layer activations from the forward pass
        const __half* d_output_logits,      // The raw output from layer 2 (before softplus)
        float* d_grad_hash_features      // Output: the gradient w.r.t. the hash features
    );
};




__global__ void init_proposal_weights_kernel(
    __half* weights, int fan_in, 
    int fan_out, unsigned long long seed
);


__global__ void activate_density_kernel(
    int n_points, 
    const __half* d_density_out_full, 
    __half* d_out_density
);




// ===================================================================
// =================== PROPOSAL NETWORK DEFINITION ===================
// ===================================================================
#endif