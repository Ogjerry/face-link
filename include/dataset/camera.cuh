#pragma once

#include <opencv2/opencv.hpp> // Main OpenCV header
#include <vector_types.h>     // For CUDA's float3
#include <vector>
#include "../common/math_utils.h"

// device version of CV::Mat
struct Mat3x3 {
    float m[9];

    __host__ __device__ float get(int r, int c) const {
        return m[r * 3 + c];
    }
};

struct Mat4x4 {
    float m[16];
};

// A helper function to manually multiply two Mat4x4 matrices (A * B)
inline Mat4x4 multiply_matrices(const Mat4x4& A, const Mat4x4& B) {
    Mat4x4 C;
    for (int i = 0; i < 4; ++i) { // Row of the output matrix C
        for (int j = 0; j < 4; ++j) { // Column of the output matrix C
            // Calculate the dot product of row i from A and column j from B
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                // A[i][k] * B[k][j]
                sum += A.m[i * 4 + k] * B.m[k * 4 + j];
            }
            C.m[i * 4 + j] = sum;
        }
    }
    return C;
}

struct CameraParameters {
    int width, height;
    Mat3x3 K;      // Intrinsics (Focal Length, Principal Point)
    Mat4x4 c2w;    // Extrinsics (Camera-to-World transformation)

    CameraParameters() : width(0), height(0) {}

    __host__ CameraParameters(
        const cv::Mat& K_cv,
        const cv::Mat& c2w_cv,
        int w, int h
    ) : width(w), height(h) {
        
        // Ensure matrices have the correct size and type
        assert(K_cv.rows == 3 && K_cv.cols == 3 && K_cv.type() == CV_32F);
        assert(c2w_cv.rows == 4 && c2w_cv.cols == 4 && c2w_cv.type() == CV_32F);
    
        // Copy intrinsics data directly
        memcpy(K.m, K_cv.data, 9 * sizeof(float));
    
        // --- FIX: Apply the OpenCV to NeRF coordinate system transformation ---
    
        // 1. Create a temporary Mat4x4 from the input OpenCV matrix
        //Mat4x4 c2w_opencv;
        memcpy(this->c2w.m, c2w_cv.data, 16 * sizeof(float));
    
        // 2. Define the OpenCV to NeRF transformation matrix (flips Y and Z axes)
            //Mat4x4 opencv_to_nerf = {{
            //    1,  0,  0,  0,
            //    0, -1,  0,  0,
            //    0,  0, -1,  0,
            //    0,  0,  0,  1
            //}};
        //
            //// 3. Apply the transformation using your helper function
            //// The member this->c2w will now hold the corrected matrix
            //this->c2w = multiply_matrices(c2w_opencv, opencv_to_nerf);
    }

    __host__ __device__ void generate_ray(
        int px, int py,
        float4& out_origin,
        float4& out_direction
    ) const {
        // Get camera intrinsics
        const float fx = K.get(0, 0);
        const float fy = K.get(1, 1);
        const float cx = K.get(0, 2);
        const float cy = K.get(1, 2);
    
        // 1. Unproject pixel to camera space direction
        float3 dir_c;
        dir_c.x = (static_cast<float>(px) + 0.5f - cx) / fx;
        dir_c.y = -(static_cast<float>(py) + 0.5f - cy) / fy;
        dir_c.z = -1.0f;
    
        // 2. Transform direction from camera to world space
        // For ROW-MAJOR storage (OpenCV default):
        // The rotation part is the upper-left 3x3 submatrix
        float3 dir_w;
        dir_w.x = dir_c.x * c2w.m[0] + dir_c.y * c2w.m[1] + dir_c.z * c2w.m[2];
        // Row 1 dot dir_c
        dir_w.y = dir_c.x * c2w.m[4] + dir_c.y * c2w.m[5] + dir_c.z * c2w.m[6];
        // Row 2 dot dir_c
        dir_w.z = dir_c.x * c2w.m[8] + dir_c.y * c2w.m[9] + dir_c.z * c2w.m[10];    
        
        // For ROW-MAJOR: translation is in the last COLUMN
        out_origin.x = c2w.m[3];   // m[0][3]
        out_origin.y = c2w.m[7];   // m[1][3]
        out_origin.z = c2w.m[11];  // m[2][3]
        out_origin.w = 1.0f;
        
        // 4. SAFER normalization to avoid NaN
        float norm_sq = dir_w.x * dir_w.x + dir_w.y * dir_w.y + dir_w.z * dir_w.z;
        
        if (norm_sq > 1e-10f) {
            float norm_inv = rsqrtf(norm_sq);
            out_direction.x = dir_w.x * norm_inv;
            out_direction.y = dir_w.y * norm_inv;
            out_direction.z = dir_w.z * norm_inv;
            out_direction.w = 0.0f;
        } else {
            // Fallback to forward direction if something goes wrong
            out_direction = make_float4(0.0f, 0.0f, 1.0f, 0.0f);
            // Debug print
            #ifdef __CUDA_ARCH__
            printf("WARNING: Zero norm direction at pixel (%d, %d)\n", px, py);
            #endif
        }
    }
};