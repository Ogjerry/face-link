#pragma once

#include <vector>
#include <string>
#include <random>
#include <iostream>
#include <fstream>
#include <cmath>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "camera.cuh"
#include "../common/cuda_wrappers.h"
#include "../common/math_utils.h"
#include "../common/json.hpp"
#include "vec3.h"




// Forward declarations for bounds setters
void renderer_set_bounds(float3 min, float3 max);
void mlp_set_bounds(float3 min, float3 max);
void occupancy_set_bounds(float3 min, float3 max); // <--- ADDED THIS

struct NerfDataset {
    // ... (rest of struct remains the same, assuming standard definition)
    int n_images;
    int width;
    int height;
    float focal_x;
    float focal_y;
    
    // Host-side data
    std::vector<float4> h_rays_o;
    std::vector<float4> h_rays_d;
    std::vector<float4> h_gt_images; // RGBA
    
    // Device buffers
    CudaDeviceBuffer<float4> d_rays_o;
    CudaDeviceBuffer<float4> d_rays_d;
    CudaDeviceBuffer<float4> d_gt_images;

    float scale;
    float3 offset;
};


struct TrainingRayBatch {
    int batch_size;
    CudaManagedBuffer<float4>* d_ray_origins;
    CudaManagedBuffer<float4>* d_ray_directions;
    CudaManagedBuffer<float4>* d_ground_truth_colors;
    CudaManagedBuffer<float>* d_near_bounds;
    CudaManagedBuffer<float>* d_far_bounds;
};



__global__ void reset_bounds_kernel(
    int n_rays,
    float* d_near,
    float* d_far
);


__global__ void calculate_ray_bounds_kernel(
    int n_rays,
    const float4* d_ray_origins,
    const float4* d_ray_directions,
    float min_x, float min_y, float min_z,
    float max_x, float max_y, float max_z,
    float outer_bound_radius, // The new parameter passed from the host
    float* d_near_bounds,
    float* d_far_bounds  
);




__global__ void sanitize_bounds_kernel(
    int n_rays,
    float* d_near_bounds, 
    float* d_far_bounds,
    float min_near_distance,
    float max_far_distance 
);




template <typename Func, typename... Args>
void launch_linear_kernel_auto(
    Func kernel,
    int n_items,
    cudaStream_t stream,
    Args... args
) {
    int blockSize = 256;
    int minGridSize = 0;

    cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, kernel, 0, 0);

    if (blockSize == 0) blockSize = 256;
    
    int gridSize = (n_items + blockSize - 1) / blockSize;

    kernel<<<gridSize, blockSize, 0, stream>>>(args...);
};






void calculate_ray_bounds(
    cublasHandle_t handle,
    int n_rays,
    const float4* d_ray_origins,
    const float4* d_ray_directions,
    const Vec3& aabb_min,
    const Vec3& aabb_max,
    float outer_bound_radius,
    float* d_near_bounds,
    float* d_far_bounds,
    cudaStream_t stream = 0
);





__global__ void generate_batch_from_camera_kernel(
    int cam_idx,
    int width,
    int height,
    const CameraParameters* __restrict__ d_camera_params,
    int batch_size,
    float4* __restrict__ out_batch_ray_origins,
    float4* __restrict__ out_batch_ray_directions,
    float4* __restrict__ out_batch_ray_colors,
    const float4* __restrict__ d_all_image_data,
    unsigned int seed
);

__global__ void generate_batch_on_the_fly_kernel(
    int n_images,
    int width,
    int height,
    const CameraParameters* __restrict__ d_camera_params,
    int batch_size,
    float4* __restrict__ out_batch_ray_origins,
    float4* __restrict__ out_batch_ray_directions,
    float4* __restrict__ out_batch_ray_colors,
    const float4* __restrict__ d_all_image_data,
    unsigned int seed
);


__global__ void debug_rays_kernel(
    CameraParameters* cameras, 
    int num_rays, 
    int width
);

class DatasetLoader {
public:
    std::vector<CameraParameters> camera_params;
    int image_width = 0, image_height = 0, total_rays = 0;
    float outer_bound_radius = 0.0f;
    int current_ray_idx = 0;


    CudaManagedBuffer<CameraParameters> d_camera_params;
    CudaManagedBuffer<float4> d_all_image_data;

    std::mt19937 random_generator;

    DatasetLoader(const std::string& base_path) : random_generator(std::random_device{}()) {
        printf("Initializing DatasetLaoder form path: %s\n", base_path.c_str());
        load_nerf_synthetic_dataset(base_path);

        printf("Copying camera parameters to device ... \n");
        d_camera_params.resize(camera_params.size());
        for ( size_t i = 0; i < camera_params.size(); i++) {
            CameraParameters device_cam;
            device_cam.width = camera_params[i].width;
            device_cam.height = camera_params[i].height;
            memcpy(device_cam.K.m, camera_params[i].K.m, 9 * sizeof(float));
            memcpy(device_cam.c2w.m, camera_params[i].c2w.m, 16 * sizeof(float));
            d_camera_params.get()[i] = device_cam;
        }
        CHECK_CUDA_THROW(cudaDeviceSynchronize());
        printf("Camera parameters are on the device.\n");
    };

    // In your dataset loader, after loading a camera matrix:
    void debug_camera_matrix(const cv::Mat& c2w, int frame_idx) {
        std::cout << "Frame " << frame_idx << " c2w matrix:" << std::endl;
        for(int i = 0; i < 4; i++) {
            for(int j = 0; j < 4; j++) {
                std::cout << c2w.at<float>(i, j) << " ";
            }
            std::cout << std::endl;
        }

        // The last row should be [0, 0, 0, 1]
        assert(abs(c2w.at<float>(3, 0)) < 1e-6);
        assert(abs(c2w.at<float>(3, 1)) < 1e-6);
        assert(abs(c2w.at<float>(3, 2)) < 1e-6);
        assert(abs(c2w.at<float>(3, 3) - 1.0f) < 1e-6);

        // Extract and verify rotation matrix
        cv::Mat R = c2w(cv::Rect(0, 0, 3, 3));
        double det = cv::determinant(R);
        std::cout << "Rotation determinant: " << det << " (should be close to 1)" << std::endl;

        // Print camera position
        std::cout << "Camera position: [" 
                  << c2w.at<float>(0, 3) << ", "
                  << c2w.at<float>(1, 3) << ", " 
                  << c2w.at<float>(2, 3) << "]" << std::endl;
    }


    void normalize_camera_poses() {
        Vec3 center_of_mass = {0.0f, 0.0f, 0.0f};

        // 1. Calculate the center of all camera positions
        for (const auto& params : this->camera_params) {
            center_of_mass.x += params.c2w.m[0 * 4 + 3];
            center_of_mass.y += params.c2w.m[1 * 4 + 3];
            center_of_mass.z += params.c2w.m[2 * 4 + 3];
        }
        center_of_mass.x /= camera_params.size();
        center_of_mass.y /= camera_params.size();
        center_of_mass.z /= camera_params.size();

        // 2. Translate all camera positions to be centered at the origin
        for (auto& params : this->camera_params) {
            params.c2w.m[0 * 4 + 3] -= center_of_mass.x;
            params.c2w.m[1 * 4 + 3] -= center_of_mass.y;
            params.c2w.m[2 * 4 + 3] -= center_of_mass.z;
        }

        // 3. Find the maximum distance from the origin to find the scene's scale
        float max_dist = 0.0f;
        for (const auto& params : this->camera_params) {
            float dist = sqrtf(
                params.c2w.m[0 * 4 + 3] * params.c2w.m[0 * 4 + 3] +
                params.c2w.m[1 * 4 + 3] * params.c2w.m[1 * 4 + 3] +
                params.c2w.m[2 * 4 + 3] * params.c2w.m[2 * 4 + 3]
            );
            if (dist > max_dist) {
                max_dist = dist;
            }
        }

        // 4. Scale all camera positions to fit within a [-1, 1] sphere
        // (This will fit nicely inside your [-1.5, 1.5] AABB)
        float scale_factor = 1.0f / max_dist;
        for (auto& params : this->camera_params) {
            params.c2w.m[0 * 4 + 3] *= scale_factor;
            params.c2w.m[1 * 4 + 3] *= scale_factor;
            params.c2w.m[2 * 4 + 3] *= scale_factor;
        }
        printf("--- Camera poses normalized. Scene center moved to origin and scaled by %.4f ---\n", scale_factor);
    }





    void get_batch_from_camera(
        int cam_idx,
        TrainingRayBatch& gpu_batch,
        int gpu_idx,
        cudaStream_t stream = 0
    ) {
        dim3 block_dim(256);
        dim3 grid_dim((gpu_batch.batch_size + block_dim.x - 1) / block_dim.x);
        generate_batch_from_camera_kernel<<<grid_dim, block_dim, 0, stream>>>(
            cam_idx,
            image_width,
            image_height,
            d_camera_params.get(),
            gpu_batch.batch_size,
            gpu_batch.d_ray_origins->get(),
            gpu_batch.d_ray_directions->get(),
            gpu_batch.d_ground_truth_colors->get(),
            d_all_image_data.get(),
            random_generator() + gpu_idx
        );
    }

    void get_next_batch(
        TrainingRayBatch& gpu_batch,
        int gpu_idx,
        cudaStream_t stream = 0
    ) {
        dim3 block_dim(256);
        dim3 grid_dim((gpu_batch.batch_size + block_dim.x - 1) / block_dim.x);

        generate_batch_on_the_fly_kernel<<<grid_dim, block_dim, 0, stream>>>(
            camera_params.size(),
            image_width,
            image_height,
            d_camera_params.get(),
            gpu_batch.batch_size,
            gpu_batch.d_ray_origins->get(),
            gpu_batch.d_ray_directions->get(),
            gpu_batch.d_ground_truth_colors->get(),
            d_all_image_data.get(),
            random_generator() + gpu_idx
        );
    };


    void debug_first_camera_on_device() {
        if (camera_params.empty()) return;
        
        // Launch a simple kernel to test ray generation
        debug_rays_kernel<<<1, 10>>>(d_camera_params.get(), 10, image_width);
        CHECK_CUDA_THROW(cudaDeviceSynchronize());
    }

private:

    void load_nerf_synthetic_dataset(const std::string& base_path) {
       // Try to open transforms.json, fallback to transforms_train.json
       std::string json_path = base_path + "/transforms.json";
       std::ifstream f(json_path);
       if (!f.is_open()) {
           json_path = base_path + "/transforms_train.json";
           f.open(json_path);
           if (!f.is_open()) {
               throw std::runtime_error("FATAL: Cannot open transforms.json or transforms_train.json in " + base_path);
           }
       }

       nlohmann::json data = nlohmann::json::parse(f);

       // BUG FIX: Removed the unsafe, misspelled direct access of data["camera_angile_x"].
       // The fallback logic below handles this case safely.

       // --- Robustly parse camera intrinsics ---
       float fx = data.value("fl_x", 0.0f);
       float fy = data.value("fl_y", 0.0f);
       float cx = data.value("cx", 0.0f);
       float cy = data.value("cy", 0.0f);
       image_width = data.value("w", 0);
       image_height = data.value("h", 0);

       // Fallback for older NeRF synthetic datasets if intrinsics are not specified directly
       if (fx == 0 && data.contains("camera_angle_x")) {
           printf("Found 'camera_angle_x', calculating focal length.\n");
           if (image_width == 0) image_width = data.value("w", 800);
           if (image_height == 0) image_height = data.value("h", 800);
           fx = fy = 0.5f * image_width / tanf(0.5f * float(data["camera_angle_x"]));
           cx = image_width / 2.0f;
           cy = image_height / 2.0f;
       }

       // DEBUG
       printf("=== DATASET DEBUG INFO ===\n");
       printf("Parsed intrinsics: fx=%.2f, fy=%.2f, cx=%.2f, cy=%.2f\n", fx, fy, cx, cy);
       printf("Image dimensions: %dx%d\n", image_width, image_height);
       printf("Number of frames in JSON: %zu\n", data["frames"].size());

       // Final check to ensure we have valid camera parameters
       if (fx == 0 || image_width == 0) {
            throw std::runtime_error("FATAL: Camera intrinsics (fl_x, w, h) could not be found or calculated from JSON.");
       }

       std::vector<float4> h_all_image_data;
       h_all_image_data.reserve(data["frames"].size() * image_width * image_height);

       int frame_count = 0;
       for (const auto& frame : data["frames"]) {
           // DEBUG
           printf("Processing frame %d...\n", frame_count++);

           if (!frame.contains("file_path") || !frame.contains("transform_matrix")) {
               fprintf(stderr, "Warning: A frame is missing 'file_path' or 'transform_matrix'. Skipping this frame.\n");
               continue; // Skip this malformed frame
           }

           std::string file_path = base_path + "/" + std::string(frame["file_path"]) + ".png";
           cv::Mat raw_image = cv::imread(file_path, cv::IMREAD_UNCHANGED);
           if (raw_image.empty()) {
               fprintf(stderr, "Warning: Failed to load image, skipping: %s\n", file_path.c_str());
               continue;
           }

           if(raw_image.cols != image_width || raw_image.rows != image_height) {
               cv::resize(raw_image, raw_image, cv::Size(image_width, image_height));
           }

           cv::Mat float_image;
           if (raw_image.channels() == 4) {
               raw_image.convertTo(float_image, CV_32FC4, 1.0 / 255.0);
            } else {
                cv::Mat rgb_float;
                raw_image.convertTo(rgb_float, CV_32FC3, 1.0 / 255.0);
                cv::cvtColor(rgb_float, float_image, cv::COLOR_BGR2BGRA);
            }
           
           

           for (int y = 0; y < image_height; ++y) {
               for (int x = 0; x < image_width; ++x) {
                   
                    cv::Vec4f pixel = float_image.at<cv::Vec4f>(y, x);

                    h_all_image_data.push_back(make_float4(
                        pixel[2], 
                        pixel[1], 
                        pixel[0],
                        pixel[3]
                    ));
               }
           }

           std::vector<std::vector<float>> c2w_nested = frame["transform_matrix"];
           cv::Mat c2w_nerf(4, 4, CV_32F);
           for(int r=0; r<4; ++r) for(int c=0; c<4; ++c) c2w_nerf.at<float>(r,c) = c2w_nested[r][c];

           // cv::Mat nerf_to_opencv = (cv::Mat_<float>(4, 4) << 1,0,0,0, 0,-1,0,0, 0,0,-1,0, 0,0,0,1);
           // cv::Mat c2w_opencv = c2w_nerf * nerf_to_opencv;

           cv::Mat K_cv = cv::Mat::zeros(3, 3, CV_32F);
           K_cv.at<float>(0, 0) = fx;
           K_cv.at<float>(1, 1) = fy;
           K_cv.at<float>(0, 2) = cx;
           K_cv.at<float>(1, 2) = cy;
           K_cv.at<float>(2, 2) = 1.0f;

           if (frame_count < 3) {
                debug_camera_matrix(c2w_nerf, frame_count);
                printf("Intrinsics for frame %d:\n", frame_count);
                printf("  fx=%.2f, fy=%.2f, cx=%.2f, cy=%.2f\n", 
                       fx, fy, cx, cy);
            }

           camera_params.emplace_back(K_cv, c2w_nerf, image_width, image_height);
       }

       //this->normalize_camera_poses();

       // Run 79: Data-driven AABB — unproject foreground pixel rays, find tight box.
       // For each foreground pixel (alpha > 0.1), compute the world-space ray using
       // the same convention as generate_ray(), then find the closest point on that
       // ray to the world origin. The min/max of these points tightly bounds the
       // visible geometry without the arbitrary 0.6f multiplier.
       {
           float3 aabb_min = make_float3(+1e9f, +1e9f, +1e9f);
           float3 aabb_max = make_float3(-1e9f, -1e9f, -1e9f);
           int fg_ray_count = 0;
           const int stride = 4;

           for (int frame_i = 0; frame_i < (int)camera_params.size(); ++frame_i) {
               const auto& cam = camera_params[frame_i];
               // Camera position (row-major c2w: translation in last column)
               float cpx = cam.c2w.m[3], cpy = cam.c2w.m[7], cpz = cam.c2w.m[11];
               float cam_dist = sqrtf(cpx*cpx + cpy*cpy + cpz*cpz);

               for (int py = 0; py < image_height; py += stride) {
                   for (int px = 0; px < image_width; px += stride) {
                       int pidx = frame_i * image_width * image_height + py * image_width + px;
                       if (h_all_image_data[pidx].w < 0.1f) continue;

                       // Unproject — same convention as generate_ray()
                       float dc_x = (px + 0.5f - cx) / fx;
                       float dc_y = -(py + 0.5f - cy) / fy;
                       float dc_z = -1.0f;

                       float dw_x = dc_x*cam.c2w.m[0] + dc_y*cam.c2w.m[1] + dc_z*cam.c2w.m[2];
                       float dw_y = dc_x*cam.c2w.m[4] + dc_y*cam.c2w.m[5] + dc_z*cam.c2w.m[6];
                       float dw_z = dc_x*cam.c2w.m[8] + dc_y*cam.c2w.m[9] + dc_z*cam.c2w.m[10];
                       float inv_n = 1.0f / sqrtf(dw_x*dw_x + dw_y*dw_y + dw_z*dw_z + 1e-10f);
                       dw_x *= inv_n; dw_y *= inv_n; dw_z *= inv_n;

                       // t* = -dot(cam_pos, dir): closest point on ray to world origin
                       float t = -(cpx*dw_x + cpy*dw_y + cpz*dw_z);
                       t = fmaxf(0.0f, fminf(t, cam_dist));

                       float ptx = cpx + t*dw_x;
                       float pty = cpy + t*dw_y;
                       float ptz = cpz + t*dw_z;

                       aabb_min.x = fminf(aabb_min.x, ptx);
                       aabb_min.y = fminf(aabb_min.y, pty);
                       aabb_min.z = fminf(aabb_min.z, ptz);
                       aabb_max.x = fmaxf(aabb_max.x, ptx);
                       aabb_max.y = fmaxf(aabb_max.y, pty);
                       aabb_max.z = fmaxf(aabb_max.z, ptz);
                       ++fg_ray_count;
                   }
               }
           }

           float3 dynamic_min, dynamic_max;
           if (fg_ray_count == 0) {
               printf("WARNING: No foreground pixels found. Falling back to camera-distance AABB.\n");
               float max_dist_sq = 0.0f;
               for (const auto& params : this->camera_params) {
                   float d2 = params.c2w.m[3]*params.c2w.m[3] +
                              params.c2w.m[7]*params.c2w.m[7] +
                              params.c2w.m[11]*params.c2w.m[11];
                   max_dist_sq = fmaxf(max_dist_sq, d2);
               }
               this->outer_bound_radius = sqrtf(max_dist_sq) * 0.6f;
               float r = this->outer_bound_radius;
               dynamic_min = make_float3(-r, -r, -r);
               dynamic_max = make_float3( r,  r,  r);
           } else {
               // 15% padding on each side around the tight hull
               float3 center = make_float3(
                   0.5f*(aabb_min.x + aabb_max.x),
                   0.5f*(aabb_min.y + aabb_max.y),
                   0.5f*(aabb_min.z + aabb_max.z)
               );
               float3 half = make_float3(
                   0.5f*(aabb_max.x - aabb_min.x) * 1.15f,
                   0.5f*(aabb_max.y - aabb_min.y) * 1.15f,
                   0.5f*(aabb_max.z - aabb_min.z) * 1.15f
               );
               dynamic_min = make_float3(center.x - half.x, center.y - half.y, center.z - half.z);
               dynamic_max = make_float3(center.x + half.x, center.y + half.y, center.z + half.z);
               this->outer_bound_radius = sqrtf(half.x*half.x + half.y*half.y + half.z*half.z);
               printf("--- Data-driven AABB from %d fg rays (stride=%d) ---\n", fg_ray_count, stride);
               printf("--- Tight hull: min=(%.3f,%.3f,%.3f) max=(%.3f,%.3f,%.3f) ---\n",
                      aabb_min.x, aabb_min.y, aabb_min.z, aabb_max.x, aabb_max.y, aabb_max.z);
               printf("--- Padded AABB: min=(%.3f,%.3f,%.3f) max=(%.3f,%.3f,%.3f) ---\n",
                      dynamic_min.x, dynamic_min.y, dynamic_min.z,
                      dynamic_max.x, dynamic_max.y, dynamic_max.z);
           }
           printf("--- Outer bounding sphere radius: %.4f ---\n", this->outer_bound_radius);
           update_device_aabb(dynamic_min, dynamic_max);
       }



       // Verify cameras after normalization
       printf("\n=== After Normalization - First Camera Check ===\n");
        if (!camera_params.empty()) {
            auto& first_cam = camera_params[0];
            printf("First camera intrinsics:\n");
            for(int i = 0; i < 9; i++) {
                if (i % 3 == 0) printf("  ");
                printf("%.2f ", first_cam.K.m[i]);
                if ((i + 1) % 3 == 0) printf("\n");
            }
            printf("First camera position: [%.3f, %.3f, %.3f]\n",
                   first_cam.c2w.m[3], first_cam.c2w.m[7], first_cam.c2w.m[11]);
        }

       d_all_image_data.resize(h_all_image_data.size());
       memcpy(d_all_image_data.get(), h_all_image_data.data(), h_all_image_data.size() * sizeof(float4));
       CHECK_CUDA_THROW(cudaDeviceSynchronize());
       printf("Successfully loaded %zu camera poses and aggregated pixel data.\n", camera_params.size());


       printf("=== FINAL DATASET STATS ===\n");
       printf("Total camera poses loaded: %zu\n", camera_params.size());
       printf("Total pixels loaded: %zu\n", h_all_image_data.size());
       printf("Expected total rays: %zu\n", camera_params.size() * image_width * image_height);
       printf("========================\n");
    }   
};



//
           //// ======================= DEBUG: PRINT THE MATRIX =======================
           // if (frame_count == 1) { // Only print the first matrix
           //     std::cout << "=== First C2W Matrix As Loaded ===" << std::endl;
           //     for(int r=0; r<4; ++r) {
           //         for(int c=0; c<4; ++c) {
           //             printf("%9.5f ", c2w_nerf.at<float>(r,c));
           //         }
           //         printf("\n");
           //     }
           //     std::cout << "====================================" << std::endl;
           // }
           // // =====================================================================
