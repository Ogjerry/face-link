#include "include/nerf/hashing.cuh"
#include "include/nerf/mlp.cuh"
#include "include/nerf/renderer.cuh"
#include "include/nerf/occupancy_grid.cuh"
#include "include/nerf/renderer_workspace.cuh"
#include "include/dataset/dataset.cuh"
#include "include/nerf/debug_kernels.cuh"


#include "include/dataset/vec3.h"
#include "include/dataset/camera.cuh"
#include "include/common/global_norm.h"




#include <fstream>
// MULTI-GPU
#include <vector>
#include <omp.h>


#include <csignal>

#include <cooperative_groups.h>
#include <nccl.h>
#include <cublas_v2.h>

#define NCCLCHECK(cmd) do {                         \
  ncclResult_t r = cmd;                             \
  if (r!= ncclSuccess) {                            \
    printf("NCCL failure %s:%d '%s'\n",              \
        __FILE__,__LINE__,ncclGetErrorString(r));    \
    exit(EXIT_FAILURE);                             \
  }                                                 \
} while(0)




__global__ void debug_hash_encode_kernel_wrapper(
    const float3 pos,
    const DeviceHashTableAccessor* table_acc,
    __half* output_features)
{
    hash_encode_kernel(pos, table_acc, output_features);
};




// Global flag
volatile sig_atomic_t stop_requested = 0;

// Signal handler function
void signal_handler(int signum) {
    printf("\n\n!!! RECEIVED STOP SIGNAL (Ctrl+C) !!!\n");
    printf("Finishing current step and rendering image...\n");
    stop_requested = 1;
}



__global__ void force_bounds_kernel(int n, float* near, float* far, float n_val, float f_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        near[idx] = n_val;
        far[idx] = f_val;
    }
}


// A simple kernel to visualize ray directions
__global__ void debug_ray_directions_kernel(
    int n_rays,
    const float3* __restrict__ d_ray_directions,
    float4* __restrict__ d_out_pixels
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rays) return;

    float3 d = d_ray_directions[idx];
    
    // Map direction [-1, 1] to color [0, 1]
    // Red = X, Green = Y, Blue = Z
    float r = (d.x * 0.5f) + 0.5f;
    float g = (d.y * 0.5f) + 0.5f;
    float b = (d.z * 0.5f) + 0.5f;

    d_out_pixels[idx] = make_float4(r, g, b, 1.0f);
}


__global__ void fill_red_kernel(
    int n_rays,
    float4* d_all_predicted_pixels
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rays) return;

    d_all_predicted_pixels[idx] = make_float4(1,0,0,1);
};


void render_image(
    cublasHandle_t handle,
    cudaStream_t stream,
    Renderer* renderer,
    DeviceHashTableAccessor* d_table_acc,
    MLP* d_mlp,
    OccupancyGrid* d_grid,
    const DatasetLoader& dataset_loader,
    const Vec3& scene_aabb_min,
    const Vec3& scene_aabb_max
) {
    printf("\n--- Rendering Novel View ---\n");

    const int width = 800;
    const int height = 800;
    const int n_total_rays = width * height;

    
    const auto& ref_cam = dataset_loader.camera_params[0];
    float fx = ref_cam.K.get(0, 0), fy = ref_cam.K.get(1, 1), cx = ref_cam.K.get(0, 2), cy = ref_cam.K.get(1, 2);


    cv::Mat c2w_novel_nerf = cv::Mat::eye(4, 4, CV_32F);
    c2w_novel_nerf.at<float>(0, 3) = 0.0f;
    c2w_novel_nerf.at<float>(1, 3) = 0.0f;
    c2w_novel_nerf.at<float>(2, 3) = 3.0f; // change according to aabb scale
    
    //c2w_novel_nerf = dataset_loader.camera_params[0].c2w.clone();

    // Use the matrix DIRECTLY. Do not multiply by a conversion matrix.
    cv::Mat K_render = cv::Mat::zeros(3, 3, CV_32F);
    K_render.at<float>(0, 0) = fx; 
    K_render.at<float>(1, 1) = fy; 
    K_render.at<float>(0, 2) = cx; 
    K_render.at<float>(1, 2) = cy; 
    K_render.at<float>(2, 2) = 1.0f;
    
    // Pass c2w_novel_nerf directly
    CameraParameters render_cam(K_render, c2w_novel_nerf, width, height);
    // CameraParameters render_cam(K_render, c2w_novel_opencv, width, height);
    

    // --- 1. Generate All Rays for the Image on the CPU ---
    std::vector<float4> h_all_ray_origins(n_total_rays);
    std::vector<float4> h_all_ray_directions(n_total_rays);

    #pragma omp parallel for
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            render_cam.generate_ray(x, y, h_all_ray_origins[y * width + x], h_all_ray_directions[y * width + x]);
        }
    }
    printf("Generated %d total rays for final render.\n", n_total_rays);

    // --- 2. Allocate Buffers ---
    CudaDeviceBuffer<float4> d_all_predicted_pixels(n_total_rays);
    CudaDeviceBuffer<float4> d_batch_ray_origins;
    CudaDeviceBuffer<float4> d_batch_ray_directions;
    CudaDeviceBuffer<float>  d_batch_near_bounds;
    CudaDeviceBuffer<float>  d_batch_far_bounds;

    // Initialize output to Red (0,0,1,1) or clear to 0
    CHECK_CUDA_THROW(cudaMemset(d_all_predicted_pixels.get(), 0, n_total_rays * sizeof(float4)));
    
    #pragma omp parallel for
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float4 orig, dir;
            render_cam.generate_ray(x, y, orig, dir);
            
            // Store as float4 (pad with 0.0f)
            h_all_ray_origins[y * width + x] = make_float4(orig.x, orig.y, orig.z, 0.0f);
            h_all_ray_directions[y * width + x] = make_float4(dir.x, dir.y, dir.z, 0.0f);
        }
    }

    // --- 3. Create and Pre-Allocate the Workspace ---
    const int render_batch_size = 1 << 12; // 16384 rays per batch
    const int render_coarse_samples = 128;
    const int render_fine_samples = 128;
    const int render_samples_per_ray = render_coarse_samples + render_fine_samples;
    
    RendererWorkspace workspace;
    workspace.allocate(
        render_batch_size, 
        render_coarse_samples, 
        render_fine_samples, 
        stream
    );
    printf("Workspace allocated for rendering with batch size %d.\n", render_batch_size);

    d_batch_ray_origins.resize(render_batch_size);
    d_batch_ray_directions.resize(render_batch_size);
    d_batch_near_bounds.resize(render_batch_size);
    d_batch_far_bounds.resize(render_batch_size);

    // --- 4. Process Image in Batches ---
    const int num_batches = (n_total_rays + render_batch_size - 1) / render_batch_size;
    
    for (int i = 0; i < num_batches; ++i) {
        const int offset = i * render_batch_size;
        const int current_batch_size = std::min(render_batch_size, n_total_rays - offset);

        // Prevents ghost data from previous batches
        const int threads = 256;
        const int blocks = (current_batch_size + threads - 1) / threads;
        
        reset_bounds_kernel<<<blocks, threads, 0, stream>>>(
            current_batch_size,
            d_batch_near_bounds.get(),
            d_batch_far_bounds.get()
        );
        
        // Copy the current batch of rays from host to device
        CHECK_CUDA_THROW(cudaMemcpyAsync(
            d_batch_ray_origins.get(), 
            h_all_ray_origins.data() + offset, 
            current_batch_size * sizeof(float4), 
            cudaMemcpyHostToDevice, stream)
        );
        CHECK_CUDA_THROW(cudaMemcpyAsync(
            d_batch_ray_directions.get(), 
            h_all_ray_directions.data() + offset, 
            current_batch_size * sizeof(float4), 
            cudaMemcpyHostToDevice, stream)
        );
        // 3. CRITICAL: Clear the Ray Info buffers to remove ghost data from previous batches
        CHECK_CUDA_THROW(cudaMemsetAsync(workspace.d_coarse_ray_info, 0, render_batch_size * sizeof(RayCompactInfo), stream));
        CHECK_CUDA_THROW(cudaMemsetAsync(workspace.d_fine_ray_info,   0, render_batch_size * sizeof(RayCompactInfo), stream));
        CHECK_CUDA_THROW(cudaMemsetAsync(workspace.d_ray_info,        0, render_batch_size * sizeof(RayCompactInfo), stream));
        // ================== [FIX END] ====================
        
        // Calculate near/far bounds for this batch
        calculate_ray_bounds(
            handle, 
            current_batch_size, 
            d_batch_ray_origins.get(), 
            d_batch_ray_directions.get(), 
            scene_aabb_min, scene_aabb_max, 
            dataset_loader.outer_bound_radius,
            d_batch_near_bounds.get(), 
            d_batch_far_bounds.get(), stream
        );


        //const int threads_sanitize = 256;
        //const int blocks_sanitize = (current_batch_size + threads - 1) / threads;
        sanitize_bounds_kernel<<<blocks, threads, 0, stream>>>(
            current_batch_size,
            d_batch_near_bounds.get(),
            d_batch_far_bounds.get(),
            MIN_NEAR,
            MAX_FAR
        );




        // 1. Reset the global atomic counter (Critical for preventing stripes/buffer overruns)
        // This resets the count to 0 so the new batch starts writing from the beginning of the buffers.
        CHECK_CUDA_THROW(cudaMemsetAsync(workspace.d_sample_counter, 0, sizeof(int), stream));

        // 2. Reset the per-ray counter (Good practice)
        // Note: We must clear the WHOLE array, not just sizeof(int)
        // render_batch_size is the number of rays in this batch
        CHECK_CUDA_THROW(cudaMemsetAsync(workspace.d_total_samples_per_ray, 0, render_batch_size * sizeof(int), stream));
        // ------------------------------------------------

        cudaStreamSynchronize(stream);

        float3 render_bg = make_float3(1.0f, 1.0f, 1.0f);


        // Render this batch using the pre-allocated workspace
        renderer->render_forward(
            handle, stream, d_table_acc, d_mlp, d_grid,
            current_batch_size,
            d_batch_ray_origins.get(),
            d_batch_ray_directions.get(),
            d_batch_near_bounds.get(),
            d_batch_far_bounds.get(),
            render_coarse_samples, render_fine_samples,
            workspace,
            // Output directly to the correct slice of the final image buffer
            (float4*)d_all_predicted_pixels.get() + offset,
            nullptr, // DEBUG TEMPORARY
            render_bg,
            true
        );
        cudaStreamSynchronize(stream);
    }

    // --- 5. Save Image ---
    CHECK_CUDA_THROW(cudaStreamSynchronize(stream));
    printf("Rendering complete. Saving image to render.png...\n");

    std::vector<float4> h_predicted_pixels(n_total_rays);
    CHECK_CUDA_THROW(cudaMemcpy(h_predicted_pixels.data(), d_all_predicted_pixels.get(), n_total_rays * sizeof(float4), cudaMemcpyDeviceToHost));

    cv::Mat image(height, width, CV_8UC4);
    for (int i = 0; i < n_total_rays; ++i) {
        float4 pixel = h_predicted_pixels[i];
        image.at<cv::Vec4b>(i / width, i % width) = cv::Vec4b(
            (unsigned char)(std::min(1.0f, std::max(0.0f, pixel.z)) * 255.0f), // B
            (unsigned char)(std::min(1.0f, std::max(0.0f, pixel.y)) * 255.0f), // G
            (unsigned char)(std::min(1.0f, std::max(0.0f, pixel.x)) * 255.0f), // R
            255.0f  // A
        );
    }
    cv::imwrite("render-image/render.png", image);
    printf("Image saved.\n");
}






// ------------ Learning Rate Scheduling ----------------

float get_learning_rate(int step, float base_lr, int decay_steps, float plateau_multiplier) {
    // Warmup: 1000 steps linear ramp.
    const int warmup_steps = 1000;
    if (step < warmup_steps) {
        return base_lr * (float)step / warmup_steps;
    }

    // 30× total decay (LR drops to ~3% of peak).
    const float final_lr_factor = 0.033f;

    float t = (float)(step - warmup_steps) / (float)(decay_steps - warmup_steps);
    t = fminf(fmaxf(t, 0.0f), 1.0f);

    // Log-space interpolation: base * (factor ^ t)
    float lr = base_lr * powf(final_lr_factor, t);

    // Apply ReduceLROnPlateau multiplier (accumulated drops from plateau detection)
    lr *= plateau_multiplier;

    return lr;
}



// ------------ Learning Rate Scheduling ----------------







void export_camera_data(
    const DatasetLoader& dataset_loader,
    const Vec3& aabb_min,
    const Vec3& aabb_max
) {
    std::ofstream outfile("poses.txt");
    if (!outfile.is_open()) {
        printf("ERROR: Could not open poses.txt for writing.\n");
        return;
    }

    // First line: write the axis-aligned bounding box
    outfile << "DatasetLoader Outer Bound Radius/AABB " << aabb_min.x << " " << aabb_min.y << " " << aabb_min.z
            << " " << aabb_max.x << " " << aabb_max.y << " " << aabb_max.z << "\n";

    // Subsequent lines: write each 4x4 camera-to-world matrix
    for (const auto& cam : dataset_loader.camera_params) {
        outfile << "c2w";
        // --- FIX: Iterate through the flat m[16] array ---
        for (int i = 0; i < 16; ++i) {
            outfile << " " << cam.c2w.m[i];
        }
        outfile << "\n";
    }

    outfile.close();
    printf("--- Exported camera data to poses.txt ---\n");
}













int main() {
    signal(SIGINT, signal_handler);

    // ==============================================================================
    // 1. PERSISTENT VARIABLES (Survivors)
    //    These stay in memory for the entire program duration (Training + Rendering).
    // ==============================================================================

    // --- Hyperparameters ---
    // FGPU_BATCH_SIZE: Number of rays per GPU per step
    // - 1<<13 (8192): Use for profiling with Nsight Compute (saves ~600MB)
    // - 1<<14 (16384): Normal training, good GPU utilization
    // Hash collisions fixed by larger T, gradient explosion fixed by AGC
    const int BATCH_SIZE = 1 << 18, FGPU_BATCH_SIZE = 1 << 13, MAX_STEPS = 30000;
    
    const int N_COARSE_SAMPLES = 128, N_FINE_SAMPLES = 128;
    
    const int OCCUPANCY_GRID_ACTIVATION_STEPS = 500, OCCUPANCY_GRID_RES = 128;
    
    // Standard Instant-NGP learning rates. Hash gradient noise from our small
    // batch (8k vs 262k) is handled by gradient accumulation (HASH_ACCUM_STEPS),
    // not by lowering LR.
    const float LR_MLP = 1e-3f, LR_HASH = 1e-2f, GRAD_CLIP_VAL = 1.0f, BETA1 = 0.9f, BETA2 = 0.99f, EPSILON = 1e-15f;
    // LR decay horizon: use MAX_STEPS for slow decay during feature learning.
    // ReduceLROnPlateau handles post-convergence stability adaptively.
    const int LR_DECAY_STEPS = MAX_STEPS;
    const float L2_REG_WEIGHT = 1e-6f;
    // Accumulate hash gradients over N steps before Adam update.
    // With 8k rays/step, each hash entry gets ~1-2 gradient contributions — pure noise.
    // Accumulating 8 steps gives ~8-16 contributions, stabilizing gradient direction.
    constexpr int HASH_ACCUM_STEPS = 8;
    
    // Note: Bounds must be persistent for render_image


    // --- GPU Setup ---
    int n_gpus = 0;
    CHECK_CUDA_THROW(cudaGetDeviceCount(&n_gpus));
    if (n_gpus == 0) { 
        printf("FATAL: No GPUs found.\n"); 
        return -1; 
    }
    printf("--- Found %d GPUs ---\n", n_gpus);
    const int SUB_BATCH_SIZE = FGPU_BATCH_SIZE / n_gpus;

    // --- Dataset ---
    printf("--- Initializing Components ---\n");
    DatasetLoader dataset_loader("./lego");
    if (dataset_loader.camera_params.empty()) return -1;


    float r = dataset_loader.outer_bound_radius;

    // FIX: Construct bounds using the radius
    const Vec3 scene_aabb_min = Vec3(-r, -r, -r); 
    const Vec3 scene_aabb_max = Vec3(r, r, r);
    
    // FIX: Update GPU with the correct radius values
    update_device_aabb(
        make_float3(-r, -r, -r),
        make_float3(r, r, r)
    );
    export_camera_data(dataset_loader, scene_aabb_min, scene_aabb_max);

    // --- Persistent Objects (Models, Streams, Handles) ---
    std::vector<MLP*> d_mlps(n_gpus);
    std::vector<HashTable*> host_hash_tables(n_gpus);
    std::vector<DeviceHashTableAccessor*> d_table_accs(n_gpus);
    std::vector<OccupancyGrid*> host_grids(n_gpus);
    std::vector<Renderer*> renderers(n_gpus);
    
    std::vector<cudaStream_t> compute_streams(n_gpus);
    std::vector<cudaStream_t> copy_streams(n_gpus);
    std::vector<std::vector<cudaEvent_t>> data_ready_events(2, std::vector<cudaEvent_t>(n_gpus));
    std::vector<cudaEvent_t> compute_done_events(n_gpus);
    std::vector<cublasHandle_t> cublas_handles(n_gpus);

    // Track sample counts per GPU for correct gradient averaging
    std::vector<int> samples_per_gpu(n_gpus, 0);

    cudaEvent_t grid_update_done_event;
    cudaEvent_t log_data_copied_event;

    // --- Initialize Persistent Resources ---
    CHECK_CUDA_THROW(cudaSetDevice(0));
    cudaEventCreateWithFlags(&log_data_copied_event, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&grid_update_done_event, cudaEventDisableTiming);

    for (int i = 0; i < n_gpus; ++i) {
        CHECK_CUDA_THROW(cudaSetDevice(i));
        cudaStreamCreate(&compute_streams[i]);
        cudaStreamCreate(&copy_streams[i]);
        cublasCreate(&cublas_handles[i]);
        cudaEventCreateWithFlags(&compute_done_events[i], cudaEventDisableTiming);
        for (int j = 0; j < 2; ++j) cudaEventCreateWithFlags(&data_ready_events[j][i], cudaEventDisableTiming);

        // Models
        host_hash_tables[i] = new HashTable(N_LEVELS, N_min, N_max, T_per_level);
        d_table_accs[i] = host_hash_tables[i]->get_device_accessor();
        cudaMallocManaged(&d_mlps[i], sizeof(MLP));
        new (d_mlps[i]) MLP(1337ULL + i);
        renderers[i] = new Renderer();
        CHECK_CUDA_THROW(cudaMallocManaged(&host_grids[i], sizeof(OccupancyGrid)));
        new (host_grids[i]) OccupancyGrid(
            make_int3(
            OCCUPANCY_GRID_RES, 
            OCCUPANCY_GRID_RES, 
            OCCUPANCY_GRID_RES
        ), 
            0.95f, 0.01f
        );
    }

    // NCCL
    ncclComm_t comms[n_gpus];
    if (n_gpus > 1) {
        printf("--- Initializing NCCL for %d GPUs ---\n", n_gpus);
        int gpus_ids[n_gpus];
        for (int i = 0; i < n_gpus; ++i) gpus_ids[i] = i;
        NCCLCHECK(ncclCommInitAll(comms, n_gpus, gpus_ids));
    } else {
        comms[0] = nullptr;
    }

    int grid_update_count = 0;
    float ema_loss = -1.f;  // Exponential moving average of loss (smoothed view)

    // ReduceLROnPlateau state: automatically reduces LR when EMA loss stops improving.
    // This is scene-agnostic — works for any dataset/complexity, unlike hardcoded step drops.
    // When EMA hasn't improved by min_delta over patience steps, LR is reduced by factor.
    float plateau_multiplier = 1.0f;     // Accumulated LR reduction (product of all drops)
    float best_ema_loss = 1e10f;         // Best EMA loss seen so far
    int steps_since_improvement = 0;     // Steps since best EMA was updated
    const int PLATEAU_PATIENCE = 500;    // Steps to wait before reducing LR
    const float PLATEAU_FACTOR = 0.2f;   // 5x reduction per plateau
    const float PLATEAU_MIN_DELTA = 0.005f; // Minimum improvement to count as "better"
    const int PLATEAU_MAX_DROPS = 3;     // Max number of LR reductions (floor: factor^3 = 0.008x)
    int plateau_drop_count = 0;
    const int PLATEAU_MIN_STEP = 1500;   // Don't check for plateau before this step (let warmup + initial learning finish)

    // ==============================================================================
    // 2. TRAINING SCOPE START {
    //    Everything defined here is freed automatically when the '}' is reached.
    // ==============================================================================
    {
        printf("\n--- Allocating Training-Only Memory ---\n");

        // --- TRANSIENT VARIABLES (Move workspaces and batch buffers HERE) ---
        std::vector<CudaManagedBuffer<float4>> d_batch_ray_origins_vec[2], d_batch_ray_directions_vec[2];
        std::vector<CudaManagedBuffer<float3>> dL_d_predicted_rgb_vec[2];
        std::vector<CudaManagedBuffer<float>> d_batch_near_bounds_vec[2], d_batch_far_bounds_vec[2], d_per_ray_mse_loss_vec[2];
        std::vector<CudaManagedBuffer<float4>> d_predicted_pixels_vec[2], d_batch_gt_colors_vec[2];
        std::vector<CudaManagedBuffer<float>> d_total_dist_loss_vec[2];
        std::vector<CudaManagedBuffer<float>> d_total_tv_loss_vec(n_gpus);
        
        // Pointers to heap memory that must be explicitly deleted BEFORE '}'
        std::vector<RendererWorkspace*> workspaces[2];
        std::vector<GradClippingWorkspace> grad_clip_workspaces(n_gpus);

        CudaPinnedBuffer<float> h_pinned_per_ray_mse_loss;
        CudaPinnedBuffer<float> h_pinned_tv_loss;
        CudaPinnedBuffer<float4> h_pinned_predicted_pixels;
        h_pinned_per_ray_mse_loss.resize(SUB_BATCH_SIZE);
        h_pinned_tv_loss.resize(1);
        h_pinned_predicted_pixels.resize(SUB_BATCH_SIZE);

        // --- Allocation ---
        printf("Allocating buffers on GPUs...\n");
        for (int i = 0; i < n_gpus; ++i) {
            CHECK_CUDA_THROW(cudaSetDevice(i));
            
            allocate_grad_clipping_workspace(d_mlps[i], host_hash_tables[i], grad_clip_workspaces[i], compute_streams[i]);
            d_total_tv_loss_vec[i].resize(1);

            for (int j = 0; j < 2; ++j) {
                // Resize Managed Vectors
                d_batch_ray_origins_vec[j].emplace_back(); d_batch_ray_origins_vec[j].back().resize(SUB_BATCH_SIZE);
                d_batch_ray_directions_vec[j].emplace_back(); d_batch_ray_directions_vec[j].back().resize(SUB_BATCH_SIZE);
                d_batch_gt_colors_vec[j].emplace_back(); d_batch_gt_colors_vec[j].back().resize(SUB_BATCH_SIZE);
                d_batch_near_bounds_vec[j].emplace_back(); d_batch_near_bounds_vec[j].back().resize(SUB_BATCH_SIZE);
                d_batch_far_bounds_vec[j].emplace_back(); d_batch_far_bounds_vec[j].back().resize(SUB_BATCH_SIZE);
                d_predicted_pixels_vec[j].emplace_back(); d_predicted_pixels_vec[j].back().resize(SUB_BATCH_SIZE);
                dL_d_predicted_rgb_vec[j].emplace_back(); dL_d_predicted_rgb_vec[j].back().resize(SUB_BATCH_SIZE);
                d_per_ray_mse_loss_vec[j].emplace_back(); d_per_ray_mse_loss_vec[j].back().resize(SUB_BATCH_SIZE);
                d_total_dist_loss_vec[j].emplace_back(); d_total_dist_loss_vec[j].back().resize(1);

                // Allocate Workspaces
                workspaces[j].push_back(new RendererWorkspace());
                workspaces[j][i]->allocate(SUB_BATCH_SIZE, N_COARSE_SAMPLES, N_FINE_SAMPLES, compute_streams[i]);
            }
        }
        CHECK_CUDA_THROW(cudaDeviceSynchronize());

        // --- Sanity Checks ---
        printf("\n--- Running Sanity Checks on GPU 0 ---\n");
        CHECK_CUDA_THROW(cudaSetDevice(0));
        run_hash_encoder_sanity_check(host_hash_tables[0], compute_streams[0]);
        run_mlp_consistency_check(cublas_handles[0], d_mlps[0], compute_streams[0]);
        run_single_ray_end_to_end_test(renderers[0], cublas_handles[0], compute_streams[0], d_table_accs[0], d_mlps[0], host_grids[0], dataset_loader);
        printf("--- Sanity Checks Complete ---\n\n");

        printf("--- Warm-up complete ---\n");

        // ==========================================================
        // === MISSING BLOCK: PRIME THE PIPELINE (Load Buffer 0) ====
        // ==========================================================
    {
        // We must load the first batch (index 0) BEFORE the loop starts
        // so that Step 1 has data to compute on.
        int start_buff_idx = 0; 
        
        #pragma omp parallel for num_threads(n_gpus)
        for (int i = 0; i < n_gpus; ++i) {
            CHECK_CUDA_THROW(cudaSetDevice(i));
            
            TrainingRayBatch start_batch = {
                SUB_BATCH_SIZE, 
                &d_batch_ray_origins_vec[start_buff_idx][i], 
                &d_batch_ray_directions_vec[start_buff_idx][i], 
                &d_batch_gt_colors_vec[start_buff_idx][i], 
                &d_batch_near_bounds_vec[start_buff_idx][i], 
                &d_batch_far_bounds_vec[start_buff_idx][i]
            };
            
            // Load data
            dataset_loader.get_next_batch(start_batch, i, copy_streams[i]);
            
            // Calculate bounds
            calculate_ray_bounds(
                cublas_handles[i], SUB_BATCH_SIZE, 
                d_batch_ray_origins_vec[start_buff_idx][i].get(), 
                d_batch_ray_directions_vec[start_buff_idx][i].get(), 
                scene_aabb_min, scene_aabb_max, 
                dataset_loader.outer_bound_radius,
                d_batch_near_bounds_vec[start_buff_idx][i].get(), 
                d_batch_far_bounds_vec[start_buff_idx][i].get(), 
                copy_streams[i]
            );

            // Sanitize bounds
            const int threads = 256;
            const int blocks = (SUB_BATCH_SIZE + threads - 1) / threads;
            sanitize_bounds_kernel<<<blocks, threads, 0, copy_streams[i]>>>(
                SUB_BATCH_SIZE,
                d_batch_near_bounds_vec[start_buff_idx][i].get(),
                d_batch_far_bounds_vec[start_buff_idx][i].get(),
                MIN_NEAR, MAX_FAR
            );
            
            // Mark data as ready for Step 1
            cudaEventRecord(data_ready_events[start_buff_idx][i], copy_streams[i]);
        }
    }
    // ==========================================================



    // ================================================================
    // ========== 2. REPLAY PHASE (The Main Training Loop) ============
    // ================================================================
    printf("\n--- Starting Asynchronous Training Loop ---\n");
    for (int step = 1; step <= MAX_STEPS; ++step) {

        if (stop_requested) {
            printf("Exiting training loop early at step %d to render.\n", step);
            break;
        }

        float n_lr_mlp = get_learning_rate(step, LR_MLP, LR_DECAY_STEPS, plateau_multiplier);
        float n_lr_hash = get_learning_rate(step, LR_HASH, LR_DECAY_STEPS, plateau_multiplier);
        

        // ================== [INSERT HERE] ==================
        // 1. Determine Background Color for this Step
        // ===================================================
        // Random background every step: forces the model to learn low density
        // in empty space (the only way to minimize loss with varying bg is to
        // be truly transparent where there's no object).
        float3 bg_color = make_float3(
            (float)rand() / RAND_MAX,
            (float)rand() / RAND_MAX,
            (float)rand() / RAND_MAX
        );
        // ===================================================


        int current_buff_idx = step % 2;
        int prev_buff_idx = (step - 1) % 2;

        #pragma omp parallel for num_threads(n_gpus)
        for (int i = 0; i < n_gpus; ++i) {
            CHECK_CUDA_THROW(cudaSetDevice(i));
            TrainingRayBatch next_batch = {
                SUB_BATCH_SIZE, 
                &d_batch_ray_origins_vec[current_buff_idx][i], 
                &d_batch_ray_directions_vec[current_buff_idx][i], 
                &d_batch_gt_colors_vec[current_buff_idx][i], 
                &d_batch_near_bounds_vec[current_buff_idx][i], 
                &d_batch_far_bounds_vec[current_buff_idx][i]
            };
            
            dataset_loader.get_next_batch(next_batch, i, copy_streams[i]);
            
            
            calculate_ray_bounds(
                cublas_handles[i], 
                SUB_BATCH_SIZE, 
                d_batch_ray_origins_vec[current_buff_idx][i].get(), 
                d_batch_ray_directions_vec[current_buff_idx][i].get(), 
                scene_aabb_min, 
                scene_aabb_max, 
                dataset_loader.outer_bound_radius,
                d_batch_near_bounds_vec[current_buff_idx][i].get(), 
                d_batch_far_bounds_vec[current_buff_idx][i].get(), 
                copy_streams[i]
            );

            
            cudaEventRecord(
                data_ready_events[current_buff_idx][i], 
                copy_streams[i]
            );
        }


        // --- PHASE 1: WARM-UP STEPS (Eager Execution, No Grid) ---
        #pragma omp parallel for num_threads(n_gpus)
        for (int i = 0; i < n_gpus; ++i) {
            CHECK_CUDA_THROW(cudaSetDevice(i));
            cudaStreamWaitEvent(
                compute_streams[i], 
                data_ready_events[prev_buff_idx][i], 
                0
            );


            const int threads = 256;
            const int blocks = (SUB_BATCH_SIZE + threads - 1) / threads;
            sanitize_bounds_kernel<<<blocks, threads, 0, compute_streams[i]>>>(
                SUB_BATCH_SIZE,
                d_batch_near_bounds_vec[prev_buff_idx][i].get(),
                d_batch_far_bounds_vec[prev_buff_idx][i].get(),
                MIN_NEAR,
                MAX_FAR
            );

            // CRITICAL: DO NOT zero gradients here! They need to be zeroed AFTER the optimizer update
            // Previous bug: Zeroing here meant gradients from backward pass were immediately discarded
            // Moved zero_grad() to after adam_update() below (line 933)

            OccupancyGrid* grid_to_use = (step > OCCUPANCY_GRID_ACTIVATION_STEPS)? host_grids[i] : nullptr; 
            RendererWorkspace& workspace = *workspaces[prev_buff_idx][i];
            
            int n_total_samples = renderers[i]->render_forward(
                cublas_handles[i],
                compute_streams[i],
                d_table_accs[i],
                d_mlps[i],
                grid_to_use,
                SUB_BATCH_SIZE,
                d_batch_ray_origins_vec[prev_buff_idx][i].get(),
                d_batch_ray_directions_vec[prev_buff_idx][i].get(),
                d_batch_near_bounds_vec[prev_buff_idx][i].get(),
                d_batch_far_bounds_vec[prev_buff_idx][i].get(),
                N_COARSE_SAMPLES,
                N_FINE_SAMPLES,
                workspace,
                d_predicted_pixels_vec[prev_buff_idx][i].get(),
                d_batch_gt_colors_vec[prev_buff_idx][i].get(),
                bg_color
            );

            // Store sample count for use in optimizer (gradient averaging)
            samples_per_gpu[i] = n_total_samples;


            // ============================= LOSS GRADIENT SCALING =============================
            // Match original Instant-NGP (tiny-cuda-nn): loss is MEAN over batch, not SUM.
            // Dividing dL/dC by N_rays here keeps gradient magnitudes reasonable (~0.1-10)
            // so gradient clipping acts as a safety net, not a constant brake.
            // This eliminates the need for HASH_GRAD_SCALE entirely — hash and MLP
            // gradients naturally have comparable magnitudes with proper normalization.
            float rgb_grad_scale = 1.0f / (float)SUB_BATCH_SIZE;
            // =================================================================================

            size_t max_samples = SUB_BATCH_SIZE * (N_COARSE_SAMPLES + N_FINE_SAMPLES);

            CHECK_CUDA_THROW(
            cudaMemsetAsync(
                workspace.dL_d_density,
                0,
                max_samples * sizeof(float),
                compute_streams[i]
            ));


            calculate_loss_kernel_mse<<< (SUB_BATCH_SIZE + 255) / 256, 256, 0, compute_streams[i] >>>(
                d_predicted_pixels_vec[prev_buff_idx][i].get(),
                d_batch_gt_colors_vec[prev_buff_idx][i].get(),
                workspace.d_ray_info,
                SUB_BATCH_SIZE,
                dL_d_predicted_rgb_vec[prev_buff_idx][i].get(),
                d_per_ray_mse_loss_vec[prev_buff_idx][i].get(),
                bg_color,
                rgb_grad_scale
            );
            
    
            // disable it for clear render
            float distortion_weight = 0.0f;// get_distortion_weight(step);
            
            
            if (distortion_weight > 0.f) {
                float* d_total_dist_loss_ptr = d_total_dist_loss_vec[current_buff_idx][i].get();
                cudaMemsetAsync(
                    d_total_dist_loss_ptr, 0, 
                    sizeof(float), 
                    compute_streams[i]
                );
                // NEW: Launch configuration for O(N) kernels
                // We launch threads = rays. 
                // Block size 256 is standard. Grid size covers all rays.
                const int threads_per_block = 256;
                const int blocks = (SUB_BATCH_SIZE + threads_per_block - 1) / threads_per_block;

                // Forward Pass
                distortion_loss_fwd_kernel_stable<<<blocks, threads_per_block, 0, compute_streams[i]>>>(
                    SUB_BATCH_SIZE, 
                    workspace.d_ray_info, 
                    workspace.d_final_sorted_TPairs, 
                    workspace.d_all_sample_dts, 
                    workspace.d_all_weights, 
                    d_total_dist_loss_ptr
                );
            
                // Backward Pass (in render backward)
                // CRITICAL FIX: Zero gradient buffers before backward pass!
                // The backward kernel uses += to accumulate gradients (line 789 in renderer.cu)
                // Without zeroing, gradients accumulate garbage/NaN values from previous iterations
                // This was causing hash gradients to be zero - the root cause of training failure!
                CHECK_CUDA_THROW(cudaMemsetAsync(workspace.dL_d_density, 0, workspace.max_samples * sizeof(float), compute_streams[i]));
                CHECK_CUDA_THROW(cudaMemsetAsync(workspace.dL_d_color, 0, workspace.max_samples * 3 * sizeof(float), compute_streams[i]));

            };
            renderers[i]->render_backward(
                cublas_handles[i], 
                compute_streams[i], 
                d_table_accs[i], 
                d_mlps[i], 
                SUB_BATCH_SIZE, 
                dL_d_predicted_rgb_vec[prev_buff_idx][i].get(), 
                workspace,
                n_total_samples,
                d_batch_ray_origins_vec[prev_buff_idx][i].get(),   // DEBUG
                d_batch_ray_directions_vec[prev_buff_idx][i].get(), // DEBUG
                distortion_weight
            );
            
            cudaEventRecord(compute_done_events[i], compute_streams[i]);
        }

        // DEBUG: Check gradient magnitudes (commented out for performance)
        // Gradient norm calculation requires GPU sync and slows down training significantly
        // if (step % 100 == 0) {
        //     float* h_grad_norm = new float[1];
        //     cublasSnrm2(cublas_handles[0],
        //         d_mlps[0]->all_gradients_size_in_elements(),
        //         d_mlps[0]->all_gradients_ptr(), 1, h_grad_norm);
        //     printf("[Step %d] MLP gradient L2 norm: %.6f\n", step, h_grad_norm[0]);
        //     cublasSnrm2(cublas_handles[0],
        //         host_hash_tables[0]->gradients_count_floats(),
        //         (float*)host_hash_tables[0]->gradients(), 1, h_grad_norm);
        //     printf("[Step %d] Hash gradient L2 norm: %.6f\n", step, h_grad_norm[0]);
        //     delete[] h_grad_norm;
        // }


        // --- Optimizer and Grid Update (happen on every step after compute is done) ---
        #pragma omp parallel for num_threads(n_gpus)
        for (int i = 0; i < n_gpus; i++) {
            CHECK_CUDA_THROW(cudaSetDevice(i));
            cudaStreamWaitEvent(compute_streams[i], compute_done_events[i], 0);

            if (n_gpus > 1) {
                void* d_mlp_grads_ptr = d_mlps[i]->all_gradients_ptr();
                size_t mlp_grads_count = d_mlps[i]->all_gradients_size_in_elements();
                void* d_hash_grads_ptr = host_hash_tables[i]->gradients();
                size_t hash_grads_count = host_hash_tables[i]->gradients_count_floats();
                NCCLCHECK(ncclGroupStart());
                if (mlp_grads_count > 0) NCCLCHECK(ncclAllReduce(
                    d_mlp_grads_ptr, 
                    d_mlp_grads_ptr, 
                    mlp_grads_count, 
                    ncclFloat, 
                    ncclSum, 
                    comms[i], 
                    compute_streams[i])
                );
                if (hash_grads_count > 0) NCCLCHECK(ncclAllReduce(
                    d_hash_grads_ptr, 
                    d_hash_grads_ptr, 
                    hash_grads_count, 
                    ncclFloat, 
                    ncclSum, 
                    comms[i], 
                    compute_streams[i])
                );
                NCCLCHECK(ncclGroupEnd());
            }

            // ============================= GRADIENT CLIPPING =============================
            // Safety net only. With rgb_grad_scale = 1/N_rays, gradient norms are
            // ~1000x smaller than before (~0.1-1.0 range). This threshold should
            // almost never trigger during normal training.
            float clip_threshold = 1000.0f;

            clip_gradients_by_global_norm(
                d_mlps[i],
                host_hash_tables[i],
                clip_threshold,
                compute_streams[i],
                grad_clip_workspaces[i],
                cublas_handles[i]
            );
            // ==================================================================================


            // Gradient normalization is now done at the loss level (rgb_grad_scale = 1/N_rays).
            // Adam batch_size = 1 means no additional division inside the optimizer.
            // This matches how tiny-cuda-nn works: mean loss → raw Adam on mean gradients.
            d_mlps[i]->adam_update(
                n_lr_mlp,
                BETA1,
                BETA2,
                EPSILON,
                step,
                L2_REG_WEIGHT,
                1,  // No division — gradient already normalized at loss level
                compute_streams[i]
            );
            // Hash gradient accumulation: only update hash every HASH_ACCUM_STEPS steps.
            // Between updates, gradients accumulate naturally via atomicAdd in backward pass.
            // This gives each entry ~8-16× more gradient samples, stabilizing direction.
            if (step % HASH_ACCUM_STEPS == 0) {
                host_hash_tables[i]->adam_update(
                    d_table_accs[i],
                    n_lr_hash,
                    BETA1,
                    BETA2,
                    EPSILON,
                    step,
                    L2_REG_WEIGHT,
                    compute_streams[i],
                    HASH_ACCUM_STEPS  // Average over accumulated steps
                );
                host_hash_tables[i]->zero_grad(compute_streams[i]);
            }

            // CRITICAL: Zero MLP gradients AFTER optimizer update, not before!
            d_mlps[i]->zero_grad(compute_streams[i]);

        }

        // step % 16 == 0
        if (step % 16 == 0) {
            bool is_grid_warmup = (grid_update_count < OCCUPANCY_GRID_ACTIVATION_STEPS );

            CHECK_CUDA_THROW(cudaSetDevice(0));
            cudaStreamWaitEvent(compute_streams[0], compute_done_events[0], 0);
            host_grids[0]->update(
                cublas_handles[0], 
                compute_streams[0], 
                d_table_accs[0], 
                d_mlps[0], 
                step,
                is_grid_warmup
            );
            grid_update_count++;
            cudaEventRecord(grid_update_done_event, compute_streams[0]);

            if (n_gpus > 1) {
                #pragma omp parallel for num_threads(n_gpus)
                for (int i = 0; i < n_gpus; i++) {
                    CHECK_CUDA_THROW(cudaSetDevice(i));
                    cudaStreamWaitEvent(compute_streams[i], grid_update_done_event, 0);
                    void* grid_data = host_grids[i]->get_grid_data_ptr();
                    size_t grid_size = host_grids[i]->get_grid_data_size();
                    NCCLCHECK(ncclBroadcast(grid_data, grid_data, grid_size, ncclChar, 0, comms[i], compute_streams[i]));
                }
            }
        }

        CHECK_CUDA_THROW(cudaDeviceSynchronize());


        // if (step == 1) {  // Only on first iteration
        //         printf("\n🔍 Running diagnostic checks AFTER backward pass...\n");
        //
        //         CHECK_CUDA_THROW(cudaSetDevice(0)); // Run debug on GPU 0
        //         const RendererWorkspace* workspace_ptr = workspaces[prev_buff_idx][0];
        //
        //         int n_total_samples_gpu0;
        //         CHECK_CUDA_THROW(cudaMemcpy(&n_total_samples_gpu0, workspace_ptr->d_sample_counter, sizeof(int), cudaMemcpyDeviceToHost));
        //
        //         DebugVisualizer::run_all_checks(
        //             compute_streams[0],
        //             d_table_accs[0],
        //             host_hash_tables[0],
        //             n_total_samples_gpu0,
        //             workspace_ptr
        //         );
        //
        //         printf("Continuing training...\n\n");
        //     }

        if (step % 10 == 0) {
            // do not use previous 10 step lag loss
            CHECK_CUDA_THROW(cudaSetDevice(0));

            if (step > 10) {
                CHECK_CUDA_THROW(cudaEventSynchronize(log_data_copied_event));
            }
            
            if (step > 10) {
                float mse_loss = 0.f;
                for (int k = 0; k < SUB_BATCH_SIZE; ++k) {
                    mse_loss += h_pinned_per_ray_mse_loss[k];
                }
                mse_loss /= SUB_BATCH_SIZE;
                // float h_tv_loss = h_pinned_tv_loss[0];
                float total_loss = mse_loss;// + current_tv_weight * h_tv_loss; 
                
                // Update EMA loss for smoothed trend view
                if (ema_loss < 0.f) ema_loss = total_loss;
                else ema_loss = 0.95f * ema_loss + 0.05f * total_loss;

                // --- ReduceLROnPlateau: detect when EMA loss stops improving ---
                int logged_step = step - 10;
                if (logged_step >= PLATEAU_MIN_STEP && plateau_drop_count < PLATEAU_MAX_DROPS) {
                    if (ema_loss < best_ema_loss - PLATEAU_MIN_DELTA) {
                        // New best — reset patience
                        best_ema_loss = ema_loss;
                        steps_since_improvement = 0;
                    } else {
                        steps_since_improvement += 10;  // Logging happens every 10 steps
                        if (steps_since_improvement >= PLATEAU_PATIENCE) {
                            plateau_multiplier *= PLATEAU_FACTOR;
                            plateau_drop_count++;
                            printf("  >>> PLATEAU DETECTED at step %d (EMA=%.4f, best=%.4f). "
                                   "LR reduced by %.0fx (multiplier=%.4f, drop #%d/%d)\n",
                                   logged_step, ema_loss, best_ema_loss,
                                   1.0f / PLATEAU_FACTOR, plateau_multiplier,
                                   plateau_drop_count, PLATEAU_MAX_DROPS);
                            // Reset patience after drop to give new LR time to settle
                            steps_since_improvement = 0;
                            best_ema_loss = ema_loss;  // Reset baseline to current level
                        }
                    }
                }

                printf("Step %d/%d, Loss: %f (EMA: %.4f), LR(hash, mlp): (%.2e, %.2e)\n",
               logged_step, MAX_STEPS, total_loss, ema_loss, n_lr_hash, n_lr_mlp);

                if (isnan(total_loss) || isinf(total_loss)) {
                    printf("ERROR: NaN/Inf detected in loss at step %d\n", logged_step);
                    n_lr_mlp *= 0.1f;
                    n_lr_hash *= 0.1f;
                    printf("Reducing learning rates to mlp=%.2e, hash=%.2e\n", n_lr_mlp, n_lr_hash);
                }

                // --- Render quality diagnostics (every 100 steps) ---
                if ((step - 10) % 100 == 0) {
                    float alpha_sum = 0.f, alpha_sq_sum = 0.f;
                    int n_opaque = 0, n_transparent = 0, n_semi = 0;
                    float max_alpha = 0.f, min_alpha = 1.f;
                    float color_sum_r = 0.f, color_sum_g = 0.f, color_sum_b = 0.f;
                    // Track color separately for opaque vs transparent rays
                    float opaque_color_r = 0.f, opaque_color_g = 0.f, opaque_color_b = 0.f;
                    int n_opaque_color = 0;
                    const float4* px = h_pinned_predicted_pixels.get();
                    for (int k = 0; k < SUB_BATCH_SIZE; ++k) {
                        float a = px[k].w;  // alpha = 1 - transmittance
                        alpha_sum += a;
                        alpha_sq_sum += a * a;
                        if (a > 0.9f) {
                            n_opaque++;
                            opaque_color_r += px[k].x;
                            opaque_color_g += px[k].y;
                            opaque_color_b += px[k].z;
                            n_opaque_color++;
                        }
                        if (a < 0.1f) n_transparent++;
                        if (a >= 0.1f && a <= 0.9f) n_semi++;
                        if (a > max_alpha) max_alpha = a;
                        if (a < min_alpha) min_alpha = a;
                        color_sum_r += px[k].x;
                        color_sum_g += px[k].y;
                        color_sum_b += px[k].z;
                    }
                    float mean_alpha = alpha_sum / SUB_BATCH_SIZE;
                    float var = alpha_sq_sum / SUB_BATCH_SIZE - mean_alpha * mean_alpha;
                    float alpha_std = var > 0.f ? sqrtf(var) : 0.f;
                    float occ_frac = (step > (int)OCCUPANCY_GRID_ACTIVATION_STEPS) ?
                        (float)*host_grids[0]->n_occupied_cells.get() / host_grids[0]->n_voxels : -1.f;
                    printf("  [DIAG] alpha: mean=%.3f std=%.3f min=%.3f max=%.3f | opaque=%d%% semi=%d%% transp=%d%% | color_all=(%.2f,%.2f,%.2f)",
                        mean_alpha, alpha_std, min_alpha, max_alpha,
                        (int)(100.f * n_opaque / SUB_BATCH_SIZE),
                        (int)(100.f * n_semi / SUB_BATCH_SIZE),
                        (int)(100.f * n_transparent / SUB_BATCH_SIZE),
                        color_sum_r / SUB_BATCH_SIZE, color_sum_g / SUB_BATCH_SIZE, color_sum_b / SUB_BATCH_SIZE);
                    if (n_opaque_color > 0) {
                        printf(" color_opaque=(%.2f,%.2f,%.2f)",
                            opaque_color_r / n_opaque_color, opaque_color_g / n_opaque_color, opaque_color_b / n_opaque_color);
                    }
                    printf(" | occ=%.1f%% | EMA=%.4f\n",
                        occ_frac >= 0 ? occ_frac * 100.f : -1.f, ema_loss);

                    // --- Density gradient direction diagnostic ---
                    // Sample density gradients (dL/d_density) to see if the loss is
                    // systematically pushing density UP or DOWN. If mostly negative,
                    // the model is actively eroding density from the scene.
                    {
                        RendererWorkspace& diag_ws = *workspaces[prev_buff_idx][0];
                        int n_samp = samples_per_gpu[0];
                        int n_copy = (n_samp > 8192) ? 8192 : n_samp;
                        if (n_copy > 0) {
                            std::vector<float> dg(n_copy);
                            cudaMemcpy(dg.data(), diag_ws.dL_d_density,
                                n_copy * sizeof(float), cudaMemcpyDeviceToHost);
                            float sp = 0, sn = 0;
                            int cp = 0, cn = 0;
                            for (int k = 0; k < n_copy; k++) {
                                if (dg[k] > 0) { sp += dg[k]; cp++; }
                                else if (dg[k] < 0) { sn += dg[k]; cn++; }
                            }
                            int cz = n_copy - cp - cn;
                            printf("  [GRAD] density: pos=%d(%.2e) neg=%d(%.2e) zero=%d/%d | net=%.2e\n",
                                cp, cp > 0 ? sp/cp : 0.f,
                                cn, cn > 0 ? sn/cn : 0.f,
                                cz, n_copy, sp + sn);
                        }
                    }
                }
            } else {
                // At step 10, we don't have any previous loss data yet
                printf("Step %d/%d, Loss: N/A (warming up async pipeline), LR(hash, mlp): (%.2e, %.2e)\n",
                       step, MAX_STEPS, n_lr_hash, n_lr_mlp);
            }
            
        
            // --- Launch the data transfer for the CURRENT step's logging ---
            
            const int logging_buffer_idx = prev_buff_idx;
            
            cudaStreamWaitEvent(copy_streams[0], compute_done_events[0], 0);

            cudaMemcpyAsync(h_pinned_per_ray_mse_loss.get(),
                            d_per_ray_mse_loss_vec[logging_buffer_idx][0].get(),
                            SUB_BATCH_SIZE * sizeof(float),
                            cudaMemcpyDeviceToHost,
                            copy_streams[0]);
        
            cudaMemcpyAsync(h_pinned_tv_loss.get(),
                            d_total_tv_loss_vec[0].get(),
                            sizeof(float),
                            cudaMemcpyDeviceToHost,
                            copy_streams[0]);

            cudaMemcpyAsync(h_pinned_predicted_pixels.get(),
                            d_predicted_pixels_vec[logging_buffer_idx][0].get(),
                            SUB_BATCH_SIZE * sizeof(float4),
                            cudaMemcpyDeviceToHost,
                            copy_streams[0]);

            // Record an event on the copy stream to signal when this transfer is complete.
            cudaEventRecord(log_data_copied_event, copy_streams[0]);
        }
    }

    printf("\n--- Cleaning up Training Resources ---\n");
    for (int i = 0; i < n_gpus; ++i) {
        free_grad_clipping_workspace(grad_clip_workspaces[i]);
        for (int j = 0; j < 2; ++j) {
            for (auto* ws : workspaces[j]) delete ws; 
        }
    }

    //printf("\nTraining finished.\n");
    CHECK_CUDA_THROW(cudaDeviceSynchronize());
    }



    CHECK_CUDA_THROW(cudaDeviceSynchronize());
    printf("Training memory released. VRAM available for rendering.\n");


    for (int i = 0; i < n_gpus; i++) { 
        d_mlps[i]->release_optimizer_states(); 
        host_hash_tables[i]->release_optimizer_states(); 
    }
    CHECK_CUDA_THROW(cudaDeviceSynchronize());
    
    CHECK_CUDA_THROW(cudaSetDevice(0));

    //bool is_grid_warmup_final = (grid_update_count < 16); // always false
    printf("\nPerforming final occupancy grid update for render...\n");
    host_grids[0]->update(
        cublas_handles[0], 
        compute_streams[0], 
        d_table_accs[0], 
        d_mlps[0], 
        MAX_STEPS + 1,
        false
    );
    CHECK_CUDA_THROW(cudaDeviceSynchronize());
    render_image(
        cublas_handles[0], 
        compute_streams[0], 
        renderers[0], 
        d_table_accs[0], 
        d_mlps[0], 
        host_grids[0], 
        dataset_loader, 
        scene_aabb_min, 
        scene_aabb_max
    );

    // ==============================================================================
    // 4. FINAL CLEANUP (Persistent Resources)
    // ==============================================================================
    for (int i = 0; i < n_gpus; ++i) {
        CHECK_CUDA_THROW(cudaSetDevice(i));
        delete renderers[i];
        //d_mlps[i]->~MLP();
        //cudaFree(d_mlps[i]);
        delete host_hash_tables[i];
        delete host_grids[i];
        if (n_gpus > 1) NCCLCHECK(ncclCommDestroy(comms[i]));
        cublasDestroy(cublas_handles[i]);
        cudaStreamDestroy(compute_streams[i]);
        cudaStreamDestroy(copy_streams[i]);
        cudaEventDestroy(compute_done_events[i]);
        for(int j=0; j<2; ++j) cudaEventDestroy(data_ready_events[j][i]);
    }
    cudaEventDestroy(grid_update_done_event);
    cudaEventDestroy(log_data_copied_event);

    return 0;
}

