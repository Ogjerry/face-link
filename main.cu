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


    // Run 75: use a real training camera (index 50 ≈ front-facing view) for 1:1 quality comparison.
    // c2w is Mat4x4 — copy into a cv::Mat for CameraParameters constructor.
    cv::Mat c2w_novel_nerf(4, 4, CV_32F);
    memcpy(c2w_novel_nerf.data, dataset_loader.camera_params[50].c2w.m, 16 * sizeof(float));

    cv::Mat K_render = cv::Mat::zeros(3, 3, CV_32F);
    K_render.at<float>(0, 0) = fx;
    K_render.at<float>(1, 1) = fy;
    K_render.at<float>(0, 2) = cx;
    K_render.at<float>(1, 2) = cy;
    K_render.at<float>(2, 2) = 1.0f;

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

// Run 102: Phase 3C — Color MLP 64→128 hidden + 2M hash + T_i routing.
//   128-wide hits native CUTLASS 128×128 tile for color layers 2-3.
//   Color MLP params: 6.5K→21K. Workspace cost: +2.6GB/workspace (+5.2GB double-buffer).
// Run 101: Transmittance-Weighted Routing + 2M hash.
//   FG: (1/L_ray)*rgb_grad_scale*(O_r-1)*T_i*dt. Bootstrap(T_i≈1), fog-annihilation(T_i→0 behind surface).
//   BG: (1/L_ray)*rgb_grad_scale*O_r*dt. Zero scalars.
//   FG: (1/L_ray)*rgb_grad_scale*(O_r-1)*(1-O_r)*dt — analytic (1-O_r)² decay.
//     Bootstrap at O_r=0, self-terminates at O_r=1. No eternal tug-of-war.
//   BG: (1/L_ray)*rgb_grad_scale*O_r*dt — stripped uniform sweep (no fog trapping).
//   Zero empirical scalars. Pure calculus.
//   sharpness = min(max_w/0.5, 1). 0=fog(bootstrap 0.3f), 1=surface(weight-proportional refine).
//   BG: 1/L_ray uniform sweep. Continuous bootstrap→refine transition, zero step thresholds.
//   FG (gt_alpha=1): mask_grad=0. RGB alone builds surface. No fog tubes.
//   BG (gt_alpha=0): 1/L_ray uniform sweep. Annihilates empty space.
//   Zero empirical scalars.
//   The pure Phase 3A test: 4× hash capacity with the provably correct gradient math.
//   Foreground: max(w_i/O_r, 1/N) concentrates at surface with bootstrap floor.
//   Background: 1/L_ray uniform sweep — dimensionally correct grid clearing.
//   Fixes Run 94/95: uniform 1/L_ray on foreground created fog tubes, not surfaces.
// Run 95: Phase 3A — Hash Table Scaling 2^19→2^21 (2M entries/level, 4× capacity).
//   Reduces hash collision rate from ~6% to ~1.5% on micro-geometry.
//   gradient math frozen: 1/L_ray normalization, tight AABB, background RGB active.
// Run 94: Ray-Length Normalization — mask_weight = 1/L_ray (dimensionally exact).
//   RGB gradient total ∝ color_error × 1.0 (dimensionless sum of weights).
//   Alpha gradient total ∝ mask_weight × opacity_error × L_ray (physical distance).
//   Setting equal: mask_weight = 1/L_ray. Run 75 L_ray≈3.33 → 0.30 ✓ Adapts to any AABB.
//   Foreground: weight-proportional alpha (w_i/O_r)*(1-a_i)*dt → matches RGB scale.
//   Background: uniform sweep O_r*dt → preserves occupancy grid culling mechanism.
//   Scene: hotdog-style (bun cylinder + sausage sphere + plate disk), 100 training views.
//   If 0.3 is a true Tier 1 architectural constant, geometry should commit and prune cleanly.
// Run 91 (Capstone): Architectural coupling constant 0.3 + tight AABB.
//   0.3 bridges fast Adam system (~1500 steps) and slow occupancy grid decay (~9200 steps).
//   Every Run 85-90 adaptive approach decayed alpha below 0.3 before grid cleared → occ 20-56%.
//   Tight AABB from Run 79 preserved — the one permanent structural win (fog box eliminated).
// Run 89: Asymmetric Deadzone — fires only when err<0 AND |err|<0.05.
//   Foreground (gt_alpha=1): err=O_r-1≤0 → deadzone when O_r>0.95 (geometry perfect).
//   Background (gt_alpha=0): err=O_r≥0 → err<0 never true → full alpha always clears.
//   Run 88 bug: symmetric |err|<0.05 stopped background at O_r=0.04 → occ=39%.
// Run 88: Margin-Based Deadzone — symmetric |err|<0.05, silent inside (WRONG for bg).
// Run 87: PCGrad — per-sample conflicting gradient projection. No scalars, no norms.
//   dot=g_rgb·g_alpha < 0 → proj_alpha = g_alpha - (dot/(g_rgb²+ε))·g_rgb ≈ 0
//   dot ≥ 0 → alpha free. ε prevents discontinuity as g_rgb→0.
// Run 86: EMA Grad-Norm Balancing — w_t = EMA(‖rgb_grad‖)/EMA(‖alpha_grad‖), β=0.99.
//   Fixes Run 85: per-step w_t variance prevented Adam from settling. EMA (τ≈100 steps)
//   gives scene-adaptive mask_weight with near-zero variance. Bias cancels in ratio.
// Run 85: Grad-Norm Balancing — w_t = ‖∂L_RGB/∂σ‖/‖∂L_alpha_unit/∂σ‖ (device-side, no D2H stall).
// Run 82 (Final Synthesis): Alpha supervision + Ray Entropy Minimization. No magic numbers.
//   Alpha: mask_grad = rgb_grad_scale*(O_r-gt_alpha)*dt  — dictates the mass (O_r target).
//   Entropy: rgb_grad_scale*dt*(g_k*T_{k+1}-R_k)       — carves the shape (delta surface).
//   Both pure derivatives, same rgb_grad_scale normalization. Applied together to foreground.
// Run 80 (capstone): Proposal Network DISABLED. Pure Hash→Density→Color pipeline.
//   Keeps: tight data-driven AABB, Decoupled Routing, pure mask gradient.
//   Removes: ProposalNetwork, ProposalHashTable, WDL, ProposalRendererWorkspace.
// Run 79: Data-driven AABB (dataset.cuh) — unproject fg pixel rays, tight hull + 15% pad.
// Run 78 (pure): Decoupled Routing + mask_weight DELETED.
// Background rays (gt_alpha==0): zero RGB gradient, mask_T_factor = rgb_grad_scale*(O_r-gt_alpha).
// No arbitrary scalar — the pure analytical derivative, normalized identically to the RGB gradient.

// --- Checkpoint: save MLP FP16 params + hash FP16 entries to disk ---
struct CheckpointMeta {
    int   step               = 0;
    float ema_loss           = -1.f;
    bool  is_polishing_phase = false;
    int   polishing_start_step = -1;
};

void save_checkpoint(int step, MLP* mlp, HashTable* hash_table,
                     float ema_loss = -1.f,
                     bool is_polishing_phase = false,
                     int polishing_start_step = -1) {
    char fname[256];
    snprintf(fname, sizeof(fname), "checkpoint_step%05d_mlp.bin", step);
    FILE* f = fopen(fname, "wb");
    if (f) {
        size_t n = mlp->fp16_params_count();
        std::vector<__half> h(n);
        cudaMemcpy(h.data(), mlp->fp16_params_ptr(), n * sizeof(__half), cudaMemcpyDeviceToHost);
        fwrite(h.data(), sizeof(__half), n, f);
        fclose(f);
        printf("[Checkpoint] MLP saved: %s (%zu params)\n", fname, n);
    }
    snprintf(fname, sizeof(fname), "checkpoint_step%05d_hash.bin", step);
    f = fopen(fname, "wb");
    if (f) {
        size_t n = hash_table->all_entries.size();
        std::vector<__half2> h(n);
        cudaMemcpy(h.data(), hash_table->all_entries.get(), n * sizeof(__half2), cudaMemcpyDeviceToHost);
        fwrite(h.data(), sizeof(__half2), n, f);
        fclose(f);
        printf("[Checkpoint] Hash saved: %s (%zu entries)\n", fname, n);
    }
    snprintf(fname, sizeof(fname), "checkpoint_step%05d.meta", step);
    f = fopen(fname, "w");
    if (f) {
        fprintf(f, "step=%d\nema_loss=%f\nis_polishing=%d\npolishing_start=%d\n",
                step, ema_loss, (int)is_polishing_phase, polishing_start_step);
        fclose(f);
    }
}

// Batch-level SSIM between predicted and GT pixel arrays (float4, RGB in .xyz).
// Uses global statistics over the entire batch — not windowed, but captures
// luminance, contrast, and cross-correlation mismatch across the training sample.
// SSIM ∈ (−1, 1], 1.0 = perfect match.
float compute_batch_ssim(const float4* pred, const float4* gt, int N) {
    const float C1 = 0.0001f;  // (0.01 * L)^2,  L=1
    const float C2 = 0.0009f;  // (0.03 * L)^2,  L=1
    double sp[3]={}, sg[3]={}, sp2[3]={}, sg2[3]={}, spg[3]={};
    for (int i = 0; i < N; ++i) {
        float p[3] = {pred[i].x, pred[i].y, pred[i].z};
        float g[3] = {  gt[i].x,   gt[i].y,   gt[i].z};
        for (int c = 0; c < 3; ++c) {
            sp[c]  += p[c]; sg[c]  += g[c];
            sp2[c] += p[c]*p[c]; sg2[c] += g[c]*g[c]; spg[c] += p[c]*g[c];
        }
    }
    float ssim = 0.f;
    for (int c = 0; c < 3; ++c) {
        double mu_p = sp[c]/N, mu_g = sg[c]/N;
        double var_p = sp2[c]/N - mu_p*mu_p;
        double var_g = sg2[c]/N - mu_g*mu_g;
        double cov   = spg[c]/N - mu_p*mu_g;
        ssim += (float)((2*mu_p*mu_g + C1)*(2*cov + C2) /
                        ((mu_p*mu_p + mu_g*mu_g + C1)*(var_p + var_g + C2)));
    }
    return ssim / 3.f;
}

// Run 110: Plateau-Driven State Machine.
// Phase 1 (geometry): single cosine over MAX_STEPS with 1000-step warmup.
// Phase 2 (color polish): cosine restarts from 0 at the plateau trigger step,
// spanning remaining steps. apply_warmup=false so LR jumps instantly to peak.
float get_learning_rate(int schedule_step, float base_lr, int cycle_length, bool apply_warmup) {
    const int warmup_steps = 1000;
    if (apply_warmup && schedule_step < warmup_steps) {
        return base_lr * (float)schedule_step / warmup_steps;
    }
    int cycle_step = schedule_step % cycle_length;
    float lr_factor = 0.5f * (1.0f + cosf(3.14159265f * (float)cycle_step / (float)cycle_length));
    return base_lr * lr_factor;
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













CheckpointMeta load_checkpoint_meta(int step) {
    CheckpointMeta meta;
    meta.step = step;
    char fname[256];
    snprintf(fname, sizeof(fname), "checkpoint_step%05d.meta", step);
    FILE* f = fopen(fname, "r");
    if (!f) {
        printf("[Resume] No meta file found at %s, using defaults.\n", fname);
        return meta;
    }
    int polishing_int = 0;
    fscanf(f, "step=%d\nema_loss=%f\nis_polishing=%d\npolishing_start=%d\n",
           &meta.step, &meta.ema_loss, &polishing_int, &meta.polishing_start_step);
    meta.is_polishing_phase = (polishing_int != 0);
    fclose(f);
    printf("[Resume] Meta: step=%d ema=%.4f polishing=%d polishing_start=%d\n",
           meta.step, meta.ema_loss, meta.is_polishing_phase, meta.polishing_start_step);
    return meta;
}

bool load_checkpoint_weights(int step, MLP* mlp, HashTable* hash_table) {
    char fname[256];
    snprintf(fname, sizeof(fname), "checkpoint_step%05d_mlp.bin", step);
    FILE* f = fopen(fname, "rb");
    if (!f) { printf("[Eval] Cannot open %s\n", fname); return false; }
    size_t n = mlp->fp16_params_count();
    std::vector<__half> h(n);
    fread(h.data(), sizeof(__half), n, f); fclose(f);
    cudaMemcpy(mlp->fp16_params_ptr(), h.data(), n * sizeof(__half), cudaMemcpyHostToDevice);
    printf("[Eval] Loaded MLP from %s (%zu params)\n", fname, n);

    snprintf(fname, sizeof(fname), "checkpoint_step%05d_hash.bin", step);
    f = fopen(fname, "rb");
    if (!f) { printf("[Eval] Cannot open %s\n", fname); return false; }
    size_t nh = hash_table->all_entries.size();
    std::vector<__half2> h2(nh);
    fread(h2.data(), sizeof(__half2), nh, f); fclose(f);
    cudaMemcpy(hash_table->all_entries.get(), h2.data(), nh * sizeof(__half2), cudaMemcpyHostToDevice);
    printf("[Eval] Loaded Hash from %s (%zu entries)\n", fname, nh);
    return true;
}

int main(int argc, char** argv) {
    signal(SIGINT, signal_handler);

    // Parse --eval STEP and --resume STEP flags
    int eval_checkpoint_step = -1;
    int resume_checkpoint_step = -1;
    for (int i = 1; i < argc - 1; ++i) {
        if (std::string(argv[i]) == "--eval")   eval_checkpoint_step   = atoi(argv[i+1]);
        if (std::string(argv[i]) == "--resume") resume_checkpoint_step = atoi(argv[i+1]);
    }

    // ==============================================================================
    // 1. PERSISTENT VARIABLES (Survivors)
    //    These stay in memory for the entire program duration (Training + Rendering).
    // ==============================================================================

    // --- Hyperparameters ---
    // FGPU_BATCH_SIZE: Number of rays per GPU per step
    // - 1<<13 (8192): Use for profiling with Nsight Compute (saves ~600MB)
    // - 1<<14 (16384): Normal training, good GPU utilization
    // Hash collisions fixed by larger T, gradient explosion fixed by AGC
    const int BATCH_SIZE = 1 << 18, FGPU_BATCH_SIZE = 1 << 12;
    const int MAX_STEPS          = 100000; // safety cap — training stops via convergence detector
    const int PHASE1_CYCLE_STEPS = 30000;  // Phase 1 LR cosine period (same as Run 117)
    const int T_POLISH_COOLDOWN  = 10000;  // Run 123: single cosine cooldown, no restarts

    const int N_COARSE_SAMPLES = 128, N_FINE_SAMPLES = 128;
    
    const int OCCUPANCY_GRID_ACTIVATION_STEPS = 500, OCCUPANCY_GRID_RES = 128;
    
    // Standard Instant-NGP learning rates. Hash gradient noise from our small
    // batch (8k vs 262k) is handled by gradient accumulation (HASH_ACCUM_STEPS),
    // not by lowering LR.
    const float LR_MLP = 1e-4f, LR_HASH = 1e-3f, BETA1 = 0.9f, BETA2 = 0.95f, EPSILON = 1e-8f;
    // Phase 1: single cosine over full MAX_STEPS (no fixed restart).
    // Phase 2: cosine over remaining steps from plateau trigger, computed at trigger time.
    const float L2_REG_WEIGHT = 1e-5f;  // Run 119: 10× increase — penalizes extreme feature magnitudes MLP exploits for isolated density blobs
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
    DatasetLoader dataset_loader("./lego");  // Run 93: asymmetric gradient routing, bulldozer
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

    // Mip-NeRF cone sampling: pixel_spread = 1/focal_length (world cone radius per unit t).
    // Kernel uses c_cone_pixel_spread / aabb_mean to convert to unit-cube space.
    {
        float fx = dataset_loader.camera_params[0].K.get(0, 0);
        set_cone_pixel_spread((1.0f / fx) * 4.0f);  // Run 122: 4× wider footprint to smear hash collision noise
    }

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
            0.95f, 0.01f   // Run 124: revert to aggressive decay — density-weighted cone now guards against air bleed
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

    // Run 118: Three-Phase State Machine + Adaptive Convergence
    // Phase 1 (0–plateau):    dist=0,    build geometry (cosine over PHASE1_CYCLE_STEPS)
    // Phase 2 (dist_on–plat): dist=5e-4, carve sponge (activates at DIST_ACTIVATE_STEP)
    // Phase 3 (plateau–conv): dist=0,    polish color; Run 123: single cosine cooldown (T_POLISH_COOLDOWN steps, no restarts)
    // Convergence: Phase 3 plateau fires fully_converged → loop exits organically.
    bool   is_polishing_phase     = false;
    bool   fully_converged        = false;
    int    polishing_start_step   = -1;
    float  ema_at_plateau_reset   = 1e9f;
    int    plateau_counter        = 0;
    float  ema_at_phase3_reset    = 1e9f;  // Phase 3 convergence tracker
    int    phase3_plateau_counter = 0;
    const int   DIST_ACTIVATE_STEP  = 10000;
    const int   PLATEAU_START_STEP  = DIST_ACTIVATE_STEP + 5000; // adaptive: 5k carve steps before plateau check
    const int   PLATEAU_PATIENCE    = 2000;
    const float PLATEAU_MIN_DELTA   = 0.001f;
    const float DIST_CARVE_WEIGHT   = 5e-4f;
    const int   PHASE3_PATIENCE     = 10000;  // Run 119: extended to ride full second cosine burst (Run 118 fired at 26170, 970 steps into burst)
    const float PHASE3_MIN_DELTA    = 3e-4f;

    // ReduceLROnPlateau state: automatically reduces LR when EMA loss stops improving.
    // This is scene-agnostic — works for any dataset/complexity, unlike hardcoded step drops.
    // When EMA hasn't improved by min_delta over patience steps, LR is reduced by factor.
    // Run 74: no plateau drops — pure exponential decay.

    // ==============================================================================
    // [EVAL MODE] Per-camera MSE diagnostic: ./nerf_app --eval STEP
    // ==============================================================================
    if (eval_checkpoint_step >= 0) {
        printf("\n=== PER-CAMERA EVAL MODE (checkpoint step %d) ===\n", eval_checkpoint_step);
        if (!load_checkpoint_weights(eval_checkpoint_step, d_mlps[0], host_hash_tables[0])) return -1;
        cudaDeviceSynchronize();

        const int EVAL_BATCH  = 1 << 13;   // 8192 rays per batch
        const int EVAL_REPS   = 8;          // batches per camera → ~65k rays per cam (~10% of image)
        const float3 bg_white = make_float3(1.f, 1.f, 1.f);
        const int n_cams      = (int)dataset_loader.camera_params.size();

        // Allocate eval buffers on GPU 0
        CudaManagedBuffer<float4> e_origins, e_dirs, e_gt, e_pred;
        CudaManagedBuffer<float>  e_near, e_far, e_loss;
        e_origins.resize(EVAL_BATCH); e_dirs.resize(EVAL_BATCH);
        e_gt.resize(EVAL_BATCH);      e_pred.resize(EVAL_BATCH);
        e_near.resize(EVAL_BATCH);    e_far.resize(EVAL_BATCH);
        e_loss.resize(EVAL_BATCH);

        TrainingRayBatch eval_batch = {
            EVAL_BATCH, &e_origins, &e_dirs, &e_gt, &e_near, &e_far
        };

        RendererWorkspace* eval_ws = new RendererWorkspace();
        eval_ws->allocate(EVAL_BATCH, N_COARSE_SAMPLES, N_FINE_SAMPLES, compute_streams[0]);

        // Dummy gradient buffer (not used in eval, but render_forward needs it via workspace)
        CudaManagedBuffer<float3> e_grad;
        e_grad.resize(EVAL_BATCH);

        std::vector<float>  cam_mse(n_cams, 0.f);
        std::vector<int>    cam_idx_order(n_cams);
        std::iota(cam_idx_order.begin(), cam_idx_order.end(), 0);

        const int threads_eval = 256;
        const int blocks_eval  = (EVAL_BATCH + threads_eval - 1) / threads_eval;

        for (int ci = 0; ci < n_cams; ++ci) {
            double mse_accum = 0.0;
            for (int rep = 0; rep < EVAL_REPS; ++rep) {
                // Sample rays from this specific camera
                dataset_loader.get_batch_from_camera(ci, eval_batch, 0, compute_streams[0]);
                calculate_ray_bounds(cublas_handles[0], EVAL_BATCH,
                    e_origins.get(), e_dirs.get(),
                    scene_aabb_min, scene_aabb_max,
                    dataset_loader.outer_bound_radius,
                    e_near.get(), e_far.get(), compute_streams[0]);
                sanitize_bounds_kernel<<<blocks_eval, threads_eval, 0, compute_streams[0]>>>(
                    EVAL_BATCH, e_near.get(), e_far.get(), MIN_NEAR, MAX_FAR);

                renderers[0]->render_forward(
                    cublas_handles[0], compute_streams[0],
                    d_table_accs[0], d_mlps[0],
                    nullptr,  // no occ grid for eval
                    EVAL_BATCH,
                    e_origins.get(), e_dirs.get(),
                    e_near.get(), e_far.get(),
                    N_COARSE_SAMPLES, N_FINE_SAMPLES,
                    *eval_ws,
                    e_pred.get(), e_gt.get(),
                    bg_white
                );

                calculate_loss_kernel_mse<<<blocks_eval, threads_eval, 0, compute_streams[0]>>>(
                    e_pred.get(), e_gt.get(), eval_ws->d_ray_info,
                    EVAL_BATCH, e_grad.get(), e_loss.get(),
                    bg_white, 1.0f / EVAL_BATCH
                );

                cudaStreamSynchronize(compute_streams[0]);
                float* h_loss = new float[EVAL_BATCH];
                cudaMemcpy(h_loss, e_loss.get(), EVAL_BATCH * sizeof(float), cudaMemcpyDeviceToHost);
                double sum = 0.0;
                for (int r = 0; r < EVAL_BATCH; ++r) sum += h_loss[r];
                mse_accum += sum / EVAL_BATCH;
                delete[] h_loss;
            }
            cam_mse[ci] = (float)(mse_accum / EVAL_REPS);
            if (ci % 10 == 0) printf("  eval cam %d/%d...\n", ci, n_cams);
        }

        // Sort cameras by MSE (worst first)
        std::sort(cam_idx_order.begin(), cam_idx_order.end(),
            [&](int a, int b){ return cam_mse[a] > cam_mse[b]; });

        printf("\n=== PER-CAMERA MSE (sorted worst→best) ===\n");
        for (int ci = 0; ci < n_cams; ++ci) {
            int idx = cam_idx_order[ci];
            printf("  [%3d] cam r_%d: MSE=%.6f  PSNR=%.2f dB\n",
                ci, idx, cam_mse[idx],
                cam_mse[idx] > 0 ? -10.f * log10f(cam_mse[idx]) : 999.f);
        }

        float total_avg = 0.f;
        for (float v : cam_mse) total_avg += v;
        total_avg /= n_cams;
        printf("\nMean MSE=%.6f  PSNR=%.2f dB\n", total_avg,
               total_avg > 0 ? -10.f * log10f(total_avg) : 999.f);
        printf("Worst cam r_%d: MSE=%.6f  Best cam r_%d: MSE=%.6f\n",
               cam_idx_order[0], cam_mse[cam_idx_order[0]],
               cam_idx_order[n_cams-1], cam_mse[cam_idx_order[n_cams-1]]);

        delete eval_ws;
        return 0;
    }
    // ==============================================================================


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
        // Pointers to heap memory that must be explicitly deleted BEFORE '}'
        std::vector<RendererWorkspace*> workspaces[2];
        std::vector<GradClippingWorkspace> grad_clip_workspaces(n_gpus);

        CudaPinnedBuffer<float> h_pinned_per_ray_mse_loss;
        CudaPinnedBuffer<float4> h_pinned_predicted_pixels;
        CudaPinnedBuffer<float4> h_pinned_gt_colors;
        h_pinned_per_ray_mse_loss.resize(SUB_BATCH_SIZE);
        h_pinned_predicted_pixels.resize(SUB_BATCH_SIZE);
        h_pinned_gt_colors.resize(SUB_BATCH_SIZE);

        // --- Allocation ---
        printf("Allocating buffers on GPUs...\n");
        for (int i = 0; i < n_gpus; ++i) {
            CHECK_CUDA_THROW(cudaSetDevice(i));
            
            allocate_grad_clipping_workspace(d_mlps[i], host_hash_tables[i], grad_clip_workspaces[i], compute_streams[i]);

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
    // --resume STEP: warm-restart from a saved checkpoint.
    // Loads weights, restores phase/EMA state. Adam optimizer states reset
    // to zero (minor sub-optimality for ~100 steps, then recovers).
    int step = 1;
    if (resume_checkpoint_step > 0) {
        printf("\n=== RESUME MODE (checkpoint step %d) ===\n", resume_checkpoint_step);
        if (!load_checkpoint_weights(resume_checkpoint_step, d_mlps[0], host_hash_tables[0])) return -1;
        CheckpointMeta meta = load_checkpoint_meta(resume_checkpoint_step);
        step                 = meta.step + 1;
        ema_loss             = meta.ema_loss;
        is_polishing_phase   = meta.is_polishing_phase;
        polishing_start_step = meta.polishing_start_step;
        printf("[Resume] Continuing from step %d, EMA=%.4f, polishing=%d\n",
               step, ema_loss, is_polishing_phase);
    }

    printf("\n--- Starting Asynchronous Training Loop ---\n");
    while (!stop_requested && !fully_converged && step <= MAX_STEPS) {

        if (stop_requested) {
            printf("Exiting training loop early at step %d to render.\n", step);
            break;
        }

        // Run 123: Phase 3 is a single cosine cooldown — cap sched_step so LR never restarts.
        // Beyond T_POLISH_COOLDOWN the cosine is pinned at its minimum (near zero).
        int   raw_phase3_step = is_polishing_phase ? (step - polishing_start_step) : step;
        int   lr_sched_step   = is_polishing_phase
                                    ? min(raw_phase3_step, T_POLISH_COOLDOWN - 1)
                                    : step;
        int   lr_cycle_length = is_polishing_phase ? T_POLISH_COOLDOWN : PHASE1_CYCLE_STEPS;
        float n_lr_mlp  = get_learning_rate(lr_sched_step, LR_MLP,  lr_cycle_length, !is_polishing_phase);
        float n_lr_hash = get_learning_rate(lr_sched_step, LR_HASH, lr_cycle_length, !is_polishing_phase);
        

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
            
            // Run 80: proposal_net = nullptr (defaults) — pure Hash→Density→Color.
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
            
    
            // Phase 2 carving: distortion active only between DIST_ACTIVATE_STEP and
            // the plateau trigger. Phase 3 (is_polishing_phase) sets it back to zero.
            float dist_weight = (!is_polishing_phase && step >= DIST_ACTIVATE_STEP)
                                    ? DIST_CARVE_WEIGHT : 0.0f;

            renderers[i]->render_backward(
                cublas_handles[i],
                compute_streams[i],
                d_table_accs[i],
                d_mlps[i],
                SUB_BATCH_SIZE,
                dL_d_predicted_rgb_vec[prev_buff_idx][i].get(),
                d_batch_gt_colors_vec[prev_buff_idx][i].get(),
                rgb_grad_scale,
                workspace,
                n_total_samples,
                d_batch_ray_origins_vec[prev_buff_idx][i].get(),
                d_batch_ray_directions_vec[prev_buff_idx][i].get(),
                host_grids[i],           // GBAA
                dist_weight              // Run 116: three-phase state machine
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

        // Checkpointing disabled — not used for resume or eval in current workflow.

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

                // Save best checkpoint whenever EMA beats the all-time low.
                // Render is produced from this checkpoint, not from the final converged state.
                // Plateau-Driven Phase Transition (Run 110)
                // Check after step PLATEAU_START_STEP (geometry must be committed first).
                // If EMA hasn't improved by PLATEAU_MIN_DELTA over PLATEAU_PATIENCE steps,
                // switch to Phase 2: warm-restart cosine LR (Run 113: no distortion).
                if (!is_polishing_phase && ema_loss > 0.f && step >= PLATEAU_START_STEP) {
                    if (ema_at_plateau_reset - ema_loss > PLATEAU_MIN_DELTA) {
                        ema_at_plateau_reset = ema_loss;
                        plateau_counter = 0;
                    } else {
                        plateau_counter += 10;
                        if (plateau_counter >= PLATEAU_PATIENCE) {
                            is_polishing_phase     = true;
                            polishing_start_step   = step;
                            ema_at_phase3_reset    = ema_loss;  // seed Phase 3 tracker at trigger point
                            phase3_plateau_counter = 0;
                            printf("[POLISH] Phase 3 triggered at step %d: EMA=%.4f occ=%.1f%% | DIST=OFF LR=RESTART\n",
                                   step, ema_loss,
                                   (float)*host_grids[0]->n_occupied_cells.get() / host_grids[0]->n_voxels * 100.f);
                        }
                    }
                }

                // Phase 3 convergence: stop when EMA flatlines for PHASE3_PATIENCE steps.
                // Run 123: single cosine cooldown (T_POLISH_COOLDOWN steps, no restarts), resetting EMA descent;
                // a genuine flatline means the Color MLP is done polishing.
                if (is_polishing_phase && ema_loss > 0.f) {
                    if (ema_at_phase3_reset - ema_loss > PHASE3_MIN_DELTA) {
                        ema_at_phase3_reset    = ema_loss;
                        phase3_plateau_counter = 0;
                    } else {
                        phase3_plateau_counter += 10;
                        if (phase3_plateau_counter >= PHASE3_PATIENCE) {
                            fully_converged = true;
                            printf("[CONVERGED] Training complete at step %d: EMA=%.4f occ=%.1f%% | Phase 3 flatlined\n",
                                   step, ema_loss,
                                   (float)*host_grids[0]->n_occupied_cells.get() / host_grids[0]->n_voxels * 100.f);
                        }
                    }
                }

                int logged_step = step - 10;

                printf("Step %d, Loss: %f (EMA: %.4f), LR(hash, mlp): (%.2e, %.2e)\n",
               logged_step, total_loss, ema_loss, n_lr_hash, n_lr_mlp);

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
                    float batch_ssim = compute_batch_ssim(
                        h_pinned_predicted_pixels.get(),
                        h_pinned_gt_colors.get(),
                        SUB_BATCH_SIZE);
                    printf(" | occ=%.1f%% | EMA=%.4f | SSIM=%.4f\n",
                        occ_frac >= 0 ? occ_frac * 100.f : -1.f, ema_loss, batch_ssim);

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

                    // --- Distortion loss logging (Run 116) ---
                    // Recompute using same state-machine formula as the backward call.
                    float cur_dist_weight = (!is_polishing_phase && (step - 10) >= DIST_ACTIVATE_STEP)
                                               ? DIST_CARVE_WEIGHT : 0.0f;
                    if (cur_dist_weight > 0.0f) {
                        RendererWorkspace& diag_ws = *workspaces[prev_buff_idx][0];
                        float h_dist_loss = 0.f;
                        cudaMemcpy(&h_dist_loss, diag_ws.d_distortion_loss,
                            sizeof(float), cudaMemcpyDeviceToHost);
                        h_dist_loss /= (float)SUB_BATCH_SIZE;
                        printf("  [DIST] loss=%.4e  weight=%.2e\n", h_dist_loss, cur_dist_weight);
                    }

                }
            } else {
                // At step 10, we don't have any previous loss data yet
                printf("Step %d, Loss: N/A (warming up async pipeline), LR(hash, mlp): (%.2e, %.2e)\n",
                       step, n_lr_hash, n_lr_mlp);
            }
            
        
            // --- Launch the data transfer for the CURRENT step's logging ---
            
            const int logging_buffer_idx = prev_buff_idx;
            
            cudaStreamWaitEvent(copy_streams[0], compute_done_events[0], 0);

            cudaMemcpyAsync(h_pinned_per_ray_mse_loss.get(),
                            d_per_ray_mse_loss_vec[logging_buffer_idx][0].get(),
                            SUB_BATCH_SIZE * sizeof(float),
                            cudaMemcpyDeviceToHost,
                            copy_streams[0]);

            cudaMemcpyAsync(h_pinned_predicted_pixels.get(),
                            d_predicted_pixels_vec[logging_buffer_idx][0].get(),
                            SUB_BATCH_SIZE * sizeof(float4),
                            cudaMemcpyDeviceToHost,
                            copy_streams[0]);

            cudaMemcpyAsync(h_pinned_gt_colors.get(),
                            d_batch_gt_colors_vec[logging_buffer_idx][0].get(),
                            SUB_BATCH_SIZE * sizeof(float4),
                            cudaMemcpyDeviceToHost,
                            copy_streams[0]);

            // Record an event on the copy stream to signal when this transfer is complete.
            cudaEventRecord(log_data_copied_event, copy_streams[0]);
        }

        step++;
    }  // while (!stop_requested && !fully_converged && step <= MAX_STEPS)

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
        // d_mlps allocated with cudaMallocManaged — must use explicit destructor + cudaFree
        d_mlps[i]->~MLP();
        cudaFree(d_mlps[i]);
        delete host_hash_tables[i];
        // host_grids allocated with cudaMallocManaged — same fix
        host_grids[i]->~OccupancyGrid();
        cudaFree(host_grids[i]);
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

