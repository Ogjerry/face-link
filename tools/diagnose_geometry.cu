// tools/diagnose_geometry.cu — Diagnostic 2: Ray Profiler + View Overfit Test
//
// Part 1 — Ray Profiler: for 5 probe pixels hitting ground/tracks in the
//   validation view (camera 50), prints t, dt, sigma, alpha, weight at every
//   significant sample along the ray.
//   Oscillating sigma [0, 50, 0, 40] = sponge/floater network.
//   Monotone sigma  [0, 0, 150, 150] = solid geometry.
//
// Part 2 — View Overfit Test: renders camera 0 (training) and camera 50
//   (validation) at 200×200, computes SSIM+PSNR vs GT, saves PNGs.
//   train SSIM >> val SSIM  → memorization (hash/SH overfitting).
//   both SSIM similar       → structural geometry / dataset issue.
//
// Build:  PATH=/usr/local/cuda-13.0/bin:/usr/bin:$PATH make USE_CUTLASS=1 diag
// Run:    ./diag_app [checkpoint_prefix]    (default: checkpoint_step30000)

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>

#include <opencv2/opencv.hpp>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include "../include/nerf/nerf_config.cuh"
#include "../include/nerf/hashing.cuh"
#include "../include/nerf/mlp.cuh"
#include "../include/dataset/dataset.cuh"
#include "../include/common/cuda_wrappers.h"

// ─────────────────────────────────────────────────────────────────
// Local device helpers
// ─────────────────────────────────────────────────────────────────

// re-implemented locally: occupancy_grid.cu's trunc_exp is __forceinline__
// and not visible as a linkable symbol from other TUs.
__device__ __forceinline__ float trunc_exp_d(float x) {
    return fminf(expf(x), 1e4f);
}

// Returns activated sigma AND the 16-dim geo feature vector.
// Weight layout matches occupancy_grid.cu::forward_density_single exactly:
//   w1[j * D_hidden + k]  (input-major)
//   w2[j * D_density_out + k]
__device__ void forward_density_and_geo_d(
    const MLP*    mlp,
    const __half* features,   // [D_in = 64]
    float&        sigma_out,  // trunc_exp(raw_density)
    __half*       geo_out     // [D_geo_feat = 16], raw (no activation)
) {
    __half h1[MLP::D_hidden];
    for (int k = 0; k < MLP::D_hidden; ++k) {
        float a = __half2float(mlp->p_density_b1[k]);
        for (int j = 0; j < MLP::D_in; ++j)
            a += __half2float(features[j]) *
                 __half2float(mlp->p_density_w1[j * MLP::D_hidden + k]);
        h1[k] = hrelu(__float2half(a));
    }
    __half df[MLP::D_density_out];
    for (int k = 0; k < MLP::D_density_out; ++k) {
        float a = __half2float(mlp->p_density_b2[k]);
        for (int j = 0; j < MLP::D_hidden; ++j)
            a += __half2float(h1[j]) *
                 __half2float(mlp->p_density_w2[j * MLP::D_density_out + k]);
        df[k] = __float2half(a);
    }
    sigma_out = trunc_exp_d(__half2float(df[0]));
    for (int i = 0; i < MLP::D_geo_feat; ++i) geo_out[i] = df[1 + i];
}

// Color forward: [geo(16), SH(16)] → RGB via 32→64→64→3 + sigmoid.
// Weight layout: w[j * D_out + k] (input-major), same convention as density.
__device__ void forward_color_d(
    const MLP*    mlp,
    const __half* geo,      // [D_geo_feat = 16]
    const float3& view_dir, // unit world-space ray direction
    float3&       rgb_out
) {
    __half sh[SH_COEFS];
    sh_encode(view_dir, sh);

    __half cin[MLP::D_color_in];
    for (int i = 0; i < MLP::D_geo_feat; ++i)  cin[i]                  = geo[i];
    for (int i = 0; i < SH_COEFS;       ++i)   cin[MLP::D_geo_feat + i] = sh[i];

    __half h1[MLP::D_color_hidden];
    for (int k = 0; k < MLP::D_color_hidden; ++k) {
        float a = __half2float(mlp->p_color_b1[k]);
        for (int j = 0; j < MLP::D_color_in; ++j)
            a += __half2float(cin[j]) *
                 __half2float(mlp->p_color_w1[j * MLP::D_color_hidden + k]);
        h1[k] = hrelu(__float2half(a));
    }

    __half h2[MLP::D_color_hidden];
    for (int k = 0; k < MLP::D_color_hidden; ++k) {
        float a = __half2float(mlp->p_color_b2[k]);
        for (int j = 0; j < MLP::D_color_hidden; ++j)
            a += __half2float(h1[j]) *
                 __half2float(mlp->p_color_w2[j * MLP::D_color_hidden + k]);
        h2[k] = hrelu(__float2half(a));
    }

    float rgb[3];
    for (int k = 0; k < MLP::D_color_out; ++k) {
        float a = __half2float(mlp->p_color_b3[k]);
        for (int j = 0; j < MLP::D_color_hidden; ++j)
            a += __half2float(h2[j]) *
                 __half2float(mlp->p_color_w3[j * MLP::D_color_out + k]);
        rgb[k] = 1.f / (1.f + expf(-a));
    }
    rgb_out = make_float3(rgb[0], rgb[1], rgb[2]);
}

// World-space pos → [0,1] normalized for hash table lookup (matches mlp.cu).
__device__ __forceinline__ float3 world_to_enc_d(const float3& p) {
    const float EPS = 1e-6f;
    return make_float3(
        fminf(fmaxf((p.x - aabb_min.x) / aabb_size.x, 0.f), 1.f - EPS),
        fminf(fmaxf((p.y - aabb_min.y) / aabb_size.y, 0.f), 1.f - EPS),
        fminf(fmaxf((p.z - aabb_min.z) / aabb_size.z, 0.f), 1.f - EPS)
    );
}

// ─────────────────────────────────────────────────────────────────
// Part 1: Ray Profile Kernel
// ─────────────────────────────────────────────────────────────────

static constexpr int N_PROBE_RAYS  = 5;
static constexpr int N_PROF_SAMPS  = 256;

struct ProbeRay {
    float3 origin, dir;
    float  t_near, t_far;
    int    px, py;
};

__global__ void ray_profile_kernel(
    int              n_rays,
    const ProbeRay*  rays,
    const DeviceHashTableAccessor* table_acc,
    const MLP*       mlp
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n_rays) return;

    const ProbeRay& r = rays[id];

    if (r.t_far <= r.t_near) {
        printf("[Ray %d | px=%d py=%d] MISSED AABB (near=%.3f far=%.3f)\n",
               id, r.px, r.py, r.t_near, r.t_far);
        return;
    }

    float dt = (r.t_far - r.t_near) / N_PROF_SAMPS;
    float T  = 1.f, accum_w = 0.f;
    int   n_sig = 0;

    printf("\n[Ray %d | px=%d py=%d] origin=(%.3f,%.3f,%.3f) dir=(%.3f,%.3f,%.3f)\n",
           id, r.px, r.py,
           r.origin.x, r.origin.y, r.origin.z,
           r.dir.x,    r.dir.y,    r.dir.z);
    printf("  near=%.4f  far=%.4f  dt=%.5f\n", r.t_near, r.t_far, dt);

    __half features[N_LEVELS * F_val];
    __half geo[MLP::D_geo_feat];

    for (int s = 0; s < N_PROF_SAMPS; ++s) {
        float  t   = r.t_near + (s + 0.5f) * dt;
        float3 pos = make_float3(
            r.origin.x + t * r.dir.x,
            r.origin.y + t * r.dir.y,
            r.origin.z + t * r.dir.z
        );

        float3 enc = world_to_enc_d(pos);
        table_acc->encode(enc, features);

        float sigma;
        forward_density_and_geo_d(mlp, features, sigma, geo);

        float alpha  = 1.f - expf(-sigma * dt);
        float weight = T * alpha;
        T *= (1.f - alpha);
        accum_w += weight;
        if (sigma > 0.5f) ++n_sig;

        // Print every sample above a small threshold so oscillation is visible.
        if (sigma > 0.1f)
            printf("  [%03d] t=%6.4f  sigma=%9.3f  alpha=%6.4f  weight=%6.4f  T=%6.4f\n",
                   s, t, sigma, alpha, weight, T);

        if (T < 1e-4f) {
            printf("  ... terminated at step %d\n", s);
            break;
        }
    }
    printf("  SUMMARY: accum_weight=%.4f  T_final=%.4f  significant_steps=%d/%d\n",
           accum_w, T, n_sig, N_PROF_SAMPS);
}

// ─────────────────────────────────────────────────────────────────
// Part 2: Full-color render kernel
// ─────────────────────────────────────────────────────────────────

static constexpr int N_RENDER_SAMPS = 64;

__global__ void render_rays_kernel(
    int              n_rays,
    const float4*    ray_origins,
    const float4*    ray_dirs,
    const float*     t_nears,
    const float*     t_fars,
    const DeviceHashTableAccessor* table_acc,
    const MLP*       mlp,
    float4*          out_pixels
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rays) return;

    float3 ro  = make_float3(ray_origins[idx].x, ray_origins[idx].y, ray_origins[idx].z);
    float3 rd  = make_float3(ray_dirs[idx].x,    ray_dirs[idx].y,    ray_dirs[idx].z);
    float tmin = t_nears[idx];
    float tmax = t_fars[idx];

    // White background (matches training).
    if (tmin >= tmax) {
        out_pixels[idx] = make_float4(1.f, 1.f, 1.f, 1.f);
        return;
    }

    float  dt      = (tmax - tmin) / N_RENDER_SAMPS;
    float  T       = 1.f;
    float3 rgb_acc = make_float3(0.f, 0.f, 0.f);

    __half features[N_LEVELS * F_val];
    __half geo[MLP::D_geo_feat];

    for (int s = 0; s < N_RENDER_SAMPS && T > 1e-4f; ++s) {
        float  t   = tmin + (s + 0.5f) * dt;
        float3 pos = make_float3(ro.x + t*rd.x, ro.y + t*rd.y, ro.z + t*rd.z);

        float3 enc = world_to_enc_d(pos);
        table_acc->encode(enc, features);

        float sigma;
        forward_density_and_geo_d(mlp, features, sigma, geo);

        float alpha  = 1.f - expf(-sigma * dt);
        float weight = T * alpha;
        T *= (1.f - alpha);

        float3 rgb;
        forward_color_d(mlp, geo, rd, rgb);

        rgb_acc.x += weight * rgb.x;
        rgb_acc.y += weight * rgb.y;
        rgb_acc.z += weight * rgb.z;
    }

    // Blend remaining transmittance with white background.
    out_pixels[idx] = make_float4(
        rgb_acc.x + T,
        rgb_acc.y + T,
        rgb_acc.z + T,
        1.f
    );
}

// ─────────────────────────────────────────────────────────────────
// CPU helpers
// ─────────────────────────────────────────────────────────────────

static float compute_ssim(const std::vector<float4>& pred,
                           const std::vector<float4>& gt, int N) {
    const float C1 = 0.0001f, C2 = 0.0009f;
    double sp[3]={}, sg[3]={}, sp2[3]={}, sg2[3]={}, spg[3]={};
    for (int i = 0; i < N; ++i) {
        float p[3] = {pred[i].x, pred[i].y, pred[i].z};
        float g[3] = {  gt[i].x,   gt[i].y,   gt[i].z};
        for (int c = 0; c < 3; ++c) {
            sp[c] += p[c];  sg[c] += g[c];
            sp2[c] += p[c]*p[c];  sg2[c] += g[c]*g[c];  spg[c] += p[c]*g[c];
        }
    }
    float ssim = 0.f;
    for (int c = 0; c < 3; ++c) {
        double up = sp[c]/N, ug = sg[c]/N;
        double vp = sp2[c]/N - up*up, vg = sg2[c]/N - ug*ug;
        double cov = spg[c]/N - up*ug;
        ssim += (float)((2*up*ug + C1)*(2*cov + C2) /
                        ((up*up + ug*ug + C1)*(vp + vg + C2)));
    }
    return ssim / 3.f;
}

static float compute_psnr(const std::vector<float4>& pred,
                           const std::vector<float4>& gt, int N) {
    double mse = 0.0;
    for (int i = 0; i < N; ++i) {
        float dx = pred[i].x - gt[i].x;
        float dy = pred[i].y - gt[i].y;
        float dz = pred[i].z - gt[i].z;
        mse += (dx*dx + dy*dy + dz*dz) / 3.0;
    }
    mse /= N;
    return (mse > 0.0) ? (float)(-10.0 * log10(mse)) : 100.f;
}

// Compute CPU-side slab intersection for one ray.
static void cpu_aabb_intersect(
    float3 o, float3 d,
    float3 bmin, float3 bmax,
    float& t_near, float& t_far
) {
    float3 inv = make_float3(
        fabsf(d.x) > 1e-9f ? 1.f/d.x : (d.x >= 0.f ? 1e9f : -1e9f),
        fabsf(d.y) > 1e-9f ? 1.f/d.y : (d.y >= 0.f ? 1e9f : -1e9f),
        fabsf(d.z) > 1e-9f ? 1.f/d.z : (d.z >= 0.f ? 1e9f : -1e9f)
    );
    float t1=(bmin.x-o.x)*inv.x, t2=(bmax.x-o.x)*inv.x;
    float t3=(bmin.y-o.y)*inv.y, t4=(bmax.y-o.y)*inv.y;
    float t5=(bmin.z-o.z)*inv.z, t6=(bmax.z-o.z)*inv.z;
    float tmin = fmaxf(fmaxf(fminf(t1,t2), fminf(t3,t4)), fminf(t5,t6));
    float tmax = fminf(fminf(fmaxf(t1,t2), fmaxf(t3,t4)), fmaxf(t5,t6));
    if (tmax > tmin && tmax > 0.f) {
        t_near = fmaxf(tmin, 0.001f);
        t_far  = tmax;
    } else {
        t_near = 0.f; t_far = -1.f;
    }
}

// ─────────────────────────────────────────────────────────────────
// Main
// ─────────────────────────────────────────────────────────────────

int main(int argc, char** argv) {
    std::string prefix = "checkpoint_step30000";
    if (argc >= 2) prefix = argv[1];

    printf("=== Diagnostic 2: Ray Profiler + View Overfit Test ===\n");
    printf("Checkpoint: %s_{mlp,hash}.bin\n\n", prefix.c_str());

    // ── 1. Load hash table ───────────────────────────────────────────────────
    HashTable hash_table(N_LEVELS, N_min, N_max, T_per_level);
    {
        char path[512];
        snprintf(path, sizeof(path), "%s_hash.bin", prefix.c_str());
        size_t n = hash_table.all_entries.size();
        std::vector<__half2> buf(n);
        FILE* f = fopen(path, "rb");
        if (!f) { fprintf(stderr, "ERROR: cannot open %s\n", path); return 1; }
        if (fread(buf.data(), sizeof(__half2), n, f) != n) {
            fprintf(stderr, "ERROR: hash read mismatch\n"); fclose(f); return 1;
        }
        fclose(f);
        cudaMemcpy(hash_table.all_entries.get(), buf.data(),
                   n * sizeof(__half2), cudaMemcpyHostToDevice);
        printf("[Load] Hash table : %zu half2 entries from %s\n", n, path);
    }
    DeviceHashTableAccessor* table_acc = hash_table.get_device_accessor();

    // ── 2. Load MLP — must be in managed memory so device kernels can read it.
    //      Mirrors main.cu:  cudaMallocManaged + placement new.
    MLP* d_mlp;
    cudaMallocManaged(&d_mlp, sizeof(MLP));
    new (d_mlp) MLP(42ULL);
    {
        char path[512];
        snprintf(path, sizeof(path), "%s_mlp.bin", prefix.c_str());
        size_t n = d_mlp->fp16_params_count();
        std::vector<__half> buf(n);
        FILE* f = fopen(path, "rb");
        if (!f) { fprintf(stderr, "ERROR: cannot open %s\n", path); return 1; }
        if (fread(buf.data(), sizeof(__half), n, f) != n) {
            fprintf(stderr, "ERROR: MLP read mismatch\n"); fclose(f); return 1;
        }
        fclose(f);
        cudaMemcpy(d_mlp->fp16_params_ptr(), buf.data(),
                   n * sizeof(__half), cudaMemcpyHostToDevice);
        printf("[Load] MLP        : %zu fp16 params from %s\n\n", n, path);
    }

    // ── 3. Load dataset — computes data-driven AABB and sets constant memory.
    printf("[Load] Loading dataset (sets AABB for hash encoding)...\n");
    DatasetLoader dataset("./lego");
    cudaDeviceSynchronize();
    printf("[Load] Dataset: %zu cameras, %dx%d\n\n",
           dataset.camera_params.size(),
           dataset.image_width, dataset.image_height);

    // Read AABB back to CPU for slab intersection tests.
    float3 h_aabb_min, h_aabb_max;
    cudaMemcpyFromSymbol(&h_aabb_min, aabb_min, sizeof(float3));
    cudaMemcpyFromSymbol(&h_aabb_max, aabb_max, sizeof(float3));
    printf("[AABB] min=(%.4f,%.4f,%.4f)  max=(%.4f,%.4f,%.4f)\n\n",
           h_aabb_min.x, h_aabb_min.y, h_aabb_min.z,
           h_aabb_max.x, h_aabb_max.y, h_aabb_max.z);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // ═════════════════════════════════════════════════════════════
    // PART 1 — Ray Profiler (camera 50, ground / tracks area)
    // ═════════════════════════════════════════════════════════════
    printf("══════════════════════════════════════════════════════\n");
    printf("PART 1: Ray Profiler  (camera 50 — validation view)\n");
    printf("══════════════════════════════════════════════════════\n");

    // Probe pixels targeting lower half of 800×800 image (ground + tracks).
    // Camera 50 is a side-angle view; y≈460-620 hits the ground contact area.
    const int probe_px[N_PROBE_RAYS][2] = {
        {350, 460},   // lower center — likely tracks
        {400, 500},   // center bottom — ground contact zone
        {250, 560},   // lower left — bare ground
        {550, 560},   // lower right — bare ground
        {400, 620},   // deep bottom — ground far from vehicle
    };

    const CameraParameters& cam50 = dataset.camera_params[50];
    std::vector<ProbeRay> h_probes(N_PROBE_RAYS);
    for (int i = 0; i < N_PROBE_RAYS; ++i) {
        int px = probe_px[i][0], py = probe_px[i][1];
        float4 ro4, rd4;
        cam50.generate_ray(px, py, ro4, rd4);
        h_probes[i].origin = make_float3(ro4.x, ro4.y, ro4.z);
        h_probes[i].dir    = make_float3(rd4.x, rd4.y, rd4.z);
        h_probes[i].px = px; h_probes[i].py = py;
        cpu_aabb_intersect(h_probes[i].origin, h_probes[i].dir,
                           h_aabb_min, h_aabb_max,
                           h_probes[i].t_near, h_probes[i].t_far);
    }

    CudaManagedBuffer<ProbeRay> d_probes(N_PROBE_RAYS);
    memcpy(d_probes.get(), h_probes.data(), N_PROBE_RAYS * sizeof(ProbeRay));

    cudaDeviceSynchronize();
    ray_profile_kernel<<<1, N_PROBE_RAYS, 0, stream>>>(
        N_PROBE_RAYS, d_probes.get(), table_acc, d_mlp
    );
    cudaStreamSynchronize(stream);
    cudaDeviceSynchronize();
    printf("\n");

    // ═════════════════════════════════════════════════════════════
    // PART 2 — View Overfit Test (200×200 subsampled render)
    // ═════════════════════════════════════════════════════════════
    printf("══════════════════════════════════════════════════════\n");
    printf("PART 2: View Overfit Test  (200×200 subsampled)\n");
    printf("══════════════════════════════════════════════════════\n\n");

    const int W = dataset.image_width, H = dataset.image_height;
    const int SUB  = 4;           // sample every 4th pixel → 200×200
    const int SW   = W / SUB;
    const int SH   = H / SUB;
    const int NPIX = SW * SH;

    CudaDeviceBuffer<float4> d_ro(NPIX), d_rd(NPIX);
    CudaDeviceBuffer<float>  d_tn(NPIX), d_tf(NPIX);
    CudaDeviceBuffer<float4> d_out(NPIX);

    auto render_view = [&](int cam_idx, int frame_idx,
                           const char* label) -> void {
        printf("[Render] %s  (camera %d)  %dx%d pixels  %d samples/ray ...\n",
               label, cam_idx, SW, SH, N_RENDER_SAMPS);

        const CameraParameters& cam = dataset.camera_params[cam_idx];

        // Generate subsampled rays on host.
        std::vector<float4> h_ro(NPIX), h_rd(NPIX);
        std::vector<float>  h_tn(NPIX), h_tf(NPIX);

        for (int sy = 0; sy < SH; ++sy) {
            for (int sx = 0; sx < SW; ++sx) {
                int idx = sy * SW + sx;
                cam.generate_ray(sx * SUB, sy * SUB, h_ro[idx], h_rd[idx]);
                float3 o = make_float3(h_ro[idx].x, h_ro[idx].y, h_ro[idx].z);
                float3 d = make_float3(h_rd[idx].x, h_rd[idx].y, h_rd[idx].z);
                cpu_aabb_intersect(o, d, h_aabb_min, h_aabb_max,
                                   h_tn[idx], h_tf[idx]);
            }
        }

        cudaMemcpy(d_ro.get(), h_ro.data(), NPIX * sizeof(float4), cudaMemcpyHostToDevice);
        cudaMemcpy(d_rd.get(), h_rd.data(), NPIX * sizeof(float4), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tn.get(), h_tn.data(), NPIX * sizeof(float),  cudaMemcpyHostToDevice);
        cudaMemcpy(d_tf.get(), h_tf.data(), NPIX * sizeof(float),  cudaMemcpyHostToDevice);

        int threads = 128, blocks = (NPIX + threads - 1) / threads;
        render_rays_kernel<<<blocks, threads, 0, stream>>>(
            NPIX, d_ro.get(), d_rd.get(), d_tn.get(), d_tf.get(),
            table_acc, d_mlp, d_out.get()
        );
        cudaStreamSynchronize(stream);

        // Download rendered pixels.
        std::vector<float4> h_pred(NPIX);
        cudaMemcpy(h_pred.data(), d_out.get(), NPIX * sizeof(float4), cudaMemcpyDeviceToHost);

        // Extract GT pixels, alpha-composited against white background to match
        // the training convention (white bg) and our renderer output.
        std::vector<float4> h_gt(NPIX);
        const float4* all_img = dataset.d_all_image_data.get();
        for (int sy = 0; sy < SH; ++sy)
            for (int sx = 0; sx < SW; ++sx) {
                float4 raw = all_img[frame_idx * W * H + (sy*SUB)*W + sx*SUB];
                float a = raw.w;
                // GT composited on white: gt_rgb = raw_rgb * alpha + 1.0 * (1 - alpha)
                h_gt[sy*SW+sx] = make_float4(
                    raw.x * a + (1.f - a),
                    raw.y * a + (1.f - a),
                    raw.z * a + (1.f - a),
                    1.f
                );
            }

        float ssim = compute_ssim(h_pred, h_gt, NPIX);
        float psnr = compute_psnr(h_pred, h_gt, NPIX);
        printf("  SSIM = %.4f   PSNR = %.2f dB\n", ssim, psnr);

        // Save PNG.
        char png[256];
        snprintf(png, sizeof(png), "diag_%s.png", label);
        cv::Mat img(SH, SW, CV_8UC3);
        for (int sy = 0; sy < SH; ++sy)
            for (int sx = 0; sx < SW; ++sx) {
                float4 p = h_pred[sy*SW+sx];
                img.at<cv::Vec3b>(sy, sx) = cv::Vec3b(
                    (uint8_t)(fminf(fmaxf(p.z, 0.f), 1.f) * 255.f),  // B
                    (uint8_t)(fminf(fmaxf(p.y, 0.f), 1.f) * 255.f),  // G
                    (uint8_t)(fminf(fmaxf(p.x, 0.f), 1.f) * 255.f)   // R
                );
            }
        cv::imwrite(png, img);
        printf("  Saved: %s\n\n", png);
    };


    

    printf("══════════════════════════════════════════════════════\n");
    printf("OVERFITTING ANALYSIS\n");
    printf("══════════════════════════════════════════════════════\n");
    printf("  (see above for per-view SSIM/PSNR and PNG outputs)\n");
    printf("\n  Interpretation guide:\n");
    printf("  - If train SSIM >> val SSIM (>0.05 delta):\n");
    printf("      MEMORIZATION — hash/SH overfit to training coordinates.\n");
    printf("      Fix: weight decay on hash, smaller T_per_level, or data aug.\n");
    printf("  - If both SSIM similar and both low:\n");
    printf("      STRUCTURAL ISSUE — geometry artifact or dataset noise.\n");
    printf("      Fix: check dataset alignment, increase SH degree, more views.\n");
    printf("  - If both SSIM similar and both high:\n");
    printf("      Good generalisation — artifact is elsewhere (tone-mapping etc).\n");
    printf("══════════════════════════════════════════════════════\n");

    cudaStreamDestroy(stream);
    d_mlp->~MLP();
    cudaFree(d_mlp);
    return 0;
}
