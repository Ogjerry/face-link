# face-link

High-throughput neural radiance field (NeRF) reconstruction engine built from scratch in **C++17** and **CUDA**, engineered for deterministic memory coalescing and low-latency ray-marching throughput.

## Result

<p align="center">
  <img src="render-image/render-run118.png" width="520" alt="Novel-view render of the NeRF-synthetic bulldozer scene, Run 118">
</p>

<p align="center"><em>Novel-view render (Run 118), NeRF-synthetic bulldozer scene, trained on a single RTX 3080.<br>
Code: tag <a href="https://github.com/Ogjerry/face-link/tree/run118-baseline"><code>run118-baseline</code></a>.</em></p>

## Architecture & Engineering Highlights

* **Custom CUDA Ray-Marching & Numerical Integration:** Implemented forward ray-marching and backward gradient propagation kernels using symmetric cone sampling (variance-reduced Monte Carlo numerical integration along active camera rays).
* **Lock-Free Gradient Reduction via CUB Radix Sort:** Eliminated global VRAM `atomicAdd` contention during hash-table backpropagation by sorting `(hash_index, gradient)` pairs via `cub::DeviceRadixSort` and performing segmented warp/block reductions—enforcing coalesced 128-byte memory transactions and maximizing L2 cache hit rates.
* **Tensor Core Acceleration:** Integrated CUTLASS matrix-multiply-accumulate (MMA) routines for multi-resolution hash-grid MLP inference and training.
* **Hardware Profiling:** Benchmarked and tuned kernel occupancy, warp execution efficiency, and memory throughput using **NVIDIA Nsight Compute**.

## Where to Find the Code

| Snapshot | What it contains | Status |
|---|---|---|
| [`run118-baseline`](https://github.com/Ogjerry/face-link/tree/run118-baseline) (tag) | Cone sampling, 8M-entry/level hash table, proposal network, plateau LR state machine. Produced the render above. | Compiles |
| [`main`](https://github.com/Ogjerry/face-link/tree/main) / [`v1-feb2026`](https://github.com/Ogjerry/face-link/tree/v1-feb2026) (tag) | Earlier baseline: hash encoding + CUTLASS MLP, 512K-entry/level hash table. | Compiles |
| In development | Radix-sort gradient reduction; renderer refactor to view-struct kernel interfaces. | Not yet published |

## Build & Run

Requires an NVIDIA GPU with compute capability ≥ 8.6 (tested on RTX 3080), CUDA 13.0, OpenCV 4, and [CUTLASS](https://github.com/NVIDIA/cutlass) in `~/cutlass`.

```bash
git checkout run118-baseline        # or stay on main for the earlier baseline
make USE_CUTLASS=1 -j8
./nerf_app                          # expects the NeRF-synthetic scene in ./lego
```

The final render is written to `render-image/render.png`.
