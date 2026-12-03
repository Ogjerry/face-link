# face-link

High-throughput neural radiance field (NeRF) reconstruction engine built from scratch in **C++17** and **CUDA**, engineered for deterministic memory coalescing and low-latency ray-marching throughput.

## Architecture & Engineering Highlights

* **Custom CUDA Ray-Marching & Numerical Integration:** Implemented forward ray-marching and backward gradient propagation kernels using symmetric cone sampling (variance-reduced Monte Carlo numerical integration along active camera rays).
* **Lock-Free Gradient Reduction via CUB Radix Sort:** Eliminated global VRAM `atomicAdd` contention during hash-table backpropagation by sorting `(hash_index, gradient)` pairs via `cub::DeviceRadixSort` and performing segmented warp/block reductions—enforcing coalesced 128-byte memory transactions and maximizing L2 cache hit rates.
* **Tensor Core Acceleration:** Integrated CUTLASS matrix-multiply-accumulate (MMA) routines for multi-resolution hash-grid MLP inference and training.
* **Hardware Profiling:** Benchmarked and tuned kernel occupancy, warp execution efficiency, and memory throughput using **NVIDIA Nsight Compute**.

## Build & Run

```bash
make USE_CUTLASS=1 -j8 && ./nerf_app
