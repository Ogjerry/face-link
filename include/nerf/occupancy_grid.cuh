#pragma once

#ifndef OCCUPANCY_GRID_H
#define OCCUPANCY_GRID_H

#include <cublas_v2.h>
#include <curand_kernel.h>
#include "hashing.cuh"
#include "../common/morton.cuh"

/////////////////////////////////////////////////////////////////////////
// ------------- Occupancy Grid ------------- //
/////////////////////////////////////////////////////////////////////////

static constexpr int MAX_CASCADES = 4;
static constexpr int CASCADE_RES[MAX_CASCADES] = {128, 256, 512, 1024};

// FORWARD DECLARATIONS:
// Instead of including the full headers, we just tell the compiler these types exist.
// This breaks the dependency cycle and solves the error.
class MLP;
struct DeviceHashTableAccessor;



__global__ void forward_density_single_kernel(
    const MLP* mlp, 
    const __half* in, 
    __half* out
);


////////////////////// Device Kernels //////////////////////

__device__ __host__ inline int linearize3D(int3 coord, int3 grid_resolution) {
    /**
     * @note: linearize seperate dimensions is quite different from
     *        uniform resolution. The z, y, x order matters for cache
     *        effeciency since z major keeps x/y neighbors in cache. 
     * 
     * @example:
     * 
     * Correct Cache:
     * 
     *      Layer 0 (z=0):
     *      [ (0,0,0) (1,0,0) (2,0,0) ]
     *      [ (0,1,0) (1,1,0) (2,1,0) ]
     *      [ (0,2,0) (1,2,0) (2,2,0) ]
     *      
     *      Layer 1 (z=1):
     *      [ (0,0,1) (1,0,1) (2,0,1) ]...
     * 
     * 
     * Inefficient Cache:
     * 
     *      X=0:
     *      [ (0,0,0) (0,1,0) (0,2,0) ]
     *      [ (0,0,1) (0,1,1) (0,2,1) ]...
     *      
     *      X=1:
     *      [ (1,0,0) (1,1,0) (1,2,0) ]...
     * 
     * 
     * 
     * Type                Data Structure       Linearization formula 
     * ______________________________________________________________
     * Uniform Resolution	int resolution;	    z*N² + y*N + x
     * ______________________________________________________________
     * Separate Dimensions	int3 resolution;	z*W*H + y*W + x     #
     * 
     */
    // Row-major order: z*width*height + y*width + x
    return coord.z * grid_resolution.y * grid_resolution.x
    + coord.y * grid_resolution.x 
    + coord.x;
};



__global__ void init_grid_rng_kernel(
    int n, 
    curandState* states, 
    unsigned long long seed
);



__global__ void update_grid_from_densities_kernel(
    int n_tasks,
    const unsigned int* d_indices,
    OccupancyGrid* grid,
    const __half* d_densities
);




////////////////////// Device Kernels //////////////////////

class OccupancyGrid {
private:
    CudaManagedBuffer<uint32_t> m_bitfield[MAX_CASCADES]; // cascaded bitfields L0-L3
    CudaManagedBuffer<float>    m_density_grid;           // density estimates (L0 only)

    CudaDeviceBuffer<curandState> m_rng_states;
    bool m_rng_initialized = false;

public:
    const float decay;
    float threshold;                     // Occupancy threshold
    int3 resolution;                     // Grid resolution
    int n_voxels;                        // Total number of voxels
    float voxel_size;


    CudaDeviceBuffer<int> d_occupied_indices; // Buffer to store the list of occupied cells
    CudaDeviceBuffer<unsigned int> d_cell_indices_to_update; // The M cells we will probe
    CudaDeviceBuffer<int> d_n_occupied_cells_device; // Counter on the device
    CudaManagedBuffer<int> n_occupied_cells; // Host-accessible counter

    // --- Constructor ---
    OccupancyGrid(int3 res, float occ_decay, float occ_threashold) :
        resolution(res),
        decay(occ_decay),
        threshold(occ_threashold),
        n_voxels(res.x * res.y * res.z),
        voxel_size(1.0f / res.x)
    {
        printf("Constructing Cascaded Occupancy Grid: L0=128³ L1=256³ L2=512³ L3=1024³\n");

        this->n_occupied_cells = CudaManagedBuffer<int>(1);
        *this->n_occupied_cells.get() = 0;

        // Allocate the device-only buffer for the atomic counter.
        this->d_n_occupied_cells_device = CudaDeviceBuffer<int>(1);

        // Density grid: float estimates at L0 resolution only.
        const int n_cells_l0 = CASCADE_RES[0] * CASCADE_RES[0] * CASCADE_RES[0];
        m_density_grid.resize(n_cells_l0);
        CHECK_CUDA_THROW(cudaMemset(m_density_grid.get(), 0, m_density_grid.nbytes()));

        // Cascaded bitfields: L0=256KB, L1=2MB, L2=16MB, L3=128MB. Init all to 0xFF
        // (conservative: all occupied) so the cascade doesn't skip anything until
        // the first update establishes real geometry.
        for (int k = 0; k < MAX_CASCADES; k++) {
            int R = CASCADE_RES[k];
            int bitfield_words = (R * R * R + 31) / 32;
            m_bitfield[k].resize(bitfield_words);
            CHECK_CUDA_THROW(cudaMemset(m_bitfield[k].get(), 0xFF, m_bitfield[k].nbytes()));
        }

        CHECK_CUDA_THROW(cudaMemset(this->d_n_occupied_cells_device.get(), 0, sizeof(int)));
        printf("Cascaded Occupancy Grid allocated (total ~146MB for bitfields).\n");
    };


    // --- Public Host-side Accessor Methods ---
    __host__ float* density_grid_data_host() const { 
        return m_density_grid.get(); 
    }
    
    // --- Methods for Multi-GPU Grid Synchronization ---
    /**
     * @brief Returns a void pointer to the raw bitfield data for NCCL operations.
     */
    __host__ void* get_grid_data_ptr() const {
        return (void*)m_bitfield[0].get();
    }

    /**
     * @brief Returns the size of the bitfield data in bytes for NCCL operations.
     */
    __host__ size_t get_grid_data_size() const {
        return m_bitfield[0].nbytes();
    }
    
    
    // --- Public Device-side Accessor Methods ---
    // These methods provide controlled, read-only access to the raw pointers for our kernels.
    __device__ uint32_t* bitfield_data(int k = 0) const { return m_bitfield[k].get(); }
    __device__ float* density_grid_data() const { return m_density_grid.get(); }
    __device__ curandState* rng_data() const { return m_rng_states.get(); }



    __device__ bool is_occupied_at_level(int k, const float3& pos) const {
        int R = 128 << k;  // 128, 256, 512, 1024 for k=0..3
        int ix = (int)(pos.x * R);
        int iy = (int)(pos.y * R);
        int iz = (int)(pos.z * R);
        if (ix < 0 || ix >= R || iy < 0 || iy >= R || iz < 0 || iz >= R) return false;
        uint32_t vi = (uint32_t)get_index_morton(ix, iy, iz);
        return (m_bitfield[k].get()[vi >> 5] >> (vi & 31u)) & 1u;
    }

    __device__ bool is_occupied(const float3& pos) const {
        return is_occupied_at_level(0, pos);
    }

    __device__ float3 normalized_pos_from_grid_coords(const int3& grid_coords) const {
        
        // Convert integer grid coords to world coords in [-1, 1] range (approx)
        return make_float3(
            (grid_coords.x + 0.5f) / resolution.x,
            (grid_coords.y + 0.5f) / resolution.y,
            (grid_coords.z + 0.5f) / resolution.z
        );
    }


    // --- Host-side Functions ---
    void update(
        cublasHandle_t handle,
        cudaStream_t stream,
        const DeviceHashTableAccessor* table_acc, 
        const MLP* mlp, 
        int step,
        bool is_warmup
    );
};


__global__ void prepare_grid_mlp_inputs_kernel(
    int n_voxels,
    const OccupancyGrid* grid,
    const DeviceHashTableAccessor* table_acc,
    __half* d_batched_hash_features
);





////////////////////// Host Kernels //////////////////////
////////////////////// Host Kernels //////////////////////


/////////////////////////////////////////////////////////////////////////
// ------------- Occupancy Grid ------------- //
/////////////////////////////////////////////////////////////////////////



#endif