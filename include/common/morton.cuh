#pragma once
#include <cuda_runtime.h>
#include <cstdint>

// "Expands" a 10-bit integer into 30 bits by inserting 2 zeros after each bit.
// 0000000001 -> 000000000100
// Used to space out the bits so we can interleave X, Y, and Z.
__host__ __device__ inline uint32_t expand_bits(uint32_t v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

// Calculates the 30-bit Morton code (Z-Curve index) for a 3D point.
// Input (x,y,z) must be in [0, 1023].
__host__ __device__ inline uint32_t morton3D(int x, int y, int z) {
    uint32_t xx = expand_bits((uint32_t)x);
    uint32_t yy = expand_bits((uint32_t)y);
    uint32_t zz = expand_bits((uint32_t)z);
    
    // Interleave: ...Z Y X Z Y X
    return xx | (yy << 1) | (zz << 2);
}


// "Compacts" 30 bits back into 10 bits by removing the zeros.
// This reverses the expand_bits operation.
__host__ __device__ inline uint32_t compact_bits(uint32_t v) {
    v &= 0x49249249u;
    v = (v ^ (v >> 2)) & 0xC30C30C3u;
    v = (v ^ (v >> 4)) & 0x0F00F00Fu;
    v = (v ^ (v >> 8)) & 0xFF0000FFu;
    v = (v ^ (v >> 16)) & 0x0000FFFFu;
    return v;
}

// Decodes a 30-bit Morton code back into (x, y, z) coordinates.
__host__ __device__ inline int3 invert_morton3D(uint32_t idx) {
    uint32_t x = compact_bits(idx);
    uint32_t y = compact_bits(idx >> 1);
    uint32_t z = compact_bits(idx >> 2);
    return make_int3((int)x, (int)y, (int)z);
}

// ===========================================================
// ================== Occupancy Grid Helper ==================
// ===========================================================

__device__  inline int get_index_morton(int x, int y, int z) {
    return (int) morton3D(x, y, z);
}



// ===========================================================
// ================== Occupancy Grid Helper ==================
// ===========================================================