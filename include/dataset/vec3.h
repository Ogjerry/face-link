#pragma once

#include <cmath>
#include <algorithm>

#include "../common/math_utils.h"
#include "../common/cuda_wrappers.h"


struct Vec3 {
    float x, y, z;
    __device__ __host__ constexpr Vec3(float v = 0.f) : x(v), y(v), z(v) {}
    __device__ __host__ constexpr Vec3(float x, float y, float z) : x(x), y(y), z(z) {}
};

constexpr float scale = 2.0f;

__device__ __host__ constexpr Vec3 operator-(const Vec3& a, const Vec3& b) { 
    return Vec3(a.x - b.x, a.y - b.y, a.z - b.z); 
};

// --- DYNAMIC SCALING VARIABLES ---
extern __constant__ float3  aabb_min;
extern __constant__ float3  aabb_max;
extern __constant__ float3 aabb_size;

// Mip-NeRF cone sampling: world-space cone radius per unit t = 1/focal_length_pixels
extern __constant__ float c_cone_pixel_spread;

// Helper to update these from the Host
void update_device_aabb(float3 min, float3 max);
void set_cone_pixel_spread(float val);

const float MIN_NEAR = 0.001f;
const float MAX_FAR =  100.0f;;



inline void update_constants_locally(float3 min, float3 max) {
    float3 size = make_float3(max.x - min.x, max.y - min.y, max.z - min.z);
    CHECK_CUDA_THROW(cudaMemcpyToSymbol(aabb_min, &min, sizeof(float3)));
    CHECK_CUDA_THROW(cudaMemcpyToSymbol(aabb_max, &max, sizeof(float3)));
    CHECK_CUDA_THROW(cudaMemcpyToSymbol(aabb_size, &size, sizeof(float3)));
}

/**
 * @brief Calculates the intersection of a ray with an Axis-Aligned Bounding Box (AABB).
 * * This function implements a robust method that handles rays parallel to the box axes.
 * * @param ray_o The origin of the ray.
 * @param ray_d The direction of the ray (should be normalized, but not required).
 * @param aabb_min The minimum coordinates (corner) of the AABB.
 * @param aabb_max The maximum coordinates (corner) of the AABB.
 * @param t_near Output parameter for the near intersection distance.
 * @param t_far Output parameter for the far intersection distance.
 * @return true if the ray intersects the box, false otherwise.
 */

__device__ inline bool get_ray_aabb_intersection(
    const float3& ray_o,
    const float3& ray_d,
    float& t_near,
    float& t_far
) {
    // 1. Safe Inverse Direction
    // If direction is 0, we treat it as extremely small to avoid Inf/NaN issues
    const float eps = 1e-9f;
    float3 inv_dir;
    inv_dir.x = 1.0f / (fabsf(ray_d.x) < eps ? copysignf(eps, ray_d.x) : ray_d.x);
    inv_dir.y = 1.0f / (fabsf(ray_d.y) < eps ? copysignf(eps, ray_d.y) : ray_d.y);
    inv_dir.z = 1.0f / (fabsf(ray_d.z) < eps ? copysignf(eps, ray_d.z) : ray_d.z);

    // 2. Slab Intersection (Standard)
    float t1 = (aabb_min.x - ray_o.x) * inv_dir.x;
    float t2 = (aabb_max.x - ray_o.x) * inv_dir.x;
    float t3 = (aabb_min.y - ray_o.y) * inv_dir.y;
    float t4 = (aabb_max.y - ray_o.y) * inv_dir.y;
    float t5 = (aabb_min.z - ray_o.z) * inv_dir.z;
    float t6 = (aabb_max.z - ray_o.z) * inv_dir.z;

    // 3. Find intersection range
    float tmin = fmaxf(fmaxf(fminf(t1, t2), fminf(t3, t4)), fminf(t5, t6));
    float tmax = fminf(fminf(fmaxf(t1, t2), fmaxf(t3, t4)), fmaxf(t5, t6));

    // 4. Check for miss
    // tmax < 0 means the box is behind the camera
    // tmin > tmax means the ray missed the box
    if (tmax < 0.0f || tmin > tmax) {
        t_near = 1e10f; // Set to safe garbage
        t_far = -1e10f;
        return false;
    }

    // 5. Valid hit: clamp near plane to 0 (don't render behind camera)
    t_near = fmaxf(tmin, 0.05f); // 0.05f is a safe "Near Plane"
    t_far = tmax;

    return true;
}


/**
 * @brief Calculates the intersection of a ray with a sphere centered at the origin.
 *
 * @param ray_o The origin of the ray.
 * @param ray_d The direction of the ray (should be normalized for correct distances).
 * @param radius The radius of the sphere.
 * @param t_near Output parameter for the near intersection distance.
 * @param t_far Output parameter for the far intersection distance.
 * @return true if the ray intersects the sphere in front of the camera, false otherwise.
 */
__device__ inline bool get_ray_sphere_intersection(
    const float3& ray_o,
    const float3& ray_d,
    float radius,
    float& t_near,
    float& t_far
) {
    // Solves the quadratic equation: a*t^2 + b*t + c = 0
    // where a = dot(D, D), b = 2*dot(O, D), c = dot(O, O) - r^2
    
    float a = ray_d.x * ray_d.x + ray_d.y * ray_d.y + ray_d.z * ray_d.z; // dot(ray_d, ray_d)
    float b = 2.0f * (ray_o.x * ray_d.x + ray_o.y * ray_d.y + ray_o.z * ray_d.z); // 2 * dot(ray_o, ray_d)
    float c = ray_o.x * ray_o.x + ray_o.y * ray_o.y + ray_o.z * ray_o.z - radius * radius; // dot(ray_o, ray_o) - r^2

    // Calculate the discriminant of the quadratic equation
    float delta = b * b - 4.0f * a * c;

    // If the discriminant is negative, the ray misses the sphere entirely.
    if (delta < 0.0f) {
        return false;
    }

    float sqrt_delta = sqrtf(delta);

    // Calculate the two intersection points (solutions for t)
    t_near = (-b - sqrt_delta) / (2.0f * a);
    t_far = (-b + sqrt_delta) / (2.0f * a);

    // If the far intersection point is behind the ray's origin,
    // then the entire intersection is behind us.
    if (t_far < 0.0f) {
        return false;
    }

    // If the ray originates inside the sphere, clamp the near plane to 0.
    t_near = fmaxf(0.0f, t_near);

    return true;
}


__device__ inline float3 world_to_normalized(const float3& world_pos) {
    return make_float3(
        (world_pos.x - aabb_min.x) / aabb_size.x,
        (world_pos.y - aabb_min.y) / aabb_size.y,
        (world_pos.z - aabb_min.z) / aabb_size.z
    );
}

__device__ inline float3 normalized_to_world(const float3& norm_pos) {
    return make_float3(
        norm_pos.x * aabb_size.x + aabb_min.x,
        norm_pos.y * aabb_size.y + aabb_min.y,
        norm_pos.z * aabb_size.z + aabb_min.z
    );
}