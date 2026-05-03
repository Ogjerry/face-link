src/nerf/renderer.o : src/nerf/renderer.cu \
    /usr/local/cuda-13.0/include/cuda_runtime.h \
    /usr/local/cuda-13.0/include/crt/host_config.h \
    /usr/local/cuda-13.0/include/builtin_types.h \
    /usr/local/cuda-13.0/include/device_types.h \
    /usr/local/cuda-13.0/include/crt/host_defines.h \
    /usr/local/cuda-13.0/include/driver_types.h \
    /usr/local/cuda-13.0/include/vector_types.h \
    /usr/local/cuda-13.0/include/surface_types.h \
    /usr/local/cuda-13.0/include/texture_types.h \
    /usr/local/cuda-13.0/include/library_types.h \
    /usr/local/cuda-13.0/include/channel_descriptor.h \
    /usr/local/cuda-13.0/include/cuda_runtime_api.h \
    /usr/local/cuda-13.0/include/cuda_device_runtime_api.h \
    /usr/local/cuda-13.0/include/driver_functions.h \
    /usr/local/cuda-13.0/include/vector_functions.h \
    /usr/local/cuda-13.0/include/vector_functions.hpp \
    /usr/local/cuda-13.0/include/crt/common_functions.h \
    /usr/local/cuda-13.0/include/crt/math_functions.h \
    /usr/local/cuda-13.0/include/crt/math_functions.hpp \
    /usr/local/cuda-13.0/include/crt/device_functions.h \
    /usr/local/cuda-13.0/include/crt/device_functions.hpp \
    /usr/local/cuda-13.0/include/device_atomic_functions.h \
    /usr/local/cuda-13.0/include/device_atomic_functions.hpp \
    /usr/local/cuda-13.0/include/crt/device_double_functions.h \
    /usr/local/cuda-13.0/include/crt/device_double_functions.hpp \
    /usr/local/cuda-13.0/include/sm_20_atomic_functions.h \
    /usr/local/cuda-13.0/include/sm_20_atomic_functions.hpp \
    /usr/local/cuda-13.0/include/sm_32_atomic_functions.h \
    /usr/local/cuda-13.0/include/sm_32_atomic_functions.hpp \
    /usr/local/cuda-13.0/include/sm_35_atomic_functions.h \
    /usr/local/cuda-13.0/include/sm_60_atomic_functions.h \
    /usr/local/cuda-13.0/include/sm_60_atomic_functions.hpp \
    /usr/local/cuda-13.0/include/sm_20_intrinsics.h \
    /usr/local/cuda-13.0/include/sm_20_intrinsics.hpp \
    /usr/local/cuda-13.0/include/sm_30_intrinsics.h \
    /usr/local/cuda-13.0/include/sm_30_intrinsics.hpp \
    /usr/local/cuda-13.0/include/sm_32_intrinsics.h \
    /usr/local/cuda-13.0/include/sm_32_intrinsics.hpp \
    /usr/local/cuda-13.0/include/sm_35_intrinsics.h \
    /usr/local/cuda-13.0/include/sm_61_intrinsics.h \
    /usr/local/cuda-13.0/include/sm_61_intrinsics.hpp \
    /usr/local/cuda-13.0/include/crt/sm_70_rt.h \
    /usr/local/cuda-13.0/include/crt/sm_70_rt.hpp \
    /usr/local/cuda-13.0/include/crt/sm_80_rt.h \
    /usr/local/cuda-13.0/include/crt/sm_80_rt.hpp \
    /usr/local/cuda-13.0/include/crt/sm_90_rt.h \
    /usr/local/cuda-13.0/include/crt/sm_90_rt.hpp \
    /usr/local/cuda-13.0/include/crt/sm_100_rt.h \
    /usr/local/cuda-13.0/include/crt/sm_100_rt.hpp \
    /usr/local/cuda-13.0/include/texture_indirect_functions.h \
    /usr/local/cuda-13.0/include/surface_indirect_functions.h \
    /usr/local/cuda-13.0/include/crt/cudacc_ext.h \
    /usr/local/cuda-13.0/include/device_launch_parameters.h \
    src/nerf/../../include/nerf/mlp.cuh \
    /usr/local/cuda-13.0/include/cuda_fp16.h \
    /usr/local/cuda-13.0/include/nv/target \
    /usr/local/cuda-13.0/include/nv/detail/__target_macros \
    /usr/local/cuda-13.0/include/nv/detail/__preprocessor \
    /usr/local/cuda-13.0/include/cuda_fp16.hpp \
    /usr/local/cuda-13.0/include/cublas_v2.h \
    /usr/local/cuda-13.0/include/cublas_api.h \
    /usr/local/cuda-13.0/include/cuComplex.h \
    /usr/local/cuda-13.0/include/cuda_bf16.h \
    /usr/local/cuda-13.0/include/cuda_bf16.hpp \
    src/nerf/../../include/nerf/nerf_config.cuh \
    src/nerf/../../include/nerf/../common/cuda_wrappers.h \
    src/nerf/../../include/nerf/occupancy_grid.cuh \
    /usr/local/cuda-13.0/include/curand_kernel.h \
    /usr/local/cuda-13.0/include/curand.h \
    /usr/local/cuda-13.0/include/curand_discrete.h \
    /usr/local/cuda-13.0/include/curand_precalc.h \
    /usr/local/cuda-13.0/include/curand_mrg32k3a.h \
    /usr/local/cuda-13.0/include/curand_mtgp32_kernel.h \
    /usr/local/cuda-13.0/include/curand_mtgp32.h \
    /usr/local/cuda-13.0/include/curand_philox4x32_x.h \
    /usr/local/cuda-13.0/include/curand_globals.h \
    /usr/local/cuda-13.0/include/curand_uniform.h \
    /usr/local/cuda-13.0/include/curand_normal.h \
    /usr/local/cuda-13.0/include/curand_normal_static.h \
    /usr/local/cuda-13.0/include/curand_lognormal.h \
    /usr/local/cuda-13.0/include/curand_poisson.h \
    /usr/local/cuda-13.0/include/curand_discrete2.h \
    src/nerf/../../include/nerf/hashing.cuh \
    src/nerf/../../include/nerf/../../UTIL/cpu_util.h \
    src/nerf/../../include/nerf/../../UTIL/err_handle.h \
    src/nerf/../../include/nerf/../common/math_utils.h \
    src/nerf/../../include/nerf/../common/../dataset/vec3.h \
    src/nerf/../../include/nerf/../common/morton.cuh \
    src/nerf/../../include/nerf/renderer.cuh \
    src/nerf/../../include/nerf/renderer_workspace.cuh \
    src/nerf/../../include/nerf/../common/distortion_loss.h

/usr/local/cuda-13.0/include/cuda_runtime.h:

/usr/local/cuda-13.0/include/crt/host_config.h:

/usr/local/cuda-13.0/include/builtin_types.h:

/usr/local/cuda-13.0/include/device_types.h:

/usr/local/cuda-13.0/include/crt/host_defines.h:

/usr/local/cuda-13.0/include/driver_types.h:

/usr/local/cuda-13.0/include/vector_types.h:

/usr/local/cuda-13.0/include/surface_types.h:

/usr/local/cuda-13.0/include/texture_types.h:

/usr/local/cuda-13.0/include/library_types.h:

/usr/local/cuda-13.0/include/channel_descriptor.h:

/usr/local/cuda-13.0/include/cuda_runtime_api.h:

/usr/local/cuda-13.0/include/cuda_device_runtime_api.h:

/usr/local/cuda-13.0/include/driver_functions.h:

/usr/local/cuda-13.0/include/vector_functions.h:

/usr/local/cuda-13.0/include/vector_functions.hpp:

/usr/local/cuda-13.0/include/crt/common_functions.h:

/usr/local/cuda-13.0/include/crt/math_functions.h:

/usr/local/cuda-13.0/include/crt/math_functions.hpp:

/usr/local/cuda-13.0/include/crt/device_functions.h:

/usr/local/cuda-13.0/include/crt/device_functions.hpp:

/usr/local/cuda-13.0/include/device_atomic_functions.h:

/usr/local/cuda-13.0/include/device_atomic_functions.hpp:

/usr/local/cuda-13.0/include/crt/device_double_functions.h:

/usr/local/cuda-13.0/include/crt/device_double_functions.hpp:

/usr/local/cuda-13.0/include/sm_20_atomic_functions.h:

/usr/local/cuda-13.0/include/sm_20_atomic_functions.hpp:

/usr/local/cuda-13.0/include/sm_32_atomic_functions.h:

/usr/local/cuda-13.0/include/sm_32_atomic_functions.hpp:

/usr/local/cuda-13.0/include/sm_35_atomic_functions.h:

/usr/local/cuda-13.0/include/sm_60_atomic_functions.h:

/usr/local/cuda-13.0/include/sm_60_atomic_functions.hpp:

/usr/local/cuda-13.0/include/sm_20_intrinsics.h:

/usr/local/cuda-13.0/include/sm_20_intrinsics.hpp:

/usr/local/cuda-13.0/include/sm_30_intrinsics.h:

/usr/local/cuda-13.0/include/sm_30_intrinsics.hpp:

/usr/local/cuda-13.0/include/sm_32_intrinsics.h:

/usr/local/cuda-13.0/include/sm_32_intrinsics.hpp:

/usr/local/cuda-13.0/include/sm_35_intrinsics.h:

/usr/local/cuda-13.0/include/sm_61_intrinsics.h:

/usr/local/cuda-13.0/include/sm_61_intrinsics.hpp:

/usr/local/cuda-13.0/include/crt/sm_70_rt.h:

/usr/local/cuda-13.0/include/crt/sm_70_rt.hpp:

/usr/local/cuda-13.0/include/crt/sm_80_rt.h:

/usr/local/cuda-13.0/include/crt/sm_80_rt.hpp:

/usr/local/cuda-13.0/include/crt/sm_90_rt.h:

/usr/local/cuda-13.0/include/crt/sm_90_rt.hpp:

/usr/local/cuda-13.0/include/crt/sm_100_rt.h:

/usr/local/cuda-13.0/include/crt/sm_100_rt.hpp:

/usr/local/cuda-13.0/include/texture_indirect_functions.h:

/usr/local/cuda-13.0/include/surface_indirect_functions.h:

/usr/local/cuda-13.0/include/crt/cudacc_ext.h:

/usr/local/cuda-13.0/include/device_launch_parameters.h:

src/nerf/../../include/nerf/mlp.cuh:

/usr/local/cuda-13.0/include/cuda_fp16.h:

/usr/local/cuda-13.0/include/nv/target:

/usr/local/cuda-13.0/include/nv/detail/__target_macros:

/usr/local/cuda-13.0/include/nv/detail/__preprocessor:

/usr/local/cuda-13.0/include/cuda_fp16.hpp:

/usr/local/cuda-13.0/include/cublas_v2.h:

/usr/local/cuda-13.0/include/cublas_api.h:

/usr/local/cuda-13.0/include/cuComplex.h:

/usr/local/cuda-13.0/include/cuda_bf16.h:

/usr/local/cuda-13.0/include/cuda_bf16.hpp:

src/nerf/../../include/nerf/nerf_config.cuh:

src/nerf/../../include/nerf/../common/cuda_wrappers.h:

src/nerf/../../include/nerf/occupancy_grid.cuh:

/usr/local/cuda-13.0/include/curand_kernel.h:

/usr/local/cuda-13.0/include/curand.h:

/usr/local/cuda-13.0/include/curand_discrete.h:

/usr/local/cuda-13.0/include/curand_precalc.h:

/usr/local/cuda-13.0/include/curand_mrg32k3a.h:

/usr/local/cuda-13.0/include/curand_mtgp32_kernel.h:

/usr/local/cuda-13.0/include/curand_mtgp32.h:

/usr/local/cuda-13.0/include/curand_philox4x32_x.h:

/usr/local/cuda-13.0/include/curand_globals.h:

/usr/local/cuda-13.0/include/curand_uniform.h:

/usr/local/cuda-13.0/include/curand_normal.h:

/usr/local/cuda-13.0/include/curand_normal_static.h:

/usr/local/cuda-13.0/include/curand_lognormal.h:

/usr/local/cuda-13.0/include/curand_poisson.h:

/usr/local/cuda-13.0/include/curand_discrete2.h:

src/nerf/../../include/nerf/hashing.cuh:

src/nerf/../../include/nerf/../../UTIL/cpu_util.h:

src/nerf/../../include/nerf/../../UTIL/err_handle.h:

src/nerf/../../include/nerf/../common/math_utils.h:

src/nerf/../../include/nerf/../common/../dataset/vec3.h:

src/nerf/../../include/nerf/../common/morton.cuh:

src/nerf/../../include/nerf/renderer.cuh:

src/nerf/../../include/nerf/renderer_workspace.cuh:

src/nerf/../../include/nerf/../common/distortion_loss.h:
