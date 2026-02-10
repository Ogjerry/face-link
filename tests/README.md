# Instant-NGP Unit Tests

Comprehensive unit tests for the Instant-NGP implementation components.

## Overview

This test suite validates the core components of the Instant-NGP neural radiance field implementation:
- **Occupancy Grid**: Spatial data structures and voxel operations
- **Hash Encoding**: Multi-resolution hash table and trilinear interpolation
- **MLP**: Neural network forward/backward passes and activation functions
- **Renderer**: Ray tracing, volume rendering, and alpha compositing

## Running Tests

### Build and Run All Tests
```bash
cd tests
make run
```

### Build Specific Test
```bash
make test_occupancy_grid_simple
make test_hash_encoding
make test_mlp
make test_renderer
```

### Clean Build Artifacts
```bash
make clean
```

## Test Coverage

### 1. Occupancy Grid Tests (`test_occupancy_grid_simple.cu`)

Tests the 3D occupancy grid used for empty space skipping:

- **Test 1: 3D Coordinate Linearization**
  - Validates z-major row-major indexing: `z*W*H + y*W + x`
  - Tests corner cases and middle values

- **Test 2: Bitfield Operations**
  - Tests occupancy bitfield get/set operations
  - Validates individual bit manipulation

- **Test 3: Grid Resolution Scaling**
  - Tests different resolutions (32³ to 256³)
  - Validates voxel size calculation

- **Test 4: Coordinate to Grid Conversion**
  - Tests continuous [0,1) to discrete grid coordinate conversion
  - Validates boundary conditions

### 2. Hash Encoding Tests (`test_hash_encoding.cu`)

Tests the multi-resolution hash table from Instant-NGP:

- **Test 1: Spatial Hash Function**
  - Validates hash function produces values within table bounds
  - Tests hash distribution and collision properties
  - Verifies deterministic hashing

- **Test 2: Trilinear Interpolation Weights**
  - Tests 8-corner trilinear interpolation weights
  - Validates weights sum to 1.0
  - Tests corner cases (exact corners, center, arbitrary positions)

- **Test 3: Multi-Resolution Level Configuration**
  - Tests Instant-NGP standard parameters (L=16, N_min=16, N_max=2048)
  - Validates growth factor calculation
  - Tests resolution progression across levels

- **Test 4: Coordinate Scaling and Voxel Calculation**
  - Tests position scaling to different resolutions
  - Validates voxel coordinate computation
  - Tests fractional part calculation for interpolation

- **Test 5: Gradient Distribution (Backward Pass)**
  - Tests gradient accumulation to 8 voxel corners
  - Validates trilinear weight distribution
  - Tests total gradient conservation

- **Test 6: Hash Collision Handling**
  - Tests behavior with small tables (forced collisions)
  - Validates hash distribution statistics

### 3. MLP Tests (`test_mlp.cu`)

Tests the neural network forward and backward passes:

- **Test 1: ReLU Activation**
  - Tests ReLU(x) = max(0, x)
  - Validates derivative computation
  - Tests positive, negative, and zero inputs

- **Test 2: Sigmoid Activation**
  - Tests sigmoid(x) = 1 / (1 + exp(-x))
  - Validates output range [0, 1]
  - Tests derivative at various points

- **Test 3: Density Activation (Exponential)**
  - Tests exp(x) activation for density
  - Validates derivative equals function value
  - Tests always-positive output

- **Test 4: Forward Pass - Single Layer**
  - Tests matrix multiplication with ReLU activation
  - Validates `output = ReLU(W * input + bias)`
  - Tests multiple samples in parallel

- **Test 5: Backward Pass - ReLU Gradient**
  - Tests gradient flow through ReLU
  - Validates gradient blocking for non-positive values
  - Tests gradient passing for positive values

- **Test 6: Gradient Numerical Stability**
  - Tests extreme values (very small, very large)
  - Validates no NaN or Inf in gradients
  - Tests numerical robustness

### 4. Renderer Tests (`test_renderer.cu`)

Tests volume rendering and ray tracing:

- **Test 1: Ray-AABB Intersection**
  - Tests ray-box intersection algorithm
  - Validates near/far intersection distances
  - Tests edge cases (inside box, pointing away, parallel rays)

- **Test 2: Alpha and Transmittance Computation**
  - Tests alpha = 1 - exp(-density * dt)
  - Tests transmittance = exp(-accumulated_density)
  - Validates monotonic decrease with accumulated density

- **Test 3: Volume Rendering - Single Sample**
  - Tests weight computation: T * (1 - exp(-density*dt))
  - Validates color accumulation
  - Tests single sample contribution

- **Test 4: Volume Rendering - Multiple Samples**
  - Tests front-to-back alpha compositing
  - Validates transmittance decay along ray
  - Tests multi-sample color blending

- **Test 5: Ray Direction Normalization**
  - Tests vector normalization
  - Validates unit length output
  - Tests various input directions

- **Test 6: Depth Sorting**
  - Tests sample sorting by depth
  - Validates ascending order
  - Tests index-based indirect sorting

## Test Results

All test suites pass successfully:
- ✅ Occupancy Grid: 4/4 tests passed
- ✅ Hash Encoding: 6/6 tests passed
- ✅ MLP: 6/6 tests passed
- ✅ Renderer: 6/6 tests passed

**Total: 22/22 tests passing**

## Implementation Details

### Test Framework

Tests use a simple assertion framework with:
- `TEST_ASSERT(condition, message)` - Boolean assertion
- `TEST_ASSERT_NEAR(val1, val2, epsilon, message)` - Floating-point equality with tolerance

### CUDA Testing

All tests run on GPU using CUDA kernels to validate device-side code:
- Kernels launched with appropriate grid/block configurations
- Results copied back to host for validation
- Proper memory management with `cudaMalloc`/`cudaFree`

### Dependencies

Tests are self-contained with minimal dependencies:
- CUDA runtime
- Standard math library (`<cmath>`)
- Common CUDA wrappers (`cuda_wrappers.h`)

No dependence on full MLP, HashTable, or Renderer classes - tests validate algorithms in isolation.

## Future Enhancements

Potential areas for additional testing:
- Adam optimizer convergence
- cuBLAS matrix multiplication correctness
- End-to-end rendering pipeline
- Gradient checksum validation
- Performance benchmarks
- Multi-GPU synchronization

## Contributing

When adding new tests:
1. Create `test_<component>.cu` file
2. Add test executable to `Makefile` `TESTS` variable
3. Add build rule and run command
4. Document test coverage in this README
5. Ensure all tests pass before committing

## License

Same as parent project.
