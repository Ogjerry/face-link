# Makefile for Instant-NGP Unit Tests

NVCC := nvcc
CUDA_PATH := /usr/local/cuda-13.0
INCLUDE_DIRS := -I$(CUDA_PATH)/include -I../include -I/usr/local/include

# Compiler flags
NVCC_FLAGS := --expt-relaxed-constexpr -O3 -rdc=true \
              -gencode arch=compute_86,code=sm_86 \
              -diag-suppress=549 -diag-suppress=20096 \
              -DCUB_IGNORE_DEPRECATED_API \
              -DTHRUST_IGNORE_DEPRECATED_CPP_DIALECT \
              -Xcompiler "-std=c++17 -Wall"

LDFLAGS := -L/usr/local/lib -L$(CUDA_PATH)/lib64 \
           -lcublas -lcublasLt -lcudart -lcusolver

# Test executables
TESTS := test_occupancy_grid_simple test_hash_encoding test_mlp test_renderer

.PHONY: all clean run

all: $(TESTS)

# Build simplified test (no dependencies)
test_occupancy_grid_simple: test_occupancy_grid_simple.cu
	@echo "Building test_occupancy_grid_simple..."
	$(NVCC) $(INCLUDE_DIRS) $(NVCC_FLAGS) $< -o $@ $(LDFLAGS)

test_hash_encoding: test_hash_encoding.cu
	@echo "Building test_hash_encoding..."
	$(NVCC) $(INCLUDE_DIRS) $(NVCC_FLAGS) $< -o $@ $(LDFLAGS)

test_mlp: test_mlp.cu
	@echo "Building test_mlp..."
	$(NVCC) $(INCLUDE_DIRS) $(NVCC_FLAGS) $< -o $@ $(LDFLAGS)

test_renderer: test_renderer.cu
	@echo "Building test_renderer..."
	$(NVCC) $(INCLUDE_DIRS) $(NVCC_FLAGS) $< -o $@ $(LDFLAGS)

# Run all tests
run: all
	@echo "\n========================================="
	@echo "Running Occupancy Grid Tests..."
	@echo "=========================================\n"
	./test_occupancy_grid_simple
	@echo "\n========================================="
	@echo "Running Hash Encoding Tests..."
	@echo "=========================================\n"
	./test_hash_encoding
	@echo "\n========================================="
	@echo "Running MLP Tests..."
	@echo "=========================================\n"
	./test_mlp
	@echo "\n========================================="
	@echo "Running Renderer Tests..."
	@echo "=========================================\n"
	./test_renderer

clean:
	rm -f $(TESTS) *.o
	@echo "Cleaned test binaries"
