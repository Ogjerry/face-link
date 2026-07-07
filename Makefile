# ====================================================================
# Makefile for CUDA NeRF Project (Corrected & Final Version)
# ====================================================================

# --- Compiler and Flags ---
CXX := g++
NVCC := nvcc
EXEC := nerf_app

# --- Build Configuration ---
# Set to 1 for a debug build, e.g., `make DEBUG=1`
DEBUG ?= 0
# GPU Architecture (can be overridden from command line)
ARCH ?= 86
# Set to 1 to enable CUTLASS fused GEMM kernels, e.g., `make USE_CUTLASS=1`
USE_CUTLASS ?= 0

# --- Include Paths ---
INCLUDES := -I/usr/local/cuda-13.0/include \
            -I./include \
            -I/usr/local/include \
            -I/usr/local/include/opencv4 \
            -I$(HOME)/cutlass/include \
            -I$(HOME)/cutlass/tools/util/include

# --- Compiler Flags ---
BASE_CXXFLAGS := -std=c++17 -Wall

# --- Create a clean way to toggle debug flags ---
ifeq ($(DEBUG), 1)
	OPTIMIZER_FLAGS := -O0
	DEBUGGER_FLAGS := -g -G
	HOST_DEBUG_FLAGS := -g
	# Don't use -Werror in debug builds
	HOST_CXXFLAGS := $(BASE_CXXFLAGS)
else
	OPTIMIZER_FLAGS := -O3
	DEBUGGER_FLAGS :=
	HOST_CXXFLAGS := $(BASE_CXXFLAGS)
endif

# --- CUTLASS GEMM flag ---
ifeq ($(USE_CUTLASS), 1)
	CUTLASS_FLAG := -DUSE_CUTLASS_GEMM
else
	CUTLASS_FLAG :=
endif

# --- FIX: Removed $(BASE_CXXFLAGS) from the start of this line ---
NVCCFLAGS := --expt-relaxed-constexpr \
			 $(OPTIMIZER_FLAGS) -rdc=true $(DEBUGGER_FLAGS) \
             -gencode arch=compute_$(ARCH),code=sm_$(ARCH) \
             -diag-suppress=549 -diag-suppress=20096 \
             -DCUB_IGNORE_DEPRECATED_API \
             -DTHRUST_IGNORE_DEPRECATED_CPP_DIALECT \
             $(CUTLASS_FLAG) \
             -Xcompiler "-fopenmp" \
             -Xcompiler "$(HOST_CXXFLAGS)"

# C++ Compiler flags now also use the debug/release settings
CXXFLAGS := $(HOST_CXXFLAGS) $(HOST_DEBUG_FLAGS)

# --- Linker Flags and Libraries ---
LDFLAGS := -L/usr/local/lib -L/usr/local/cuda-13.0/lib64 -Xcompiler -fopenmp
LDLIBS := -lopencv_core -lopencv_imgcodecs -lopencv_highgui -lopencv_imgproc \
          -lcublas -lcublasLt -lcudart -lcusolver -lnccl -lgomp

# --- Source Files and Objects (Automatic Discovery) ---
SRC_DIRS := . src/nerf src/dataset
SRCS := $(foreach dir,$(SRC_DIRS),$(wildcard $(dir)/*.cu) $(wildcard $(dir)/*.cpp))
OBJS := $(SRCS:.cu=.o)
OBJS := $(OBJS:.cpp=.o)
DEPS := $(OBJS:.o=.d)

# --- Build Rules ---
all: $(EXEC)

# Use the C++ compiler for robust linking
$(EXEC): $(OBJS)
	$(NVCC) -rdc=true $(DEBUGGER_FLAGS) $^ -o $@ $(LDFLAGS) $(LDLIBS)
	@echo "✅ Linking complete. Executable created: $(EXEC)"

# Rule to compile .cu files
%.o: %.cu
	$(NVCC) $(INCLUDES) $(NVCCFLAGS) -c $< -o $@ -MMD -MP

# Rule to compile .cpp files
%.o: %.cpp
	$(CXX) $(INCLUDES) $(CXXFLAGS) -c $< -o $@ -MMD -MP

# --- Dependency Handling ---
-include $(DEPS)

# --- Density Manifold Diagnostic Tool ---
# Links against nerf infrastructure but NOT main.o or renderer.o
DIAG_DEPS := src/nerf/mlp.o src/nerf/hashing.o src/nerf/occupancy_grid.o src/dataset/dataset_utils.o
DIAG_OBJ  := tools/diagnose_geometry.o

tools/diagnose_geometry.o: tools/diagnose_geometry.cu
	$(NVCC) $(INCLUDES) $(NVCCFLAGS) -c $< -o $@

diag: $(DIAG_OBJ) $(DIAG_DEPS)
	$(NVCC) -rdc=true $(DEBUGGER_FLAGS) $^ -o diag_app $(LDFLAGS) $(LDLIBS)
	@echo "✅ diag_app built."

# --- Clean Rule ---
clean:
	@echo "🧹 Cleaning up generated files..."
	rm -f $(EXEC) $(OBJS) $(DEPS) diag_app $(DIAG_OBJ)
	@echo "Cleanup complete."

.PHONY: all clean diag
