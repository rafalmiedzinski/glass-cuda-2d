CXX      ?= g++
NVCC     ?= nvcc
ARCH     ?= sm_75
NVCC_ARCH_FLAGS ?= -arch=$(ARCH)

CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -fopenmp
# Note: -std=c++14 avoids the Ubuntu 22.04 nvcc 11.5 + g++ 11 std_function.h pack-expansion bug
NVCCFLAGS := -O3 -std=c++14 $(NVCC_ARCH_FLAGS) -Xcompiler -Wall

.PHONY: all cpu cuda clean test-cpu

all: cpu cuda

cpu: glass2d_cpu

cuda: glass2d_cuda

glass2d_cpu: src/cpu_solver.cpp src/params.hpp
	$(CXX) $(CXXFLAGS) src/cpu_solver.cpp -o glass2d_cpu

glass2d_cuda: src/cuda_solver.cu src/params.hpp
	$(NVCC) $(NVCCFLAGS) src/cuda_solver.cu -o glass2d_cuda

test-cpu: glass2d_cpu
	./glass2d_cpu --config configs/validation.cfg --precision double

clean:
	rm -f glass2d_cpu glass2d_cuda glass2d_cpu.exe glass2d_cuda.exe
