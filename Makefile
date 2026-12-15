NVCC := /usr/local/cuda/bin/nvcc
CXX  := g++

ARCH := -arch=sm_75
CXXFLAGS := -O3 -std=c++17 -march=native -Wall -Wextra -Iinclude -I/usr/local/cuda/include -pthread
NVCCFLAGS := -O3 -std=c++17 $(ARCH) -Iinclude --use_fast_math -Xcompiler "-Wall -Wextra -pthread"
LDFLAGS := -L/usr/local/cuda/lib64 -lcudart -lcublas -lpthread

OBJS := build/gguf.o build/tokenizer.o build/qwen35_model.o build/kernels.o build/main.o

all: qwen35-cuda

build:
	mkdir -p build

build/%.o: src/%.cpp include/*.h include/*.cuh | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/kernels.o: src/kernels.cu include/kernels.cuh include/ggml_quants.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

qwen35-cuda: $(OBJS)
	$(CXX) $(OBJS) $(LDFLAGS) -o $@

unit_test: tests/unit_test.cu build/kernels.o | build
	$(NVCC) $(NVCCFLAGS) tests/unit_test.cu build/kernels.o -o build/unit_test $(LDFLAGS)

test: unit_test
	./build/unit_test

clean:
	rm -rf build qwen35-cuda

.PHONY: all test clean
