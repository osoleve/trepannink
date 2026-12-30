NVCC ?= /usr/local/cuda/bin/nvcc
CUDA_LIBDIR ?= $(abspath $(dir $(shell command -v $(NVCC)))../lib64)
ARCH ?= sm_121
FLAGS = -O3 -std=c++17 -arch=$(ARCH) -Xcompiler=-Wall,-fPIC,-pthread
CU = decoder.cu moe.cu attention.cu residual.cu ../head/inkhead.cu ../inktrace.cu
HEADERS = decoder.h moe.h attention.h residual.h ../head/inkhead.h ../head/packed.cuh ../inktrace.h

all: libtrepannink.so
libtrepannink.so: $(CU:.cu=.o) $(HEADERS)
	$(NVCC) -arch=$(ARCH) --shared -Xcompiler=-fPIC,-pthread -o $@ $(CU:.cu=.o) -lcublas -Xlinker=-rpath,$(CUDA_LIBDIR)
%.o: %.cu $(HEADERS) Makefile
	$(NVCC) $(FLAGS) -c $< -o $@
