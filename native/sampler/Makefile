NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_121

libinksampler.so: sampler.cu lanes.h Makefile
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -Xcompiler=-Wall,-fPIC --shared $< -o $@
