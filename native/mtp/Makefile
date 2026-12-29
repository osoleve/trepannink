NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_121

libinkmtp.so: mtp.cu Makefile
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -Xcompiler=-Wall,-fPIC --shared $< -lcublas -o $@
