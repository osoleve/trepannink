NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_121
FLAGS = -O3 -std=c++17 -arch=$(ARCH) -Xcompiler=-Wall,-pthread

.PHONY: all test
all: libinktrace.so bench

libinktrace.so: inktrace.cu inktrace.h
	$(NVCC) $(FLAGS) --shared -Xcompiler=-fPIC -o $@ $<

bench: bench.cpp inktrace.h libinktrace.so
	$(NVCC) $(FLAGS) -o $@ $< -L. -linktrace -Xlinker -rpath -Xlinker '$$ORIGIN'

test: all
	./bench
	python3 test_transport.py
