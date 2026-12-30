CUDA ?= /usr/local/cuda
NVCC = $(CUDA)/bin/nvcc
FLAGS = -O3 -std=c++17 -arch=sm_121
LIB = -L$(CUDA)/lib64 -Xlinker=-rpath,$(CUDA)/lib64
CUPTI = $(CUDA)/extras/CUPTI/samples
D = ../../native/decode
BUILD = build/native/decode

all: build/counters build/stream diagnostic
build/check_scaled: check_scaled.cu $(D)/moe.cu $(D)/moe.h $(D)/nvfp4.cuh
	mkdir -p build
	$(NVCC) -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a -DINK_SM121 $< $(LIB) -o $@
build/check_unpack: check_unpack.cu $(D)/moe.cu $(D)/moe.h
	mkdir -p build
	$(NVCC) $(FLAGS) $< $(LIB) -o $@
build/counters: counters.cpp
	mkdir -p build
	$(CXX) -O2 -std=c++17 -I$(CUDA)/include -I$(CUPTI)/pm_sampling -I$(CUPTI)/common $< \
	    -L$(CUDA)/lib64 -Wl,-rpath,$(CUDA)/lib64 -lcupti -lcuda -lcudart -o $@
build/stream: stream.cu
	mkdir -p build
	$(NVCC) $(FLAGS) $< $(LIB) -lcublas -o $@
.PHONY: diagnostic
diagnostic:
	$(MAKE) -C $(D)
	mkdir -p $(BUILD)
	cp -R ../../trepannink build/
	$(NVCC) $(FLAGS) $(CPPFLAGS) --shared -Xcompiler=-fPIC,-pthread -o $(BUILD)/libtrepannink.so \
	    projections.cu $(D)/decoder.o $(D)/attention.o $(D)/residual.o \
	    ../../native/head/inkhead.o ../../native/inktrace.o $(LIB) -lcublas
