CUDA ?= /usr/local/cuda
NVCC = $(CUDA)/bin/nvcc
FLAGS = -O3 -std=c++17 -arch=sm_121
LIB = -L$(CUDA)/lib64 -Xlinker=-rpath,$(CUDA)/lib64
CUPTI = $(CUDA)/extras/CUPTI/samples
D = ../../native/decode
BUILD = build/native/decode

all: build/counters build/stream diagnostic
build/check_keys: check_keys.cu $(D)/keys.cuh
	mkdir -p build
	$(NVCC) $(FLAGS) $< $(LIB) -o $@
build/check_scales: check_scales.cu $(D)/moe.cu $(D)/moe.h
	mkdir -p build
	$(NVCC) $(FLAGS) $< $(LIB) -o $@
build/check_router: check_router.cu $(D)/moe.cu $(D)/moe.h $(D)/nvfp4.cuh
	mkdir -p build
	$(NVCC) -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a -DINK_SM121 $< $(LIB) -o $@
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
.PHONY: diagnostic four-diagnostic four-attention
four-attention: four-diagnostic
	test -n "$(PREVIOUS)"
	$(NVCC) $(FLAGS) --shared -Xcompiler=-fPIC,-pthread -I$(D) -o build/previous_attention.so \
	    attention_variant.cu "$(PREVIOUS)" $(LIB) -lcublas
	$(NVCC) $(FLAGS) --shared -Xcompiler=-fPIC,-pthread -o build/four/native/decode/libtrepannink.so \
	    four_swap.cu $(D)/moe.o $(D)/attention.o $(D)/residual.o \
	    ../../native/head/inkhead.o ../../native/inktrace.o $(LIB) -lcublas

four-diagnostic:
	$(MAKE) -C $(D)
	$(MAKE) -C ../../native/sampler
	mkdir -p build/four/native/decode build/four/native/sampler
	cp ../../native/sampler/libinksampler.so build/four/native/sampler/
	cp -R ../../trepannink build/four/
	$(NVCC) $(FLAGS) --shared -Xcompiler=-fPIC,-pthread -o build/four/native/decode/libtrepannink.so \
	    four_decoder.cu $(D)/moe.o $(D)/attention.o $(D)/residual.o \
	    ../../native/head/inkhead.o ../../native/inktrace.o $(LIB) -lcublas
	$(NVCC) $(FLAGS) --shared -Xcompiler=-fPIC -o build/four_project.so four_project.cu $(D)/moe.o $(LIB)

.PHONY: four-compact
four-compact: four-diagnostic
	$(NVCC) $(FLAGS) --shared -Xcompiler=-fPIC -DINK_REPLAY_SCALES \
	    -o build/four_scales.so four_project.cu $(D)/moe.o $(LIB)

diagnostic:
	$(MAKE) -C $(D)
	mkdir -p $(BUILD)
	cp -R ../../trepannink build/
	$(NVCC) $(FLAGS) $(CPPFLAGS) --shared -Xcompiler=-fPIC,-pthread -o $(BUILD)/libtrepannink.so \
	    projections.cu $(D)/decoder.o $(D)/attention.o $(D)/residual.o \
	    ../../native/head/inkhead.o ../../native/inktrace.o $(LIB) -lcublas
