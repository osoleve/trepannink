NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_121
FLAGS = -O3 -std=c++17 -arch=$(ARCH) -Xcompiler=-Wall

.PHONY: all test
all: libinkhead.so smoke

libinkhead.so: inkhead.cu inkhead.h
	$(NVCC) $(FLAGS) --shared -Xcompiler=-fPIC -o $@ $<

../libinktrace.so: ../inktrace.cu ../inktrace.h ../Makefile
	$(MAKE) -C .. libinktrace.so

smoke: smoke.cpp inkhead.h libinkhead.so ../inktrace.h ../libinktrace.so
	$(NVCC) $(FLAGS) -o $@ $< -L. -linkhead -L.. -linktrace \
	    -Xlinker -rpath -Xlinker '$$ORIGIN:$$ORIGIN/..'

test: all
	./smoke
