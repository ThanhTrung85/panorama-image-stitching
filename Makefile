# Biên dịch: make ARCH=sm_86   (sm_75 = Turing/T4, sm_80 = A100, sm_86 = RTX 30xx, sm_89 = RTX 40xx)
# --fmad=false: tắt FMA trong code device để kết quả GPU khớp V0 (V0 trên x86 không dùng FMA).
NVCC ?= nvcc
ARCH ?= sm_75
SRC  := src/main.cu src/stb_impl.cpp src/v0_sequential.cpp src/v1_basic.cu src/v2_opt.cu src/v3_opt.cu

stitch: $(SRC) src/common.h src/versions.h src/cuda_utils.cuh
	$(NVCC) -O2 -arch=$(ARCH) -std=c++17 --fmad=false -Isrc $(SRC) -o $@

clean:
	rm -f stitch
