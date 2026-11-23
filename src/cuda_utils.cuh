// Authors: Nhóm 15
// External sources adapted from: none
//
// cuda_utils.cuh - tiện ích CUDA dùng chung: kiểm tra lỗi, in tên GPU.
#ifndef CUDA_UTILS_CUH
#define CUDA_UTILS_CUH

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

// Bọc mọi lời gọi CUDA runtime: lỗi thì in vị trí và dừng chương trình
#define CUDA_CHECK(call)                                                                   \
    do {                                                                                   \
        cudaError_t err__ = (call);                                                        \
        if (err__ != cudaSuccess) {                                                        \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,               \
                    cudaGetErrorString(err__));                                            \
            exit(EXIT_FAILURE);                                                            \
        }                                                                                  \
    } while (0)

// Gọi ngay sau mỗi lần launch kernel để bắt lỗi cấu hình launch
#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

// Đề yêu cầu in tên GPU cùng mọi kết quả đo
static inline void print_gpu_info(void) {
    int dev = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("GPU: %s (compute capability %d.%d, %.1f GB, %d SMs)\n", prop.name, prop.major, prop.minor,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), prop.multiProcessorCount);
}

#endif // CUDA_UTILS_CUH
