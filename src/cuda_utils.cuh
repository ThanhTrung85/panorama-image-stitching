#ifndef CUDA_UTILS_CUH
#define CUDA_UTILS_CUH

#include <stdio.h>
#include <stdlib.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
// Macro bọc các hàm CUDA API để tự động in ra lỗi và dòng code gây lỗi nếu thất bại
#define CHECK_CUDA(call) {                                                 \
    cudaError_t err = call;                                                \
    if (err != cudaSuccess) {                                              \
        fprintf(stderr, "CUDA Error: %s at %s:%d\n",                       \
                cudaGetErrorString(err), __FILE__, __LINE__);              \
        exit(EXIT_FAILURE);                                                \
    }                                                                      \
}
#else
typedef int cudaError_t;
#define cudaSuccess 0
static inline const char* cudaGetErrorString(int err) { (void)err; return "No CUDA"; }
#define CHECK_CUDA(call) { (void)(call); }
#endif

#endif // CUDA_UTILS_CUH