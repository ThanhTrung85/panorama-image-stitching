// Authors: Nhóm 15
// External sources adapted from: none
//
// versions.h - khai báo hàm của các version. Mọi version dùng chung kiểu dữ liệu và tham số ở common.h.
#ifndef VERSIONS_H
#define VERSIONS_H

#include "common.h"

#ifdef __cplusplus
extern "C" {
#endif

// ----------------------------------------------------------------------------
// Helper dùng chung (host) - V1, V2, ... gọi lại để kết quả khớp V0
// ----------------------------------------------------------------------------
// Bảng BRIEF: BRIEF_COMPARISONS dòng, mỗi dòng 4 số (ax, ay, bx, by). GPU copy sang constant memory.
const signed char* brief_get_pattern(void);

// Sinh sẵn chỉ số mẫu RANSAC: out_samples có iters*4 phần tử, 4 chỉ số khác nhau trong [0, num_matches).
// GPU dùng đúng dãy này => cùng hypothesis với V0.
void ransac_generate_samples(int num_matches, int iters, int* out_samples);

// Ngưỡng inlier (px) theo độ rộng ảnh: RANSAC_THRESH_PX khi <= 1920, tăng tuyến tính khi lớn hơn
float ransac_threshold_for_width(int width);

// Cạnh canvas tối đa cho phép (CANVAS_MAX_SCALE x cạnh lớn nhất của hai ảnh vào)
int canvas_max_dim(int wA, int hA, int wB, int hB);

// ----------------------------------------------------------------------------
// V0 - Sequential (CPU, 1 luồng)
// ----------------------------------------------------------------------------
// Stage 1: RGB -> xám -> Gaussian tách. img_out_gray: width*height byte.
void v0_preprocess(const unsigned char* img_in_rgb, unsigned char* img_out_gray, int width, int height);

// Stage 2: Harris + NMS + top-N mỗi ô lưới. Trả về số keypoint (<= max_kpts).
int  v0_detect_keypoints(const unsigned char* img_gray, int width, int height, Keypoint* out_kpts, int max_kpts);

// Stage 3: BRIEF. out_desc: num_kpts * DESC_LENGTH byte.
void v0_compute_descriptors(const unsigned char* img_gray, int width, int height,
                            const Keypoint* kpts, int num_kpts, unsigned char* out_desc);

// Stage 4: brute-force Hamming + ratio test + cross-check. Trả về số match.
int  v0_match_features(const unsigned char* descA, int numA, const unsigned char* descB, int numB,
                       Match* out_matches, int max_matches);

// Stage 5: RANSAC + DLT + LS. out_H (3x3, row-major) ánh xạ ảnh B -> hệ toạ độ ảnh A.
// Trả về số inlier cuối cùng (0 nếu thất bại, khi đó out_H = ma trận đơn vị).
int  v0_estimate_homography(const Keypoint* kptsA, const Keypoint* kptsB, const Match* matches,
                            int num_matches, float thresh_px, float* out_H);

// Stage 6a: dựng khung canvas ở GIỮA hai ảnh bằng P = H^(1/2) (xem v0_sequential.cpp).
// Trả về M2A, M2B (3x3 float, row-major): ánh xạ điểm của canvas -> toạ độ ảnh A / ảnh B.
// Pixel (x, y) của canvas ứng với điểm (x - off_x, y - off_y) trong khung đó.
// Trả về 1 nếu H hợp lệ; 0 nếu không (khi đó bố cục dự phòng: A | B cạnh nhau, không warp).
int  v0_compute_canvas(int wA, int hA, int wB, int hB, const float* H, int max_dim,
                       int* out_w, int* out_h, int* off_x, int* off_y, float* M2A, float* M2B);

// Stage 6b: inverse warp cả hai ảnh + bù sáng + feathering.
void v0_warp_and_blend(const unsigned char* imgA_rgb, int wA, int hA,
                       const unsigned char* imgB_rgb, int wB, int hB,
                       const float* M2A, const float* M2B,
                       unsigned char* img_out_panorama, int out_w, int out_h, int offset_x, int offset_y);

// Giải phóng bộ đệm làm việc tĩnh của V0 (gọi một lần trước khi thoát)
void v0_cleanup(void);

// ----------------------------------------------------------------------------
// Kết quả và thời gian chung cho các version GPU (V1, V2, ...)
// ----------------------------------------------------------------------------
typedef struct {
    float stage_ms[6];   // thời gian GPU từng stage (cudaEvent, gồm cả các lần đọc nhỏ về host trong stage đó)
    float h2d_ms;        // chuyển 2 ảnh RGB host -> device
    float d2h_ms;        // chuyển panorama device -> host
    float kernel_ms;     // tổng 6 stage (không gồm h2d/d2h)
    float total_ms;      // end-to-end: h2d + 6 stage + d2h
} GpuTimes;

typedef struct {
    int numA, numB, numMatches, inliers;
    float H[9];                       // B -> A (pixel), giống V0
    int outW, outH;
    int canvasFallback;               // 1 nếu H không dùng được (bố cục A | B cạnh nhau)
    const unsigned char* pano;        // panorama trên host, do V1 sở hữu, hợp lệ tới lần v1_run kế tiếp
} PipelineOutput;

// ----------------------------------------------------------------------------
// V1 - Basic CUDA (định nghĩa trong v1_basic.cu, chỉ biên dịch bằng nvcc)
// ----------------------------------------------------------------------------
void* v1_create(int wA, int hA, int wB, int hB);   // cấp phát bộ nhớ GPU một lần (ngoài vùng đo)
int   v1_run(void* ctx, const unsigned char* rgbA, const unsigned char* rgbB,
             PipelineOutput* out, GpuTimes* times); // chạy 1 lần toàn bộ pipeline; trả 1 nếu thành công
void  v1_destroy(void* ctx);

// ----------------------------------------------------------------------------
// V2 - Optimized CUDA: V1 + kernel fusion / shared-memory tiling cho Stage 1 và Stage 2a-d (v2_opt.cu)
// Cùng giao diện với V1.
// ----------------------------------------------------------------------------
void* v2_create(int wA, int hA, int wB, int hB);
int   v2_run(void* ctx, const unsigned char* rgbA, const unsigned char* rgbB,
             PipelineOutput* out, GpuTimes* times);
void  v2_destroy(void* ctx);

// ----------------------------------------------------------------------------
// V3 - V2 + pinned host memory cho truyền dữ liệu (v3_opt.cu). Cùng giao diện với V1/V2.
// ----------------------------------------------------------------------------
void* v3_create(int wA, int hA, int wB, int hB);
int   v3_run(void* ctx, const unsigned char* rgbA, const unsigned char* rgbB,
             PipelineOutput* out, GpuTimes* times);
void  v3_destroy(void* ctx);

#ifdef __cplusplus
}
#endif

#endif // VERSIONS_H