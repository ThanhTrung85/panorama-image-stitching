#ifndef VERSIONS_H
#define VERSIONS_H

#include "common.h"

/* 
 * THIẾT KẾ MỞ RỘNG CUDA:
 * Toàn bộ dữ liệu truyền vào là mảng 1D.
 * - Ảnh Grayscale 1D: index = row * width + col
 * - Ảnh RGB 1D: index = (row * width + col) * 3 + channel
 */

#ifdef __cplusplus
extern "C" {
#endif

// Stage 1: Tiền xử lý (RGB -> Grayscale -> Blur)
void v0_preprocess(unsigned char* img_in_rgb, unsigned char* img_out_gray, int width, int height);

// Stage 2: Phát hiện điểm đặc trưng
// Hàm trả về số lượng keypoint thực tế tìm được (<= max_kpts)
int v0_detect_keypoints(unsigned char* img_gray, int width, int height, Keypoint* out_kpts, int max_kpts);

// Stage 3: Trích xuất đặc trưng
// out_desc là mảng 1D kích thước (num_kpts * DESC_LENGTH)
void v0_compute_descriptors(unsigned char* img_gray, int width, int height, Keypoint* kpts, int num_kpts, unsigned char* out_desc);

// Stage 4: Ghép cặp đặc trưng (Brute-force + Ratio Test)
// Hàm trả về số lượng cặp thực tế khớp nhau
int v0_match_features(unsigned char* descA, int numA, unsigned char* descB, int numB, Match* out_matches, int max_matches);

// Stage 5: Ước lượng Homography (RANSAC)
// out_H là mảng 1D gồm 9 phần tử float (ma trận 3x3 trải phẳng)
void v0_estimate_homography(Keypoint* kptsA, Keypoint* kptsB, Match* matches, int num_matches, float* out_H);

// Stage 6: Uốn cong và Pha trộn (Inverse Warping & Blending)
void v0_warp_and_blend(unsigned char* imgA, int wA, int hA, 
                       unsigned char* imgB, int wB, int hB, 
                       float* H, unsigned char* img_out_panorama, int out_w, int out_h);

// Tiện ích tính kích thước canvas tự động dựa trên phép chiếu H
void v0_compute_canvas(int wA, int hA, int wB, int hB, const float* H,
                       int max_dim,
                       int* out_w, int* out_h, float* off_x, float* off_y);

#ifdef __cplusplus
}
#endif

#endif // VERSIONS_H