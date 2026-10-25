// Author: Nhóm 15 (Chịu trách nhiệm Stage 1 & Stage 5)
// Description: C implementation of 6 image stitching stages for V0 Midterm
// Note: All 2D and 3D arrays are flattened to 1D Row-major order arrays.

#include "versions.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>

// ============================================================================
// HẰNG SỐ VÀ CẤU HÌNH QUY CHUẨN ĐỒ ÁN (ĐỒNG BỘ CHO V0, V1, V2...)
// ============================================================================
#define P_GAUSS_RADIUS   3       // Bán kính lọc 7-tap (2*R + 1 = 7)
#define P_GAUSS_SIGMA    1.4f    // Sigma Gaussian
#define P_RANSAC_ITERS   5000    // 1000 vòng lặp hypotheses
#define P_RANSAC_THRESH  3.0f    // Ngưỡng khoảng cách inlier (3 pixel)
#define P_RNG_SEED       12345u  // Seed cố định cho LCG đảm bảo tính xác định (deterministic)

// Định nghĩa cấu trúc ImagePyramid nội bộ cho Stage 1
#ifndef MAX_PYRAMID_LEVELS
#define MAX_PYRAMID_LEVELS 4
#endif

typedef struct {
    int num_levels;
    int widths[MAX_PYRAMID_LEVELS];
    int heights[MAX_PYRAMID_LEVELS];
    unsigned char* data[MAX_PYRAMID_LEVELS];
} ImagePyramid;

// Mảng 7 trọng số Gaussian số nguyên chuẩn hóa tổng = 256
static const int GAUSS_WT[7] = { 7, 27, 57, 74, 57, 27, 7 };

static inline int ClampInt(int val, int low, int high) {
    if (val < low) return low;
    if (val > high) return high;
    return val;
}

// Bộ sinh số giả ngẫu nhiên LCG (Linear Congruential Generator) xác định
// Đảm bảo cùng seed cho ra đúng chuỗi chỉ số trên mọi hệ điều hành CPU và GPU
static inline uint32_t RandLCG(uint32_t* state) {
    *state = (*state * 1664525u + 1013904223u);
    return *state;
}

// Kiểm tra 3 điểm thẳng hàng bằng định thức (diện tích tam giác x 2)
static inline bool AreCollinear(double x1, double y1, double x2, double y2, double x3, double y3) {
    double cross = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1);
    return fabs(cross) < 1e-4;
}

// Kiểm tra trong 4 điểm có 3 điểm nào thẳng hàng hay không (điều kiện suy biến)
static bool CheckDegenerate(const double pts[4][2]) {
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            for (int k = j + 1; k < 4; ++k) {
                if (AreCollinear(pts[i][0], pts[i][1],
                                 pts[j][0], pts[j][1],
                                 pts[k][0], pts[k][1])) {
                    return true;
                }
            }
        }
    }
    return false;
}

// Khử Gauss giải hệ phương trình tuyến tính A * x = b kích thước 8x8 kèm Partial Pivoting
static bool SolveLinear8x8(double A[8][8], double b[8], double x[8]) {
    const int N = 8;
    for (int col = 0; col < N; ++col) {
        int maxRow = col;
        double maxVal = fabs(A[col][col]);
        for (int row = col + 1; row < N; ++row) {
            double v = fabs(A[row][col]);
            if (v > maxVal) {
                maxVal = v;
                maxRow = row;
            }
        }
        if (maxVal < 1e-12) return false; // Ma trận suy biến

        if (maxRow != col) {
            for (int k = col; k < N; ++k) {
                double tmp = A[col][k];
                A[col][k] = A[maxRow][k];
                A[maxRow][k] = tmp;
            }
            double tmpB = b[col];
            b[col] = b[maxRow];
            b[maxRow] = tmpB;
        }

        for (int row = col + 1; row < N; ++row) {
            double factor = A[row][col] / A[col][col];
            for (int k = col; k < N; ++k) {
                A[row][k] -= factor * A[col][k];
            }
            b[row] -= factor * b[col];
        }
    }

    for (int row = N - 1; row >= 0; --row) {
        double sum = b[row];
        for (int k = row + 1; k < N; ++k) {
            sum -= A[row][k] * x[k];
        }
        if (fabs(A[row][row]) < 1e-12) return false;
        x[row] = sum / A[row][row];
    }
    return true;
}

// Giải DLT (Direct Linear Transform) tìm ma trận Homography 3x3 từ 4 cặp điểm (src -> dst)
// Áp dụng chuẩn hóa tọa độ Hartley (Hartley Normalization) để triệt tiêu số điều kiện xấu và mất mát độ chính xác
static bool SolveDLT4Points(const double src[4][2], const double dst[4][2], double H[9]) {
    if (CheckDegenerate(src) || CheckDegenerate(dst)) {
        return false;
    }

    // 1. Hartley Normalization
    double cx_src = 0.0, cy_src = 0.0;
    double cx_dst = 0.0, cy_dst = 0.0;
    for (int i = 0; i < 4; ++i) {
        cx_src += src[i][0];
        cy_src += src[i][1];
        cx_dst += dst[i][0];
        cy_dst += dst[i][1];
    }
    cx_src *= 0.25; cy_src *= 0.25;
    cx_dst *= 0.25; cy_dst *= 0.25;

    double dist_src = 0.0, dist_dst = 0.0;
    for (int i = 0; i < 4; ++i) {
        double dx_s = src[i][0] - cx_src;
        double dy_s = src[i][1] - cy_src;
        dist_src += sqrt(dx_s * dx_s + dy_s * dy_s);

        double dx_d = dst[i][0] - cx_dst;
        double dy_d = dst[i][1] - cy_dst;
        dist_dst += sqrt(dx_d * dx_d + dy_d * dy_d);
    }
    dist_src *= 0.25;
    dist_dst *= 0.25;

    if (dist_src < 1e-4 || dist_dst < 1e-4) return false;

    double s_src = sqrt(2.0) / dist_src;
    double s_dst = sqrt(2.0) / dist_dst;

    double n_src[4][2], n_dst[4][2];
    for (int i = 0; i < 4; ++i) {
        n_src[i][0] = (src[i][0] - cx_src) * s_src;
        n_src[i][1] = (src[i][1] - cy_src) * s_src;
        n_dst[i][0] = (dst[i][0] - cx_dst) * s_dst;
        n_dst[i][1] = (dst[i][1] - cy_dst) * s_dst;
    }

    double A[8][8] = {{0}};
    double b[8] = {0};
    double sol[8] = {0};

    for (int i = 0; i < 4; ++i) {
        double x = n_src[i][0], y = n_src[i][1];
        double u = n_dst[i][0], v = n_dst[i][1];

        A[2 * i][0] = x;
        A[2 * i][1] = y;
        A[2 * i][2] = 1.0;
        A[2 * i][6] = -u * x;
        A[2 * i][7] = -u * y;
        b[2 * i]    = u;

        A[2 * i + 1][3] = x;
        A[2 * i + 1][4] = y;
        A[2 * i + 1][5] = 1.0;
        A[2 * i + 1][6] = -v * x;
        A[2 * i + 1][7] = -v * y;
        b[2 * i + 1]    = v;
    }

    if (!SolveLinear8x8(A, b, sol)) {
        return false;
    }

    double H_norm[9];
    for (int i = 0; i < 8; ++i) H_norm[i] = sol[i];
    H_norm[8] = 1.0;

    // Denormalize: H = T_dst^-1 * H_norm * T_src
    double M[9];
    M[0] = H_norm[0] * s_src;
    M[1] = H_norm[1] * s_src;
    M[2] = H_norm[0] * (-s_src * cx_src) + H_norm[1] * (-s_src * cy_src) + H_norm[2];

    M[3] = H_norm[3] * s_src;
    M[4] = H_norm[4] * s_src;
    M[5] = H_norm[3] * (-s_src * cx_src) + H_norm[4] * (-s_src * cy_src) + H_norm[5];

    M[6] = H_norm[6] * s_src;
    M[7] = H_norm[7] * s_src;
    M[8] = H_norm[6] * (-s_src * cx_src) + H_norm[7] * (-s_src * cy_src) + H_norm[8];

    double inv_s_dst = 1.0 / s_dst;
    H[0] = inv_s_dst * M[0] + cx_dst * M[6];
    H[1] = inv_s_dst * M[1] + cx_dst * M[7];
    H[2] = inv_s_dst * M[2] + cx_dst * M[8];

    H[3] = inv_s_dst * M[3] + cy_dst * M[6];
    H[4] = inv_s_dst * M[4] + cy_dst * M[7];
    H[5] = inv_s_dst * M[5] + cy_dst * M[8];

    H[6] = M[6];
    H[7] = M[7];
    H[8] = M[8];

    if (fabs(H[8]) > 1e-10) {
        double inv_h8 = 1.0 / H[8];
        for (int i = 0; i < 9; ++i) H[i] *= inv_h8;
    }
    return true;
}

// Kiểm tra tính hợp lệ về mặt hình học của ma trận Homography:
// Bảo đảm không bị lật ngược (đảo lộn), không biến dạng méo mó quá mức, và bảo toàn hình học panorama tự nhiên
static int CheckHomographyValid(const double H[9], double wB, double hB) {
    for (int i = 0; i < 9; ++i) {
        if (!isfinite(H[i])) return 1;
    }

    // 1. Không bị lật gương hoặc đảo chiều (H[0] > 0, H[4] > 0)
    if (H[0] <= 0.20 || H[4] <= 0.20) return 2;

    // 2. Camera panning scale check (cho phép zoom nhẹ hoặc perspective keystoning)
    double sx = sqrt(H[0] * H[0] + H[3] * H[3]);
    double sy = sqrt(H[1] * H[1] + H[4] * H[4]);
    if (sx < 0.60 || sx > 1.60 || sy < 0.60 || sy > 1.60) return 3;
    if (fabs(sx - sy) > 0.40) return 4;

    // 3. Giới hạn độ méo/xoay (Shear): Với camera chụp panorama thông thường, hai trục tọa độ cảm biến vuông góc (dot_axes ~ 0)
    double dot_axes = (H[0] * H[1] + H[3] * H[4]) / (sx * sy);
    if (fabs(dot_axes) > 0.22) return 5; // Góc lệch trục không quá 12 độ
    if (fabs(H[1]) > 0.28 || fabs(H[3]) > 0.28) return 5; // Giới hạn thành phần shear ngang và dọc

    // 4. Định thức affine
    double det_aff = H[0] * H[4] - H[1] * H[3];
    if (det_aff < 0.25 || det_aff > 2.50) return 6;

    // 5. Kiểm tra 4 góc ảnh B khi chiếu sang ảnh A
    double corners[4][2] = {
        { 0.0, 0.0 },
        { wB,  0.0 },
        { wB,  hB  },
        { 0.0, hB  }
    };
    double proj[4][2];

    for (int i = 0; i < 4; ++i) {
        double w = H[6] * corners[i][0] + H[7] * corners[i][1] + H[8];
        if (w < 0.20 || w > 4.0) return 7;
        proj[i][0] = (H[0] * corners[i][0] + H[1] * corners[i][1] + H[2]) / w;
        proj[i][1] = (H[3] * corners[i][0] + H[4] * corners[i][1] + H[5]) / w;
    }

    // 6. Kiểm tra tính lồi và bảo toàn hướng quay (cross product > 0)
    for (int i = 0; i < 4; ++i) {
        int next = (i + 1) % 4;
        int next2 = (i + 2) % 4;
        double dx1 = proj[next][0] - proj[i][0];
        double dy1 = proj[next][1] - proj[i][1];
        double dx2 = proj[next2][0] - proj[next][0];
        double dy2 = proj[next2][1] - proj[next][1];
        double cross = dx1 * dy2 - dy1 * dx2;
        if (cross <= 0.0) return 8;
    }

    // 7. Diện tích tứ giác chiếu
    double area = 0.5 * (
        (proj[0][0]*proj[1][1] - proj[1][0]*proj[0][1]) +
        (proj[1][0]*proj[2][1] - proj[2][0]*proj[1][1]) +
        (proj[2][0]*proj[3][1] - proj[3][0]*proj[2][1]) +
        (proj[3][0]*proj[0][1] - proj[0][0]*proj[3][1])
    );
    double orig_area = wB * hB;
    if (area < 0.20 * orig_area || area > 4.00 * orig_area) return 9;

    return 0; // Hợp lệ
}

static bool IsValidHomography(const double H[9], double wB, double hB) {
    return CheckHomographyValid(H, wB, hB) == 0;
}


typedef struct {
    int idx[4];
} QuadIndices;

// ============================================================================
// STAGE 1: CÁC FUNCTION RIÊNG BIỆT CHO TIỀN XỬ LÝ (PREPROCESS)
// ============================================================================

// Function riêng 1.1: Chuyển ảnh RGB sang Grayscale 1 kênh bằng số nguyên ITU-R BT.601
void v0_stage1_rgb_to_gray(const unsigned char* img_in_rgb, unsigned char* img_out_gray, int width, int height) {
    const size_t npix = (size_t)width * height;
    for (size_t i = 0; i < npix; ++i) {
        int r = img_in_rgb[i * 3 + 0];
        int g = img_in_rgb[i * 3 + 1];
        int b = img_in_rgb[i * 3 + 2];
        // Công thức chuẩn ITU-R BT.601 số nguyên: (77*R + 150*G + 29*B) >> 8
        img_out_gray[i] = (unsigned char)((77 * r + 150 * g + 29 * b) >> 8);
    }
}

// Function riêng 1.2: Lọc mờ Gaussian Blur 1D tách được (Separable Filter: Ngang rồi Dọc) với bộ đệm truyền vào
void v0_stage1_gaussian_blur_preallocated(unsigned char* img_gray, int width, int height, unsigned char* tmp) {
    if (!tmp || !img_gray) return;

    // Giai đoạn 1.2a: Lọc tích chập theo hàng ngang (Horizontal Pass)
    for (int y = 0; y < height; ++y) {
        size_t rowOffset = (size_t)y * width;
        for (int x = 0; x < width; ++x) {
            int acc = 0;
            for (int k = -P_GAUSS_RADIUS; k <= P_GAUSS_RADIUS; ++k) {
                int cx = ClampInt(x + k, 0, width - 1);
                acc += GAUSS_WT[k + P_GAUSS_RADIUS] * (int)img_gray[rowOffset + cx];
            }
            tmp[rowOffset + x] = (unsigned char)((acc + 128) >> 8); // Làm tròn số nguyên
        }
    }

    // Giai đoạn 1.2b: Lọc tích chập theo cột dọc (Vertical Pass)
    for (int y = 0; y < height; ++y) {
        size_t rowOffset = (size_t)y * width;
        for (int x = 0; x < width; ++x) {
            int acc = 0;
            for (int k = -P_GAUSS_RADIUS; k <= P_GAUSS_RADIUS; ++k) {
                int cy = ClampInt(y + k, 0, height - 1);
                acc += GAUSS_WT[k + P_GAUSS_RADIUS] * (int)tmp[(size_t)cy * width + x];
            }
            img_gray[rowOffset + x] = (unsigned char)((acc + 128) >> 8); // Ghi đè vào mảng kết quả
        }
    }
}

// Lọc mờ Gaussian Blur tự động cấp phát bộ đệm trung gian
void v0_stage1_gaussian_blur(unsigned char* img_gray, int width, int height) {
    const size_t npix = (size_t)width * height;
    unsigned char* tmp = (unsigned char*)malloc(npix);
    if (!tmp) return;
    v0_stage1_gaussian_blur_preallocated(img_gray, width, height, tmp);
    free(tmp);
}

// Function chính gọi toàn bộ quy trình Stage 1
// Style tối ưu và mạnh nhất: Grayscale ITU-R BT.601 số nguyên + Gaussian Blur 7-tap tách rời (Separable)
void v0_preprocess(unsigned char* img_in_rgb, unsigned char* img_out_gray, int width, int height) {
    // 1. Chuyển sang Grayscale chuẩn ITU-R BT.601 bằng số nguyên
    v0_stage1_rgb_to_gray(img_in_rgb, img_out_gray, width, height);

    // 2. Làm mượt bằng Gaussian Blur 7-tap tách rời (Separable: Quét ngang rồi quét dọc)
    // Bảo toàn độ đồng nhất gradient cho Harris Detector và thứ tự cường độ sáng cho BRIEF Descriptor
    v0_stage1_gaussian_blur(img_out_gray, width, height);
}

// Function mở rộng 1.5: Gamma Correction - Hiệu chỉnh độ sáng phi tuyến cho ảnh thiếu sáng
void v0_stage1_gamma_correction(const unsigned char* src, unsigned char* dst, int width, int height, float gamma) {
    if (!src || !dst || width <= 0 || height <= 0) return;
    if (gamma <= 0.0f) gamma = 1.0f;

    // Bảng tra LUT 256 phần tử để tối ưu O(1) cho mỗi pixel
    unsigned char lut[256];
    for (int i = 0; i < 256; ++i) {
        float val = powf((float)i / 255.0f, gamma) * 255.0f;
        if (val < 0.0f) val = 0.0f;
        if (val > 255.0f) val = 255.0f;
        lut[i] = (unsigned char)(val + 0.5f);
    }

    const size_t npix = (size_t)width * height;
    for (size_t i = 0; i < npix; ++i) {
        dst[i] = lut[src[i]];
    }
}

// Function mở rộng 1.6: CLAHE (Contrast Limited Adaptive Histogram Equalization)
// Tăng tương phản cục bộ, lấy lại chi tiết vùng tối cho ảnh Challenging không bị cháy sáng
void v0_stage1_clahe(const unsigned char* src, unsigned char* dst, int width, int height, int grid_x, int grid_y, float clip_limit) {
    if (!src || !dst || width <= 0 || height <= 0) return;
    if (grid_x < 2) grid_x = 8;
    if (grid_y < 2) grid_y = 8;
    if (clip_limit < 1.0f) clip_limit = 2.0f;

    int num_tiles = grid_x * grid_y;
    int* cdf = (int*)calloc(num_tiles * 256, sizeof(int));
    if (!cdf) return;

    int tile_w = (width + grid_x - 1) / grid_x;
    int tile_h = (height + grid_y - 1) / grid_y;

    // 1. Tính toán Histogram và CDF cho từng ô (Tile)
    for (int gy = 0; gy < grid_y; ++gy) {
        int y_start = gy * tile_h;
        int y_end = (gy + 1) * tile_h;
        if (y_end > height) y_end = height;
        int cur_th = y_end - y_start;

        for (int gx = 0; gx < grid_x; ++gx) {
            int x_start = gx * tile_w;
            int x_end = (gx + 1) * tile_w;
            if (x_end > width) x_end = width;
            int cur_tw = x_end - x_start;
            int tile_pixels = cur_tw * cur_th;
            if (tile_pixels <= 0) continue;

            int tile_idx = gy * grid_x + gx;
            int hist[256] = {0};

            for (int y = y_start; y < y_end; ++y) {
                size_t offset = (size_t)y * width;
                for (int x = x_start; x < x_end; ++x) {
                    hist[src[offset + x]]++;
                }
            }

            // Clip histogram theo ngưỡng clip_limit
            int clip_val = (int)(clip_limit * tile_pixels / 256.0f);
            if (clip_val < 1) clip_val = 1;

            int excess = 0;
            for (int i = 0; i < 256; ++i) {
                if (hist[i] > clip_val) {
                    excess += hist[i] - clip_val;
                    hist[i] = clip_val;
                }
            }

            // Phân phối lại phần excess đều cho 256 bins
            int bonus = excess / 256;
            int remainder = excess % 256;
            for (int i = 0; i < 256; ++i) {
                hist[i] += bonus;
            }
            for (int i = 0; i < remainder; ++i) {
                hist[i]++;
            }

            // Tính hàm phân phối tích lũy CDF chuẩn hóa về [0, 255]
            int cum = 0;
            int* tile_cdf = &cdf[tile_idx * 256];
            for (int i = 0; i < 256; ++i) {
                cum += hist[i];
                tile_cdf[i] = (cum * 255) / tile_pixels;
                if (tile_cdf[i] > 255) tile_cdf[i] = 255;
            }
        }
    }

    // 2. Nội suy song tuyến tính (Bilinear Interpolation) cho từng pixel
    for (int y = 0; y < height; ++y) {
        float fy = ((float)y / tile_h) - 0.5f;
        int gy1 = (int)floorf(fy);
        int gy2 = gy1 + 1;
        float ty = fy - gy1;

        if (gy1 < 0) { gy1 = 0; gy2 = 0; ty = 0.0f; }
        if (gy2 >= grid_y) { gy2 = grid_y - 1; gy1 = gy2; ty = 0.0f; }

        size_t row_offset = (size_t)y * width;

        for (int x = 0; x < width; ++x) {
            float fx = ((float)x / tile_w) - 0.5f;
            int gx1 = (int)floorf(fx);
            int gx2 = gx1 + 1;
            float tx = fx - gx1;

            if (gx1 < 0) { gx1 = 0; gx2 = 0; tx = 0.0f; }
            if (gx2 >= grid_x) { gx2 = grid_x - 1; gx1 = gx2; tx = 0.0f; }

            int v = src[row_offset + x];

            int cdf11 = cdf[(gy1 * grid_x + gx1) * 256 + v];
            int cdf12 = cdf[(gy1 * grid_x + gx2) * 256 + v];
            int cdf21 = cdf[(gy2 * grid_x + gx1) * 256 + v];
            int cdf22 = cdf[(gy2 * grid_x + gx2) * 256 + v];

            float top = (1.0f - tx) * cdf11 + tx * cdf12;
            float bot = (1.0f - tx) * cdf21 + tx * cdf22;
            int final_val = (int)roundf((1.0f - ty) * top + ty * bot);

            if (final_val < 0) final_val = 0;
            if (final_val > 255) final_val = 255;

            dst[row_offset + x] = (unsigned char)final_val;
        }
    }

    free(cdf);
}

// Function mở rộng 1.7: Bilateral Filter - Lọc giảm nhiễu bảo toàn biên cạnh lá/cây cối
void v0_stage1_bilateral_filter(const unsigned char* src, unsigned char* dst, int width, int height, int radius, float sigma_s, float sigma_r) {
    if (!src || !dst || width <= 0 || height <= 0) return;
    if (radius < 1) radius = 3;
    if (sigma_s <= 0.0f) sigma_s = 3.0f;
    if (sigma_r <= 0.0f) sigma_r = 25.0f;

    int diam = 2 * radius + 1;
    float* spatial_w = (float*)malloc(diam * diam * sizeof(float));
    if (!spatial_w) return;

    float two_sigma_s_sq = 2.0f * sigma_s * sigma_s;
    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            float dist_sq = (float)(dx * dx + dy * dy);
            spatial_w[(dy + radius) * diam + (dx + radius)] = expf(-dist_sq / two_sigma_s_sq);
        }
    }

    float range_w[256];
    float two_sigma_r_sq = 2.0f * sigma_r * sigma_r;
    for (int diff = 0; diff < 256; ++diff) {
        range_w[diff] = expf(-(float)(diff * diff) / two_sigma_r_sq);
    }

    for (int y = 0; y < height; ++y) {
        size_t row_offset = (size_t)y * width;
        for (int x = 0; x < width; ++x) {
            int center_val = src[row_offset + x];
            float sum_val = 0.0f;
            float sum_weight = 0.0f;

            for (int dy = -radius; dy <= radius; ++dy) {
                int ny = ClampInt(y + dy, 0, height - 1);
                size_t n_offset = (size_t)ny * width;
                int sp_row = (dy + radius) * diam;

                for (int dx = -radius; dx <= radius; ++dx) {
                    int nx = ClampInt(x + dx, 0, width - 1);
                    int n_val = src[n_offset + nx];
                    int diff = abs(n_val - center_val);

                    float w = spatial_w[sp_row + (dx + radius)] * range_w[diff];
                    sum_val += w * (float)n_val;
                    sum_weight += w;
                }
            }

            int out_val = (int)roundf(sum_val / sum_weight);
            if (out_val < 0) out_val = 0;
            if (out_val > 255) out_val = 255;
            dst[row_offset + x] = (unsigned char)out_val;
        }
    }

    free(spatial_w);
}

// Function riêng 1.3: Hạ mẫu (Downsample) 2x lấy mẫu điểm chẵn sau khi làm mượt
static void Downsample2x(const unsigned char* src, int sw, int sh, unsigned char* dst, int dw, int dh) {
    for (int dy = 0; dy < dh; ++dy) {
        int sy = dy * 2;
        if (sy >= sh) sy = sh - 1;
        for (int dx = 0; dx < dw; ++dx) {
            int sx = dx * 2;
            if (sx >= sw) sx = sw - 1;
            dst[dy * dw + dx] = src[sy * sw + sx];
        }
    }
}

// Function riêng 1.4: Xây dựng Gaussian Image Pyramid đa tầng (Level 0, Level 1, Level 2, ...)
void v0_stage1_build_pyramid(const unsigned char* img_in_gray, int width, int height, ImagePyramid* pyr, int levels) {
    if (levels > MAX_PYRAMID_LEVELS) levels = MAX_PYRAMID_LEVELS;
    if (levels < 1) levels = 1;

    pyr->num_levels = levels;
    pyr->widths[0] = width;
    pyr->heights[0] = height;
    pyr->data[0] = (unsigned char*)malloc((size_t)width * height);
    if (pyr->data[0]) {
        memcpy(pyr->data[0], img_in_gray, (size_t)width * height);
    }

    for (int l = 1; l < levels; ++l) {
        int prev_w = pyr->widths[l - 1];
        int prev_h = pyr->heights[l - 1];
        int cur_w = prev_w / 2;
        int cur_h = prev_h / 2;
        if (cur_w < 4 || cur_h < 4) {
            pyr->num_levels = l;
            break;
        }

        pyr->widths[l] = cur_w;
        pyr->heights[l] = cur_h;
        pyr->data[l] = (unsigned char*)malloc((size_t)cur_w * cur_h);
        if (!pyr->data[l]) {
            pyr->num_levels = l;
            break;
        }

        // Tạo bản copy của tầng trước để lọc Gaussian rồi downsample
        unsigned char* tmp = (unsigned char*)malloc((size_t)prev_w * prev_h);
        if (!tmp) break;
        memcpy(tmp, pyr->data[l - 1], (size_t)prev_w * prev_h);
        v0_stage1_gaussian_blur(tmp, prev_w, prev_h);

        Downsample2x(tmp, prev_w, prev_h, pyr->data[l], cur_w, cur_h);
        free(tmp);
    }
}

// Function giải phóng bộ nhớ của Gaussian Image Pyramid
void v0_stage1_free_pyramid(ImagePyramid* pyr) {
    for (int l = 0; l < pyr->num_levels; ++l) {
        if (pyr->data[l]) {
            free(pyr->data[l]);
            pyr->data[l] = NULL;
        }
    }
    pyr->num_levels = 0;
}

// ============================================================================
// STAGE 2: KEYPOINT DETECTION (Harris Corner Detector)
// ============================================================================
// Hàm phụ (helper function) để thực hiện làm mờ Gaussian cho mảng số thực float
void helper_gaussian_blur_float(float* img_in, float* img_out, int width, int height) {
    // Sử dụng bộ lọc Gaussian 3x3 đơn giản
    float kernel[3][3] = {
        {1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f},
        {2.0f/16.0f, 4.0f/16.0f, 2.0f/16.0f},
        {1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f}
    };

    // Quét qua các điểm bên trong (bỏ qua viền độ dày 1) để tránh tràn bộ nhớ
    for (int row = 1; row < height - 1; row++) {
        for (int col = 1; col < width - 1; col++) {
            float sum = 0.0f;
            
            // Quét qua cửa sổ 3x3 lân cận
            for (int i = -1; i <= 1; i++) {
                for (int j = -1; j <= 1; j++) {
                    int neighbor_idx = (row + i) * width + (col + j);
                    sum += img_in[neighbor_idx] * kernel[i + 1][j + 1];
                }
            }
            int idx = row * width + col;
            img_out[idx] = sum;
        }
    }
}

// Hàm so sánh dùng cho qsort (Sắp xếp Keypoint theo response giảm dần để lấy Top-K)
static int compare_keypoints(const void* a, const void* b) {
    const Keypoint* kp1 = (const Keypoint*)a;
    const Keypoint* kp2 = (const Keypoint*)b;
    if (kp1->response < kp2->response) return 1;
    if (kp1->response > kp2->response) return -1;
    return 0;
}

// Thuật toán Harris Corner Detector với cơ chế chọn Top-K điểm mạnh nhất
int v0_detect_keypoints(unsigned char* img_gray, int width, int height, Keypoint* out_kpts, int max_kpts) {
    int kpt_count = 0;
    int num_pixels = width * height;

    // 1. Cấp phát bộ nhớ cho các mảng phụ 
    float* Ixx = (float*)calloc(num_pixels, sizeof(float));
    float* Iyy = (float*)calloc(num_pixels, sizeof(float));
    float* Ixy = (float*)calloc(num_pixels, sizeof(float));
    float* Sxx = (float*)calloc(num_pixels, sizeof(float));
    float* Syy = (float*)calloc(num_pixels, sizeof(float));
    float* Sxy = (float*)calloc(num_pixels, sizeof(float));
    float* R   = (float*)calloc(num_pixels, sizeof(float));

    // Mảng tạm thời để lưu TẤT CẢ các điểm cực đại cục bộ thỏa mãn (để sau đó lấy Top-K)
    Keypoint* temp_kpts = (Keypoint*)malloc(num_pixels * sizeof(Keypoint));
    int temp_count = 0;

    if (!temp_kpts || !Ixx || !Iyy || !Ixy || !Sxx || !Syy || !Sxy || !R) {
        if (temp_kpts) free(temp_kpts);
        if (Ixx) free(Ixx); if (Iyy) free(Iyy); if (Ixy) free(Ixy);
        if (Sxx) free(Sxx); if (Syy) free(Syy); if (Sxy) free(Sxy);
        if (R) free(R);
        return 0;
    }

    // 2. Tính đạo hàm Gradients và các ma trận thành phần
    // Bỏ qua viền 1 pixel để tránh lỗi bộ nhớ
    for (int row = 1; row < height - 1; row++) {
        for (int col = 1; col < width - 1; col++) {
            int idx = row * width + col;
            
            // Toán tử Sobel cơ bản [-1, 0, 1]
            float Ix = (float)(img_gray[row * width + (col + 1)] - img_gray[row * width + (col - 1)]);
            float Iy = (float)(img_gray[(row + 1) * width + col] - img_gray[(row - 1) * width + col]);

            Ixx[idx] = Ix * Ix;
            Iyy[idx] = Iy * Iy;
            Ixy[idx] = Ix * Iy;
        }
    }

    // 3. Làm mờ Gaussian trên các ma trận thành phần
    helper_gaussian_blur_float(Ixx, Sxx, width, height);
    helper_gaussian_blur_float(Iyy, Syy, width, height);
    helper_gaussian_blur_float(Ixy, Sxy, width, height);

    // 4. Tính Harris Response R
    float k = 0.04f; // Hằng số thực nghiệm Harris
    for (int row = 0; row < height; row++) {
        for (int col = 0; col < width; col++) {
            int idx = row * width + col;
            float det = (Sxx[idx] * Syy[idx]) - (Sxy[idx] * Sxy[idx]);
            float trace = Sxx[idx] + Syy[idx];
            R[idx] = det - k * (trace * trace);
        }
    }

    // 5. Thresholding và Triệt tiêu cực đại cục bộ (NMS)
    float threshold = 10000.0f; // Ngưỡng thực nghiệm tối ưu
    
    // Bỏ qua viền 1 pixel để dùng được cửa sổ 3x3 kiểm tra NMS
    for (int row = 1; row < height - 1; row++) {
        for (int col = 1; col < width - 1; col++) {
            int idx = row * width + col;
            
            if (R[idx] > threshold) {
                int is_local_max = 1; // Giả sử là lớn nhất
                
                // So sánh với 8 điểm lân cận
                for (int i = -1; i <= 1; i++) {
                    for (int j = -1; j <= 1; j++) {
                        if (i == 0 && j == 0) continue; // Bỏ qua chính nó
                        
                        int neighbor_idx = (row + i) * width + (col + j);
                        if (R[neighbor_idx] > R[idx]) {
                            is_local_max = 0;
                            break; // Dừng sớm vì đã tìm thấy điểm mạnh hơn
                        }
                    }
                    if (is_local_max == 0) break;
                }

                // Nếu là cực đại cục bộ, lưu vào mảng tạm để xếp hạng
                if (is_local_max == 1) {
                    temp_kpts[temp_count].x = (float)col;
                    temp_kpts[temp_count].y = (float)row;
                    temp_kpts[temp_count].response = R[idx];
                    temp_count++;
                }
            }
        }
    }

    // 6. Sắp xếp và chọn Top-K điểm có độ phản ứng (Response) mạnh nhất toàn ảnh
    if (temp_count > 0) {
        qsort(temp_kpts, temp_count, sizeof(Keypoint), compare_keypoints);
    }
    
    // Chỉ lấy tối đa max_kpts điểm tốt nhất cho đầu ra
    kpt_count = (temp_count < max_kpts) ? temp_count : max_kpts;
    for (int i = 0; i < kpt_count; i++) {
        out_kpts[i] = temp_kpts[i];
    }

    // 7. Giải phóng bộ nhớ tạm (giải phóng cả temp_kpts)
    free(temp_kpts);
    free(Ixx); free(Iyy); free(Ixy);
    free(Sxx); free(Syy); free(Sxy);
    free(R);

    return kpt_count; // Trả về số lượng thực tế tìm được
}

// ============================================================================
// STAGE 3: COMPUTE DESCRIPTORS (BRIEF)
// ============================================================================
#define BRIEF_PATCH_RADIUS 8
#define BRIEF_COMPARISONS (DESC_LENGTH * 8)
#define MATCH_RATIO_THRESHOLD 0.80f

static int clamp_int(int value, int lower, int upper) {
    if (value < lower) {
        return lower;
    }
    if (value > upper) {
        return upper;
    }
    return value;
}

static unsigned int brief_random(unsigned int* state) {
    *state = *state * 1664525u + 1013904223u;
    return *state;
}

static void brief_pair(int comparison, int* ax, int* ay, int* bx, int* by) {
    static int initialized = 0;
    static int pattern_a[BRIEF_COMPARISONS][2];
    static int pattern_b[BRIEF_COMPARISONS][2];
    static unsigned int state = 0x14159265u;
    int i;

    if (!initialized) {
        for (i = 0; i < BRIEF_COMPARISONS; ++i) {
            pattern_a[i][0] = (int)(brief_random(&state) % (2 * BRIEF_PATCH_RADIUS + 1)) - BRIEF_PATCH_RADIUS;
            pattern_a[i][1] = (int)(brief_random(&state) % (2 * BRIEF_PATCH_RADIUS + 1)) - BRIEF_PATCH_RADIUS;
            pattern_b[i][0] = (int)(brief_random(&state) % (2 * BRIEF_PATCH_RADIUS + 1)) - BRIEF_PATCH_RADIUS;
            pattern_b[i][1] = (int)(brief_random(&state) % (2 * BRIEF_PATCH_RADIUS + 1)) - BRIEF_PATCH_RADIUS;
        }
        initialized = 1;
    }

    *ax = pattern_a[comparison][0];
    *ay = pattern_a[comparison][1];
    *bx = pattern_b[comparison][0];
    *by = pattern_b[comparison][1];
}

void v0_compute_descriptors(unsigned char* img_gray, int width, int height, Keypoint* kpts, int num_kpts, unsigned char* out_desc) {
    int keypoint_index;

    if (img_gray == NULL || kpts == NULL || out_desc == NULL ||
        width <= 0 || height <= 0 || num_kpts <= 0) {
        return;
    }

    for (keypoint_index = 0; keypoint_index < num_kpts; ++keypoint_index) {
        int comparison;
        int base_x = (int)lroundf(kpts[keypoint_index].x);
        int base_y = (int)lroundf(kpts[keypoint_index].y);
        unsigned char* descriptor = out_desc + keypoint_index * DESC_LENGTH;
        memset(descriptor, 0, DESC_LENGTH);

        int patch_scale = (width >= 1600) ? 2 : 1;
        for (comparison = 0; comparison < BRIEF_COMPARISONS; ++comparison) {
            int ax;
            int ay;
            int bx;
            int by;
            int first_x;
            int first_y;
            int second_x;
            int second_y;
            unsigned char first_value;
            unsigned char second_value;

            brief_pair(comparison, &ax, &ay, &bx, &by);

            first_x = clamp_int(base_x + ax * patch_scale, 0, width - 1);
            first_y = clamp_int(base_y + ay * patch_scale, 0, height - 1);
            second_x = clamp_int(base_x + bx * patch_scale, 0, width - 1);
            second_y = clamp_int(base_y + by * patch_scale, 0, height - 1);
            first_value = img_gray[first_y * width + first_x];
            second_value = img_gray[second_y * width + second_x];

            if (first_value < second_value) {
                descriptor[comparison / 8] |=
                    (unsigned char)(1u << (comparison % 8));
            } else {
                descriptor[comparison / 8] &=
                    (unsigned char)~(1u << (comparison % 8));
            }
        }
    }
}

// ============================================================================
// STAGE 4: MATCH FEATURES (Hamming Brute-Force Matcher + Lowe's Ratio Test)
// ============================================================================
static int hamming_distance(const unsigned char* first, const unsigned char* second) {
    int distance = 0;
    int byte_index;

    for (byte_index = 0; byte_index < DESC_LENGTH; ++byte_index) {
        unsigned char value = (unsigned char)(first[byte_index] ^ second[byte_index]);
        while (value != 0) {
            distance += (int)(value & 1u);
            value = (unsigned char)(value >> 1);
        }
    }

    return distance;
}

int v0_match_features(unsigned char* descA, int numA, unsigned char* descB, int numB, Match* out_matches, int max_matches) {
    int match_count = 0;

    if (descA == NULL || descB == NULL || out_matches == NULL ||
        numA <= 0 || numB <= 0 || max_matches <= 0) {
        return 0;
    }

    // Cấp phát mảng tạm hỗ trợ Cross-Check (Mutual Nearest Neighbor)
    int* match_A_to_B = (int*)malloc(sizeof(int) * numA);
    int* dist_A_to_B = (int*)malloc(sizeof(int) * numA);
    int* best_for_B = (int*)malloc(sizeof(int) * numB);
    int* best_dist_B = (int*)malloc(sizeof(int) * numB);

    if (!match_A_to_B || !dist_A_to_B || !best_for_B || !best_dist_B) {
        if (match_A_to_B) free(match_A_to_B);
        if (dist_A_to_B) free(dist_A_to_B);
        if (best_for_B) free(best_for_B);
        if (best_dist_B) free(best_dist_B);
        return 0;
    }

    for (int j = 0; j < numB; ++j) {
        best_for_B[j] = -1;
        best_dist_B[j] = DESC_LENGTH * 8 + 1;
    }
    for (int i = 0; i < numA; ++i) {
        match_A_to_B[i] = -1;
        dist_A_to_B[i] = DESC_LENGTH * 8 + 1;
    }

    // Pass 1: Tìm best & second-best cho A -> B (Lowe's test), đồng thời cập nhật best cho B -> A (Symmetric)
    for (int query_index = 0; query_index < numA; ++query_index) {
        int best_index = -1;
        int best_distance = DESC_LENGTH * 8 + 1;
        int second_best_distance = DESC_LENGTH * 8 + 1;
        const unsigned char* query_descriptor = descA + query_index * DESC_LENGTH;

        for (int train_index = 0; train_index < numB; ++train_index) {
            int distance = hamming_distance(
                query_descriptor,
                descB + train_index * DESC_LENGTH
            );

            // Cập nhật cho hướng A -> B
            if (distance < best_distance) {
                second_best_distance = best_distance;
                best_distance = distance;
                best_index = train_index;
            } else if (distance < second_best_distance) {
                second_best_distance = distance;
            }

            // Đồng thời cập nhật best cho hướng B -> A (không phát sinh thêm phép tính khoảng cách)
            if (distance < best_dist_B[train_index]) {
                best_dist_B[train_index] = distance;
                best_for_B[train_index] = query_index;
            }
        }

        // Lọc Lowe's ratio test cho hướng A -> B
        if (best_index >= 0 && second_best_distance > 0 &&
            (float)best_distance < MATCH_RATIO_THRESHOLD * (float)second_best_distance) {
            match_A_to_B[query_index] = best_index;
            dist_A_to_B[query_index] = best_distance;
        }
    }

    // Pass 2: Cross-Check (Mutual Best Match)
    // Chỉ chấp nhận nếu A_i chọn B_j VÀ B_j cũng chọn A_i là điểm gần nhất
    for (int query_index = 0; query_index < numA && match_count < max_matches; ++query_index) {
        int train_index = match_A_to_B[query_index];
        if (train_index >= 0) {
            if (best_for_B[train_index] == query_index) {
                out_matches[match_count].queryIdx = query_index;
                out_matches[match_count].trainIdx = train_index;
                out_matches[match_count].distance = (float)dist_A_to_B[query_index];
                ++match_count;
            }
        }
    }

    // Fallback an toàn: Nếu do điều kiện đối xứng quá khắt khe mà số match < 8,
    // sử dụng lại toàn bộ tập match từ Lowe's test 1 chiều để PROSAC không bị thiếu điểm
    if (match_count < 8) {
        match_count = 0;
        for (int query_index = 0; query_index < numA && match_count < max_matches; ++query_index) {
            int train_index = match_A_to_B[query_index];
            if (train_index >= 0) {
                out_matches[match_count].queryIdx = query_index;
                out_matches[match_count].trainIdx = train_index;
                out_matches[match_count].distance = (float)dist_A_to_B[query_index];
                ++match_count;
            }
        }
    }

    free(match_A_to_B);
    free(dist_A_to_B);
    free(best_for_B);
    free(best_dist_B);

    return match_count;
}

// ============================================================================
// STAGE 5: CÁC FUNCTION RIÊNG BIỆT CHO RANSAC HOMOGRAPHY
// ============================================================================

// Function riêng 5.1: Sinh trước danh sách 1000 hypotheses gồm 4 chỉ số cặp match ngẫu nhiên
void v0_stage5_generate_hypotheses(QuadIndices* hypotheses, int num_matches, int iters, uint32_t seed) {
    uint32_t rng = seed;
    for (int iter = 0; iter < iters; ++iter) {
        int picked = 0;
        while (picked < 4) {
            int cand = (int)(RandLCG(&rng) % (uint32_t)num_matches);
            bool dup = false;
            for (int k = 0; k < picked; ++k) {
                if (hypotheses[iter].idx[k] == cand) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                hypotheses[iter].idx[picked++] = cand;
            }
        }
    }
}

// Function riêng 5.2: Chiếu điểm từ ảnh B sang ảnh A (pA ~ H * pB) và đếm số Inliers
int v0_stage5_count_inliers(const Keypoint* kptsA, const Keypoint* kptsB, 
                           const Match* matches, int num_matches, 
                           const double H[9], double threshSq) {
    int curInliers = 0;
    for (int j = 0; j < num_matches; ++j) {
        const Match* m = &matches[j];
        double xb = (double)kptsB[m->trainIdx].x;
        double yb = (double)kptsB[m->trainIdx].y;
        double xa = (double)kptsA[m->queryIdx].x;
        double ya = (double)kptsA[m->queryIdx].y;

        double w = H[6] * xb + H[7] * yb + H[8];
        if (fabs(w) < 1e-7) continue;

        double u = (H[0] * xb + H[1] * yb + H[2]) / w;
        double v = (H[3] * xb + H[4] * yb + H[5]) / w;

        double dx = u - xa;
        double dy = v - ya;
        double distSq = dx * dx + dy * dy;

        if (distSq <= threshSq) {
            curInliers++;
        }
    }
    return curInliers;
}

// Forward declaration
void v0_stage5_estimate_homography_prosac(Keypoint* kptsA, Keypoint* kptsB, Match* matches, int num_matches, float* out_H, int max_iters);


// Hàm so sánh dùng qsort sắp xếp match theo thứ tự khoảng cách tăng dần (Ranking)
static int CompareMatchesAsc(const void* a, const void* b) {
    const Match* ma = (const Match*)a;
    const Match* mb = (const Match*)b;
    if (ma->distance < mb->distance) return -1;
    if (ma->distance > mb->distance) return 1;
    return 0;
}

// Function riêng 5.3: Ước lượng Homography bằng PROSAC (Progressive Sample Consensus dựa trên Match Ranking)
void v0_stage5_estimate_homography_prosac(Keypoint* kptsA, Keypoint* kptsB, Match* matches, int num_matches, float* out_H, int max_iters) {
    // Khởi tạo ma trận đơn vị 3x3
    out_H[0] = 1.0f; out_H[1] = 0.0f; out_H[2] = 0.0f;
    out_H[3] = 0.0f; out_H[4] = 1.0f; out_H[5] = 0.0f;
    out_H[6] = 0.0f; out_H[7] = 0.0f; out_H[8] = 1.0f;

    if (num_matches < 4) return;
    if (max_iters <= 0) max_iters = P_RANSAC_ITERS;

    // 1. Sắp xếp matches theo chất lượng (ranking theo khoảng cách tăng dần)
    Match* sorted_matches = (Match*)malloc(sizeof(Match) * num_matches);
    if (!sorted_matches) return;
    memcpy(sorted_matches, matches, sizeof(Match) * num_matches);
    qsort(sorted_matches, num_matches, sizeof(Match), CompareMatchesAsc);

    // Ước lượng kích thước ảnh B từ tọa độ keypoints
    double max_xB = 1000.0, max_yB = 1000.0;
    for (int i = 0; i < num_matches; ++i) {
        int idx = sorted_matches[i].trainIdx;
        if ((double)kptsB[idx].x > max_xB) max_xB = (double)kptsB[idx].x;
        if ((double)kptsB[idx].y > max_yB) max_yB = (double)kptsB[idx].y;
    }
    double approx_wB = max_xB + 30.0;
    double approx_hB = max_yB + 30.0;

    uint32_t rng = (uint32_t)P_RNG_SEED;
    double thresh = (max_xB >= 2000.0) ? 5.5 : ((max_xB >= 1000.0) ? 4.5 : 3.5);
    const double threshSq = thresh * thresh;
    int bestInliers = 0;
    double bestH[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };

    int pool_size = 4;
    int iters_for_pool = (max_iters / num_matches > 0) ? (max_iters / num_matches) : 1;

    for (int iter = 0; iter < max_iters; ++iter) {
        if (iter > 0 && (iter % iters_for_pool == 0) && pool_size < num_matches) {
            pool_size++;
        }

        int sample_idx[4];
        if (pool_size > 4) {
            sample_idx[3] = pool_size - 1;
            int picked = 0;
            while (picked < 3) {
                int cand = (int)(RandLCG(&rng) % (uint32_t)(pool_size - 1));
                bool dup = false;
                for (int k = 0; k < picked; ++k) {
                    if (sample_idx[k] == cand) { dup = true; break; }
                }
                if (!dup) sample_idx[picked++] = cand;
            }
        } else {
            sample_idx[0] = 0; sample_idx[1] = 1; sample_idx[2] = 2; sample_idx[3] = 3;
        }

        double srcPts[4][2], dstPts[4][2];
        for (int k = 0; k < 4; ++k) {
            const Match* m = &sorted_matches[sample_idx[k]];
            const Keypoint* pB = &kptsB[m->trainIdx];
            const Keypoint* pA = &kptsA[m->queryIdx];
            srcPts[k][0] = (double)pB->x; srcPts[k][1] = (double)pB->y;
            dstPts[k][0] = (double)pA->x; dstPts[k][1] = (double)pA->y;
        }

        double curH[9];
        if (SolveDLT4Points(srcPts, dstPts, curH)) {
            if (IsValidHomography(curH, approx_wB, approx_hB)) {
                int curInliers = v0_stage5_count_inliers(kptsA, kptsB, sorted_matches, num_matches, curH, threshSq);
                if (curInliers > bestInliers) {
                    bestInliers = curInliers;
                    memcpy(bestH, curH, sizeof(curH));
                    if (bestInliers >= (int)(0.80 * num_matches)) break;
                }
            }
        }
    }

    free(sorted_matches);

    printf("Stage 5 PROSAC: bestInliers = %d / %d matches\n", bestInliers, num_matches);
    int min_required_inliers = 10;
    if (min_required_inliers > (int)(0.06 * num_matches)) {
        min_required_inliers = (int)(0.06 * num_matches);
    }
    if (min_required_inliers < 6) min_required_inliers = 6;
    if (num_matches < 6) min_required_inliers = 4;

    if (bestInliers >= min_required_inliers) {
        for (int i = 0; i < 9; ++i) {
            out_H[i] = (float)bestH[i];
        }
    } else {
        printf("Stage 5 PROSAC: Warning: inliers (%d) below threshold (%d). Fallback to Identity.\n", bestInliers, min_required_inliers);
        out_H[0] = 1.0f; out_H[1] = 0.0f; out_H[2] = 0.0f;
        out_H[3] = 0.0f; out_H[4] = 1.0f; out_H[5] = 0.0f;
        out_H[6] = 0.0f; out_H[7] = 0.0f; out_H[8] = 1.0f;
    }
}

// Function chính gọi toàn bộ quy trình Stage 5 RANSAC / PROSAC
void v0_estimate_homography(Keypoint* kptsA, Keypoint* kptsB, Match* matches, int num_matches, float* out_H) {
    v0_stage5_estimate_homography_prosac(kptsA, kptsB, matches, num_matches, out_H, P_RANSAC_ITERS);
}

// ============================================================================
// STAGE 6: WARP AND BLEND (Inverse Warping & Average Blending)
// ============================================================================
void helper_invert_3x3(float* H, float* H_inv) {
    // Tính định thức (Determinant)
    float det = H[0]*(H[4]*H[8] - H[5]*H[7]) 
              - H[1]*(H[3]*H[8] - H[5]*H[6]) 
              + H[2]*(H[3]*H[7] - H[4]*H[6]);
              
    // Nếu định thức quá nhỏ (ma trận suy biến), fallback về ma trận đơn vị
    if (fabsf(det) < 1e-6f) {
        for(int i = 0; i < 9; i++) H_inv[i] = (i % 4 == 0) ? 1.0f : 0.0f;
        return;
    }
    
    float invdet = 1.0f / det;
    
    // Tính ma trận phụ hợp và nhân với 1/det
    H_inv[0] = (H[4]*H[8] - H[5]*H[7]) * invdet;
    H_inv[1] = (H[2]*H[7] - H[1]*H[8]) * invdet;
    H_inv[2] = (H[1]*H[5] - H[2]*H[4]) * invdet;
    H_inv[3] = (H[5]*H[6] - H[3]*H[8]) * invdet;
    H_inv[4] = (H[0]*H[8] - H[2]*H[6]) * invdet;
    H_inv[5] = (H[2]*H[3] - H[0]*H[5]) * invdet;
    H_inv[6] = (H[3]*H[7] - H[4]*H[6]) * invdet;
    H_inv[7] = (H[1]*H[6] - H[0]*H[7]) * invdet;
    H_inv[8] = (H[0]*H[4] - H[1]*H[3]) * invdet;
}

// Hàm phụ 2: Bilinear Interpolation
// Giúp lấy màu mượt mà khi tọa độ (x, y) là số thực.
void helper_bilinear_interpolate(unsigned char* img, int w, int h, float x, float y, unsigned char* out_color) {
    int x1 = (int)x;
    int y1 = (int)y;
    int x2 = x1 + 1;
    int y2 = y1 + 1;

    // Xử lý tràn viền an toàn
    x2 = (x2 < w) ? x2 : x1;
    y2 = (y2 < h) ? y2 : y1;

    float a = x - x1;
    float b = y - y1;

    for (int c = 0; c < 3; c++) {
        // Lấy màu của 4 điểm nguyên lân cận (truy cập mảng 1D 3 kênh màu)
        float p1 = img[(y1 * w + x1) * 3 + c];
        float p2 = img[(y1 * w + x2) * 3 + c];
        float p3 = img[(y2 * w + x1) * 3 + c];
        float p4 = img[(y2 * w + x2) * 3 + c];

        // Công thức lai ghép nội suy
        float val = (1 - a) * (1 - b) * p1 + a * (1 - b) * p2 + (1 - a) *   b   * p3 + a *   b   * p4;
                        
        out_color[c] = (unsigned char)val;
    }
}

// Warp and Blend by average blending method
void v0_warp_and_blend(unsigned char* imgA_rgb, int wA, int hA, 
                       unsigned char* imgB_rgb, int wB, int hB, 
                       float* H, unsigned char* img_out_panorama, int out_w, int out_h) {
    if (!imgA_rgb || !imgB_rgb || !H || !img_out_panorama || out_w <= 0 || out_h <= 0) return;

    // 1. Tìm ma trận nghịch đảo H^-1
    float H_inv[9];
    helper_invert_3x3(H, H_inv);

    // 2. Tính toán hộp bao (Bounding Box) mở rộng của đa giác ảnh ghép (Image A + Image B)
    // Chiếu 4 góc của ảnh B sang hệ tọa độ của ảnh A
    float cornersB[4][2] = {
        { 0.0f, 0.0f },
        { (float)wB, 0.0f },
        { (float)wB, (float)hB },
        { 0.0f, (float)hB }
    };

    float min_x = 0.0f, max_x = (float)wA;
    float min_y = 0.0f, max_y = (float)hA;
    bool valid_proj = true;

    for (int i = 0; i < 4; ++i) {
        float wb = H[6] * cornersB[i][0] + H[7] * cornersB[i][1] + H[8];
        if (fabsf(wb) < 1e-4f) {
            valid_proj = false;
            break;
        }
        float xb = (H[0] * cornersB[i][0] + H[1] * cornersB[i][1] + H[2]) / wb;
        float yb = (H[3] * cornersB[i][0] + H[4] * cornersB[i][1] + H[5]) / wb;

        if (xb < min_x) min_x = xb;
        if (xb > max_x) max_x = xb;
        if (yb < min_y) min_y = yb;
        if (yb > max_y) max_y = yb;
    }

    // Căn chỉnh không gian tọa độ tham chiếu (Reference Frame Alignment):
    // Ảnh A là ảnh quy chiếu chuẩn, bắt đầu tại tọa độ y=0
    // - Trục X: Nếu ảnh B nằm ở bên trái (min_x < 0), dời cả 2 ảnh sang phải để B bắt đầu tại x=0.
    //           Nếu ảnh B nằm bên phải (min_x >= 0), offset_x = 0 (ảnh A bắt đầu ngay tại x=0).
    float offset_x = (min_x < -5.0f) ? -min_x : 0.0f;

    // - Trục Y: Cố định ảnh A khớp với đỉnh canvas (offset_y = 0.0f) để không bao giờ bị cắt xén
    //           hoặc để lại vệt đen nhân tạo ở đỉnh ảnh.
    //           Nếu canvas cao hơn ảnh A (out_h > hA), căn giữa theo chiều dọc.
    float offset_y = 0.0f;
    if (out_h > hA) {
        offset_y = (float)(out_h - hA) * 0.5f;
    }

    // 3. Quét qua toàn bộ điểm ảnh của bức ảnh Panorama đầu ra
    for (int y = 0; y < out_h; y++) {
        float ref_y = (float)y - offset_y;
        int iy_A = (int)lroundf(ref_y);

        for (int x = 0; x < out_w; x++) {
            int out_idx = (y * out_w + x) * 3;
            float ref_x = (float)x - offset_x;
            int ix_A = (int)lroundf(ref_x);

            // ẢNH A Reference Image
            unsigned char colorA[3] = {0, 0, 0};
            int in_A = 0; // Cờ đánh dấu điểm này có nằm trong ảnh A không
            
            if (ix_A >= 0 && ix_A < wA && iy_A >= 0 && iy_A < hA) {
                int a_idx = (iy_A * wA + ix_A) * 3;
                colorA[0] = imgA_rgb[a_idx];
                colorA[1] = imgA_rgb[a_idx + 1];
                colorA[2] = imgA_rgb[a_idx + 2];
                in_A = 1;
            }

            // ẢNH B Warped Image
            unsigned char colorB[3] = {0, 0, 0};
            int in_B = 0; // Cờ đánh dấu điểm này có nằm trong ảnh B không
            
            // Dò ngược từ hệ quy chiếu chuẩn (ref_x, ref_y) về ảnh B bằng H^-1
            float w_B = H_inv[6] * ref_x + H_inv[7] * ref_y + H_inv[8];
            
            if (fabsf(w_B) > 1e-6f) { // Tránh chia cho 0
                float x_B = (H_inv[0] * ref_x + H_inv[1] * ref_y + H_inv[2]) / w_B;
                float y_B = (H_inv[3] * ref_x + H_inv[4] * ref_y + H_inv[5]) / w_B;

                // Nếu tọa độ dò ngược rơi vào bên trong khung của Ảnh B
                if (x_B >= 0.0f && x_B < (float)(wB - 1) && y_B >= 0.0f && y_B < (float)(hB - 1)) {
                    helper_bilinear_interpolate(imgB_rgb, wB, hB, x_B, y_B, colorB);
                    in_B = 1;
                }
            }

            // BLENDING 
            if (in_A && in_B) {
                // Vùng chồng lấp: Dùng thuật toán Average Blending
                img_out_panorama[out_idx]     = (unsigned char)(((int)colorA[0] + (int)colorB[0]) / 2);
                img_out_panorama[out_idx + 1] = (unsigned char)(((int)colorA[1] + (int)colorB[1]) / 2);
                img_out_panorama[out_idx + 2] = (unsigned char)(((int)colorA[2] + (int)colorB[2]) / 2);
            } else if (in_A) {
                // Chỉ có ảnh A
                img_out_panorama[out_idx]     = colorA[0];
                img_out_panorama[out_idx + 1] = colorA[1];
                img_out_panorama[out_idx + 2] = colorA[2];
            } else if (in_B) {
                // Chỉ có ảnh B
                img_out_panorama[out_idx]     = colorB[0];
                img_out_panorama[out_idx + 1] = colorB[1];
                img_out_panorama[out_idx + 2] = colorB[2];
            } else {
                // Không có ảnh nào (Nền đen)
                img_out_panorama[out_idx]     = 0;
                img_out_panorama[out_idx + 1] = 0;
                img_out_panorama[out_idx + 2] = 0;
            }
        }
    }
}
