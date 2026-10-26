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
// CẤU HÌNH PIPELINE LỌC & BẢO VỆ KEYPOINT (HOT REGION & REDUCED PENALTY)
// ============================================================================
// 1: Dùng cơ chế phạt cũ (Legacy) để đối sánh
// 0: Dùng cơ chế mới: Vùng Nóng (Hot Region) + PROTECTED + Giảm phạt
#ifndef USE_LEGACY_PENALTY
#define USE_LEGACY_PENALTY 0
#endif

// BƯỚC 2: Cấu hình Vùng Nóng & Keypoint PROTECTED
#define HOT_THRESH                  0.35f
#define HOT_EDGE_PRIORITY_BOOST     0.30f
#define HOT_EDGE_WIDTH_RATIO        0.15f
#define HOT_GRID_CELL_SIZE          64

// BƯỚC 3: Cấu hình Giảm phạt & Soft-Penalty cho Stage 3, 4, 5
#define MATCH_RATIO_NORMAL          0.80f
#define MATCH_RATIO_PROTECTED       0.92f
#define MIN_KEEP_RATIO              0.15f
#define MATCH_RATIO_SOFT_PENALTY    0.50f
#define MAX_TOTAL_PENALTY           0.50f
#define PROSAC_THRESH_BASE          5.5f
#define PROSAC_THRESH_PROTECTED     8.5f

// ============================================================================
// CẤU HÌNH STAGE 6: WARP & BLEND (TỰ ĐỘNG CANVAS, NỀN TRẮNG, HÌNH THANG)
// ============================================================================
#ifndef USE_LEGACY_CANVAS
#define USE_LEGACY_CANVAS           0     // 1: Canvas cũ cố định (0,0) nền đen | 0: Canvas tự động nền trắng
#endif

#define WARP_MODE_SINGLE_REF        0     // 0: Anh A lam goc phang (chu nhat), Anh B warp theo H (hinh thang)
#define WARP_MODE_MIDPLANE          1     // 1: Mat phang giua (Mid-plane): Ca 2 anh deu loe 2 bien ngoai, that o giua (Figure 1)
#ifndef WARP_MODE
#define WARP_MODE                   WARP_MODE_MIDPLANE
#endif
#define MIDPLANE_FLARE_SLOPE        0.14f // Do doc mo rong 2 bien ngoai (~14% flare giong Figure 1)

#define BLEND_MODE_AVERAGE          0     // Blending trung bình cộng (A+B)/2
#define BLEND_MODE_FEATHER          1     // Blending trọng số khoảng cách mép (Feathering)
#define BLEND_MODE_MULTIBAND        2     // Seamline + Multi-band Blending (Burt & Adelson)
#ifndef BLEND_MODE
#define BLEND_MODE                  BLEND_MODE_MULTIBAND
#endif

#define CANVAS_MAX_DIM              8000  // Giới hạn chiều tối đa canvas (chống tràn RAM)
#define CANVAS_PADDING              15    // Viền đệm quanh bounding box (pixel)

#ifndef DRAW_OUTLINES
#define DRAW_OUTLINES               0     // 1: Vẽ khung viền đỏ (A) và xanh dương (B) như Figure 1 | 0: Tắt
#endif
#define OUTLINE_THICKNESS           3     // Độ dày nét viền (pixel)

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

// Giai ma tran Affine 6-DOF tu 3 cap diem khong thang hang (triet tieu suy bien projective)
static bool SolveAffine3Points(const double src[3][2], const double dst[3][2], double H[9]) {
    double x1 = src[0][0], y1 = src[0][1];
    double x2 = src[1][0], y2 = src[1][1];
    double x3 = src[2][0], y3 = src[2][1];

    double u1 = dst[0][0], v1 = dst[0][1];
    double u2 = dst[1][0], v2 = dst[1][1];
    double u3 = dst[2][0], v3 = dst[2][1];

    double det = (x1 - x3) * (y2 - y3) - (x2 - x3) * (y1 - y3);
    if (fabs(det) < 1.0) return false;
    double invDet = 1.0 / det;

    double dx1 = x1 - x3, dy1 = y1 - y3;
    double dx2 = x2 - x3, dy2 = y2 - y3;
    double du1 = u1 - u3, du2 = u2 - u3;
    double dv1 = v1 - v3, dv2 = v2 - v3;

    double a11 = (du1 * dy2 - du2 * dy1) * invDet;
    double a12 = (dx1 * du2 - dx2 * du1) * invDet;
    double tx  = u3 - a11 * x3 - a12 * y3;

    double a21 = (dv1 * dy2 - dv2 * dy1) * invDet;
    double a22 = (dx1 * dv2 - dx2 * dv1) * invDet;
    double ty  = v3 - a21 * x3 - a22 * y3;

    H[0] = a11; H[1] = a12; H[2] = tx;
    H[3] = a21; H[4] = a22; H[5] = ty;
    H[6] = 0.0; H[7] = 0.0; H[8] = 1.0;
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

// Ước lượng lại ma trận Homography dựa trên TOÀN BỘ tập Inliers bằng Overdetermined DLT (Bình phương tối thiểu Least Squares)
// Thay vì chỉ giữ ma trận từ 4 điểm ngẫu nhiên, phương pháp này tối ưu hóa sai số trung bình trên hàng trăm điểm inliers.
static bool RefineHomographyAllInliers(const Keypoint* kptsA, const Keypoint* kptsB, 
                                       const Match* matches, int num_matches, 
                                       const double initH[9], double threshSq, 
                                       double approx_wB, double approx_hB, double outH[9]) {
    if (num_matches < 4) return false;

    int* inlier_indices = (int*)malloc((size_t)num_matches * sizeof(int));
    if (!inlier_indices) return false;
    int num_inliers = 0;

    for (int j = 0; j < num_matches; ++j) {
        const Match* m = &matches[j];
        double xb = (double)kptsB[m->trainIdx].x;
        double yb = (double)kptsB[m->trainIdx].y;
        double xa = (double)kptsA[m->queryIdx].x;
        double ya = (double)kptsA[m->queryIdx].y;

        double w = initH[6] * xb + initH[7] * yb + initH[8];
        if (fabs(w) < 1e-7) continue;

        double u = (initH[0] * xb + initH[1] * yb + initH[2]) / w;
        double v = (initH[3] * xb + initH[4] * yb + initH[5]) / w;

        double dx = u - xa;
        double dy = v - ya;
        if (dx * dx + dy * dy <= threshSq) {
            inlier_indices[num_inliers++] = j;
        }
    }

    if (num_inliers < 6) {
        free(inlier_indices);
        return false;
    }

    // 1. Chuẩn hóa Hartley Normalization trên toàn bộ inliers
    double cx_src = 0.0, cy_src = 0.0, cx_dst = 0.0, cy_dst = 0.0;
    for (int i = 0; i < num_inliers; ++i) {
        int idx = inlier_indices[i];
        cx_src += (double)kptsB[matches[idx].trainIdx].x;
        cy_src += (double)kptsB[matches[idx].trainIdx].y;
        cx_dst += (double)kptsA[matches[idx].queryIdx].x;
        cy_dst += (double)kptsA[matches[idx].queryIdx].y;
    }
    cx_src /= (double)num_inliers; cy_src /= (double)num_inliers;
    cx_dst /= (double)num_inliers; cy_dst /= (double)num_inliers;

    double dist_src = 0.0, dist_dst = 0.0;
    for (int i = 0; i < num_inliers; ++i) {
        int idx = inlier_indices[i];
        double dx_s = (double)kptsB[matches[idx].trainIdx].x - cx_src;
        double dy_s = (double)kptsB[matches[idx].trainIdx].y - cy_src;
        dist_src += sqrt(dx_s * dx_s + dy_s * dy_s);

        double dx_d = (double)kptsA[matches[idx].queryIdx].x - cx_dst;
        double dy_d = (double)kptsA[matches[idx].queryIdx].y - cy_dst;
        dist_dst += sqrt(dx_d * dx_d + dy_d * dy_d);
    }
    dist_src /= (double)num_inliers;
    dist_dst /= (double)num_inliers;

    if (dist_src < 1e-4 || dist_dst < 1e-4) {
        free(inlier_indices);
        return false;
    }

    double s_src = sqrt(2.0) / dist_src;
    double s_dst = sqrt(2.0) / dist_dst;

    // 2. Phân bố mật độ theo lưới 4x4 để cân bằng trọng số không gian (Spatial Cell Balancing)
    int cell_counts[4][4] = {{0}};
    double cell_w = (approx_wB > 10.0) ? (approx_wB / 4.0) : 250.0;
    double cell_h = (approx_hB > 10.0) ? (approx_hB / 4.0) : 250.0;
    for (int i = 0; i < num_inliers; ++i) {
        int idx = inlier_indices[i];
        double xb = (double)kptsB[matches[idx].trainIdx].x;
        double yb = (double)kptsB[matches[idx].trainIdx].y;
        int col = (int)(xb / cell_w);
        int row = (int)(yb / cell_h);
        if (col < 0) col = 0; if (col > 3) col = 3;
        if (row < 0) row = 0; if (row > 3) row = 3;
        cell_counts[row][col]++;
    }

    // Thiết lập hệ phương trình chuẩn tắc (Normal Equations): (A^T * W * A) * h_8 = A^T * W * b
    double M_norm[8][8] = {{0}};
    double b_norm[8] = {0};

    for (int i = 0; i < num_inliers; ++i) {
        int idx = inlier_indices[i];
        double orig_xb = (double)kptsB[matches[idx].trainIdx].x;
        double orig_yb = (double)kptsB[matches[idx].trainIdx].y;
        int col = (int)(orig_xb / cell_w);
        int row = (int)(orig_yb / cell_h);
        if (col < 0) col = 0; if (col > 3) col = 3;
        if (row < 0) row = 0; if (row > 3) row = 3;
        int cell_cnt = cell_counts[row][col];
        // Trọng số nghịch đảo căn bậc hai mật độ: ô càng đông thì mỗi điểm giảm trọng số, ô thưa thì giữ trọng số cao
        double wt = (cell_cnt > 0) ? (1.0 / sqrt((double)cell_cnt)) : 1.0;

        double x = (orig_xb - cx_src) * s_src;
        double y = (orig_yb - cy_src) * s_src;
        double u = ((double)kptsA[matches[idx].queryIdx].x - cx_dst) * s_dst;
        double v = ((double)kptsA[matches[idx].queryIdx].y - cy_dst) * s_dst;

        // Row 1: [x, y, 1, 0, 0, 0, -u*x, -u*y] * h = u
        double r1[8] = { x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y };
        double rhs1 = u;

        // Row 2: [0, 0, 0, x, y, 1, -v*x, -v*y] * h = v
        double r2[8] = { 0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y };
        double rhs2 = v;

        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                M_norm[r][c] += wt * (r1[r] * r1[c] + r2[r] * r2[c]);
            }
            b_norm[r] += wt * (r1[r] * rhs1 + r2[r] * rhs2);
        }
    }

    // 3. Giải hệ phương trình 8x8
    double sol[8] = {0};
    bool solved8x8 = SolveLinear8x8(M_norm, b_norm, sol);

    if (solved8x8) {
        double H_norm[9];
        for (int i = 0; i < 8; ++i) H_norm[i] = sol[i];
        H_norm[8] = 1.0;

        // 4. Khôi phục tỷ lệ (Denormalize)
        double T[9];
        T[0] = H_norm[0] * s_src;
        T[1] = H_norm[1] * s_src;
        T[2] = H_norm[0] * (-s_src * cx_src) + H_norm[1] * (-s_src * cy_src) + H_norm[2];

        T[3] = H_norm[3] * s_src;
        T[4] = H_norm[4] * s_src;
        T[5] = H_norm[3] * (-s_src * cx_src) + H_norm[4] * (-s_src * cy_src) + H_norm[5];

        T[6] = H_norm[6] * s_src;
        T[7] = H_norm[7] * s_src;
        T[8] = H_norm[6] * (-s_src * cx_src) + H_norm[7] * (-s_src * cy_src) + H_norm[8];

        double inv_s_dst = 1.0 / s_dst;
        outH[0] = inv_s_dst * T[0] + cx_dst * T[6];
        outH[1] = inv_s_dst * T[1] + cx_dst * T[7];
        outH[2] = inv_s_dst * T[2] + cx_dst * T[8];

        outH[3] = inv_s_dst * T[3] + cy_dst * T[6];
        outH[4] = inv_s_dst * T[4] + cy_dst * T[7];
        outH[5] = inv_s_dst * T[5] + cy_dst * T[8];

        outH[6] = T[6];
        outH[7] = T[7];
        outH[8] = T[8];

        if (fabs(outH[8]) > 1e-10) {
            double inv_h8 = 1.0 / outH[8];
            for (int i = 0; i < 9; ++i) outH[i] *= inv_h8;
        }

        if (IsValidHomography(outH, approx_wB, approx_hB)) {
            free(inlier_indices);
            return true;
        }
    }

    // NẾU 8-DOF BỊ SUY BIẾN / LOE MÉO NGOÀI VÙNG CHỒNG LẤN:
    // Áp dụng mô hình Affine Homography 6-DOF (xA = a11*xB + a12*yB + tx, yA = a21*xB + a22*yB + ty)
    // Mô hình này triệt tiêu hoàn toàn mẫu số w (w = 1.0 cố định), không bao giờ bị nổ góc phối cảnh ở biên
    double sum_xx = 0, sum_yy = 0, sum_xy = 0, sum_x = 0, sum_y = 0;
    double sum_xu = 0, sum_yu = 0, sum_u = 0;
    double sum_xv = 0, sum_yv = 0, sum_v = 0;
    double N = 0.0;

    for (int i = 0; i < num_inliers; ++i) {
        int idx = inlier_indices[i];
        double xb = (double)kptsB[matches[idx].trainIdx].x;
        double yb = (double)kptsB[matches[idx].trainIdx].y;
        double xa = (double)kptsA[matches[idx].queryIdx].x;
        double ya = (double)kptsA[matches[idx].queryIdx].y;

        int col = (int)(xb / cell_w);
        int row = (int)(yb / cell_h);
        if (col < 0) col = 0; if (col > 3) col = 3;
        if (row < 0) row = 0; if (row > 3) row = 3;
        int cell_cnt = cell_counts[row][col];
        double wt = (cell_cnt > 0) ? (1.0 / sqrt((double)cell_cnt)) : 1.0;

        sum_xx += wt * xb * xb; sum_yy += wt * yb * yb; sum_xy += wt * xb * yb;
        sum_x  += wt * xb;      sum_y  += wt * yb;
        sum_xu += wt * xb * xa; sum_yu += wt * yb * xa; sum_u  += wt * xa;
        sum_xv += wt * xb * ya; sum_yv += wt * yb * ya; sum_v  += wt * ya;
        N      += wt;
    }
    free(inlier_indices);

    double C[3][3] = {
        { sum_xx, sum_xy, sum_x },
        { sum_xy, sum_yy, sum_y },
        { sum_x,  sum_y,  N }
    };
    double detC = C[0][0]*(C[1][1]*C[2][2] - C[1][2]*C[2][1])
                - C[0][1]*(C[1][0]*C[2][2] - C[1][2]*C[2][0])
                + C[0][2]*(C[1][0]*C[2][1] - C[1][1]*C[2][0]);

    if (fabs(detC) > 1e-7) {
        double invDet = 1.0 / detC;
        double a11 = ((C[1][1]*C[2][2] - C[1][2]*C[2][1])*sum_xu + (C[0][2]*C[2][1] - C[0][1]*C[2][2])*sum_yu + (C[0][1]*C[1][2] - C[0][2]*C[1][1])*sum_u) * invDet;
        double a12 = ((C[1][2]*C[2][0] - C[1][0]*C[2][2])*sum_xu + (C[0][0]*C[2][2] - C[0][2]*C[2][0])*sum_yu + (C[0][2]*C[1][0] - C[0][0]*C[1][2])*sum_u) * invDet;
        double tx  = ((C[1][0]*C[2][1] - C[1][1]*C[2][0])*sum_xu + (C[0][1]*C[2][0] - C[0][0]*C[2][1])*sum_yu + (C[0][0]*C[1][1] - C[0][1]*C[1][0])*sum_u) * invDet;

        double a21 = ((C[1][1]*C[2][2] - C[1][2]*C[2][1])*sum_xv + (C[0][2]*C[2][1] - C[0][1]*C[2][2])*sum_yv + (C[0][1]*C[1][2] - C[0][2]*C[1][1])*sum_v) * invDet;
        double a22 = ((C[1][2]*C[2][0] - C[1][0]*C[2][2])*sum_xv + (C[0][0]*C[2][2] - C[0][2]*C[2][0])*sum_yv + (C[0][2]*C[1][0] - C[0][0]*C[1][2])*sum_v) * invDet;
        double ty  = ((C[1][0]*C[2][1] - C[1][1]*C[2][0])*sum_xv + (C[0][1]*C[2][0] - C[0][0]*C[2][1])*sum_yv + (C[0][0]*C[1][1] - C[0][1]*C[1][0])*sum_v) * invDet;

        outH[0] = a11; outH[1] = a12; outH[2] = tx;
        outH[3] = a21; outH[4] = a22; outH[5] = ty;
        outH[6] = 0.0; outH[7] = 0.0; outH[8] = 1.0;

        return IsValidHomography(outH, approx_wB, approx_hB);
    }

    return false;
}

// RMSE sai số chiếu (px) trên các match có sai số <= sqrt(threshSq). Trả về số inlier qua out_count.
static double HomographyInlierRMSE(const Keypoint* kptsA, const Keypoint* kptsB,
                                   const Match* matches, int num_matches,
                                   const double H[9], double threshSq, int* out_count) {
    double sum = 0.0;
    int cnt = 0;
    for (int j = 0; j < num_matches; ++j) {
        double xb = (double)kptsB[matches[j].trainIdx].x;
        double yb = (double)kptsB[matches[j].trainIdx].y;
        double w = H[6] * xb + H[7] * yb + H[8];
        if (fabs(w) < 1e-7) continue;
        double dx = (H[0] * xb + H[1] * yb + H[2]) / w - (double)kptsA[matches[j].queryIdx].x;
        double dy = (H[3] * xb + H[4] * yb + H[5]) / w - (double)kptsA[matches[j].queryIdx].y;
        double d2 = dx * dx + dy * dy;
        if (d2 <= threshSq) { sum += d2; cnt++; }
    }
    if (out_count) *out_count = cnt;
    return cnt > 0 ? sqrt(sum / (double)cnt) : 1e9;
}

static void Mul3x3(const double A[9], const double B[9], double C[9]) {
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] + A[r * 3 + 1] * B[1 * 3 + c] + A[r * 3 + 2] * B[2 * 3 + c];
}

// Tinh chỉnh phi tuyến H bằng Levenberg-Marquardt + trọng số Huber (IRLS), tối thiểu hóa
// SAI SỐ CHIẾU HÌNH HỌC (reprojection error, px) thay vì sai số đại số của DLT.
// Tọa độ được chuẩn hóa (dịch về tâm inlier, chia 1000) để hệ 8x8 điều kiện tốt.
// H: vào = ước lượng ban đầu, ra = kết quả (chỉ ghi nếu thành công & hợp lệ).
static bool PolishHomographyLM(const Keypoint* kptsA, const Keypoint* kptsB,
                               const Match* matches, int num_matches,
                               double H[9], double gatePx, double huberPx,
                               double ridgeMult,
                               double approx_wB, double approx_hB) {
    const double S = 1000.0;
    int* idx = (int*)malloc((size_t)num_matches * sizeof(int));
    if (!idx) return false;
    int n = 0;
    double gateSq = gatePx * gatePx;
    double cx = 0.0, cy = 0.0;
    for (int j = 0; j < num_matches; ++j) {
        double xb = (double)kptsB[matches[j].trainIdx].x;
        double yb = (double)kptsB[matches[j].trainIdx].y;
        double w = H[6] * xb + H[7] * yb + H[8];
        if (fabs(w) < 1e-7) continue;
        double dx = (H[0] * xb + H[1] * yb + H[2]) / w - (double)kptsA[matches[j].queryIdx].x;
        double dy = (H[3] * xb + H[4] * yb + H[5]) / w - (double)kptsA[matches[j].queryIdx].y;
        if (dx * dx + dy * dy <= gateSq) { idx[n++] = j; cx += xb; cy += yb; }
    }
    if (n < 12) { free(idx); return false; }
    cx /= n; cy /= n;

    double* P = (double*)malloc((size_t)n * 4 * sizeof(double));
    if (!P) { free(idx); return false; }
    for (int i = 0; i < n; ++i) {
        const Match* m = &matches[idx[i]];
        P[i * 4 + 0] = ((double)kptsB[m->trainIdx].x - cx) / S;
        P[i * 4 + 1] = ((double)kptsB[m->trainIdx].y - cy) / S;
        P[i * 4 + 2] = ((double)kptsA[m->queryIdx].x - cx) / S;
        P[i * 4 + 3] = ((double)kptsA[m->queryIdx].y - cy) / S;
    }
    free(idx);

    double T[9]    = { 1.0 / S, 0, -cx / S, 0, 1.0 / S, -cy / S, 0, 0, 1 };
    double Tinv[9] = { S, 0, cx, 0, S, cy, 0, 0, 1 };
    double tmp[9], Hn[9];
    Mul3x3(T, H, tmp);
    Mul3x3(tmp, Tinv, Hn);
    if (fabs(Hn[8]) < 1e-12) { free(P); return false; }
    for (int i = 0; i < 9; ++i) Hn[i] /= Hn[8];

    const double c = huberPx / S;
    double lambda = 1e-3;
    // Ridge prior kéo h6,h7 (độ nghiêng phối cảnh) về 0: tránh nổ phối cảnh khi inlier chỉ nằm trong dải chồng lấn hẹp
    const double ridge = ridgeMult * (double)n * c * c;

    #define LM_COST(HH, OUT) do { \
        double _s = 0.0; \
        for (int i = 0; i < n; ++i) { \
            double x = P[i*4], y = P[i*4+1]; \
            double w = (HH)[6]*x + (HH)[7]*y + 1.0; \
            if (fabs(w) < 1e-9) { _s += 1e6; continue; } \
            double rx = ((HH)[0]*x + (HH)[1]*y + (HH)[2]) / w - P[i*4+2]; \
            double ry = ((HH)[3]*x + (HH)[4]*y + (HH)[5]) / w - P[i*4+3]; \
            double r = sqrt(rx*rx + ry*ry); \
            _s += (r <= c) ? r*r : (2.0*c*r - c*c); \
        } \
        _s += ridge * ((HH)[6]*(HH)[6] + (HH)[7]*(HH)[7]); \
        (OUT) = _s; } while (0)

    double cost;
    LM_COST(Hn, cost);

    for (int it = 0; it < 30; ++it) {
        double A[8][8] = {{0}};
        double g[8] = {0};
        for (int i = 0; i < n; ++i) {
            double x = P[i*4], y = P[i*4+1];
            double w = Hn[6]*x + Hn[7]*y + 1.0;
            if (fabs(w) < 1e-9) continue;
            double u = (Hn[0]*x + Hn[1]*y + Hn[2]) / w;
            double v = (Hn[3]*x + Hn[4]*y + Hn[5]) / w;
            double rx = u - P[i*4+2], ry = v - P[i*4+3];
            double r = sqrt(rx*rx + ry*ry);
            double wt = (r <= c) ? 1.0 : c / r;
            double iw = 1.0 / w;
            double J1[8] = { x*iw, y*iw, iw, 0, 0, 0, -u*x*iw, -u*y*iw };
            double J2[8] = { 0, 0, 0, x*iw, y*iw, iw, -v*x*iw, -v*y*iw };
            for (int a = 0; a < 8; ++a) {
                g[a] += wt * (J1[a] * rx + J2[a] * ry);
                for (int b = 0; b < 8; ++b)
                    A[a][b] += wt * (J1[a] * J1[b] + J2[a] * J2[b]);
            }
        }
        g[6] += ridge * Hn[6]; g[7] += ridge * Hn[7];
        A[6][6] += ridge; A[7][7] += ridge;
        bool improved = false;
        for (int tries = 0; tries < 10 && !improved; ++tries) {
            double Ad[8][8], rhs[8], delta[8] = {0};
            for (int a = 0; a < 8; ++a) {
                for (int b = 0; b < 8; ++b) Ad[a][b] = A[a][b];
                Ad[a][a] += lambda * (A[a][a] + 1e-9);
                rhs[a] = -g[a];
            }
            if (!SolveLinear8x8(Ad, rhs, delta)) { lambda *= 10.0; continue; }
            double Hc[9];
            for (int k = 0; k < 8; ++k) Hc[k] = Hn[k] + delta[k];
            Hc[8] = 1.0;
            double newCost;
            LM_COST(Hc, newCost);
            if (newCost < cost) {
                double dn = 0.0;
                for (int k = 0; k < 8; ++k) dn += delta[k] * delta[k];
                memcpy(Hn, Hc, sizeof(Hn));
                bool converged = (cost - newCost) < 1e-12 * (cost + 1e-30) || dn < 1e-20;
                cost = newCost;
                lambda *= 0.3;
                improved = true;
                if (converged) it = 1000;
            } else {
                lambda *= 10.0;
            }
        }
        if (!improved) break;
    }
    #undef LM_COST
    free(P);

    double outH[9];
    Mul3x3(Tinv, Hn, tmp);
    Mul3x3(tmp, T, outH);
    if (fabs(outH[8]) < 1e-12) return false;
    for (int i = 0; i < 9; ++i) outH[i] /= outH[8];
    if (!IsValidHomography(outH, approx_wB, approx_hB)) return false;
    memcpy(H, outH, sizeof(outH));
    return true;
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
// BƯỚC 2: ĐỊNH NGHĨA VÙNG NÓNG (HOT REGION) & BẢO VỆ KEYPOINT
// ============================================================================
static unsigned char* s_protA = NULL;
static int s_protA_count = 0;
static unsigned char* s_protB = NULL;
static int s_protB_count = 0;
static int s_desc_call_count = 0;

void compute_hot_mask(const unsigned char* img_gray, int width, int height,
                      const Keypoint* kpts, int num_kpts,
                      float* out_heatmap, unsigned char* out_protected) {
    if (kpts == NULL || num_kpts <= 0 || out_protected == NULL) return;

    // 1. Tìm max response để chuẩn hóa
    float max_resp = 1.0f;
    for (int i = 0; i < num_kpts; ++i) {
        if (kpts[i].response > max_resp) max_resp = kpts[i].response;
    }

    // 2. Tính mật độ theo lưới 2D (Cell size = HOT_GRID_CELL_SIZE)
    int gw = (width + HOT_GRID_CELL_SIZE - 1) / HOT_GRID_CELL_SIZE;
    int gh = (height + HOT_GRID_CELL_SIZE - 1) / HOT_GRID_CELL_SIZE;
    int* grid = (int*)calloc((size_t)gw * gh, sizeof(int));
    if (!grid) return;

    for (int i = 0; i < num_kpts; ++i) {
        int gx = (int)(kpts[i].x / HOT_GRID_CELL_SIZE);
        int gy = (int)(kpts[i].y / HOT_GRID_CELL_SIZE);
        if (gx < 0) gx = 0; if (gx >= gw) gx = gw - 1;
        if (gy < 0) gy = 0; if (gy >= gh) gy = gh - 1;
        grid[gy * gw + gx]++;
    }

    int max_density = 1;
    for (int i = 0; i < gw * gh; ++i) {
        if (grid[i] > max_density) max_density = grid[i];
    }

    // 3. Tính điểm hot_score & gán cờ PROTECTED
    float edge_w = (float)width * HOT_EDGE_WIDTH_RATIO;
    for (int i = 0; i < num_kpts; ++i) {
        int gx = (int)(kpts[i].x / HOT_GRID_CELL_SIZE);
        int gy = (int)(kpts[i].y / HOT_GRID_CELL_SIZE);
        if (gx < 0) gx = 0; if (gx >= gw) gx = gw - 1;
        if (gy < 0) gy = 0; if (gy >= gh) gy = gh - 1;

        float density_norm = (float)grid[gy * gw + gx] / (float)max_density;
        float resp_norm = sqrtf(fmaxf(0.0f, kpts[i].response) / max_resp);

        // Vùng biên trái hoặc biên phải: luôn được cộng điểm ưu tiên
        float edge_boost = 0.0f;
        if (kpts[i].x < edge_w || kpts[i].x > (float)width - edge_w) {
            edge_boost = HOT_EDGE_PRIORITY_BOOST;
        }

        float hot_score = 0.40f * density_norm + 0.30f * resp_norm + edge_boost;
        out_protected[i] = (hot_score >= HOT_THRESH) ? 1 : 0;
    }

    // 4. Nếu yêu cầu xuất heatmap:
    if (out_heatmap != NULL) {
        for (int r = 0; r < height; ++r) {
            int gy = (int)(r / HOT_GRID_CELL_SIZE);
            if (gy >= gh) gy = gh - 1;
            for (int c = 0; c < width; ++c) {
                int gx = (int)(c / HOT_GRID_CELL_SIZE);
                if (gx >= gw) gx = gw - 1;
                float d = (float)grid[gy * gw + gx] / (float)max_density;
                float b = (c < edge_w || c > (float)width - edge_w) ? HOT_EDGE_PRIORITY_BOOST : 0.0f;
                out_heatmap[r * width + c] = fminf(1.0f, 0.70f * d + b);
            }
        }
    }

    free(grid);
}

// ============================================================================
// STAGE 3: COMPUTE DESCRIPTORS (BRIEF + REFLECT PADDING)
// ============================================================================
#define BRIEF_PATCH_RADIUS 8
#define BRIEF_COMPARISONS (DESC_LENGTH * 8)

static inline int reflect_coord(int coord, int max_val) {
#if USE_LEGACY_PENALTY
    if (coord < 0) return 0;
    if (coord > max_val) return max_val;
    return coord;
#else
    if (coord < 0) coord = -coord;
    if (coord > max_val) coord = 2 * max_val - coord;
    if (coord < 0) coord = 0;
    if (coord > max_val) coord = max_val;
    return coord;
#endif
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

    // Tự động tính và lưu trữ vùng nóng (Hot Region) cho Stage 4 & 5
#if !USE_LEGACY_PENALTY
    if (s_desc_call_count % 2 == 0) {
        if (s_protA) free(s_protA);
        s_protA = (unsigned char*)malloc(num_kpts);
        s_protA_count = num_kpts;
        compute_hot_mask(img_gray, width, height, kpts, num_kpts, NULL, s_protA);
    } else {
        if (s_protB) free(s_protB);
        s_protB = (unsigned char*)malloc(num_kpts);
        s_protB_count = num_kpts;
        compute_hot_mask(img_gray, width, height, kpts, num_kpts, NULL, s_protB);
    }
    s_desc_call_count++;
#endif

    for (keypoint_index = 0; keypoint_index < num_kpts; ++keypoint_index) {
        int comparison;
        int base_x = (int)lroundf(kpts[keypoint_index].x);
        int base_y = (int)lroundf(kpts[keypoint_index].y);
        unsigned char* descriptor = out_desc + keypoint_index * DESC_LENGTH;
        memset(descriptor, 0, DESC_LENGTH);

        int patch_scale = (width >= 1600) ? 2 : 1;
        for (comparison = 0; comparison < BRIEF_COMPARISONS; ++comparison) {
            int ax, ay, bx, by;
            brief_pair(comparison, &ax, &ay, &bx, &by);

            // BƯỚC 3: Dùng reflect_coord thay vì clamp_int để mép biên không bị dẹt/trùng descriptor
            int first_x = reflect_coord(base_x + ax * patch_scale, width - 1);
            int first_y = reflect_coord(base_y + ay * patch_scale, height - 1);
            int second_x = reflect_coord(base_x + bx * patch_scale, width - 1);
            int second_y = reflect_coord(base_y + by * patch_scale, height - 1);

            unsigned char first_value = img_gray[first_y * width + first_x];
            unsigned char second_value = img_gray[second_y * width + second_x];

            if (first_value < second_value) {
                descriptor[comparison / 8] |= (unsigned char)(1u << (comparison % 8));
            } else {
                descriptor[comparison / 8] &= (unsigned char)~(1u << (comparison % 8));
            }
        }
    }
}

// ============================================================================
// STAGE 4: MATCH FEATURES (GIẢM PHẠT + SOFT-PENALTY CHO KEYPOINT PROTECTED)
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

int v0_match_features_hot(unsigned char* descA, int numA, const unsigned char* protA,
                          unsigned char* descB, int numB, const unsigned char* protB,
                          Match* out_matches, int max_matches) {
    int match_count = 0;

    if (descA == NULL || descB == NULL || out_matches == NULL ||
        numA <= 0 || numB <= 0 || max_matches <= 0) {
        return 0;
    }

    // Tự động dùng cache nếu chưa truyền
    if (protA == NULL && s_protA != NULL && s_protA_count == numA) protA = s_protA;
    if (protB == NULL && s_protB != NULL && s_protB_count == numB) protB = s_protB;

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

    // Pass 1: Tìm best & second-best A -> B
    for (int query_index = 0; query_index < numA; ++query_index) {
        int best_index = -1;
        int best_distance = DESC_LENGTH * 8 + 1;
        int second_best_distance = DESC_LENGTH * 8 + 1;
        const unsigned char* query_descriptor = descA + query_index * DESC_LENGTH;

        for (int train_index = 0; train_index < numB; ++train_index) {
            int distance = hamming_distance(query_descriptor, descB + train_index * DESC_LENGTH);

            if (distance < best_distance) {
                second_best_distance = best_distance;
                best_distance = distance;
                best_index = train_index;
            } else if (distance < second_best_distance) {
                second_best_distance = distance;
            }

            if (distance < best_dist_B[train_index]) {
                best_dist_B[train_index] = distance;
                best_for_B[train_index] = query_index;
            }
        }

        // BƯỚC 3: Nếu là điểm PROTECTED, nới lỏng ratio test để giảm 50% mức phạt
#if USE_LEGACY_PENALTY
        float ratio_thresh = MATCH_RATIO_NORMAL;
#else
        float ratio_thresh = (protA && protA[query_index]) ? MATCH_RATIO_PROTECTED : MATCH_RATIO_NORMAL;
#endif
        if (best_index >= 0 && second_best_distance > 0 &&
            (float)best_distance < ratio_thresh * (float)second_best_distance) {
            match_A_to_B[query_index] = best_index;
            dist_A_to_B[query_index] = best_distance;
        }
    }

    // Pass 2: Cross-Check với cơ chế SOFT-PENALTY cho keypoint PROTECTED
    for (int query_index = 0; query_index < numA && match_count < max_matches; ++query_index) {
        int train_index = match_A_to_B[query_index];
        if (train_index >= 0) {
            int is_mutual = (best_for_B[train_index] == query_index);
#if USE_LEGACY_PENALTY
            if (is_mutual) {
                out_matches[match_count].queryIdx = query_index;
                out_matches[match_count].trainIdx = train_index;
                out_matches[match_count].distance = (float)dist_A_to_B[query_index];
                ++match_count;
            }
#else
            int is_prot = (protA && protA[query_index]) || (protB && protB[train_index]);
            if (is_mutual) {
                // Điểm mutual bình thường
                out_matches[match_count].queryIdx = query_index;
                out_matches[match_count].trainIdx = train_index;
                out_matches[match_count].distance = (float)dist_A_to_B[query_index];
                ++match_count;
            } else if (is_prot) {
                // Keypoint PROTECTED: KHÔNG BỎ, chuyển hard-reject thành soft-penalty
                float penalty = (float)dist_A_to_B[query_index] * MATCH_RATIO_SOFT_PENALTY;
                if (penalty > (float)dist_A_to_B[query_index] * MAX_TOTAL_PENALTY) {
                    penalty = (float)dist_A_to_B[query_index] * MAX_TOTAL_PENALTY;
                }
                out_matches[match_count].queryIdx = query_index;
                out_matches[match_count].trainIdx = train_index;
                out_matches[match_count].distance = (float)dist_A_to_B[query_index] + penalty;
                ++match_count;
            }
#endif
        }
    }

    // BƯỚC 3: Đảm bảo tối thiểu (MIN_KEEP_RATIO)
#if !USE_LEGACY_PENALTY
    int min_expected = (int)(numA * MIN_KEEP_RATIO);
    if (min_expected > max_matches) min_expected = max_matches;
    if (match_count < min_expected) {
        for (int query_index = 0; query_index < numA && match_count < max_matches; ++query_index) {
            int train_index = match_A_to_B[query_index];
            if (train_index >= 0) {
                bool already = false;
                for (int m = 0; m < match_count; ++m) {
                    if (out_matches[m].queryIdx == query_index) { already = true; break; }
                }
                if (!already) {
                    out_matches[match_count].queryIdx = query_index;
                    out_matches[match_count].trainIdx = train_index;
                    out_matches[match_count].distance = (float)dist_A_to_B[query_index] * (1.0f + MAX_TOTAL_PENALTY);
                    ++match_count;
                }
            }
        }
    }
#else
    // Fallback an toàn kiểu cũ nếu match_count < 8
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
#endif

    free(match_A_to_B);
    free(dist_A_to_B);
    free(best_for_B);
    free(best_dist_B);

    return match_count;
}

int v0_match_features(unsigned char* descA, int numA, unsigned char* descB, int numB, Match* out_matches, int max_matches) {
    return v0_match_features_hot(descA, numA, NULL, descB, numB, NULL, out_matches, max_matches);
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

#if USE_LEGACY_PENALTY
        if (distSq <= threshSq) {
            curInliers++;
        }
#else
        // BƯỚC 3: Nếu là điểm PROTECTED, nới lỏng ngưỡng sai số chiếu lại (PROSAC_THRESH_PROTECTED)
        double curThreshSq = threshSq;
        int is_prot = 0;
        if (s_protA && m->queryIdx < s_protA_count && s_protA[m->queryIdx]) is_prot = 1;
        if (s_protB && m->trainIdx < s_protB_count && s_protB[m->trainIdx]) is_prot = 1;
        if (is_prot) {
            curThreshSq = (double)PROSAC_THRESH_PROTECTED * (double)PROSAC_THRESH_PROTECTED;
        }

        if (distSq <= curThreshSq) {
            curInliers++;
        }
#endif
    }
    return curInliers;
}

// Function riêng 5.2b: Chấm điểm bao phủ không gian (Spatial Grid Coverage Scoring)
// Chia ảnh B thành lưới 4x4 ô. Giả thuyết tốt là giả thuyết có inlier trải đều qua nhiều ô lưới,
// thay vì tất cả inlier bị dồn cục vào 1-2 ô nhỏ.
static double v0_stage5_score_spatial_coverage(const Keypoint* kptsA, const Keypoint* kptsB, 
                                               const Match* matches, int num_matches, 
                                               const double H[9], double threshSq,
                                               double approx_wB, double approx_hB,
                                               int* out_inliers) {
    int cell_counts[4][4] = {{0}};
    int total_inliers = 0;
    double cell_w = (approx_wB > 10.0) ? (approx_wB / 4.0) : 250.0;
    double cell_h = (approx_hB > 10.0) ? (approx_hB / 4.0) : 250.0;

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
            total_inliers++;
            int col = (int)(xb / cell_w);
            int row = (int)(yb / cell_h);
            if (col < 0) col = 0; if (col > 3) col = 3;
            if (row < 0) row = 0; if (row > 3) row = 3;
            cell_counts[row][col]++;
        }
    }
    if (out_inliers) *out_inliers = total_inliers;

    int occupied_cells = 0;
    int capped_inliers = 0;
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            if (cell_counts[r][c] > 0) {
                occupied_cells++;
                // Giới hạn đóng góp tối đa mỗi ô để tránh 1 ô dày đặc lấn át toàn cục
                capped_inliers += (cell_counts[r][c] > 12) ? 12 : cell_counts[r][c];
            }
        }
    }
    // Điểm số kết hợp: số inliers đã cân bằng + thưởng độ phủ đa dạng ô không gian
    return (double)capped_inliers + (double)occupied_cells * 4.0;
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

// Function riêng 5.3: Ước lượng Homography bằng PROSAC (Progressive Sample Consensus dựa trên Match Ranking & Phân bố không gian)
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
    double bestSpatialScore = 0.0;
    double bestH[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };

    int pool_size = 4;
    int iters_for_pool = (max_iters / (num_matches * 2) > 0) ? (max_iters / (num_matches * 2)) : 1;
    double min_sample_dist = (approx_wB >= 2000.0) ? 15.0 : 8.0; // Khoảng cách tối thiểu tránh điểm trùng lặp
    double min_dist_sq = min_sample_dist * min_sample_dist;

    for (int iter = 0; iter < max_iters; ++iter) {
        if (iter > 0 && (iter % iters_for_pool == 0) && pool_size < num_matches) {
            pool_size++;
        }

        int sample_idx[4];
        double srcPts[4][2], dstPts[4][2];
        bool spatial_ok = false;

        for (int retry = 0; retry < 15 && !spatial_ok; ++retry) {
            if (pool_size > 4 && pool_size < num_matches && (iter % 3 != 0)) {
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
                int picked = 0;
                while (picked < 4) {
                    int cand = (int)(RandLCG(&rng) % (uint32_t)pool_size);
                    bool dup = false;
                    for (int k = 0; k < picked; ++k) {
                        if (sample_idx[k] == cand) { dup = true; break; }
                    }
                    if (!dup) sample_idx[picked++] = cand;
                }
            }

            for (int k = 0; k < 4; ++k) {
                const Match* m = &sorted_matches[sample_idx[k]];
                const Keypoint* pB = &kptsB[m->trainIdx];
                const Keypoint* pA = &kptsA[m->queryIdx];
                srcPts[k][0] = (double)pB->x; srcPts[k][1] = (double)pB->y;
                dstPts[k][0] = (double)pA->x; dstPts[k][1] = (double)pA->y;
            }

            // Kiểm tra 4 điểm không bị trùng lặp hoặc dồn cục quá gần (< 8-15 px)
            spatial_ok = true;
            for (int i = 0; i < 4 && spatial_ok; ++i) {
                for (int j = i + 1; j < 4; ++j) {
                    double dxb = srcPts[i][0] - srcPts[j][0];
                    double dyb = srcPts[i][1] - srcPts[j][1];
                    if (dxb * dxb + dyb * dyb < min_dist_sq) { spatial_ok = false; break; }
                }
            }
            if (pool_size <= 6) spatial_ok = true; // Ở các mẫu đầu tiên cho phép lấy
        }

        double curH[9];
        bool h_ok = false;
        if (SolveDLT4Points(srcPts, dstPts, curH) && IsValidHomography(curH, approx_wB, approx_hB)) {
            h_ok = true;
        } else if (SolveAffine3Points(srcPts, dstPts, curH) && IsValidHomography(curH, approx_wB, approx_hB)) {
            h_ok = true;
        }

        if (h_ok) {
            int curInliers = 0;
            double curScore = v0_stage5_score_spatial_coverage(kptsA, kptsB, sorted_matches, num_matches,
                                                               curH, threshSq, approx_wB, approx_hB, &curInliers);
            if (curScore > bestSpatialScore) {
                bestSpatialScore = curScore;
                bestInliers = curInliers;
                memcpy(bestH, curH, sizeof(curH));
                if (bestInliers >= (int)(0.80 * num_matches)) break;
            }
        }
    }

    // BƯỚC TINH CHỈNH CUỐI CÙNG: Tối ưu hóa lại H trên TOÀN BỘ tập Inliers bằng Overdetermined DLT (Least Squares)
    // Triệt tiêu sai số làm tròn và nhiễu sub-pixel của 4 điểm mẫu ngẫu nhiên
    if (bestInliers >= 6) {
        double refinedH[9];
        if (RefineHomographyAllInliers(kptsA, kptsB, sorted_matches, num_matches, bestH, threshSq, approx_wB, approx_hB, refinedH)) {
            int refinedInliers = v0_stage5_count_inliers(kptsA, kptsB, sorted_matches, num_matches, refinedH, threshSq);
            printf("Stage 5 PROSAC Refinement (All Inliers Least Squares): Inliers %d -> %d | Toi uu toan cuc thanh cong!\n", bestInliers, refinedInliers);
            if (refinedInliers >= bestInliers - 3) {
                memcpy(bestH, refinedH, sizeof(bestH));
                bestInliers = refinedInliers;
            }
        }
    }

    // BƯỚC TINH CHỈNH PHI TUYẾN: LM + Huber trên sai số chiếu hình học, thu hẹp dần ngưỡng chọn inlier (annealing)
    // để loại các cặp lệch lớn khỏi hàm mục tiêu, H khớp chính xác hơn trên các điểm tốt.
    if (bestInliers >= 12) {
        int c0 = 0;
        double rmse0 = HomographyInlierRMSE(kptsA, kptsB, sorted_matches, num_matches, bestH, threshSq, &c0);
        double polished[9];
        memcpy(polished, bestH, sizeof(polished));
        double bestPolRmse = rmse0;
        int bestPolCnt = c0;
        const double ridges[6] = { 0.0, 1e2, 1e3, 1e4, 1e5, 1e6 };
        for (int ri = 0; ri < 6; ++ri) {
            double cand[9];
            memcpy(cand, bestH, sizeof(cand));
            double gates[3] = { thresh, 0.7 * thresh, 0.5 * thresh };
            bool ok = false;
            for (int s = 0; s < 3; ++s) {
                double g = gates[s] < 2.5 ? 2.5 : gates[s];
                if (PolishHomographyLM(kptsA, kptsB, sorted_matches, num_matches, cand, g, 1.5, ridges[ri], approx_wB, approx_hB)) ok = true;
            }
            if (!ok) continue;
            int cc = 0;
            double rm = HomographyInlierRMSE(kptsA, kptsB, sorted_matches, num_matches, cand, threshSq, &cc);
            printf("  [LM ridge=%g] inliers %d | RMSE %.3f px | h6=%.2e h7=%.2e\n", ridges[ri], cc, rm, cand[6], cand[7]);
            if (cc >= c0 - 2 && rm < bestPolRmse) {
                bestPolRmse = rm; bestPolCnt = cc;
                memcpy(polished, cand, sizeof(polished));
            }
        }
        int c1 = bestPolCnt;
        double rmse1 = bestPolRmse;
        printf("Stage 5 LM Polish: inliers %d -> %d | RMSE %.3f px -> %.3f px\n", c0, c1, rmse0, rmse1);
        if (c1 >= c0 - 2 && rmse1 < rmse0) {
            memcpy(bestH, polished, sizeof(bestH));
            bestInliers = c1;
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
// STAGE 6: WARP AND BLEND (TỰ ĐỘNG CANVAS, NỀN TRẮNG, HÌNH THANG, FEATHER BLENDING)
// ============================================================================

// Hàm phụ 1: Nghịch đảo ma trận 3x3 với kiểm tra định thức & chuẩn hóa H[8] = 1
int helper_invert_3x3(const float* H, float* H_inv) {
    if (!H || !H_inv) return 0;

    // Chuẩn hóa H sao cho H[8] = 1.0f trước khi nghịch đảo để ổn định số học
    float H_norm[9];
    float norm_factor = (fabsf(H[8]) > 1e-7f) ? H[8] : 1.0f;
    for (int i = 0; i < 9; ++i) {
        H_norm[i] = H[i] / norm_factor;
    }

    // Tính định thức (Determinant)
    float det = H_norm[0] * (H_norm[4] * H_norm[8] - H_norm[5] * H_norm[7]) 
              - H_norm[1] * (H_norm[3] * H_norm[8] - H_norm[5] * H_norm[6]) 
              + H_norm[2] * (H_norm[3] * H_norm[7] - H_norm[4] * H_norm[6]);
              
    // Nếu định thức quá nhỏ (ma trận suy biến), báo lỗi
    if (fabsf(det) < 1e-7f) {
        for (int i = 0; i < 9; i++) H_inv[i] = (i % 4 == 0) ? 1.0f : 0.0f;
        return 0; // Thất bại (ma trận suy biến)
    }
    
    float invdet = 1.0f / det;
    
    // Ma trận phụ hợp chia cho định thức
    H_inv[0] = (H_norm[4] * H_norm[8] - H_norm[5] * H_norm[7]) * invdet;
    H_inv[1] = (H_norm[2] * H_norm[7] - H_norm[1] * H_norm[8]) * invdet;
    H_inv[2] = (H_norm[1] * H_norm[5] - H_norm[2] * H_norm[4]) * invdet;
    H_inv[3] = (H_norm[5] * H_norm[6] - H_norm[3] * H_norm[8]) * invdet;
    H_inv[4] = (H_norm[0] * H_norm[8] - H_norm[2] * H_norm[6]) * invdet;
    H_inv[5] = (H_norm[2] * H_norm[3] - H_norm[0] * H_norm[5]) * invdet;
    H_inv[6] = (H_norm[3] * H_norm[7] - H_norm[4] * H_norm[6]) * invdet;
    H_inv[7] = (H_norm[1] * H_norm[6] - H_norm[0] * H_norm[7]) * invdet;
    H_inv[8] = (H_norm[0] * H_norm[4] - H_norm[1] * H_norm[3]) * invdet;
    return 1; // Thành công
}

// Hàm phụ 2: Bilinear Interpolation an toàn tràn viền & làm tròn +0.5f tránh tối màu
void helper_bilinear_interpolate(const unsigned char* img, int w, int h, float x, float y, unsigned char* out_color) {
    if (!img || !out_color) return;

    // Giới hạn x, y an toàn trong khung ảnh
    if (x < 0.0f) x = 0.0f;
    if (x > (float)(w - 1)) x = (float)(w - 1);
    if (y < 0.0f) y = 0.0f;
    if (y > (float)(h - 1)) y = (float)(h - 1);

    int x1 = (int)x;
    int y1 = (int)y;
    int x2 = (x1 + 1 < w) ? x1 + 1 : x1;
    int y2 = (y1 + 1 < h) ? y1 + 1 : y1;

    float a = x - (float)x1;
    float b = y - (float)y1;

    for (int c = 0; c < 3; c++) {
        float p1 = (float)img[(y1 * w + x1) * 3 + c];
        float p2 = (float)img[(y1 * w + x2) * 3 + c];
        float p3 = (float)img[(y2 * w + x1) * 3 + c];
        float p4 = (float)img[(y2 * w + x2) * 3 + c];

        float val = (1.0f - a) * (1.0f - b) * p1 + a * (1.0f - b) * p2 + 
                    (1.0f - a) * b * p3 + a * b * p4;
                        
        // Làm tròn +0.5f để tránh bị tối màu khi ép sang unsigned char
        int c_int = (int)(val + 0.5f);
        if (c_int < 0) c_int = 0;
        if (c_int > 255) c_int = 255;
        out_color[c] = (unsigned char)c_int;
    }
}

// Hàm phụ 3: Chuyển đổi tọa độ hệ A sang hệ Mid-plane (Warp phối cảnh đối xứng 2 bên)
static inline void helper_project_midplane(float xa, float ya, int wA, int hA, const float* H, float* out_xm, float* out_ym) {
#if WARP_MODE == WARP_MODE_MIDPLANE
    float cA_x = (float)wA * 0.5f;
    float cB_x = H[2] + (float)wA * 0.5f; // Điểm trung tâm ảnh B trong hệ tọa độ A
    float x_center = (cA_x + cB_x) * 0.5f; // Trọng tâm đường eo giữa 2 ảnh
    float yc = (float)hA * 0.5f;
    float s = MIDPLANE_FLARE_SLOPE;

    // Càng xa tâm trung tâm về 2 biên ngoài thì chiều cao càng dãn nở
    float dx = (xa <= x_center) ? (x_center - xa) : (xa - x_center);
    float scale = 1.0f + s * (dx / (float)wA);
    *out_xm = xa;
    *out_ym = yc + (ya - yc) * scale;
#else
    *out_xm = xa;
    *out_ym = ya;
#endif
}

// Hàm phụ 4: Chuyển đổi ngược từ tọa độ Mid-plane về hệ A (Inverse Warping)
static inline void helper_inverse_midplane(float xm, float ym, int wA, int hA, const float* H, float* out_xa, float* out_ya) {
#if WARP_MODE == WARP_MODE_MIDPLANE
    float cA_x = (float)wA * 0.5f;
    float cB_x = H[2] + (float)wA * 0.5f;
    float x_center = (cA_x + cB_x) * 0.5f;
    float yc = (float)hA * 0.5f;
    float s = MIDPLANE_FLARE_SLOPE;

    float dx = (xm <= x_center) ? (x_center - xm) : (xm - x_center);
    float scale = 1.0f + s * (dx / (float)wA);
    *out_xa = xm;
    *out_ya = yc + (ym - yc) / scale;
#else
    *out_xa = xm;
    *out_ya = ym;
#endif
}

// BƯỚC 2: Tính kích thước canvas và độ dời offset tự động
void v0_compute_canvas(int wA, int hA, int wB, int hB, const float* H,
                       int max_dim,
                       int* out_w, int* out_h, float* off_x, float* off_y) {
    if (!H || !out_w || !out_h || !off_x || !off_y) return;

    // 1. Tọa độ 4 góc ảnh A ban đầu và 4 góc ảnh B ban đầu
    float raw_cornersA[4][2] = {
        { 0.0f, 0.0f }, { (float)wA, 0.0f }, { (float)wA, (float)hA }, { 0.0f, (float)hA }
    };
    float raw_cornersB[4][2] = {
        { 0.0f, 0.0f }, { (float)wB, 0.0f }, { (float)wB, (float)hB }, { 0.0f, (float)hB }
    };

    float pts[8][2];

    // 2. Chiếu 4 góc ảnh A sang không gian chiếu (Midplane hoặc Planar A)
    for (int i = 0; i < 4; ++i) {
        helper_project_midplane(raw_cornersA[i][0], raw_cornersA[i][1], wA, hA, H, &pts[i][0], &pts[i][1]);
    }

    // 3. Chiếu 4 góc của ảnh B qua H, sau đó chiếu sang không gian chiếu
    int valid_proj = 1;
    for (int i = 0; i < 4; ++i) {
        float xb = raw_cornersB[i][0];
        float yb = raw_cornersB[i][1];
        float wb = H[6] * xb + H[7] * yb + H[8];

        if (fabsf(wb) <= 1e-6f) {
            valid_proj = 0;
            break;
        }

        float xa = (H[0] * xb + H[1] * yb + H[2]) / wb;
        float ya = (H[3] * xb + H[4] * yb + H[5]) / wb;
        helper_project_midplane(xa, ya, wA, hA, H, &pts[4 + i][0], &pts[4 + i][1]);
    }

    if (!valid_proj) {
        printf("v0_compute_canvas: Canh bao: phep chieu H khong hop le (wb <= 0). Dung canvas mac dinh.\n");
        *out_w = wA + wB;
        *out_h = (hA > hB) ? hA : hB;
        *off_x = 0.0f;
        *off_y = 0.0f;
        return;
    }

    // 4. Bounding box của cả 8 điểm (minX, minY, maxX, maxY)
    float minX = pts[0][0], maxX = pts[0][0];
    float minY = pts[0][1], maxY = pts[0][1];

    for (int i = 1; i < 8; ++i) {
        if (pts[i][0] < minX) minX = pts[i][0];
        if (pts[i][0] > maxX) maxX = pts[i][0];
        if (pts[i][1] < minY) minY = pts[i][1];
        if (pts[i][1] > maxY) maxY = pts[i][1];
    }

    // 5. Cộng thêm viền đệm padding quanh bounding box
    float pad = (float)CANVAS_PADDING;
    minX -= pad;
    minY -= pad;
    maxX += pad;
    maxY += pad;

    float raw_off_x = (minX < 0.0f) ? -minX : 0.0f;
    float raw_off_y = (minY < 0.0f) ? -minY : 0.0f;
    int raw_w = (int)ceilf(maxX + raw_off_x);
    int raw_h = (int)ceilf(maxY + raw_off_y);

    // 6. Giới hạn an toàn max_dim (tránh tràn RAM nếu ma trận kéo góc quá xa)
    if (max_dim <= 0) max_dim = CANVAS_MAX_DIM;
    if (raw_w > max_dim || raw_h > max_dim) {
        float scale = (float)max_dim / (float)((raw_w > raw_h) ? raw_w : raw_h);
        printf("v0_compute_canvas: Canvas vuot qua %d px (%dx%d). Thu ti le scale = %.3f\n",
               max_dim, raw_w, raw_h, scale);
        *out_w = (int)ceilf(raw_w * scale);
        *out_h = (int)ceilf(raw_h * scale);
        *off_x = raw_off_x * scale;
        *off_y = raw_off_y * scale;
    } else {
        *out_w = raw_w;
        *out_h = raw_h;
        *off_x = raw_off_x;
        *off_y = raw_off_y;
    }
}

// BƯỚC 4: Vẽ đường thẳng bằng thuật toán Bresenham với độ dày chỉ định
static void draw_line_bresenham(unsigned char* img, int w, int h, int x0, int y0, int x1, int y1,
                                unsigned char r, unsigned char g, unsigned char b, int thickness) {
    int dx = abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
    int dy = -abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
    int err = dx + dy, e2;
    int radius = thickness / 2;

    while (1) {
        for (int ty = -radius; ty <= radius; ++ty) {
            for (int tx = -radius; tx <= radius; ++tx) {
                int px = x0 + tx;
                int py = y0 + ty;
                if (px >= 0 && px < w && py >= 0 && py < h) {
                    int idx = (py * w + px) * 3;
                    img[idx]     = r;
                    img[idx + 1] = g;
                    img[idx + 2] = b;
                }
            }
        }
        if (x0 == x1 && y0 == y1) break;
        e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}

// BƯỚC 4: Vẽ khung viền minh họa (Hình thang ảnh A màu đỏ, Hình thang ảnh B màu xanh dương)
static void draw_trapezoid_outlines(unsigned char* img_out, int out_w, int out_h,
                                    int wA, int hA, int wB, int hB,
                                    const float* H, float off_x, float off_y) {
    // 1. Khung hình thang ảnh A (Đỏ): 4 góc của ảnh A sau phối cảnh
    float cA[4][2] = { {0, 0}, {(float)wA, 0}, {(float)wA, (float)hA}, {0, (float)hA} };
    int ax[4], ay[4];
    for (int i = 0; i < 4; ++i) {
        float xm, ym;
        helper_project_midplane(cA[i][0], cA[i][1], wA, hA, H, &xm, &ym);
        ax[i] = (int)(xm + off_x + 0.5f);
        ay[i] = (int)(ym + off_y + 0.5f);
    }
    for (int i = 0; i < 4; ++i) {
        int next = (i + 1) % 4;
        draw_line_bresenham(img_out, out_w, out_h, ax[i], ay[i], ax[next], ay[next], 255, 30, 30, OUTLINE_THICKNESS);
    }

    // 2. Khung hình thang ảnh B (Xanh dương): 4 góc ảnh B chiếu qua H và Midplane
    float cB[4][2] = { {0, 0}, {(float)wB, 0}, {(float)wB, (float)hB}, {0, (float)hB} };
    int bx[4], by[4];
    for (int i = 0; i < 4; ++i) {
        float wb = H[6] * cB[i][0] + H[7] * cB[i][1] + H[8];
        if (fabsf(wb) > 1e-6f) {
            float xa = (H[0] * cB[i][0] + H[1] * cB[i][1] + H[2]) / wb;
            float ya = (H[3] * cB[i][0] + H[4] * cB[i][1] + H[5]) / wb;
            float xm, ym;
            helper_project_midplane(xa, ya, wA, hA, H, &xm, &ym);
            bx[i] = (int)(xm + off_x + 0.5f);
            by[i] = (int)(ym + off_y + 0.5f);
        } else {
            bx[i] = 0; by[i] = 0;
        }
    }
    for (int i = 0; i < 4; ++i) {
        int next = (i + 1) % 4;
        draw_line_bresenham(img_out, out_w, out_h, bx[i], by[i], bx[next], by[next], 30, 120, 255, OUTLINE_THICKNESS);
    }
}

// ============================================================================
// SEAMLINE + MULTI-BAND BLENDING (BURT & ADELSON 2-BAND PYRAMID FUSION)
// ============================================================================
// Làm mượt Separable 1D ngang + 1D dọc có chuẩn hóa (Normalized Convolution)
// Giúp làm phẳng mượt mà dải tần số thấp (ánh sáng/màu nền) mà không bị dẹt mép
static void helper_separable_blur_overlap(const float* src_delta, const float* src_mask,
                                          float* dst_delta, int bw, int bh, int radius) {
    if (bw <= 0 || bh <= 0 || radius <= 0) return;

    float* temp_delta = (float*)malloc((size_t)bw * bh * 3 * sizeof(float));
    float* temp_mask  = (float*)malloc((size_t)bw * bh * sizeof(float));
    float* blur_mask  = (float*)malloc((size_t)bw * bh * sizeof(float));

    if (!temp_delta || !temp_mask || !blur_mask) {
        if (temp_delta) free(temp_delta);
        if (temp_mask)  free(temp_mask);
        if (blur_mask)  free(blur_mask);
        memcpy(dst_delta, src_delta, (size_t)bw * bh * 3 * sizeof(float));
        return;
    }

    // 1. Quét ngang (Horizontal 1D Box Filter với cửa sổ trượt O(1) per pixel)
    for (int y = 0; y < bh; ++y) {
        float sum_r = 0.0f, sum_g = 0.0f, sum_b = 0.0f, sum_m = 0.0f;

        for (int k = -radius; k <= radius; ++k) {
            int cx = k < 0 ? 0 : (k >= bw ? bw - 1 : k);
            int idx = (y * bw + cx);
            sum_r += src_delta[idx * 3 + 0];
            sum_g += src_delta[idx * 3 + 1];
            sum_b += src_delta[idx * 3 + 2];
            sum_m += src_mask[idx];
        }

        for (int x = 0; x < bw; ++x) {
            int idx = (y * bw + x);
            temp_delta[idx * 3 + 0] = sum_r;
            temp_delta[idx * 3 + 1] = sum_g;
            temp_delta[idx * 3 + 2] = sum_b;
            temp_mask[idx]          = sum_m;

            int x_out = x - radius;
            int x_in  = x + radius + 1;
            int c_out = x_out < 0 ? 0 : (x_out >= bw ? bw - 1 : x_out);
            int c_in  = x_in < 0 ? 0 : (x_in >= bw ? bw - 1 : x_in);

            sum_r += src_delta[(y * bw + c_in) * 3 + 0] - src_delta[(y * bw + c_out) * 3 + 0];
            sum_g += src_delta[(y * bw + c_in) * 3 + 1] - src_delta[(y * bw + c_out) * 3 + 1];
            sum_b += src_delta[(y * bw + c_in) * 3 + 2] - src_delta[(y * bw + c_out) * 3 + 2];
            sum_m += src_mask[y * bw + c_in] - src_mask[y * bw + c_out];
        }
    }

    // 2. Quét dọc (Vertical 1D Box Filter với cửa sổ trượt O(1) per pixel)
    for (int x = 0; x < bw; ++x) {
        float sum_r = 0.0f, sum_g = 0.0f, sum_b = 0.0f, sum_m = 0.0f;

        for (int k = -radius; k <= radius; ++k) {
            int cy = k < 0 ? 0 : (k >= bh ? bh - 1 : k);
            int idx = (cy * bw + x);
            sum_r += temp_delta[idx * 3 + 0];
            sum_g += temp_delta[idx * 3 + 1];
            sum_b += temp_delta[idx * 3 + 2];
            sum_m += temp_mask[idx];
        }

        for (int y = 0; y < bh; ++y) {
            int idx = (y * bw + x);
            dst_delta[idx * 3 + 0] = sum_r;
            dst_delta[idx * 3 + 1] = sum_g;
            dst_delta[idx * 3 + 2] = sum_b;
            blur_mask[idx]         = sum_m;

            int y_out = y - radius;
            int y_in  = y + radius + 1;
            int c_out = y_out < 0 ? 0 : (y_out >= bh ? bh - 1 : y_out);
            int c_in  = y_in < 0 ? 0 : (y_in >= bh ? bh - 1 : y_in);

            sum_r += temp_delta[(c_in * bw + x) * 3 + 0] - temp_delta[(c_out * bw + x) * 3 + 0];
            sum_g += temp_delta[(c_in * bw + x) * 3 + 1] - temp_delta[(c_out * bw + x) * 3 + 1];
            sum_b += temp_delta[(c_in * bw + x) * 3 + 2] - temp_delta[(c_out * bw + x) * 3 + 2];
            sum_m += temp_mask[c_in * bw + x] - temp_mask[c_out * bw + x];
        }
    }

    // 3. Chuẩn hóa Normalized Convolution: delta_low = delta_sum / (mask_sum + eps)
    const size_t total_pix = (size_t)bw * bh;
    for (size_t i = 0; i < total_pix; ++i) {
        float m = blur_mask[i];
        if (m > 1e-3f) {
            dst_delta[i * 3 + 0] /= m;
            dst_delta[i * 3 + 1] /= m;
            dst_delta[i * 3 + 2] /= m;
        } else {
            dst_delta[i * 3 + 0] = 0.0f;
            dst_delta[i * 3 + 1] = 0.0f;
            dst_delta[i * 3 + 2] = 0.0f;
        }
    }

    free(temp_delta);
    free(temp_mask);
    free(blur_mask);
}

// ----------------------------------------------------------------------------
// SEAM CUTTING THEO ĐỘ TƯƠNG ĐỒNG (Min-cost path / Dynamic Programming)
// Đường cắt KHÔNG còn là đường hình học tùy ý (cách đều 2 mép) mà đi qua nơi hai ảnh sau khi warp
// KHỚP NHAU NHẤT (khác biệt màu + khác biệt gradient nhỏ), tức là nơi các đặc trưng hai ảnh
// thực sự trùng nhau về không gian. Cạnh sắc (tần số cao) giữ 100% từ 1 ảnh, màu nền (tần số thấp)
// được bù mượt quanh đường cắt (Burt & Adelson).
// ----------------------------------------------------------------------------
#ifndef SEAM_DP_ENABLE
#define SEAM_DP_ENABLE 1
#endif

#define SEAM_LUM(p) (0.299f * (float)(p)[0] + 0.587f * (float)(p)[1] + 0.114f * (float)(p)[2])

static void helper_seam_dp_blend(unsigned char* imgA_rgb, int wA, int hA,
                                 unsigned char* imgB_rgb, int wB, int hB,
                                 const float* H, const float* H_inv, float off_x, float off_y,
                                 unsigned char* out, int out_w,
                                 int min_ox, int max_ox, int min_oy, int max_oy, int blur_radius) {
    const int bw = max_ox - min_ox + 1;
    const int bh = max_oy - min_oy + 1;
    const size_t npix = (size_t)bw * bh;

    float* delta_raw = (float*)calloc(npix * 3, sizeof(float));
    float* mask_ov   = (float*)calloc(npix, sizeof(float));
    float* delta_low = (float*)malloc(npix * 3 * sizeof(float));
    unsigned char* ovA = (unsigned char*)malloc(npix * 3);
    unsigned char* ovB = (unsigned char*)malloc(npix * 3);
    float* en        = (float*)malloc(npix * sizeof(float));
    float* dp        = (float*)malloc(npix * sizeof(float));
    signed char* par = (signed char*)malloc(npix);
    int* lo = (int*)malloc((size_t)bh * sizeof(int));
    int* hi = (int*)malloc((size_t)bh * sizeof(int));
    int* sx = (int*)malloc((size_t)bh * sizeof(int));

    if (!delta_raw || !mask_ov || !delta_low || !ovA || !ovB || !en || !dp || !par || !lo || !hi || !sx) goto cleanup;

    // 1. Lấy màu A và B tại mọi pixel chồng lấn
    for (int y = 0; y < bh; ++y) {
        float ym = (float)(y + min_oy) - off_y;
        for (int x = 0; x < bw; ++x) {
            float xm = (float)(x + min_ox) - off_x;
            float xa, ya;
            helper_inverse_midplane(xm, ym, wA, hA, H, &xa, &ya);
            size_t b = (size_t)y * bw + x;
            if (!(xa >= 0.0f && xa < (float)(wA - 1) && ya >= 0.0f && ya < (float)(hA - 1))) continue;
            float w_B = H_inv[6] * xa + H_inv[7] * ya + H_inv[8];
            if (fabsf(w_B) <= 1e-6f) continue;
            float x_B = (H_inv[0] * xa + H_inv[1] * ya + H_inv[2]) / w_B;
            float y_B = (H_inv[3] * xa + H_inv[4] * ya + H_inv[5]) / w_B;
            if (!(x_B >= 0.0f && x_B < (float)(wB - 1) && y_B >= 0.0f && y_B < (float)(hB - 1))) continue;
            helper_bilinear_interpolate(imgA_rgb, wA, hA, xa, ya, &ovA[b * 3]);
            helper_bilinear_interpolate(imgB_rgb, wB, hB, x_B, y_B, &ovB[b * 3]);
            for (int c = 0; c < 3; ++c) delta_raw[b * 3 + c] = (float)ovB[b * 3 + c] - (float)ovA[b * 3 + c];
            mask_ov[b] = 1.0f;
        }
    }

    // 2. Năng lượng bất tương đồng = |ΔRGB| + 0.5*|Δgradient| (chỉ tại pixel hợp lệ ở cả 2 ảnh)
    for (int y = 0; y < bh; ++y) {
        lo[y] = bw; hi[y] = -1;
        for (int x = 0; x < bw; ++x) {
            size_t b = (size_t)y * bw + x;
            if (mask_ov[b] > 0.5f) {
                if (x < lo[y]) lo[y] = x;
                if (x > hi[y]) hi[y] = x;
            }
            en[b] = 1e9f;
        }
    }
    for (int y = 0; y < bh; ++y) {
        for (int x = lo[y]; x <= hi[y]; ++x) {
            size_t b = (size_t)y * bw + x;
            if (mask_ov[b] <= 0.5f) continue;
            float ec = (fabsf(delta_raw[b * 3]) + fabsf(delta_raw[b * 3 + 1]) + fabsf(delta_raw[b * 3 + 2])) / 3.0f;
            float eg = 0.0f;
            if (x > 0 && x < bw - 1 && y > 0 && y < bh - 1) {
                size_t bl = b - 1, br = b + 1, bu = b - bw, bd = b + bw;
                if (mask_ov[bl] > 0.5f && mask_ov[br] > 0.5f && mask_ov[bu] > 0.5f && mask_ov[bd] > 0.5f) {
                    float gxA = SEAM_LUM(&ovA[br * 3]) - SEAM_LUM(&ovA[bl * 3]);
                    float gxB = SEAM_LUM(&ovB[br * 3]) - SEAM_LUM(&ovB[bl * 3]);
                    float gyA = SEAM_LUM(&ovA[bd * 3]) - SEAM_LUM(&ovA[bu * 3]);
                    float gyB = SEAM_LUM(&ovB[bd * 3]) - SEAM_LUM(&ovB[bu * 3]);
                    eg = 0.5f * (fabsf(gxA - gxB) + fabsf(gyA - gyB));
                }
            }
            en[b] = ec + 0.5f * eg;
        }
    }

    // 3. Quy hoạch động tìm đường cắt chi phí nhỏ nhất (mỗi hàng dịch tối đa ±1 px)
    const float MOVE_PEN = 2.0f;
    for (int y = 0; y < bh; ++y) {
        for (int x = lo[y]; x <= hi[y]; ++x) {
            size_t b = (size_t)y * bw + x;
            float best = 1e30f; signed char bp = 127;
            if (y > 0 && hi[y - 1] >= lo[y - 1]) {
                for (int d = -1; d <= 1; ++d) {
                    int xp = x + d;
                    if (xp < lo[y - 1] || xp > hi[y - 1]) continue;
                    float v = dp[(size_t)(y - 1) * bw + xp] + (d ? MOVE_PEN : 0.0f);
                    if (v < best) { best = v; bp = (signed char)d; }
                }
            }
            if (bp == 127) { dp[b] = en[b]; par[b] = 127; }
            else           { dp[b] = en[b] + best; par[b] = bp; }
        }
    }
    for (int y = bh - 1; y >= 0; --y) {
        if (hi[y] < lo[y]) { sx[y] = -1; continue; }
        if (y == bh - 1 || sx[y + 1] < 0 || par[(size_t)(y + 1) * bw + sx[y + 1]] == 127) {
            int bx = lo[y]; float bv = dp[(size_t)y * bw + bx];
            for (int x = lo[y] + 1; x <= hi[y]; ++x) {
                float v = dp[(size_t)y * bw + x];
                if (v < bv) { bv = v; bx = x; }
            }
            sx[y] = bx;
        } else {
            sx[y] = sx[y + 1] + par[(size_t)(y + 1) * bw + sx[y + 1]];
        }
    }

    // 4. Làm mượt dải tần số thấp (độ sáng/màu nền) rồi bù quanh đường cắt
    helper_separable_blur_overlap(delta_raw, mask_ov, delta_low, bw, bh, blur_radius);
    const float RAMP = (float)((bw / 2 > 60) ? ((bw / 2 < 220) ? bw / 2 : 220) : 60);
    for (int y = 0; y < bh; ++y) {
        if (sx[y] < 0) continue;
        for (int x = lo[y]; x <= hi[y]; ++x) {
            size_t b = (size_t)y * bw + x;
            if (mask_ov[b] <= 0.5f) continue;
            int isA = (x < sx[y]);
            float s = isA ? (float)(sx[y] - x) : (float)(x - sx[y]);
            float wgt = 0.5f * (1.0f - s / RAMP);
            if (wgt < 0.0f) wgt = 0.0f;
            size_t o = ((size_t)(y + min_oy) * out_w + (x + min_ox)) * 3;
            for (int c = 0; c < 3; ++c) {
                float base = isA ? (float)ovA[b * 3 + c] : (float)ovB[b * 3 + c];
                float val = base + (isA ? wgt : -wgt) * delta_low[b * 3 + c] + 0.5f;
                if (val < 0.0f) val = 0.0f;
                if (val > 255.0f) val = 255.0f;
                out[o + c] = (unsigned char)val;
            }
        }
    }

cleanup:
    free(delta_raw); free(mask_ov); free(delta_low); free(ovA); free(ovB);
    free(en); free(dp); free(par); free(lo); free(hi); free(sx);
}

// BƯỚC 3: Uốn cong và Pha trộn (Inverse Warping, Nền Trắng, Feathering Blending)
void v0_warp_and_blend(unsigned char* imgA_rgb, int wA, int hA, 
                       unsigned char* imgB_rgb, int wB, int hB, 
                       float* H, unsigned char* img_out_panorama, int out_w, int out_h) {
    if (!imgA_rgb || !imgB_rgb || !H || !img_out_panorama || out_w <= 0 || out_h <= 0) return;

#if USE_LEGACY_CANVAS
    // =========================================================================
    // CHẾ ĐỘ CŨ (USE_LEGACY_CANVAS = 1): Ảnh A cố định tại (0,0), nền đen, (A+B)/2
    // =========================================================================
    float H_inv[9];
    helper_invert_3x3(H, H_inv);

    for (int y = 0; y < out_h; y++) {
        for (int x = 0; x < out_w; x++) {
            int out_idx = (y * out_w + x) * 3;
            unsigned char colorA[3] = {0, 0, 0};
            int in_A = 0;

            if (x < wA && y < hA) {
                int a_idx = (y * wA + x) * 3;
                colorA[0] = imgA_rgb[a_idx];
                colorA[1] = imgA_rgb[a_idx + 1];
                colorA[2] = imgA_rgb[a_idx + 2];
                in_A = 1;
            }

            unsigned char colorB[3] = {0, 0, 0};
            int in_B = 0;
            float w_B = H_inv[6] * x + H_inv[7] * y + H_inv[8];

            if (fabsf(w_B) > 1e-6f) {
                float x_B = (H_inv[0] * x + H_inv[1] * y + H_inv[2]) / w_B;
                float y_B = (H_inv[3] * x + H_inv[4] * y + H_inv[5]) / w_B;

                if (x_B >= 0.0f && x_B < (float)(wB - 1) && y_B >= 0.0f && y_B < (float)(hB - 1)) {
                    helper_bilinear_interpolate(imgB_rgb, wB, hB, x_B, y_B, colorB);
                    in_B = 1;
                }
            }

            if (in_A && in_B) {
                img_out_panorama[out_idx]     = (unsigned char)(((int)colorA[0] + (int)colorB[0]) / 2);
                img_out_panorama[out_idx + 1] = (unsigned char)(((int)colorA[1] + (int)colorB[1]) / 2);
                img_out_panorama[out_idx + 2] = (unsigned char)(((int)colorA[2] + (int)colorB[2]) / 2);
            } else if (in_A) {
                img_out_panorama[out_idx]     = colorA[0];
                img_out_panorama[out_idx + 1] = colorA[1];
                img_out_panorama[out_idx + 2] = colorA[2];
            } else if (in_B) {
                img_out_panorama[out_idx]     = colorB[0];
                img_out_panorama[out_idx + 1] = colorB[1];
                img_out_panorama[out_idx + 2] = colorB[2];
            } else {
                img_out_panorama[out_idx]     = 0;
                img_out_panorama[out_idx + 1] = 0;
                img_out_panorama[out_idx + 2] = 0;
            }
        }
    }
#else
    // =========================================================================
    // CHẾ ĐỘ MỚI (USE_LEGACY_CANVAS = 0): Tự động Canvas, Nền Trắng, Feather Blending
    // =========================================================================
    // 1. Tính toán ma trận nghịch đảo H^-1
    float H_inv[9];
    if (!helper_invert_3x3(H, H_inv)) {
        printf("v0_warp_and_blend: Loi: Ma tran Homography H suy bien, khong the nghich dao.\n");
        return;
    }

    // 2. Tính offset dịch chuyển tọa độ để không bị mất góc âm
    int calc_w, calc_h;
    float off_x = 0.0f, off_y = 0.0f;
    v0_compute_canvas(wA, hA, wB, hB, H, CANVAS_MAX_DIM, &calc_w, &calc_h, &off_x, &off_y);

    // Bounding box vùng chồng lấn (phục vụ Multi-band Blending)
    int min_ox = out_w, max_ox = -1;
    int min_oy = out_h, max_oy = -1;

    // 3. Quét toàn bộ điểm ảnh trên canvas đầu ra
    for (int y = 0; y < out_h; y++) {
        float ym = (float)y - off_y;

        for (int x = 0; x < out_w; x++) {
            float xm = (float)x - off_x;
            int out_idx = (y * out_w + x) * 3;

            // Chuyển ngược từ không gian phối cảnh canvas về không gian hệ ảnh A
            float xa, ya;
            helper_inverse_midplane(xm, ym, wA, hA, H, &xa, &ya);

            // --- ẢNH A: Kiểm tra xem pixel có nằm trong Ảnh A không ---
            unsigned char colorA[3] = {0, 0, 0};
            int in_A = 0;
            if (xa >= 0.0f && xa < (float)(wA - 1) && ya >= 0.0f && ya < (float)(hA - 1)) {
                helper_bilinear_interpolate(imgA_rgb, wA, hA, xa, ya, colorA);
                in_A = 1;
            }

            // --- ẢNH B: Ánh xạ ngược tọa độ hệ A về hệ B qua H^-1 ---
            unsigned char colorB[3] = {0, 0, 0};
            int in_B = 0;
            float x_B = 0.0f, y_B = 0.0f;
            float w_B = H_inv[6] * xa + H_inv[7] * ya + H_inv[8];

            if (fabsf(w_B) > 1e-6f) { // Kiểm tra tránh chia cho 0 và điểm sau camera
                x_B = (H_inv[0] * xa + H_inv[1] * ya + H_inv[2]) / w_B;
                y_B = (H_inv[3] * xa + H_inv[4] * ya + H_inv[5]) / w_B;

                if (x_B >= 0.0f && x_B < (float)(wB - 1) && y_B >= 0.0f && y_B < (float)(hB - 1)) {
                    helper_bilinear_interpolate(imgB_rgb, wB, hB, x_B, y_B, colorB);
                    in_B = 1;
                }
            }

            // --- BLENDING & XỬ LÝ MÀU SẮC ---
            if (in_A && in_B) {
#if BLEND_MODE == BLEND_MODE_MULTIBAND
                // Ghi nhận bounding box vùng chồng lấn
                if (x < min_ox) min_ox = x;
                if (x > max_ox) max_ox = x;
                if (y < min_oy) min_oy = y;
                if (y > max_oy) max_oy = y;

                // TẦN SỐ CAO: Cắt dứt khoát theo Hard Seam (chọn 1 trong 2 dựa trên khoảng cách tới mép)
                float dA_x = fminf(xa, (float)wA - 1.0f - xa);
                float dA_y = fminf(ya, (float)hA - 1.0f - ya);
                float distA = fminf(dA_x, dA_y);
                if (distA < 0.0f) distA = 0.0f;

                float dB_x = fminf(x_B, (float)wB - 1.0f - x_B);
                float dB_y = fminf(y_B, (float)hB - 1.0f - y_B);
                float distB = fminf(dB_x, dB_y);
                if (distB < 0.0f) distB = 0.0f;

                // Lấy 100% từ 1 ảnh (Zero Ghosting, cạnh sắc nét)
                if (distA >= distB) {
                    img_out_panorama[out_idx]     = colorA[0];
                    img_out_panorama[out_idx + 1] = colorA[1];
                    img_out_panorama[out_idx + 2] = colorA[2];
                } else {
                    img_out_panorama[out_idx]     = colorB[0];
                    img_out_panorama[out_idx + 1] = colorB[1];
                    img_out_panorama[out_idx + 2] = colorB[2];
                }
#elif BLEND_MODE == BLEND_MODE_FEATHER
                // Blending mềm mại dựa trên khoảng cách tới 4 mép biên (Feathering)
                float dA_x = fminf(xa, (float)wA - 1.0f - xa);
                float dA_y = fminf(ya, (float)hA - 1.0f - ya);
                float distA = fminf(dA_x, dA_y);
                if (distA < 0.0f) distA = 0.0f;

                float dB_x = fminf(x_B, (float)wB - 1.0f - x_B);
                float dB_y = fminf(y_B, (float)hB - 1.0f - y_B);
                float distB = fminf(dB_x, dB_y);
                if (distB < 0.0f) distB = 0.0f;

                float sumDist = distA + distB;
                if (sumDist > 1e-4f) {
                    float wA_norm = distA / sumDist;
                    float wB_norm = distB / sumDist;
                    img_out_panorama[out_idx]     = (unsigned char)(wA_norm * colorA[0] + wB_norm * colorB[0] + 0.5f);
                    img_out_panorama[out_idx + 1] = (unsigned char)(wA_norm * colorA[1] + wB_norm * colorB[1] + 0.5f);
                    img_out_panorama[out_idx + 2] = (unsigned char)(wA_norm * colorA[2] + wB_norm * colorB[2] + 0.5f);
                } else {
                    img_out_panorama[out_idx]     = (unsigned char)(((int)colorA[0] + (int)colorB[0]) / 2);
                    img_out_panorama[out_idx + 1] = (unsigned char)(((int)colorA[1] + (int)colorB[1]) / 2);
                    img_out_panorama[out_idx + 2] = (unsigned char)(((int)colorA[2] + (int)colorB[2]) / 2);
                }
#else
                // Chế độ Average: (A + B) / 2
                img_out_panorama[out_idx]     = (unsigned char)(((int)colorA[0] + (int)colorB[0]) / 2);
                img_out_panorama[out_idx + 1] = (unsigned char)(((int)colorA[1] + (int)colorB[1]) / 2);
                img_out_panorama[out_idx + 2] = (unsigned char)(((int)colorA[2] + (int)colorB[2]) / 2);
#endif
            } else if (in_A) {
                img_out_panorama[out_idx]     = colorA[0];
                img_out_panorama[out_idx + 1] = colorA[1];
                img_out_panorama[out_idx + 2] = colorA[2];
            } else if (in_B) {
                img_out_panorama[out_idx]     = colorB[0];
                img_out_panorama[out_idx + 1] = colorB[1];
                img_out_panorama[out_idx + 2] = colorB[2];
            } else {
                // NỀN TRẮNG: pixel không thuộc ảnh nào được tô màu trắng (255, 255, 255)
                img_out_panorama[out_idx]     = 255;
                img_out_panorama[out_idx + 1] = 255;
                img_out_panorama[out_idx + 2] = 255;
            }
        }
    }

#if BLEND_MODE == BLEND_MODE_MULTIBAND
    // BƯỚC 2: FUSION TẦN SỐ THẤP (BURT & ADELSON MULTI-BAND BLENDING)
    // Tự động triệt tiêu vệt cắt ranh giới độ sáng/phơi sáng mà vẫn giữ 100% cạnh sắc nét không bị bóng ma
#if SEAM_DP_ENABLE
    if (min_ox <= max_ox && min_oy <= max_oy) {
        int bw_ = max_ox - min_ox + 1;
        int blur_radius_ = (bw_ > 300) ? 45 : (bw_ / 6 + 5);
        helper_seam_dp_blend(imgA_rgb, wA, hA, imgB_rgb, wB, hB, H, H_inv, off_x, off_y,
                             img_out_panorama, out_w, min_ox, max_ox, min_oy, max_oy, blur_radius_);
    }
#else
    if (min_ox <= max_ox && min_oy <= max_oy) {
        int bw = max_ox - min_ox + 1;
        int bh = max_oy - min_oy + 1;
        size_t box_npix = (size_t)bw * bh;

        float* delta_raw = (float*)calloc(box_npix * 3, sizeof(float));
        float* mask_ov   = (float*)calloc(box_npix, sizeof(float));
        float* delta_low = (float*)malloc(box_npix * 3 * sizeof(float));

        if (delta_raw && mask_ov && delta_low) {
            // Quét lại chỉ trong bounding box vùng chồng lấn
            for (int y = min_oy; y <= max_oy; ++y) {
                float ym = (float)y - off_y;
                for (int x = min_ox; x <= max_ox; ++x) {
                    float xm = (float)x - off_x;
                    float xa, ya;
                    helper_inverse_midplane(xm, ym, wA, hA, H, &xa, &ya);

                    if (xa >= 0.0f && xa < (float)(wA - 1) && ya >= 0.0f && ya < (float)(hA - 1)) {
                        float w_B = H_inv[6] * xa + H_inv[7] * ya + H_inv[8];
                        if (fabsf(w_B) > 1e-6f) {
                            float x_B = (H_inv[0] * xa + H_inv[1] * ya + H_inv[2]) / w_B;
                            float y_B = (H_inv[3] * xa + H_inv[4] * ya + H_inv[5]) / w_B;

                            if (x_B >= 0.0f && x_B < (float)(wB - 1) && y_B >= 0.0f && y_B < (float)(hB - 1)) {
                                unsigned char cA[3], cB[3];
                                helper_bilinear_interpolate(imgA_rgb, wA, hA, xa, ya, cA);
                                helper_bilinear_interpolate(imgB_rgb, wB, hB, x_B, y_B, cB);

                                int b_idx = (y - min_oy) * bw + (x - min_ox);
                                delta_raw[b_idx * 3 + 0] = (float)cB[0] - (float)cA[0];
                                delta_raw[b_idx * 3 + 1] = (float)cB[1] - (float)cA[1];
                                delta_raw[b_idx * 3 + 2] = (float)cB[2] - (float)cA[2];
                                mask_ov[b_idx]           = 1.0f;
                            }
                        }
                    }
                }
            }

            // Bán kính làm mượt dải tần số thấp tỉ lệ theo kích thước ảnh
            int blur_radius = (bw > 300) ? 45 : (bw / 6 + 5);
            helper_separable_blur_overlap(delta_raw, mask_ov, delta_low, bw, bh, blur_radius);

            // Bù dải tần số thấp mượt mà qua vết cắt
            for (int y = min_oy; y <= max_oy; ++y) {
                float ym = (float)y - off_y;
                for (int x = min_ox; x <= max_ox; ++x) {
                    int b_idx = (y - min_oy) * bw + (x - min_ox);
                    if (mask_ov[b_idx] > 0.5f) {
                        float xm = (float)x - off_x;
                        float xa, ya;
                        helper_inverse_midplane(xm, ym, wA, hA, H, &xa, &ya);
                        float w_B = H_inv[6] * xa + H_inv[7] * ya + H_inv[8];
                        float x_B = (H_inv[0] * xa + H_inv[1] * ya + H_inv[2]) / w_B;
                        float y_B = (H_inv[3] * xa + H_inv[4] * ya + H_inv[5]) / w_B;

                        float dA_x = fminf(xa, (float)wA - 1.0f - xa);
                        float dA_y = fminf(ya, (float)hA - 1.0f - ya);
                        float distA = fminf(dA_x, dA_y);
                        if (distA < 0.0f) distA = 0.0f;

                        float dB_x = fminf(x_B, (float)wB - 1.0f - x_B);
                        float dB_y = fminf(y_B, (float)hB - 1.0f - y_B);
                        float distB = fminf(dB_x, dB_y);
                        if (distB < 0.0f) distB = 0.0f;

                        float sumDist = distA + distB;
                        float W = (sumDist > 1e-4f) ? (distA / sumDist) : 0.5f;

                        int out_idx = (y * out_w + x) * 3;
                        if (distA >= distB) {
                            // Phía A: Bù (1 - W) * delta_low
                            for (int c = 0; c < 3; ++c) {
                                float val = (float)img_out_panorama[out_idx + c] + (1.0f - W) * delta_low[b_idx * 3 + c] + 0.5f;
                                if (val < 0.0f) val = 0.0f;
                                if (val > 255.0f) val = 255.0f;
                                img_out_panorama[out_idx + c] = (unsigned char)val;
                            }
                        } else {
                            // Phía B: Trừ W * delta_low
                            for (int c = 0; c < 3; ++c) {
                                float val = (float)img_out_panorama[out_idx + c] - W * delta_low[b_idx * 3 + c] + 0.5f;
                                if (val < 0.0f) val = 0.0f;
                                if (val > 255.0f) val = 255.0f;
                                img_out_panorama[out_idx + c] = (unsigned char)val;
                            }
                        }
                    }
                }
            }

            free(delta_raw);
            free(mask_ov);
            free(delta_low);
        }
    }
#endif /* SEAM_DP_ENABLE */
#endif

#if DRAW_OUTLINES
    // Vẽ khung viền đỏ (A) và xanh dương (B) như Figure 1
    draw_trapezoid_outlines(img_out_panorama, out_w, out_h, wA, hA, wB, hB, H, off_x, off_y);
#endif

#endif
}
