// Authors: Nhóm 15
// External sources adapted from: none (không chép code ngoài). Thuật toán tham khảo:
//   - Harris & Stephens, "A combined corner and edge detector", 1988
//   - Calonder et al., "BRIEF: Binary Robust Independent Elementary Features", ECCV 2010
//   - Hartley & Zisserman, "Multiple View Geometry", ch. 4 (DLT, chuẩn hoá toạ độ)
//   - Fischler & Bolles, "RANSAC", 1981
//
// v0_sequential.cpp - V0: bản tuần tự (1 luồng, không OpenMP/SIMD) của 6 stage ghép panorama.
// Mọi mảng 2D được trải phẳng thành mảng 1D theo thứ tự hàng (row-major).
// Thiết kế để dễ ánh xạ sang CUDA: mỗi stage chỉ gồm các bước stencil / per-pixel / per-keypoint /
// per-match / per-hypothesis rời rạc, không dùng cấu trúc dữ liệu động.

#include "versions.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef char desc_length_must_be_multiple_of_8[(DESC_LENGTH % 8 == 0) ? 1 : -1];

// ============================================================================
// Tiện ích
// ============================================================================
static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

static inline uint32_t xorshift32(uint32_t* s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

// Bộ đệm làm việc tĩnh, chỉ tăng kích thước: cấp phát nằm ngoài vùng đo thời gian (lần warm-up).
static struct {
    float* f[7];
    size_t f_n;
    unsigned char* u8;
    size_t u8_n;
} g_ws = { { NULL, NULL, NULL, NULL, NULL, NULL, NULL }, 0, NULL, 0 };

static float** ws_floats(size_t n) {
    if (g_ws.f_n < n) {
        for (int i = 0; i < 7; ++i) {
            free(g_ws.f[i]);
            g_ws.f[i] = (float*)malloc(n * sizeof(float));
        }
        g_ws.f_n = n;
    }
    return g_ws.f;
}

static unsigned char* ws_u8(size_t n) {
    if (g_ws.u8_n < n) {
        free(g_ws.u8);
        g_ws.u8 = (unsigned char*)malloc(n);
        g_ws.u8_n = n;
    }
    return g_ws.u8;
}

void v0_cleanup(void) {
    for (int i = 0; i < 7; ++i) { free(g_ws.f[i]); g_ws.f[i] = NULL; }
    free(g_ws.u8);
    g_ws.u8 = NULL;
    g_ws.f_n = g_ws.u8_n = 0;
}

// ============================================================================
// STAGE 1: PREPROCESS  (RGB -> xám -> Gaussian tách)
//   GPU: kernel per-pixel (gray) + stencil 1D x2 (blur). Toàn số nguyên => GPU khớp V0 từng bit.
// ============================================================================
static const int GAUSS_WT[2 * GAUSS_RADIUS + 1] = GAUSS_WEIGHTS;   // tổng = 256

static void rgb_to_gray(const unsigned char* rgb, unsigned char* gray, int width, int height) {
    const size_t npix = (size_t)width * height;
    for (size_t i = 0; i < npix; ++i) {
        int r = rgb[i * 3 + 0], g = rgb[i * 3 + 1], b = rgb[i * 3 + 2];
        gray[i] = (unsigned char)((77 * r + 150 * g + 29 * b) >> 8);    // ITU-R BT.601
    }
}

static void gaussian_blur_u8(unsigned char* img, int width, int height) {
    unsigned char* tmp = ws_u8((size_t)width * height);

    for (int y = 0; y < height; ++y) {                  // pass ngang
        for (int x = 0; x < width; ++x) {
            int sum = 0;
            for (int k = -GAUSS_RADIUS; k <= GAUSS_RADIUS; ++k)
                sum += img[y * width + clampi(x + k, 0, width - 1)] * GAUSS_WT[k + GAUSS_RADIUS];
            tmp[y * width + x] = (unsigned char)((sum + 128) >> 8);
        }
    }
    for (int y = 0; y < height; ++y) {                  // pass dọc
        for (int x = 0; x < width; ++x) {
            int sum = 0;
            for (int k = -GAUSS_RADIUS; k <= GAUSS_RADIUS; ++k)
                sum += tmp[clampi(y + k, 0, height - 1) * width + x] * GAUSS_WT[k + GAUSS_RADIUS];
            img[y * width + x] = (unsigned char)((sum + 128) >> 8);
        }
    }
}

void v0_preprocess(const unsigned char* img_in_rgb, unsigned char* img_out_gray, int width, int height) {
    rgb_to_gray(img_in_rgb, img_out_gray, width, height);
    gaussian_blur_u8(img_out_gray, width, height);
}

// ============================================================================
// STAGE 2: KEYPOINT DETECTION  (Harris + NMS + chọn top-N theo ô lưới)
//   GPU: (a) gradient+tensor: per-pixel; (b) cửa sổ Gaussian: stencil tách; (c) R: per-pixel;
//        (d) R_max: reduction; (e) NMS + chọn top-N: mỗi block một ô lưới (không cần sort toàn cục).
// ============================================================================
// Làm mờ Gaussian tách 7 tap cho mảng float (cửa sổ tích phân của ma trận cấu trúc Harris)
static void blur7_float(const float* src, float* dst, float* tmp, int width, int height) {
    float wt[2 * GAUSS_RADIUS + 1];
    for (int i = 0; i < 2 * GAUSS_RADIUS + 1; ++i) wt[i] = (float)GAUSS_WT[i] * (1.0f / 256.0f);

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float sum = 0.0f;
            for (int k = -GAUSS_RADIUS; k <= GAUSS_RADIUS; ++k)
                sum += src[y * width + clampi(x + k, 0, width - 1)] * wt[k + GAUSS_RADIUS];
            tmp[y * width + x] = sum;
        }
    }
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float sum = 0.0f;
            for (int k = -GAUSS_RADIUS; k <= GAUSS_RADIUS; ++k)
                sum += tmp[clampi(y + k, 0, height - 1) * width + x] * wt[k + GAUSS_RADIUS];
            dst[y * width + x] = sum;
        }
    }
}

// Chèn keypoint vào danh sách top-N (giảm dần theo response) của một ô lưới.
// Bằng nhau => giữ điểm đến trước (thứ tự quét raster) để kết quả xác định.
static void cell_insert(Keypoint* arr, int* count, int cap, const Keypoint& kp) {
    int i;
    if (*count < cap) {
        i = (*count)++;
        arr[i] = kp;
    } else if (kp.response > arr[cap - 1].response) {
        i = cap - 1;
        arr[i] = kp;
    } else {
        return;
    }
    while (i > 0 && arr[i].response > arr[i - 1].response) {
        Keypoint t = arr[i]; arr[i] = arr[i - 1]; arr[i - 1] = t;
        --i;
    }
}

int v0_detect_keypoints(const unsigned char* img_gray, int width, int height, Keypoint* out_kpts, int max_kpts) {
    const int m = KEYPOINT_BORDER;
    if (width <= 2 * m + 1 || height <= 2 * m + 1) return 0;

    const size_t npix = (size_t)width * height;
    float** f = ws_floats(npix);
    float *Ixx = f[0], *Iyy = f[1], *Ixy = f[2], *Sxx = f[3], *Syy = f[4], *Sxy = f[5], *tmp = f[6];

    // (a) Gradient Sobel 3x3 (chia 8 để có đơn vị "mức xám / pixel") và các tích Ix^2, Iy^2, IxIy
    for (int y = 0; y < height; ++y) {
        const int ym = clampi(y - 1, 0, height - 1) * width;
        const int y0 = y * width;
        const int yp = clampi(y + 1, 0, height - 1) * width;
        for (int x = 0; x < width; ++x) {
            const int xm = clampi(x - 1, 0, width - 1);
            const int xp = clampi(x + 1, 0, width - 1);
            const float ix = (float)((img_gray[ym + xp] + 2 * img_gray[y0 + xp] + img_gray[yp + xp]) -
                                     (img_gray[ym + xm] + 2 * img_gray[y0 + xm] + img_gray[yp + xm])) * 0.125f;
            const float iy = (float)((img_gray[yp + xm] + 2 * img_gray[yp + x] + img_gray[yp + xp]) -
                                     (img_gray[ym + xm] + 2 * img_gray[ym + x] + img_gray[ym + xp])) * 0.125f;
            Ixx[y0 + x] = ix * ix;
            Iyy[y0 + x] = iy * iy;
            Ixy[y0 + x] = ix * iy;
        }
    }

    // (b) Cửa sổ Gaussian tích phân ma trận cấu trúc
    blur7_float(Ixx, Sxx, tmp, width, height);
    blur7_float(Iyy, Syy, tmp, width, height);
    blur7_float(Ixy, Sxy, tmp, width, height);

    // (c) Đáp ứng Harris R = det(M) - k * trace(M)^2  (ghi đè lên Ixx)
    float* R = Ixx;
    for (size_t i = 0; i < npix; ++i) {
        const float det = Sxx[i] * Syy[i] - Sxy[i] * Sxy[i];
        const float tr = Sxx[i] + Syy[i];
        R[i] = det - HARRIS_K * tr * tr;
    }

    // (d) R_max trên vùng hợp lệ -> ngưỡng tương đối (không phụ thuộc độ phân giải / độ tương phản)
    float rmax = 0.0f;
    for (int y = m; y < height - m; ++y)
        for (int x = m; x < width - m; ++x)
            if (R[y * width + x] > rmax) rmax = R[y * width + x];
    if (rmax <= 0.0f) return 0;
    const float thr = HARRIS_REL_THRESH * rmax;

    // (e) NMS (2r+1)^2 + giữ top-N điểm mạnh nhất mỗi ô lưới => keypoint phân bố đều trên ảnh
    const int cells = GRID_COLS * GRID_ROWS;
    int per_cell = max_kpts / cells;
    if (per_cell < 1) per_cell = 1;
    Keypoint* cell_k = (Keypoint*)malloc((size_t)cells * per_cell * sizeof(Keypoint));
    int* cell_n = (int*)calloc((size_t)cells, sizeof(int));
    if (!cell_k || !cell_n) { free(cell_k); free(cell_n); return 0; }

    const int vw = width - 2 * m, vh = height - 2 * m;
    for (int y = m; y < height - m; ++y) {
        const int cy = (int)((long long)(y - m) * GRID_ROWS / vh);
        for (int x = m; x < width - m; ++x) {
            const float r = R[y * width + x];
            if (r <= thr) continue;

            int is_max = 1;
            for (int dy = -NMS_RADIUS; dy <= NMS_RADIUS && is_max; ++dy)
                for (int dx = -NMS_RADIUS; dx <= NMS_RADIUS; ++dx)
                    if ((dx || dy) && R[(y + dy) * width + (x + dx)] > r) { is_max = 0; break; }
            if (!is_max) continue;

            const int cx = (int)((long long)(x - m) * GRID_COLS / vw);
            const int c = cy * GRID_COLS + cx;
            Keypoint kp = { (float)x, (float)y, r };
            cell_insert(cell_k + (size_t)c * per_cell, &cell_n[c], per_cell, kp);
        }
    }

    int count = 0;
    for (int c = 0; c < cells && count < max_kpts; ++c)
        for (int i = 0; i < cell_n[c] && count < max_kpts; ++i)
            out_kpts[count++] = cell_k[(size_t)c * per_cell + i];

    free(cell_k);
    free(cell_n);
    return count;
}

// ============================================================================
// STAGE 3: BRIEF DESCRIPTOR  (256 bit, cặp điểm lấy mẫu Gaussian đẳng hướng)
//   GPU: mỗi thread (hoặc warp) một keypoint; bảng cặp điểm đặt ở constant memory.
// ============================================================================
static signed char g_brief[BRIEF_COMPARISONS][4];
static int g_brief_ready = 0;

static double uniform01(uint32_t* s) { return ((double)(xorshift32(s) >> 8) + 0.5) / 16777216.0; }

static void gauss2(uint32_t* s, double* z0, double* z1) {          // Box-Muller
    const double u1 = uniform01(s), u2 = uniform01(s);
    const double r = sqrt(-2.0 * log(u1));
    const double a = 6.283185307179586 * u2;
    *z0 = r * cos(a);
    *z1 = r * sin(a);
}

static void brief_init(void) {
    uint32_t state = BRIEF_SEED;
    const double sigma = (2.0 * BRIEF_PATCH_RADIUS + 1.0) / 5.0;     // BRIEF "G II": sigma = S/5
    for (int i = 0; i < BRIEF_COMPARISONS; ++i) {
        for (;;) {
            double z[4];
            gauss2(&state, &z[0], &z[1]);
            gauss2(&state, &z[2], &z[3]);
            int v[4];
            for (int k = 0; k < 4; ++k)
                v[k] = clampi((int)floor(z[k] * sigma + 0.5), -BRIEF_PATCH_RADIUS, BRIEF_PATCH_RADIUS);
            if (v[0] == v[2] && v[1] == v[3]) continue;              // hai điểm trùng nhau: bốc lại
            for (int k = 0; k < 4; ++k) g_brief[i][k] = (signed char)v[k];
            break;
        }
    }
    g_brief_ready = 1;
}

const signed char* brief_get_pattern(void) {
    if (!g_brief_ready) brief_init();
    return &g_brief[0][0];
}

void v0_compute_descriptors(const unsigned char* img_gray, int width, int height,
                            const Keypoint* kpts, int num_kpts, unsigned char* out_desc) {
    if (!img_gray || !kpts || !out_desc || width <= 0 || height <= 0 || num_kpts <= 0) return;
    const signed char* pat = brief_get_pattern();

    for (int k = 0; k < num_kpts; ++k) {
        const int bx = (int)(kpts[k].x + 0.5f);
        const int by = (int)(kpts[k].y + 0.5f);
        unsigned char* desc = out_desc + (size_t)k * DESC_LENGTH;
        memset(desc, 0, DESC_LENGTH);

        for (int c = 0; c < BRIEF_COMPARISONS; ++c) {
            const signed char* p = pat + 4 * c;
            const int x1 = clampi(bx + p[0], 0, width - 1), y1 = clampi(by + p[1], 0, height - 1);
            const int x2 = clampi(bx + p[2], 0, width - 1), y2 = clampi(by + p[3], 0, height - 1);
            if (img_gray[y1 * width + x1] < img_gray[y2 * width + x2])
                desc[c >> 3] |= (unsigned char)(1u << (c & 7));
        }
    }
}

// ============================================================================
// STAGE 4: MATCHING  (brute-force Hamming + Lowe ratio test + cross-check)
//   GPU: bài toán all-pairs giống nhân ma trận; tile descriptor vào shared memory, dùng __popc.
//   Cross-check trên GPU = chạy thêm một lượt B->A.
// ============================================================================
static inline int popcount64(uint64_t v) {
    v = v - ((v >> 1) & 0x5555555555555555ULL);
    v = (v & 0x3333333333333333ULL) + ((v >> 2) & 0x3333333333333333ULL);
    v = (v + (v >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (int)((v * 0x0101010101010101ULL) >> 56);
}

static inline int hamming_distance(const unsigned char* a, const unsigned char* b) {
    int d = 0;
    for (int i = 0; i < DESC_LENGTH / 8; ++i) {
        uint64_t x, y;
        memcpy(&x, a + 8 * i, 8);
        memcpy(&y, b + 8 * i, 8);
        d += popcount64(x ^ y);
    }
    return d;
}

int v0_match_features(const unsigned char* descA, int numA, const unsigned char* descB, int numB,
                      Match* out_matches, int max_matches) {
    if (!descA || !descB || !out_matches || numA <= 0 || numB <= 0 || max_matches <= 0) return 0;
    if (numA > MAX_KEYPOINTS) numA = MAX_KEYPOINTS;
    if (numB > MAX_KEYPOINTS) numB = MAX_KEYPOINTS;

    static int rowBest[MAX_KEYPOINTS], rowSecond[MAX_KEYPOINTS], rowIdx[MAX_KEYPOINTS];
    static int colBest[MAX_KEYPOINTS], colIdx[MAX_KEYPOINTS];
    const int INF = DESC_LENGTH * 8 + 1;
    for (int j = 0; j < numB; ++j) { colBest[j] = INF; colIdx[j] = -1; }

    // Một lượt duyệt toàn bộ cặp (i, j): cập nhật best/second theo hàng và best theo cột
    for (int i = 0; i < numA; ++i) {
        const unsigned char* di = descA + (size_t)i * DESC_LENGTH;
        int best = INF, second = INF, bidx = -1;
        for (int j = 0; j < numB; ++j) {
            const int d = hamming_distance(di, descB + (size_t)j * DESC_LENGTH);
            if (d < best) { second = best; best = d; bidx = j; }
            else if (d < second) { second = d; }
            if (d < colBest[j]) { colBest[j] = d; colIdx[j] = i; }
        }
        rowBest[i] = best; rowSecond[i] = second; rowIdx[i] = bidx;
    }

    int count = 0;
    for (int i = 0; i < numA && count < max_matches; ++i) {
        const int j = rowIdx[i];
        if (j < 0) continue;
        if (rowBest[i] > MATCH_MAX_DISTANCE) continue;                                   // quá xa
        if (!((float)rowBest[i] < MATCH_RATIO_THRESHOLD * (float)rowSecond[i])) continue; // Lowe ratio
        if (colIdx[j] != i) continue;                                                    // cross-check
        out_matches[count].queryIdx = i;
        out_matches[count].trainIdx = j;
        out_matches[count].distance = (float)rowBest[i];
        ++count;
    }
    return count;
}

// ============================================================================
// STAGE 5: HOMOGRAPHY  (RANSAC + DLT 4 điểm + tinh chỉnh least-squares)
//   GPU: mỗi thread (hoặc warp) một hypothesis; đếm inlier = reduction; chọn best = argmax.
//   Mọi thứ trong vòng RANSAC dùng float trên toạ độ đã chuẩn hoá (Hartley) => an toàn cho GPU.
// ============================================================================
struct Norm2D { double cx, cy, s; };

// Chuẩn hoá Hartley: dời trọng tâm về gốc, scale để khoảng cách trung bình tới gốc = sqrt(2)
static Norm2D hartley_normalization(const float* px, const float* py, int n) {
    double cx = 0, cy = 0;
    for (int i = 0; i < n; ++i) { cx += px[i]; cy += py[i]; }
    cx /= n; cy /= n;
    double d = 0;
    for (int i = 0; i < n; ++i) d += sqrt((px[i] - cx) * (px[i] - cx) + (py[i] - cy) * (py[i] - cy));
    d /= n;
    Norm2D t = { cx, cy, d > 1e-9 ? 1.41421356237309505 / d : 1.0 };
    return t;
}

// Gauss-Jordan có chọn pivot một phần, hệ 8x8 mở rộng M[8][9]; nghiệm nằm ở cột 8
template <typename T>
static bool solve8(T M[8][9], T eps) {
    for (int i = 0; i < 8; ++i) {
        int piv = i;
        T best = fabs(M[i][i]);
        for (int r = i + 1; r < 8; ++r)
            if (fabs(M[r][i]) > best) { best = fabs(M[r][i]); piv = r; }
        if (best < eps) return false;
        if (piv != i)
            for (int c = i; c < 9; ++c) { T t = M[i][c]; M[i][c] = M[piv][c]; M[piv][c] = t; }
        const T inv = T(1) / M[i][i];
        for (int c = i; c < 9; ++c) M[i][c] *= inv;
        for (int r = 0; r < 8; ++r) {
            if (r == i) continue;
            const T fct = M[r][i];
            if (fct == T(0)) continue;
            for (int c = i; c < 9; ++c) M[r][c] -= fct * M[i][c];
        }
    }
    return true;
}

static inline bool nearly_collinear(float ax, float ay, float bx, float by, float cx, float cy) {
    return fabsf((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) < RANSAC_MIN_TRIPLE_AREA2;
}

static bool degenerate_sample(const float* x, const float* y, const int* idx) {
    return nearly_collinear(x[idx[0]], y[idx[0]], x[idx[1]], y[idx[1]], x[idx[2]], y[idx[2]]) ||
           nearly_collinear(x[idx[0]], y[idx[0]], x[idx[1]], y[idx[1]], x[idx[3]], y[idx[3]]) ||
           nearly_collinear(x[idx[0]], y[idx[0]], x[idx[2]], y[idx[2]], x[idx[3]], y[idx[3]]) ||
           nearly_collinear(x[idx[1]], y[idx[1]], x[idx[2]], y[idx[2]], x[idx[3]], y[idx[3]]);
}

// Hai hàng DLT (h33 = 1) cho một cặp điểm (xs,ys) -> (xd,yd); vế phải ở cột cuối
template <typename T>
static inline void dlt_rows(T xs, T ys, T xd, T yd, T r1[8], T* b1, T r2[8], T* b2) {
    r1[0] = xs; r1[1] = ys; r1[2] = 1; r1[3] = 0;  r1[4] = 0;  r1[5] = 0; r1[6] = -xd * xs; r1[7] = -xd * ys; *b1 = xd;
    r2[0] = 0;  r2[1] = 0;  r2[2] = 0; r2[3] = xs; r2[4] = ys; r2[5] = 1; r2[6] = -yd * xs; r2[7] = -yd * ys; *b2 = yd;
}

// Đếm inlier của hypothesis h (toạ độ chuẩn hoá): sai số chuyển điểm B -> A <= thr
template <typename T>
static int count_inliers(const float* sx, const float* sy, const float* dx, const float* dy, int n,
                         const T* h, T thr2, int* inlier_list) {
    int cnt = 0;
    for (int j = 0; j < n; ++j) {
        const T w = h[6] * sx[j] + h[7] * sy[j] + T(1);
        if (w <= T(1e-6)) continue;
        const T u = (h[0] * sx[j] + h[1] * sy[j] + h[2]) / w - dx[j];
        const T v = (h[3] * sx[j] + h[4] * sy[j] + h[5]) / w - dy[j];
        if (u * u + v * v <= thr2) {
            if (inlier_list) inlier_list[cnt] = j;
            ++cnt;
        }
    }
    return cnt;
}

void ransac_generate_samples(int num_matches, int iters, int* out_samples) {
    uint32_t state = RANSAC_SEED;
    for (int it = 0; it < iters; ++it) {
        int picked = 0;
        while (picked < 4) {
            const uint32_t r = xorshift32(&state);
            const int cand = (int)(((uint64_t)r * (uint64_t)num_matches) >> 32);   // multiply-shift, không dùng %
            int dup = 0;
            for (int k = 0; k < picked; ++k) if (out_samples[it * 4 + k] == cand) { dup = 1; break; }
            if (!dup) out_samples[it * 4 + picked++] = cand;
        }
    }
}

float ransac_threshold_for_width(int width) {
    return RANSAC_THRESH_PX * (width > 1920 ? (float)width / 1920.0f : 1.0f);
}

int canvas_max_dim(int wA, int hA, int wB, int hB) {
    int longest = wA > hA ? wA : hA;
    if (wB > longest) longest = wB;
    if (hB > longest) longest = hB;
    return (int)(CANVAS_MAX_SCALE * (float)longest);
}

int v0_estimate_homography(const Keypoint* kptsA, const Keypoint* kptsB, const Match* matches,
                           int num_matches, float thresh_px, float* out_H) {
    for (int i = 0; i < 9; ++i) out_H[i] = (i % 4 == 0) ? 1.0f : 0.0f;
    if (num_matches < 4) return 0;
    if (num_matches > MAX_MATCHES) num_matches = MAX_MATCHES;
    const int n = num_matches;

    // 1. Gom điểm: nguồn = ảnh B (trainIdx), đích = ảnh A (queryIdx); chuẩn hoá Hartley
    static float sx[MAX_MATCHES], sy[MAX_MATCHES], dx[MAX_MATCHES], dy[MAX_MATCHES];
    for (int j = 0; j < n; ++j) {
        sx[j] = kptsB[matches[j].trainIdx].x;  sy[j] = kptsB[matches[j].trainIdx].y;
        dx[j] = kptsA[matches[j].queryIdx].x;  dy[j] = kptsA[matches[j].queryIdx].y;
    }
    const Norm2D TB = hartley_normalization(sx, sy, n);
    const Norm2D TA = hartley_normalization(dx, dy, n);
    for (int j = 0; j < n; ++j) {
        sx[j] = (float)((sx[j] - TB.cx) * TB.s);  sy[j] = (float)((sy[j] - TB.cy) * TB.s);
        dx[j] = (float)((dx[j] - TA.cx) * TA.s);  dy[j] = (float)((dy[j] - TA.cy) * TA.s);
    }
    // T_A là phép đồng dạng (scale TA.s) => sai số pixel * TA.s = sai số trong không gian chuẩn hoá
    const double thr_n = (double)thresh_px * TA.s;

    // 2. RANSAC: các hypothesis độc lập (chỉ số mẫu sinh sẵn, dùng chung với GPU)
    static int samples[RANSAC_ITERS * 4];
    ransac_generate_samples(n, RANSAC_ITERS, samples);

    int best_count = 0;
    float best_h[8] = { 0 };
    const float thr2f = (float)(thr_n * thr_n);
    for (int it = 0; it < RANSAC_ITERS; ++it) {
        const int* idx = samples + it * 4;
        if (degenerate_sample(sx, sy, idx) || degenerate_sample(dx, dy, idx)) continue;

        float M[8][9];
        for (int k = 0; k < 4; ++k) {
            float r1[8], r2[8], b1, b2;
            const int j = idx[k];
            dlt_rows<float>(sx[j], sy[j], dx[j], dy[j], r1, &b1, r2, &b2);
            for (int c = 0; c < 8; ++c) { M[2 * k][c] = r1[c]; M[2 * k + 1][c] = r2[c]; }
            M[2 * k][8] = b1; M[2 * k + 1][8] = b2;
        }
        if (!solve8<float>(M, 1e-7f)) continue;

        float h[8];
        for (int c = 0; c < 8; ++c) h[c] = M[c][8];
        const int cnt = count_inliers<float>(sx, sy, dx, dy, n, h, thr2f, NULL);
        if (cnt > best_count) {                       // "> " => khi hoà, giữ hypothesis có chỉ số nhỏ nhất
            best_count = cnt;
            for (int c = 0; c < 8; ++c) best_h[c] = h[c];
        }
    }
    if (best_count < 4) return 0;

    // 3. Tinh chỉnh least-squares (phương trình chuẩn 8x8, double) trên inlier; siết ngưỡng dần
    double h[8];
    for (int c = 0; c < 8; ++c) h[c] = best_h[c];
    static int inl[MAX_MATCHES];
    double thr = thr_n;
    for (int pass = 0; pass < REFINE_PASSES; ++pass) {
        const int cnt = count_inliers<double>(sx, sy, dx, dy, n, h, thr * thr, inl);
        if (cnt < 8) break;

        double AtA[8][9];
        memset(AtA, 0, sizeof(AtA));
        for (int k = 0; k < cnt; ++k) {
            const int j = inl[k];
            double r1[8], r2[8], b1, b2;
            dlt_rows<double>(sx[j], sy[j], dx[j], dy[j], r1, &b1, r2, &b2);
            for (int a = 0; a < 8; ++a) {
                for (int b = 0; b < 8; ++b) AtA[a][b] += r1[a] * r1[b] + r2[a] * r2[b];
                AtA[a][8] += r1[a] * b1 + r2[a] * b2;
            }
        }
        if (!solve8<double>(AtA, 1e-12)) break;
        for (int c = 0; c < 8; ++c) h[c] = AtA[c][8];
        thr *= REFINE_SHRINK;
    }
    const int final_inliers = count_inliers<double>(sx, sy, dx, dy, n, h, thr_n * thr_n, NULL);

    // 4. Trả về không gian pixel: H = T_A^-1 * H_n * T_B, rồi chuẩn hoá H[8] = 1
    const double Hn[9] = { h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1.0 };
    const double TBm[9] = { TB.s, 0, -TB.s * TB.cx, 0, TB.s, -TB.s * TB.cy, 0, 0, 1 };
    const double TAi[9] = { 1.0 / TA.s, 0, TA.cx, 0, 1.0 / TA.s, TA.cy, 0, 0, 1 };
    double tmp[9], Hp[9];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) {
            tmp[r * 3 + c] = Hn[r * 3] * TBm[c] + Hn[r * 3 + 1] * TBm[3 + c] + Hn[r * 3 + 2] * TBm[6 + c];
        }
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) {
            Hp[r * 3 + c] = TAi[r * 3] * tmp[c] + TAi[r * 3 + 1] * tmp[3 + c] + TAi[r * 3 + 2] * tmp[6 + c];
        }
    if (fabs(Hp[8]) < 1e-12) return 0;
    for (int i = 0; i < 9; ++i) out_H[i] = (float)(Hp[i] / Hp[8]);
    return final_inliers;
}

// ============================================================================
// STAGE 6: WARP + BLEND  (khung tham chiếu GIỮA + inverse warp + bù sáng + feathering)
//
// Vì sao khung giữa: nếu lấy ảnh A làm khung tham chiếu, toàn bộ góc quay giữa hai ảnh dồn vào B;
// khi hai ảnh lệch nhau 40-60 độ thì mép xa của B bị kéo ra gần vô cực (w -> 0) và canvas phình ra
// hàng chục nghìn pixel. Thay vào đó đặt khung canvas "ở giữa" hai ảnh: P = H^(1/2) (căn bậc hai ma trận),
//     B -> canvas : P        A -> canvas : P^-1        canvas -> A : P        canvas -> B : P^-1
// Mỗi ảnh chỉ phải quay một nửa góc nên độ méo ở mép giảm mạnh. P chỉ tính một lần trên host (ma trận 3x3).
//   GPU: mỗi thread một pixel canvas (2 phép gather); bù sáng = reduction cộng số nguyên 64 bit
//   trên vùng chồng lấn => khớp V0 từng bit.
// ============================================================================
static int invert3x3d(const double* m, double* r) {
    const double a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5], g = m[6], h = m[7], i = m[8];
    const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if (!(fabs(det) > 1e-18)) return 0;
    const double k = 1.0 / det;
    r[0] = (e * i - f * h) * k;  r[1] = (c * h - b * i) * k;  r[2] = (b * f - c * e) * k;
    r[3] = (f * g - d * i) * k;  r[4] = (a * i - c * g) * k;  r[5] = (c * d - a * f) * k;
    r[6] = (d * h - e * g) * k;  r[7] = (b * g - a * h) * k;  r[8] = (a * e - b * d) * k;
    return 1;
}

static void mul3x3d(const double* a, const double* b, double* r) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
}

// Căn bậc hai ma trận 3x3 bằng lặp Denman-Beavers (hội tụ bậc hai khi không có trị riêng âm thực).
static int matrix_sqrt3x3(const double* A, double* S) {
    double Y[9], Z[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 }, Yi[9], Zi[9], Yn[9], Zn[9];
    double scale = 1.0;
    for (int i = 0; i < 9; ++i) { Y[i] = A[i]; if (fabs(A[i]) > scale) scale = fabs(A[i]); }
    for (int it = 0; it < 100; ++it) {
        if (!invert3x3d(Y, Yi) || !invert3x3d(Z, Zi)) return 0;
        double diff = 0.0;
        for (int i = 0; i < 9; ++i) {
            Yn[i] = 0.5 * (Y[i] + Zi[i]);
            Zn[i] = 0.5 * (Z[i] + Yi[i]);
            const double dd = fabs(Yn[i] - Y[i]);
            if (dd > diff) diff = dd;
        }
        if (!(diff == diff)) return 0;                                  // NaN
        memcpy(Y, Yn, sizeof(Y));
        memcpy(Z, Zn, sizeof(Z));
        if (diff < 1e-11 * scale) {
            double chk[9];                                              // kiểm tra S*S == A
            mul3x3d(Y, Y, chk);
            for (int i = 0; i < 9; ++i) if (fabs(chk[i] - A[i]) > 1e-6 * scale) return 0;
            memcpy(S, Y, sizeof(Y));
            return 1;
        }
    }
    return 0;
}

// Chiếu điểm bằng ma trận 3x3 (double); trả 0 nếu w <= CANVAS_MIN_W (điểm gần/ở phía sau camera)
static int project_corner(const double* M, double x, double y, double* u, double* v) {
    const double w = M[6] * x + M[7] * y + M[8];
    if (w <= CANVAS_MIN_W) return 0;
    *u = (M[0] * x + M[1] * y + M[2]) / w;
    *v = (M[3] * x + M[4] * y + M[5]) / w;
    return 1;
}

// Bố cục dự phòng khi H không dùng được: A | B cạnh nhau, không warp
static void layout_side_by_side(int wA, int hA, int wB, int hB, int* out_w, int* out_h, int* off_x, int* off_y,
                                float* M2A, float* M2B) {
    *out_w = wA + wB; *out_h = hA > hB ? hA : hB; *off_x = 0; *off_y = 0;
    for (int i = 0; i < 9; ++i) M2A[i] = M2B[i] = (i % 4 == 0) ? 1.0f : 0.0f;
    M2B[2] = -(float)wA;                                                // canvas (x,y) -> B (x - wA, y)
}

int v0_compute_canvas(int wA, int hA, int wB, int hB, const float* H, int max_dim,
                      int* out_w, int* out_h, int* off_x, int* off_y, float* M2A, float* M2B) {
    layout_side_by_side(wA, hA, wB, hB, out_w, out_h, off_x, off_y, M2A, M2B);

    double Hd[9];
    for (int i = 0; i < 9; ++i) Hd[i] = H[i];
    const double det = Hd[0] * (Hd[4] * Hd[8] - Hd[5] * Hd[7]) - Hd[1] * (Hd[3] * Hd[8] - Hd[5] * Hd[6]) +
                       Hd[2] * (Hd[3] * Hd[7] - Hd[4] * Hd[6]);
    if (!(det > 1e-12)) return 0;                                       // suy biến hoặc đảo hướng ảnh
    const double s = cbrt(det);
    double Hn[9], P[9], Pi[9];
    for (int i = 0; i < 9; ++i) Hn[i] = Hd[i] / s;                      // det = 1 => trị riêng ~ phép quay
    if (!matrix_sqrt3x3(Hn, P)) return 0;
    if (fabs(P[8]) < 1e-9) return 0;
    for (int i = 0; i < 9; ++i) P[i] /= P[8];
    if (!invert3x3d(P, Pi)) return 0;

    // Bao hình chữ nhật của 4 góc A (qua P^-1) và 4 góc B (qua P) trong khung canvas
    const double cx[4] = { 0.0, (double)(wA - 1), (double)(wA - 1), 0.0 };
    const double cy[4] = { 0.0, 0.0, (double)(hA - 1), (double)(hA - 1) };
    const double bx[4] = { 0.0, (double)(wB - 1), (double)(wB - 1), 0.0 };
    const double by[4] = { 0.0, 0.0, (double)(hB - 1), (double)(hB - 1) };
    double minx = 1e300, miny = 1e300, maxx = -1e300, maxy = -1e300;
    for (int k = 0; k < 8; ++k) {
        double u, v;
        const int ok = (k < 4) ? project_corner(Pi, cx[k], cy[k], &u, &v) : project_corner(P, bx[k - 4], by[k - 4], &u, &v);
        if (!ok) return 0;
        if (u < minx) minx = u;
        if (u > maxx) maxx = u;
        if (v < miny) miny = v;
        if (v > maxy) maxy = v;
    }
    const int ix0 = (int)floor(minx), iy0 = (int)floor(miny);
    const double cw = ceil(maxx) - ix0 + 1, ch = ceil(maxy) - iy0 + 1;
    if (!(cw <= max_dim && ch <= max_dim && cw * ch <= (double)CANVAS_MAX_PIXELS)) return 0;   // H phi lý (canvas quá lớn)

    *out_w = (int)cw; *out_h = (int)ch; *off_x = -ix0; *off_y = -iy0;
    for (int i = 0; i < 9; ++i) { M2A[i] = (float)P[i]; M2B[i] = (float)Pi[i]; }   // canvas -> A, canvas -> B
    return 1;
}

// Chiếu điểm (x, y) của khung canvas về ảnh (w x h) bằng ma trận M (float). Trả 0 nếu rơi ngoài ảnh.
static inline int project_to_image(const float* M, float x, float y, int w, int h, float* u, float* v) {
    const float d = M[6] * x + M[7] * y + M[8];
    if (d <= 1e-6f) return 0;                                           // phía sau camera
    const float id = 1.0f / d;
    const float uu = (M[0] * x + M[1] * y + M[2]) * id;
    const float vv = (M[3] * x + M[4] * y + M[5]) * id;
    if (uu < 0.0f || uu > (float)(w - 1) || vv < 0.0f || vv > (float)(h - 1)) return 0;
    *u = uu; *v = vv;
    return 1;
}

static inline void bilinear_rgb(const unsigned char* img, int w, int h, float x, float y, float out[3]) {
    const int x1 = (int)x, y1 = (int)y;
    const int x2 = (x1 + 1 < w) ? x1 + 1 : x1;
    const int y2 = (y1 + 1 < h) ? y1 + 1 : y1;
    const float a = x - (float)x1, b = y - (float)y1;
    const float w1 = (1.0f - a) * (1.0f - b), w2 = a * (1.0f - b), w3 = (1.0f - a) * b, w4 = a * b;
    const unsigned char* p1 = img + ((size_t)y1 * w + x1) * 3;
    const unsigned char* p2 = img + ((size_t)y1 * w + x2) * 3;
    const unsigned char* p3 = img + ((size_t)y2 * w + x1) * 3;
    const unsigned char* p4 = img + ((size_t)y2 * w + x2) * 3;
    for (int c = 0; c < 3; ++c) out[c] = w1 * p1[c] + w2 * p2[c] + w3 * p3[c] + w4 * p4[c];
}

// Trọng số feathering: bình phương khoảng cách (chuẩn hoá) tới cạnh gần nhất của ảnh
static inline float border_weight(float x, float y, int w, int h) {
    float dx = fminf(x, (float)(w - 1) - x) / (0.5f * (float)w);
    float dy = fminf(y, (float)(h - 1) - y) / (0.5f * (float)h);
    if (dx < 0.0f) dx = 0.0f;
    if (dy < 0.0f) dy = 0.0f;
    const float d = fminf(fminf(dx, dy), 1.0f);
    return d * d;
}

static inline unsigned char to_u8(float v) {
    const int i = (int)(v + 0.5f);
    return (unsigned char)(i > 255 ? 255 : (i < 0 ? 0 : i));
}

// Bù sáng: gain từng kênh = tổng(A) / tổng(B) trên vùng chồng lấn (lấy mẫu thưa); sau đó B được nhân gain
static void estimate_gain(const unsigned char* A, int wA, int hA, const unsigned char* B, int wB, int hB,
                          const float* M2A, const float* M2B, int out_w, int out_h, int off_x, int off_y,
                          float gain[3]) {
    uint64_t sumA[3] = { 0, 0, 0 }, sumB[3] = { 0, 0, 0 };
    long long samples = 0;
    gain[0] = gain[1] = gain[2] = 1.0f;

    for (int y = 0; y < out_h; y += GAIN_SAMPLE_STRIDE) {
        for (int x = 0; x < out_w; x += GAIN_SAMPLE_STRIDE) {
            const float mx = (float)(x - off_x), my = (float)(y - off_y);
            float ua, va, ub, vb;
            if (!project_to_image(M2A, mx, my, wA, hA, &ua, &va)) continue;
            if (!project_to_image(M2B, mx, my, wB, hB, &ub, &vb)) continue;
            float ca[3], cb[3];
            bilinear_rgb(A, wA, hA, ua, va, ca);
            bilinear_rgb(B, wB, hB, ub, vb, cb);
            for (int c = 0; c < 3; ++c) { sumA[c] += to_u8(ca[c]); sumB[c] += to_u8(cb[c]); }
            ++samples;
        }
    }
    if (samples < GAIN_MIN_SAMPLES) return;
    for (int c = 0; c < 3; ++c) {
        if (sumB[c] == 0) continue;
        const float g = (float)((double)sumA[c] / (double)sumB[c]);
        gain[c] = g < GAIN_MIN ? GAIN_MIN : (g > GAIN_MAX ? GAIN_MAX : g);
    }
}

void v0_warp_and_blend(const unsigned char* imgA_rgb, int wA, int hA,
                       const unsigned char* imgB_rgb, int wB, int hB,
                       const float* M2A, const float* M2B,
                       unsigned char* img_out_panorama, int out_w, int out_h, int offset_x, int offset_y) {
    float gain[3];
    estimate_gain(imgA_rgb, wA, hA, imgB_rgb, wB, hB, M2A, M2B, out_w, out_h, offset_x, offset_y, gain);

    for (int y = 0; y < out_h; ++y) {
        for (int x = 0; x < out_w; ++x) {
            unsigned char* out = img_out_panorama + ((size_t)y * out_w + x) * 3;

            // Điểm tương ứng trong khung canvas (đã bù offset), rồi chiếu về từng ảnh
            const float mx = (float)(x - offset_x), my = (float)(y - offset_y);
            float ca[3] = { 0, 0, 0 }, cb[3] = { 0, 0, 0 }, ua = 0, va = 0, ub = 0, vb = 0;

            const int in_A = project_to_image(M2A, mx, my, wA, hA, &ua, &va);
            if (in_A) bilinear_rgb(imgA_rgb, wA, hA, ua, va, ca);
            const int in_B = project_to_image(M2B, mx, my, wB, hB, &ub, &vb);
            if (in_B) {
                bilinear_rgb(imgB_rgb, wB, hB, ub, vb, cb);
                for (int c = 0; c < 3; ++c) cb[c] *= gain[c];
            }

            if (in_A && in_B) {
                const float wa = border_weight(ua, va, wA, hA);
                const float wb = border_weight(ub, vb, wB, hB);
                const float tot = wa + wb;
                const float alpha = (tot > 1e-6f) ? wa / tot : 0.5f;
                for (int c = 0; c < 3; ++c) out[c] = to_u8(ca[c] * alpha + cb[c] * (1.0f - alpha));
            } else if (in_A) {
                for (int c = 0; c < 3; ++c) out[c] = to_u8(ca[c]);
            } else if (in_B) {
                for (int c = 0; c < 3; ++c) out[c] = to_u8(cb[c]);
            } else {
                out[0] = out[1] = out[2] = 0;
            }
        }
    }
}