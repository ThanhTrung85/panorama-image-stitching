// Authors: Nhóm 15
// External sources adapted from: none (không chép code ngoài). Thuật toán và tham số giống hệt
// v0_sequential.cpp; tài liệu CUDA tham khảo: CUDA C++ Programming Guide (NVIDIA).
//
// v3_opt.cu - V3: V2 + MỘT ý tưởng tối ưu duy nhất: PINNED (page-locked) HOST MEMORY cho truyền dữ liệu H2D/D2H.
//
// Động lực (số đo V2, ảnh 4K, RTX 3050 Ti Laptop; log_v2_4k): tổng kernel 14.9 ms nhưng H2D 5.5 ms + D2H 14.3 ms
// = 19.8 ms = 57% thời gian end-to-end (34.7 ms). Panorama 10524x3820x3 ~ 120 MB đi qua D2H trong 14.3 ms ~ 8.4 GB/s:
// bộ nhớ pageable buộc driver chép qua bộ đệm trung gian (staging) rồi mới DMA, nên chậm hơn đường truyền PCIe.
//
// Thay đổi so với V2 (chỉ các điểm sau; mọi kernel giữ nguyên từng dòng, chỉ đổi tên k2_ -> k3_):
//   - Panorama trên host: malloc -> cudaMallocHost (pinned), cấp phát ở lần warm-up (ngoài vùng đo).
//   - Hai ảnh vào (do stb_image cấp phát bằng malloc): cudaHostRegister để ghim bộ nhớ NGAY TẠI chỗ, không chép thêm.
//     Đăng ký diễn ra ở lần gọi đầu (warm-up) và được giải phóng ở v3_destroy; các lần sau dùng lại.
//   - Nếu ghim thất bại (một số môi trường), tự động quay về pageable và in cảnh báo; kết quả không đổi.
//
// Kết quả số học không thể đổi vì không kernel nào thay đổi: V3 phải trùng V0/V1/V2 từng bit.
//
// THREAD MAPPING: giống hệt V2 (xem v2_opt.cu).

#include "versions.h"
#include "cuda_utils.cuh"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// ============================================================================
// Hằng số cấu hình launch và kiểm tra tĩnh
// ============================================================================
#define BLK_X 16
#define BLK_Y 16
#define PER_CELL        (MAX_KEYPOINTS / (GRID_COLS * GRID_ROWS))   // top-N mỗi ô (= 21)
#define NUM_CELLS       (GRID_COLS * GRID_ROWS)
#define CELL_THREADS    256
#define SCAN_THREADS    1024
#define RANSAC_BLOCK    128
#define NUM_STAGES      6

static_assert(DESC_LENGTH == 32, "kernel BRIEF dùng 1 warp = 32 byte descriptor");
static_assert(DESC_LENGTH % 8 == 0, "Hamming đọc theo từ 64 bit");
static_assert(MAX_KEYPOINTS == PER_CELL * NUM_CELLS, "MAX_KEYPOINTS phải chia hết cho số ô lưới");
static_assert(MAX_MATCHES <= 3 * SCAN_THREADS, "compaction một block xử lý <= 3 phần tử/thread");
static_assert(NUM_CELLS <= 1024, "kernel gom keypoint dùng 1 block, 1 thread/ô");

typedef struct { float m[9]; } Mat3;                         // truyền ma trận 3x3 vào kernel theo giá trị
typedef struct { double cxB, cyB, sB, cxA, cyA, sA; } NormParams;   // chuẩn hoá Hartley của B (nguồn) và A (đích)
typedef struct { float H[9]; int inliers; } HResult;

// ============================================================================
// Bộ nhớ hằng
// ============================================================================
__constant__ int c3_gauss[2 * GAUSS_RADIUS + 1] = GAUSS_WEIGHTS;
__constant__ signed char c3_brief[BRIEF_COMPARISONS * 4];

// ============================================================================
// Hàm device tiện ích
// ============================================================================
static __device__ __forceinline__ int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
static __device__ __forceinline__ float absv(float x) { return fabsf(x); }
static __device__ __forceinline__ double absv(double x) { return fabs(x); }

static __device__ __forceinline__ unsigned char to_u8(float v) {
    const int i = (int)(v + 0.5f);
    return (unsigned char)(i > 255 ? 255 : (i < 0 ? 0 : i));
}

// Exclusive scan trong một block (Hillis-Steele). s_tmp có blockDim.x phần tử. Trả về tổng qua *total.
static __device__ int block_exclusive_scan(int v, int* s_tmp, int* total) {
    const int tid = threadIdx.x;
    s_tmp[tid] = v;
    __syncthreads();
    for (int off = 1; off < (int)blockDim.x; off <<= 1) {
        const int t = (tid >= off) ? s_tmp[tid - off] : 0;
        __syncthreads();
        s_tmp[tid] += t;
        __syncthreads();
    }
    *total = s_tmp[blockDim.x - 1];
    const int ex = s_tmp[tid] - v;
    __syncthreads();                                        // cho phép dùng lại s_tmp ngay sau đó
    return ex;
}

// ============================================================================
// Ý TƯỞNG CHÍNH CỦA V2: KERNEL FUSION + SHARED-MEMORY TILING cho các chuỗi stencil
//
// Vì sao (profiling V1, ảnh 4K, RTX 3050 Ti Laptop): Stage 1 + Stage 2a-d (gray, blur, gradient, blur tensor,
// Harris, R_max) là 8-9 kernel, mỗi kernel đọc/ghi lại mảng 8.3 Mpixel (float) ra global memory. Các kernel blur7
// đạt ~166 GB/s ~ gần băng thông RAM => chúng bị giới hạn bởi băng thông, không phải tính toán.
// Cách làm: mỗi block 16x16 nạp một tile kèm vùng "halo" 3 pixel vào shared memory, làm cả chuỗi
// (gradient -> blur ngang -> blur dọc -> Harris -> R_max) trên shared memory rồi chỉ ghi kết quả cuối (R) ra global.
// Các mảng trung gian (Ixx, Iyy, Ixy, Sxx, Syy, Sxy, tmp) không còn tồn tại ở global memory.
//
// Khớp V0/V1 từng bit: mọi giá trị trung gian vẫn là cùng kiểu số, cùng thứ tự cộng k = -3..3; vùng halo được tính
// theo toạ độ ĐÃ KẸP vào ảnh (clamp) đúng như cách V0/V1 kẹp chỉ số khi đọc mảng trung gian.
// ============================================================================
#define TILE 16
#define HALO GAUSS_RADIUS
#define TILE_H (TILE + 2 * HALO)          // 22: cạnh tile kèm halo

// ---------------------------------------------------------------------------
// Stage 1 (gộp): RGB -> xám -> Gaussian ngang -> Gaussian dọc, 1 kernel.
//   Block 16x16 tính một tile đầu ra 16x16. Số nguyên => khớp V0/V1 tuyệt đối.
// ---------------------------------------------------------------------------
__global__ void k3_gray_blur(const unsigned char* rgb, unsigned char* out, int w, int h) {
    __shared__ unsigned char s_gray[TILE_H][TILE_H];      // xám kèm halo
    __shared__ unsigned char s_hb[TILE_H][TILE];          // sau blur ngang (hàng có halo, cột không halo)

    const int tid = threadIdx.y * TILE + threadIdx.x;
    const int x0 = blockIdx.x * TILE, y0 = blockIdx.y * TILE;

    for (int i = tid; i < TILE_H * TILE_H; i += TILE * TILE) {
        const int r = i / TILE_H, c = i % TILE_H;
        const int sx = clampi(x0 - HALO + c, 0, w - 1);
        const int sy = clampi(y0 - HALO + r, 0, h - 1);
        const size_t p = (size_t)sy * w + sx;
        const int rr = rgb[p * 3 + 0], gg = rgb[p * 3 + 1], bb = rgb[p * 3 + 2];
        s_gray[r][c] = (unsigned char)((77 * rr + 150 * gg + 29 * bb) >> 8);
    }
    __syncthreads();

    for (int i = tid; i < TILE_H * TILE; i += TILE * TILE) {
        const int r = i / TILE, c = i % TILE;
        int sum = 0;
        for (int k = -GAUSS_RADIUS; k <= GAUSS_RADIUS; ++k)
            sum += s_gray[r][c + HALO + k] * c3_gauss[k + GAUSS_RADIUS];
        s_hb[r][c] = (unsigned char)((sum + 128) >> 8);
    }
    __syncthreads();

    const int x = x0 + threadIdx.x, y = y0 + threadIdx.y;
    if (x >= w || y >= h) return;
    int sum = 0;
    for (int k = -GAUSS_RADIUS; k <= GAUSS_RADIUS; ++k)
        sum += s_hb[threadIdx.y + HALO + k][threadIdx.x] * c3_gauss[k + GAUSS_RADIUS];
    out[(size_t)y * w + x] = (unsigned char)((sum + 128) >> 8);
}

// Gradient Sobel/8 và các tích Ix^2, Iy^2, IxIy tại (x, y) - giống hệt k_gradient của V1
static __device__ __forceinline__ void tensor_at(const unsigned char* g, int w, int h, int x, int y,
                                                 float* oxx, float* oyy, float* oxy) {
    const int ym = clampi(y - 1, 0, h - 1) * w;
    const int y0 = y * w;
    const int yp = clampi(y + 1, 0, h - 1) * w;
    const int xm = clampi(x - 1, 0, w - 1);
    const int xp = clampi(x + 1, 0, w - 1);
    const float ix = (float)((g[ym + xp] + 2 * g[y0 + xp] + g[yp + xp]) -
                             (g[ym + xm] + 2 * g[y0 + xm] + g[yp + xm])) * 0.125f;
    const float iy = (float)((g[yp + xm] + 2 * g[yp + x] + g[yp + xp]) -
                             (g[ym + xm] + 2 * g[ym + x] + g[ym + xp])) * 0.125f;
    *oxx = ix * ix;
    *oyy = iy * iy;
    *oxy = ix * iy;
}

// ---------------------------------------------------------------------------
// Stage 2a-d (gộp): gradient -> Gaussian 7x7 tách trên 3 kênh tensor -> R = det - k*trace^2 -> R_max
//   Ghi duy nhất mảng R ra global memory (cần cho NMS) và cập nhật R_max bằng atomicMax theo block.
// ---------------------------------------------------------------------------
__global__ void k3_harris_fused(const unsigned char* gray, float* R, int w, int h, int* d_rmax_bits) {
    __shared__ float s_t[3][TILE_H][TILE_H];     // Ixx, Iyy, Ixy kèm halo
    __shared__ float s_hb[3][TILE_H][TILE];      // sau blur ngang
    __shared__ float s_max[TILE * TILE];

    const int tid = threadIdx.y * TILE + threadIdx.x;
    const int x0 = blockIdx.x * TILE, y0 = blockIdx.y * TILE;

    // (1) tensor tại các điểm đã kẹp vào ảnh (kể cả halo)
    for (int i = tid; i < TILE_H * TILE_H; i += TILE * TILE) {
        const int r = i / TILE_H, c = i % TILE_H;
        const int sx = clampi(x0 - HALO + c, 0, w - 1);
        const int sy = clampi(y0 - HALO + r, 0, h - 1);
        tensor_at(gray, w, h, sx, sy, &s_t[0][r][c], &s_t[1][r][c], &s_t[2][r][c]);
    }
    __syncthreads();

    // (2) Gaussian ngang cho cả 3 kênh (cùng thứ tự cộng với k_blur7_h)
    for (int i = tid; i < TILE_H * TILE; i += TILE * TILE) {
        const int r = i / TILE, c = i % TILE;
        for (int ch = 0; ch < 3; ++ch) {
            float sum = 0.0f;
            for (int k = -GAUSS_RADIUS; k <= GAUSS_RADIUS; ++k)
                sum += s_t[ch][r][c + HALO + k] * ((float)c3_gauss[k + GAUSS_RADIUS] * (1.0f / 256.0f));
            s_hb[ch][r][c] = sum;
        }
    }
    __syncthreads();

    // (3) Gaussian dọc + Harris + R_max
    const int x = x0 + threadIdx.x, y = y0 + threadIdx.y;
    float rv = 0.0f;
    if (x < w && y < h) {
        float S[3];
        for (int ch = 0; ch < 3; ++ch) {
            float sum = 0.0f;
            for (int k = -GAUSS_RADIUS; k <= GAUSS_RADIUS; ++k)
                sum += s_hb[ch][threadIdx.y + HALO + k][threadIdx.x] * ((float)c3_gauss[k + GAUSS_RADIUS] * (1.0f / 256.0f));
            S[ch] = sum;
        }
        const float det = S[0] * S[1] - S[2] * S[2];
        const float tr = S[0] + S[1];
        const float r = det - HARRIS_K * tr * tr;
        R[y * w + x] = r;
        const int m = KEYPOINT_BORDER;
        if (x >= m && x < w - m && y >= m && y < h - m) rv = fmaxf(r, 0.0f);
    }
    s_max[tid] = rv;
    __syncthreads();
    for (int st = (TILE * TILE) / 2; st > 0; st >>= 1) {
        if (tid < st) s_max[tid] = fmaxf(s_max[tid], s_max[tid + st]);
        __syncthreads();
    }
    if (tid == 0) atomicMax(d_rmax_bits, __float_as_int(s_max[0]));
}

// (e1) NMS (2r+1)^2: nms[i] = R nếu là cực đại cục bộ và vượt ngưỡng, ngược lại 0
__global__ void k3_nms(const float* R, float* nms, int w, int h, const int* d_rmax_bits) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int m = KEYPOINT_BORDER;
    if (x < m || x >= w - m || y < m || y >= h - m) return;
    const float thr = HARRIS_REL_THRESH * __int_as_float(*d_rmax_bits);
    const float r = R[y * w + x];
    float out = 0.0f;
    if (r > thr) {
        int is_max = 1;
        for (int dy = -NMS_RADIUS; dy <= NMS_RADIUS && is_max; ++dy)
            for (int dx = -NMS_RADIUS; dx <= NMS_RADIUS; ++dx)
                if ((dx || dy) && R[(y + dy) * w + (x + dx)] > r) { is_max = 0; break; }
        if (is_max) out = r;
    }
    nms[y * w + x] = out;
}

// (e2) Top-N mỗi ô lưới. 1 block = 1 ô. Mỗi vòng: cả block tìm ứng viên tốt nhất CHƯA chọn theo khoá
// (response giảm dần, chỉ số raster tăng dần) - đúng thứ tự "ổn định" của cell_insert trong V0.
__global__ void k3_select_cell_keypoints(const float* nms, int w, int h, Keypoint* cell_k, int* cell_n) {
    __shared__ float s_v[CELL_THREADS];
    __shared__ int   s_li[CELL_THREADS];
    __shared__ float s_prevV;
    __shared__ int   s_prevLi;
    __shared__ int   s_done;

    const int tid = threadIdx.x;
    const int c = blockIdx.x;
    const int cy = c / GRID_COLS, cx = c % GRID_COLS;
    const int m = KEYPOINT_BORDER;
    const int vw = w - 2 * m, vh = h - 2 * m;
    // Ô (cx, cy) gồm các pixel có floor((x-m)*GRID_COLS/vw) == cx  <=>  x in [x0, x1)
    const int x0 = m + (cx * vw + GRID_COLS - 1) / GRID_COLS;
    const int x1 = m + ((cx + 1) * vw + GRID_COLS - 1) / GRID_COLS;
    const int y0 = m + (cy * vh + GRID_ROWS - 1) / GRID_ROWS;
    const int y1 = m + ((cy + 1) * vh + GRID_ROWS - 1) / GRID_ROWS;
    const int cw = x1 - x0, ch = y1 - y0;
    const int total = (cw > 0 && ch > 0) ? cw * ch : 0;

    if (tid == 0) { s_prevV = INFINITY; s_prevLi = -1; s_done = 0; }
    __syncthreads();

    int count = 0;
    for (int round = 0; round < PER_CELL; ++round) {
        const float pv = s_prevV;
        const int pl = s_prevLi;
        float bv = 0.0f;
        int bl = INT_MAX;
        for (int li = tid; li < total; li += CELL_THREADS) {
            const int ly = li / cw, lx = li - ly * cw;
            const float v = nms[(y0 + ly) * w + (x0 + lx)];
            if (v > 0.0f && (v < pv || (v == pv && li > pl)) && v > bv) { bv = v; bl = li; }
        }
        s_v[tid] = bv;
        s_li[tid] = bl;
        __syncthreads();
        for (int st = CELL_THREADS / 2; st > 0; st >>= 1) {
            if (tid < st) {
                const float ov = s_v[tid + st];
                const int ol = s_li[tid + st];
                if (ov > s_v[tid] || (ov == s_v[tid] && ol < s_li[tid])) { s_v[tid] = ov; s_li[tid] = ol; }
            }
            __syncthreads();
        }
        if (tid == 0) {
            if (s_v[0] > 0.0f) {
                const int li = s_li[0];
                const int ly = li / cw, lx = li - ly * cw;
                Keypoint kp;
                kp.x = (float)(x0 + lx);
                kp.y = (float)(y0 + ly);
                kp.response = s_v[0];
                cell_k[c * PER_CELL + count] = kp;
                ++count;
                s_prevV = s_v[0];
                s_prevLi = li;
            } else {
                s_done = 1;
            }
        }
        __syncthreads();
        if (s_done) break;                                   // điều kiện đồng nhất trong block
    }
    if (tid == 0) cell_n[c] = count;
}

// (e3) Gom keypoint của các ô theo thứ tự ô (như V0). 1 block, 1 thread = 1 ô.
__global__ void k3_compact_keypoints(const Keypoint* cell_k, const int* cell_n, Keypoint* out, int* d_num) {
    const int c = threadIdx.x;
    int off = 0;
    for (int i = 0; i < c; ++i) off += cell_n[i];
    const int n = cell_n[c];
    for (int i = 0; i < n; ++i) out[off + i] = cell_k[c * PER_CELL + i];
    if (c == NUM_CELLS - 1) *d_num = off + n;
}

// ============================================================================
// STAGE 3: BRIEF  (1 block = 1 keypoint, 32 thread; thread t ghi byte t của descriptor)
// ============================================================================
__global__ void k3_brief(const unsigned char* gray, int w, int h, const Keypoint* kpts, unsigned char* desc) {
    const int k = blockIdx.x;
    const int t = threadIdx.x;
    const Keypoint kp = kpts[k];
    const int bx = (int)(kp.x + 0.5f);
    const int by = (int)(kp.y + 0.5f);
    unsigned char byte = 0;
    for (int b = 0; b < 8; ++b) {
        const signed char* p = c3_brief + 4 * (t * 8 + b);
        const int x1 = clampi(bx + p[0], 0, w - 1), y1 = clampi(by + p[1], 0, h - 1);
        const int x2 = clampi(bx + p[2], 0, w - 1), y2 = clampi(by + p[3], 0, h - 1);
        if (gray[y1 * w + x1] < gray[y2 * w + x2]) byte |= (unsigned char)(1u << b);
    }
    desc[(size_t)k * DESC_LENGTH + t] = byte;
}

// ============================================================================
// STAGE 4: MATCHING
// ============================================================================
static __device__ __forceinline__ int hamming(const unsigned long long* a, const unsigned long long* b) {
    int d = 0;
    for (int i = 0; i < DESC_LENGTH / 8; ++i) d += __popcll(a[i] ^ b[i]);
    return d;
}

// 4a: mỗi thread một keypoint của A; best / second / chỉ số best theo hàng
__global__ void k3_match_rows(const unsigned char* descA, int numA, const unsigned char* descB, int numB,
                             int* rowBest, int* rowSecond, int* rowIdx) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numA) return;
    const int INF = DESC_LENGTH * 8 + 1;
    const unsigned long long* di = (const unsigned long long*)(descA + (size_t)i * DESC_LENGTH);
    int best = INF, second = INF, bidx = -1;
    for (int j = 0; j < numB; ++j) {
        const int d = hamming(di, (const unsigned long long*)(descB + (size_t)j * DESC_LENGTH));
        if (d < best) { second = best; best = d; bidx = j; }
        else if (d < second) { second = d; }
    }
    rowBest[i] = best; rowSecond[i] = second; rowIdx[i] = bidx;
}

// 4b: mỗi thread một keypoint của B; chỉ số i của A tốt nhất (hoà: i nhỏ nhất, như V0 quét i tăng dần)
__global__ void k3_match_cols(const unsigned char* descA, int numA, const unsigned char* descB, int numB, int* colIdx) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= numB) return;
    const int INF = DESC_LENGTH * 8 + 1;
    const unsigned long long* dj = (const unsigned long long*)(descB + (size_t)j * DESC_LENGTH);
    int best = INF, bidx = -1;
    for (int i = 0; i < numA; ++i) {
        const int d = hamming((const unsigned long long*)(descA + (size_t)i * DESC_LENGTH), dj);
        if (d < best) { best = d; bidx = i; }
    }
    colIdx[j] = bidx;
}

static __device__ __forceinline__ bool match_accepted(int i, const int* rowBest, const int* rowSecond,
                                                      const int* rowIdx, const int* colIdx) {
    const int j = rowIdx[i];
    if (j < 0) return false;
    if (rowBest[i] > MATCH_MAX_DISTANCE) return false;
    if (!((float)rowBest[i] < MATCH_RATIO_THRESHOLD * (float)rowSecond[i])) return false;
    if (colIdx[j] != i) return false;
    return true;
}

// 4c: 1 block 1024 thread; mỗi thread một đoạn liên tiếp => compaction giữ nguyên thứ tự i tăng dần
__global__ void __launch_bounds__(SCAN_THREADS) k3_match_filter(const int* rowBest, const int* rowSecond, const int* rowIdx, const int* colIdx,
                               int numA, Match* out, int* d_count) {
    __shared__ int s_tmp[SCAN_THREADS];
    const int tid = threadIdx.x;
    const int chunk = (numA + SCAN_THREADS - 1) / SCAN_THREADS;
    const int begin = tid * chunk;
    const int end = min(begin + chunk, numA);
    int cnt = 0;
    for (int i = begin; i < end; ++i) cnt += match_accepted(i, rowBest, rowSecond, rowIdx, colIdx) ? 1 : 0;
    int total;
    int off = block_exclusive_scan(cnt, s_tmp, &total);
    for (int i = begin; i < end; ++i) {
        if (!match_accepted(i, rowBest, rowSecond, rowIdx, colIdx)) continue;
        Match mt;
        mt.queryIdx = i; mt.trainIdx = rowIdx[i]; mt.distance = (float)rowBest[i];
        out[off++] = mt;
    }
    if (tid == 0) *d_count = total;
}

// ============================================================================
// STAGE 5: HOMOGRAPHY  (các hàm template giống v0_sequential.cpp, dùng được ở device)
// ============================================================================
template <typename T>
static __device__ bool solve8(T M[8][9], T eps) {
    for (int i = 0; i < 8; ++i) {
        int piv = i;
        T best = absv(M[i][i]);
        for (int r = i + 1; r < 8; ++r)
            if (absv(M[r][i]) > best) { best = absv(M[r][i]); piv = r; }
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

static __device__ __forceinline__ bool nearly_collinear(float ax, float ay, float bx, float by, float cx, float cy) {
    return fabsf((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) < RANSAC_MIN_TRIPLE_AREA2;
}

static __device__ bool degenerate_sample(const float* x, const float* y, const int* idx) {
    return nearly_collinear(x[idx[0]], y[idx[0]], x[idx[1]], y[idx[1]], x[idx[2]], y[idx[2]]) ||
           nearly_collinear(x[idx[0]], y[idx[0]], x[idx[1]], y[idx[1]], x[idx[3]], y[idx[3]]) ||
           nearly_collinear(x[idx[0]], y[idx[0]], x[idx[2]], y[idx[2]], x[idx[3]], y[idx[3]]) ||
           nearly_collinear(x[idx[1]], y[idx[1]], x[idx[2]], y[idx[2]], x[idx[3]], y[idx[3]]);
}

template <typename T>
static __device__ __forceinline__ void dlt_rows(T xs, T ys, T xd, T yd, T r1[8], T* b1, T r2[8], T* b2) {
    r1[0] = xs; r1[1] = ys; r1[2] = 1; r1[3] = 0;  r1[4] = 0;  r1[5] = 0; r1[6] = -xd * xs; r1[7] = -xd * ys; *b1 = xd;
    r2[0] = 0;  r2[1] = 0;  r2[2] = 0; r2[3] = xs; r2[4] = ys; r2[5] = 1; r2[6] = -yd * xs; r2[7] = -yd * ys; *b2 = yd;
}

// match j có là inlier của hypothesis h (toạ độ chuẩn hoá) không
template <typename T>
static __device__ __forceinline__ bool is_inlier(const float* sx, const float* sy, const float* dx, const float* dy,
                                                 int j, const T* h, T thr2) {
    const T w = h[6] * sx[j] + h[7] * sy[j] + T(1);
    if (w <= T(1e-6)) return false;
    const T u = (h[0] * sx[j] + h[1] * sy[j] + h[2]) / w - dx[j];
    const T v = (h[3] * sx[j] + h[4] * sy[j] + h[5]) / w - dy[j];
    return u * u + v * v <= thr2;
}

// 5a: gom toạ độ: nguồn = B (trainIdx), đích = A (queryIdx)
__global__ void k3_gather_points(const Match* matches, int n, const Keypoint* kptsA, const Keypoint* kptsB,
                                float* sx, float* sy, float* dx, float* dy) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    sx[j] = kptsB[matches[j].trainIdx].x;  sy[j] = kptsB[matches[j].trainIdx].y;
    dx[j] = kptsA[matches[j].queryIdx].x;  dy[j] = kptsA[matches[j].queryIdx].y;
}

// 5a: chuẩn hoá Hartley. Hai thread (0: B, 1: A); cộng double TUẦN TỰ theo j để khớp V0 từng bit (n <= 3024 nên rẻ).
__global__ void k3_hartley(const float* sx, const float* sy, const float* dx, const float* dy, int n, NormParams* out) {
    const float* px = (threadIdx.x == 0) ? sx : dx;
    const float* py = (threadIdx.x == 0) ? sy : dy;
    double cx = 0, cy = 0;
    for (int i = 0; i < n; ++i) { cx += px[i]; cy += py[i]; }
    cx /= n; cy /= n;
    double d = 0;
    for (int i = 0; i < n; ++i) d += sqrt((px[i] - cx) * (px[i] - cx) + (py[i] - cy) * (py[i] - cy));
    d /= n;
    const double s = d > 1e-9 ? 1.41421356237309505 / d : 1.0;
    if (threadIdx.x == 0) { out->cxB = cx; out->cyB = cy; out->sB = s; }
    else                  { out->cxA = cx; out->cyA = cy; out->sA = s; }
}

__global__ void k3_apply_norm(float* sx, float* sy, float* dx, float* dy, int n, const NormParams* np) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    sx[j] = (float)((sx[j] - np->cxB) * np->sB);  sy[j] = (float)((sy[j] - np->cyB) * np->sB);
    dx[j] = (float)((dx[j] - np->cxA) * np->sA);  dy[j] = (float)((dy[j] - np->cyA) * np->sA);
}

// 5b: 1 thread = 1 hypothesis (mẫu 4 điểm sinh sẵn trên host, dùng chung với V0)
__global__ void k3_ransac_hypotheses(const float* sx, const float* sy, const float* dx, const float* dy, int n,
                                    const int* samples, const NormParams* np, float thresh_px,
                                    int* hypCount, float* hypH) {
    const int it = blockIdx.x * blockDim.x + threadIdx.x;
    if (it >= RANSAC_ITERS) return;
    hypCount[it] = 0;
    const int* idx = samples + it * 4;
    if (degenerate_sample(sx, sy, idx) || degenerate_sample(dx, dy, idx)) return;

    float M[8][9];
    for (int k = 0; k < 4; ++k) {
        float r1[8], r2[8], b1, b2;
        const int j = idx[k];
        dlt_rows<float>(sx[j], sy[j], dx[j], dy[j], r1, &b1, r2, &b2);
        for (int c = 0; c < 8; ++c) { M[2 * k][c] = r1[c]; M[2 * k + 1][c] = r2[c]; }
        M[2 * k][8] = b1; M[2 * k + 1][8] = b2;
    }
    if (!solve8<float>(M, 1e-7f)) return;

    float h[8];
    for (int c = 0; c < 8; ++c) h[c] = M[c][8];
    const double thr_n = (double)thresh_px * np->sA;
    const float thr2f = (float)(thr_n * thr_n);
    int cnt = 0;
    for (int j = 0; j < n; ++j) cnt += is_inlier<float>(sx, sy, dx, dy, j, h, thr2f) ? 1 : 0;

    hypCount[it] = cnt;
    for (int c = 0; c < 8; ++c) hypH[it * 8 + c] = h[c];
}

// 5c: hypothesis nhiều inlier nhất; hoà => chỉ số nhỏ nhất (giống "cnt > best_count" trong V0)
__global__ void k3_ransac_best(const int* hypCount, const float* hypH, float* bestH, int* bestOk) {
    __shared__ int s_cnt[256];
    __shared__ int s_it[256];
    const int tid = threadIdx.x;
    int bc = 0, bi = INT_MAX;
    for (int it = tid; it < RANSAC_ITERS; it += 256)
        if (hypCount[it] > bc) { bc = hypCount[it]; bi = it; }
    s_cnt[tid] = bc; s_it[tid] = bi;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            const int oc = s_cnt[tid + st], oi = s_it[tid + st];
            if (oc > s_cnt[tid] || (oc == s_cnt[tid] && oi < s_it[tid])) { s_cnt[tid] = oc; s_it[tid] = oi; }
        }
        __syncthreads();
    }
    if (tid == 0) {
        *bestOk = (s_cnt[0] >= 4) ? 1 : 0;
        if (s_cnt[0] >= 4)
            for (int c = 0; c < 8; ++c) bestH[c] = hypH[s_it[0] * 8 + c];
    }
}

// Đếm (và liệt kê theo thứ tự j tăng dần) inlier double của h. Cả block gọi; trả tổng cho mọi thread.
static __device__ int block_collect_inliers(const float* sx, const float* sy, const float* dx, const float* dy,
                                            int n, const double* h, double thr2, int* list, int* s_tmp) {
    const int tid = threadIdx.x;
    const int chunk = (n + SCAN_THREADS - 1) / SCAN_THREADS;
    const int begin = tid * chunk;
    const int end = min(begin + chunk, n);
    int cnt = 0;
    for (int j = begin; j < end; ++j) cnt += is_inlier<double>(sx, sy, dx, dy, j, h, thr2) ? 1 : 0;
    int total;
    int off = block_exclusive_scan(cnt, s_tmp, &total);
    if (list)
        for (int j = begin; j < end; ++j)
            if (is_inlier<double>(sx, sy, dx, dy, j, h, thr2)) list[off++] = j;
    __syncthreads();
    return total;
}

// 5d: tinh chỉnh LS + denormalize, 1 block 1024 thread.
//   Phương trình chuẩn: thread t < 72 giữ phần tử (a, b) của AtA và cộng TUẦN TỰ qua các inlier theo thứ tự k
//   => cùng thứ tự cộng double như V0 (khớp từng bit); thread 0 giải hệ 8x8.
__global__ void __launch_bounds__(SCAN_THREADS) k3_refine(const float* sx, const float* sy, const float* dx, const float* dy, int n,
                         const float* bestH, const int* bestOk, const NormParams* np, float thresh_px,
                         HResult* res) {
    __shared__ int    s_inl[MAX_MATCHES];
    __shared__ int    s_tmp[SCAN_THREADS];
    __shared__ double s_h[8];
    __shared__ double s_AtA[8][9];
    __shared__ int    s_stop;

    const int tid = threadIdx.x;
    if (tid == 0) {
        for (int i = 0; i < 9; ++i) res->H[i] = (i % 4 == 0) ? 1.0f : 0.0f;
        res->inliers = 0;
        for (int c = 0; c < 8; ++c) s_h[c] = (double)bestH[c];
        s_stop = 0;
    }
    __syncthreads();
    if (*bestOk == 0) return;                                  // RANSAC thất bại: giữ H đơn vị, 0 inlier

    const double thr_n = (double)thresh_px * np->sA;
    double thr = thr_n;
    for (int pass = 0; pass < REFINE_PASSES; ++pass) {
        const int cnt = block_collect_inliers(sx, sy, dx, dy, n, s_h, thr * thr, s_inl, s_tmp);
        if (cnt < 8) break;

        if (tid < 72) {
            const int a = tid / 9, b = tid % 9;
            double acc = 0.0;
            for (int k = 0; k < cnt; ++k) {
                const int j = s_inl[k];
                double r1[8], r2[8], b1, b2;
                dlt_rows<double>((double)sx[j], (double)sy[j], (double)dx[j], (double)dy[j], r1, &b1, r2, &b2);
                const double rb1 = (b < 8) ? r1[b] : b1;
                const double rb2 = (b < 8) ? r2[b] : b2;
                acc += r1[a] * rb1 + r2[a] * rb2;
            }
            s_AtA[a][b] = acc;
        }
        __syncthreads();
        if (tid == 0) {
            if (solve8<double>(s_AtA, 1e-12)) {
                for (int c = 0; c < 8; ++c) s_h[c] = s_AtA[c][8];
            } else {
                s_stop = 1;
            }
        }
        __syncthreads();
        if (s_stop) break;
        thr *= REFINE_SHRINK;
    }
    const int final_inliers = block_collect_inliers(sx, sy, dx, dy, n, s_h, thr_n * thr_n, NULL, s_tmp);

    if (tid == 0) {
        // H = T_A^-1 * H_n * T_B  (double, cùng công thức với V0), rồi chuẩn hoá H[8] = 1
        const double Hn[9] = { s_h[0], s_h[1], s_h[2], s_h[3], s_h[4], s_h[5], s_h[6], s_h[7], 1.0 };
        const double TBm[9] = { np->sB, 0, -np->sB * np->cxB, 0, np->sB, -np->sB * np->cyB, 0, 0, 1 };
        const double TAi[9] = { 1.0 / np->sA, 0, np->cxA, 0, 1.0 / np->sA, np->cyA, 0, 0, 1 };
        double tmp[9], Hp[9];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                tmp[r * 3 + c] = Hn[r * 3] * TBm[c] + Hn[r * 3 + 1] * TBm[3 + c] + Hn[r * 3 + 2] * TBm[6 + c];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                Hp[r * 3 + c] = TAi[r * 3] * tmp[c] + TAi[r * 3 + 1] * tmp[3 + c] + TAi[r * 3 + 2] * tmp[6 + c];
        if (!(fabs(Hp[8]) < 1e-12)) {
            for (int i = 0; i < 9; ++i) res->H[i] = (float)(Hp[i] / Hp[8]);
            res->inliers = final_inliers;
        }
    }
}

// ============================================================================
// STAGE 6: WARP + BLEND
// ============================================================================
static __device__ __forceinline__ int project_to_image(const float* M, float x, float y, int w, int h,
                                                       float* u, float* v) {
    const float d = M[6] * x + M[7] * y + M[8];
    if (d <= 1e-6f) return 0;
    const float id = 1.0f / d;
    const float uu = (M[0] * x + M[1] * y + M[2]) * id;
    const float vv = (M[3] * x + M[4] * y + M[5]) * id;
    if (uu < 0.0f || uu > (float)(w - 1) || vv < 0.0f || vv > (float)(h - 1)) return 0;
    *u = uu; *v = vv;
    return 1;
}

static __device__ __forceinline__ void bilinear_rgb(const unsigned char* img, int w, int h, float x, float y,
                                                    float out[3]) {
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

static __device__ __forceinline__ float border_weight(float x, float y, int w, int h) {
    float dx = fminf(x, (float)(w - 1) - x) / (0.5f * (float)w);
    float dy = fminf(y, (float)(h - 1) - y) / (0.5f * (float)h);
    if (dx < 0.0f) dx = 0.0f;
    if (dy < 0.0f) dy = 0.0f;
    const float d = fminf(fminf(dx, dy), 1.0f);
    return d * d;
}

// 6a: tổng kênh trên vùng chồng lấn (lấy mẫu stride 4). 1 thread = 1 mẫu; cộng nguyên tử số nguyên 64 bit.
// sums[0..2] = tổng A, sums[3..5] = tổng B, sums[6] = số mẫu. Số nguyên => không phụ thuộc thứ tự => khớp V0.
__global__ void k3_gain_sums(const unsigned char* A, int wA, int hA, const unsigned char* B, int wB, int hB,
                            Mat3 M2A, Mat3 M2B, int out_w, int out_h, int off_x, int off_y,
                            unsigned long long* sums) {
    const int x = (blockIdx.x * blockDim.x + threadIdx.x) * GAIN_SAMPLE_STRIDE;
    const int y = (blockIdx.y * blockDim.y + threadIdx.y) * GAIN_SAMPLE_STRIDE;
    if (x >= out_w || y >= out_h) return;
    const float mx = (float)(x - off_x), my = (float)(y - off_y);
    float ua, va, ub, vb;
    if (!project_to_image(M2A.m, mx, my, wA, hA, &ua, &va)) return;
    if (!project_to_image(M2B.m, mx, my, wB, hB, &ub, &vb)) return;
    float ca[3], cb[3];
    bilinear_rgb(A, wA, hA, ua, va, ca);
    bilinear_rgb(B, wB, hB, ub, vb, cb);
    for (int c = 0; c < 3; ++c) {
        atomicAdd(&sums[c], (unsigned long long)to_u8(ca[c]));
        atomicAdd(&sums[3 + c], (unsigned long long)to_u8(cb[c]));
    }
    atomicAdd(&sums[6], 1ULL);
}

__global__ void k3_gain_finalize(const unsigned long long* sums, float* gain) {
    gain[0] = gain[1] = gain[2] = 1.0f;
    if ((long long)sums[6] < GAIN_MIN_SAMPLES) return;
    for (int c = 0; c < 3; ++c) {
        if (sums[3 + c] == 0) continue;
        const float g = (float)((double)sums[c] / (double)sums[3 + c]);
        gain[c] = g < GAIN_MIN ? GAIN_MIN : (g > GAIN_MAX ? GAIN_MAX : g);
    }
}

// 6b: 1 thread = 1 pixel canvas: 2 phép gather bilinear + bù sáng B + feathering
__global__ void k3_warp_blend(const unsigned char* A, int wA, int hA, const unsigned char* B, int wB, int hB,
                             Mat3 M2A, Mat3 M2B, const float* gain,
                             unsigned char* out_img, int out_w, int out_h, int off_x, int off_y) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= out_w || y >= out_h) return;
    unsigned char* out = out_img + ((size_t)y * out_w + x) * 3;

    const float mx = (float)(x - off_x), my = (float)(y - off_y);
    float ca[3] = { 0, 0, 0 }, cb[3] = { 0, 0, 0 }, ua = 0, va = 0, ub = 0, vb = 0;

    const int in_A = project_to_image(M2A.m, mx, my, wA, hA, &ua, &va);
    if (in_A) bilinear_rgb(A, wA, hA, ua, va, ca);
    const int in_B = project_to_image(M2B.m, mx, my, wB, hB, &ub, &vb);
    if (in_B) {
        bilinear_rgb(B, wB, hB, ub, vb, cb);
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

// ============================================================================
// HOST: ngữ cảnh, cấp phát một lần (ngoài vùng đo), điều phối từng stage
// ============================================================================
typedef struct {
    int wA, hA, wB, hB;
    size_t npixMax;

    // ảnh vào + xám + workspace
    unsigned char *d_rgbA, *d_rgbB, *d_grayA, *d_grayB;
    float* d_f[2];                                  // R, bản đồ NMS (V2 không còn 5 mảng trung gian khác)
    int* d_rmax;
    // keypoint, descriptor
    Keypoint *d_kptsA, *d_kptsB, *d_cellK;
    int *d_cellN, *d_num;                           // d_num[0] = số keypoint A, d_num[1] = B
    unsigned char *d_descA, *d_descB;
    // matching
    int *d_rowBest, *d_rowSecond, *d_rowIdx, *d_colIdx, *d_nMatches;
    Match* d_matches;
    // homography
    float *d_sx, *d_sy, *d_dx, *d_dy;
    int* d_samples;
    int* d_hypCount;
    float *d_hypH, *d_bestH;
    int* d_bestOk;
    NormParams* d_norm;
    HResult* d_res;
    // warp / blend
    unsigned char* d_pano;
    size_t panoCap;
    unsigned long long* d_gainSums;
    float* d_gain;
    // panorama trên host (V1 sở hữu)
    unsigned char* h_pano;                          // PINNED (cudaMallocHost)
    size_t hPanoCap;
    // ảnh vào đã được ghim bằng cudaHostRegister (nhớ con trỏ để chỉ đăng ký một lần)
    const unsigned char *regA, *regB;
    size_t regABytes, regBBytes;
    // sự kiện đo thời gian
    cudaEvent_t evBegin, evEnd, evH2D[2], evD2H[2], evStage[NUM_STAGES][2];
} V3Ctx;

template <typename T>
static void dmalloc(T** p, size_t count) { CUDA_CHECK(cudaMalloc((void**)p, count * sizeof(T))); }

void* v3_create(int wA, int hA, int wB, int hB) {
    V3Ctx* c = (V3Ctx*)calloc(1, sizeof(V3Ctx));
    c->wA = wA; c->hA = hA; c->wB = wB; c->hB = hB;
    const size_t nA = (size_t)wA * hA, nB = (size_t)wB * hB;
    c->npixMax = nA > nB ? nA : nB;

    CUDA_CHECK(cudaFree(0));                        // khởi tạo context CUDA ngoài vùng đo
    dmalloc(&c->d_rgbA, nA * 3);  dmalloc(&c->d_rgbB, nB * 3);
    dmalloc(&c->d_grayA, nA);     dmalloc(&c->d_grayB, nB);
    for (int i = 0; i < 2; ++i) dmalloc(&c->d_f[i], c->npixMax);
    dmalloc(&c->d_rmax, 1);

    dmalloc(&c->d_kptsA, MAX_KEYPOINTS);  dmalloc(&c->d_kptsB, MAX_KEYPOINTS);
    dmalloc(&c->d_cellK, MAX_KEYPOINTS);  dmalloc(&c->d_cellN, NUM_CELLS);  dmalloc(&c->d_num, 2);
    dmalloc(&c->d_descA, (size_t)MAX_KEYPOINTS * DESC_LENGTH);
    dmalloc(&c->d_descB, (size_t)MAX_KEYPOINTS * DESC_LENGTH);

    dmalloc(&c->d_rowBest, MAX_KEYPOINTS);  dmalloc(&c->d_rowSecond, MAX_KEYPOINTS);
    dmalloc(&c->d_rowIdx, MAX_KEYPOINTS);   dmalloc(&c->d_colIdx, MAX_KEYPOINTS);
    dmalloc(&c->d_nMatches, 1);             dmalloc(&c->d_matches, MAX_MATCHES);

    dmalloc(&c->d_sx, MAX_MATCHES); dmalloc(&c->d_sy, MAX_MATCHES);
    dmalloc(&c->d_dx, MAX_MATCHES); dmalloc(&c->d_dy, MAX_MATCHES);
    dmalloc(&c->d_samples, (size_t)RANSAC_ITERS * 4);
    dmalloc(&c->d_hypCount, RANSAC_ITERS);  dmalloc(&c->d_hypH, (size_t)RANSAC_ITERS * 8);
    dmalloc(&c->d_bestH, 8);  dmalloc(&c->d_bestOk, 1);
    dmalloc(&c->d_norm, 1);   dmalloc(&c->d_res, 1);

    dmalloc(&c->d_gainSums, 7);  dmalloc(&c->d_gain, 3);

    CUDA_CHECK(cudaMemcpyToSymbol(c3_brief, brief_get_pattern(), sizeof(signed char) * BRIEF_COMPARISONS * 4));

    CUDA_CHECK(cudaEventCreate(&c->evBegin));  CUDA_CHECK(cudaEventCreate(&c->evEnd));
    for (int i = 0; i < 2; ++i) { CUDA_CHECK(cudaEventCreate(&c->evH2D[i])); CUDA_CHECK(cudaEventCreate(&c->evD2H[i])); }
    for (int s = 0; s < NUM_STAGES; ++s)
        for (int i = 0; i < 2; ++i) CUDA_CHECK(cudaEventCreate(&c->evStage[s][i]));
    return c;
}

void v3_destroy(void* ctx) {
    V3Ctx* c = (V3Ctx*)ctx;
    if (!c) return;
    cudaFree(c->d_rgbA); cudaFree(c->d_rgbB); cudaFree(c->d_grayA); cudaFree(c->d_grayB);
    for (int i = 0; i < 2; ++i) cudaFree(c->d_f[i]);
    cudaFree(c->d_rmax);
    cudaFree(c->d_kptsA); cudaFree(c->d_kptsB); cudaFree(c->d_cellK); cudaFree(c->d_cellN); cudaFree(c->d_num);
    cudaFree(c->d_descA); cudaFree(c->d_descB);
    cudaFree(c->d_rowBest); cudaFree(c->d_rowSecond); cudaFree(c->d_rowIdx); cudaFree(c->d_colIdx);
    cudaFree(c->d_nMatches); cudaFree(c->d_matches);
    cudaFree(c->d_sx); cudaFree(c->d_sy); cudaFree(c->d_dx); cudaFree(c->d_dy);
    cudaFree(c->d_samples); cudaFree(c->d_hypCount); cudaFree(c->d_hypH); cudaFree(c->d_bestH);
    cudaFree(c->d_bestOk); cudaFree(c->d_norm); cudaFree(c->d_res);
    cudaFree(c->d_pano); cudaFree(c->d_gainSums); cudaFree(c->d_gain);
    if (c->regA) cudaHostUnregister((void*)c->regA);
    if (c->regB) cudaHostUnregister((void*)c->regB);
    if (c->h_pano) cudaFreeHost(c->h_pano);
    cudaEventDestroy(c->evBegin); cudaEventDestroy(c->evEnd);
    for (int i = 0; i < 2; ++i) { cudaEventDestroy(c->evH2D[i]); cudaEventDestroy(c->evD2H[i]); }
    for (int s = 0; s < NUM_STAGES; ++s)
        for (int i = 0; i < 2; ++i) cudaEventDestroy(c->evStage[s][i]);
    free(c);
}

static inline dim3 grid2d(int w, int h) { return dim3((w + BLK_X - 1) / BLK_X, (h + BLK_Y - 1) / BLK_Y); }

static float event_ms(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventSynchronize(b));
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    return ms;
}

// ---------------------------------------------------------------------------
// Stage 1 cho một ảnh
// ---------------------------------------------------------------------------
static void stage1_image(V3Ctx* c, const unsigned char* d_rgb, unsigned char* d_gray, int w, int h) {
    (void)c;
    const dim3 grid = grid2d(w, h), block(TILE, TILE);
    k3_gray_blur<<<grid, block>>>(d_rgb, d_gray, w, h);           CUDA_CHECK_LAUNCH();   // gray + blur ngang + blur dọc
}

// ---------------------------------------------------------------------------
// Stage 2 cho một ảnh; số keypoint ghi vào d_num_slot (device)
// ---------------------------------------------------------------------------
static void stage2_image(V3Ctx* c, const unsigned char* d_gray, int w, int h, Keypoint* d_kpts, int* d_num_slot) {
    const int m = KEYPOINT_BORDER;
    if (w <= 2 * m + 1 || h <= 2 * m + 1) { CUDA_CHECK(cudaMemset(d_num_slot, 0, sizeof(int))); return; }

    const dim3 grid = grid2d(w, h), block(TILE, TILE);
    float *R = c->d_f[0], *nms = c->d_f[1];

    CUDA_CHECK(cudaMemset(c->d_rmax, 0, sizeof(int)));
    k3_harris_fused<<<grid, block>>>(d_gray, R, w, h, c->d_rmax); CUDA_CHECK_LAUNCH();   // gradient+blur+Harris+R_max
    k3_nms<<<grid, block>>>(R, nms, w, h, c->d_rmax);             CUDA_CHECK_LAUNCH();
    k3_select_cell_keypoints<<<NUM_CELLS, CELL_THREADS>>>(nms, w, h, c->d_cellK, c->d_cellN);  CUDA_CHECK_LAUNCH();
    k3_compact_keypoints<<<1, NUM_CELLS>>>(c->d_cellK, c->d_cellN, d_kpts, d_num_slot);        CUDA_CHECK_LAUNCH();
}

// ---------------------------------------------------------------------------
// Ghim (page-lock) buffer ảnh do người gọi cấp phát. Thất bại không phải lỗi nghiêm trọng: vẫn chạy với pageable.
// ---------------------------------------------------------------------------
static void pin_input(const unsigned char** reg, size_t* regBytes, const unsigned char* p, size_t bytes) {
    if (*reg == p && *regBytes == bytes) return;
    if (*reg) { cudaHostUnregister((void*)*reg); *reg = NULL; *regBytes = 0; }
    if (cudaHostRegister((void*)p, bytes, cudaHostRegisterDefault) == cudaSuccess) {
        *reg = p; *regBytes = bytes;
    } else {
        cudaGetLastError();                                          // xoá trạng thái lỗi
        fprintf(stderr, "Warning: cudaHostRegister failed, V3 falls back to pageable input for this image.\n");
    }
}

// ---------------------------------------------------------------------------
// Pipeline đầy đủ một lần
// ---------------------------------------------------------------------------
int v3_run(void* ctx, const unsigned char* rgbA, const unsigned char* rgbB, PipelineOutput* out, GpuTimes* times) {
    V3Ctx* c = (V3Ctx*)ctx;
    const int wA = c->wA, hA = c->hA, wB = c->wB, hB = c->hB;
    static int h_samples[RANSAC_ITERS * 4];
    memset(times, 0, sizeof(*times));
    memset(out, 0, sizeof(*out));

    CUDA_CHECK(cudaEventRecord(c->evBegin));

    // ---- Ghim hai ảnh vào (chỉ làm khi con trỏ/kích thước đổi, tức lần warm-up; không nằm trong vùng đo) ----
    pin_input(&c->regA, &c->regABytes, rgbA, (size_t)wA * hA * 3);
    pin_input(&c->regB, &c->regBBytes, rgbB, (size_t)wB * hB * 3);

    // ---- H2D: hai ảnh RGB ----
    CUDA_CHECK(cudaEventRecord(c->evH2D[0]));
    CUDA_CHECK(cudaMemcpy(c->d_rgbA, rgbA, (size_t)wA * hA * 3, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(c->d_rgbB, rgbB, (size_t)wB * hB * 3, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(c->evH2D[1]));

    // ---- Stage 1: Preprocess ----
    CUDA_CHECK(cudaEventRecord(c->evStage[0][0]));
    stage1_image(c, c->d_rgbA, c->d_grayA, wA, hA);
    stage1_image(c, c->d_rgbB, c->d_grayB, wB, hB);
    CUDA_CHECK(cudaEventRecord(c->evStage[0][1]));

    // ---- Stage 2: Keypoints (cuối stage đọc 2 số nguyên về host để biết kích thước launch kế tiếp) ----
    CUDA_CHECK(cudaEventRecord(c->evStage[1][0]));
    stage2_image(c, c->d_grayA, wA, hA, c->d_kptsA, c->d_num + 0);
    stage2_image(c, c->d_grayB, wB, hB, c->d_kptsB, c->d_num + 1);
    int h_num[2];
    CUDA_CHECK(cudaMemcpy(h_num, c->d_num, sizeof(h_num), cudaMemcpyDeviceToHost));
    const int numA = h_num[0], numB = h_num[1];
    CUDA_CHECK(cudaEventRecord(c->evStage[1][1]));

    // ---- Stage 3: BRIEF ----
    CUDA_CHECK(cudaEventRecord(c->evStage[2][0]));
    if (numA > 0) { k3_brief<<<numA, DESC_LENGTH>>>(c->d_grayA, wA, hA, c->d_kptsA, c->d_descA); CUDA_CHECK_LAUNCH(); }
    if (numB > 0) { k3_brief<<<numB, DESC_LENGTH>>>(c->d_grayB, wB, hB, c->d_kptsB, c->d_descB); CUDA_CHECK_LAUNCH(); }
    CUDA_CHECK(cudaEventRecord(c->evStage[2][1]));

    // ---- Stage 4: Matching ----
    CUDA_CHECK(cudaEventRecord(c->evStage[3][0]));
    int numMatches = 0;
    if (numA > 0 && numB > 0) {
        k3_match_rows<<<(numA + 127) / 128, 128>>>(c->d_descA, numA, c->d_descB, numB,
                                                  c->d_rowBest, c->d_rowSecond, c->d_rowIdx);      CUDA_CHECK_LAUNCH();
        k3_match_cols<<<(numB + 127) / 128, 128>>>(c->d_descA, numA, c->d_descB, numB, c->d_colIdx); CUDA_CHECK_LAUNCH();
        k3_match_filter<<<1, SCAN_THREADS>>>(c->d_rowBest, c->d_rowSecond, c->d_rowIdx, c->d_colIdx, numA,
                                            c->d_matches, c->d_nMatches);                          CUDA_CHECK_LAUNCH();
        CUDA_CHECK(cudaMemcpy(&numMatches, c->d_nMatches, sizeof(int), cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaEventRecord(c->evStage[3][1]));

    // ---- Stage 5: RANSAC + LS (cuối stage đọc H về host để dựng canvas) ----
    CUDA_CHECK(cudaEventRecord(c->evStage[4][0]));
    HResult res;
    for (int i = 0; i < 9; ++i) res.H[i] = (i % 4 == 0) ? 1.0f : 0.0f;
    res.inliers = 0;
    if (numMatches >= 4) {
        const int n = numMatches;
        const int nb = (n + 127) / 128;
        k3_gather_points<<<nb, 128>>>(c->d_matches, n, c->d_kptsA, c->d_kptsB, c->d_sx, c->d_sy, c->d_dx, c->d_dy);
        CUDA_CHECK_LAUNCH();
        k3_hartley<<<1, 2>>>(c->d_sx, c->d_sy, c->d_dx, c->d_dy, n, c->d_norm);                         CUDA_CHECK_LAUNCH();
        k3_apply_norm<<<nb, 128>>>(c->d_sx, c->d_sy, c->d_dx, c->d_dy, n, c->d_norm);                   CUDA_CHECK_LAUNCH();

        ransac_generate_samples(n, RANSAC_ITERS, h_samples);                  // dùng chung với V0
        CUDA_CHECK(cudaMemcpy(c->d_samples, h_samples, sizeof(h_samples), cudaMemcpyHostToDevice));

        const float thresh_px = ransac_threshold_for_width(wA);
        k3_ransac_hypotheses<<<(RANSAC_ITERS + RANSAC_BLOCK - 1) / RANSAC_BLOCK, RANSAC_BLOCK>>>(
            c->d_sx, c->d_sy, c->d_dx, c->d_dy, n, c->d_samples, c->d_norm, thresh_px, c->d_hypCount, c->d_hypH);
        CUDA_CHECK_LAUNCH();
        k3_ransac_best<<<1, 256>>>(c->d_hypCount, c->d_hypH, c->d_bestH, c->d_bestOk);                  CUDA_CHECK_LAUNCH();
        k3_refine<<<1, SCAN_THREADS>>>(c->d_sx, c->d_sy, c->d_dx, c->d_dy, n, c->d_bestH, c->d_bestOk,
                                      c->d_norm, thresh_px, c->d_res);                                 CUDA_CHECK_LAUNCH();
        CUDA_CHECK(cudaMemcpy(&res, c->d_res, sizeof(res), cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaEventRecord(c->evStage[4][1]));

    // ---- Stage 6: Warp + Blend ----
    CUDA_CHECK(cudaEventRecord(c->evStage[5][0]));
    int ox = 0, oy = 0, outW = 0, outH = 0;
    Mat3 M2A, M2B;
    const int max_dim = canvas_max_dim(wA, hA, wB, hB);
    const int canvasOk = v0_compute_canvas(wA, hA, wB, hB, res.H, max_dim, &outW, &outH, &ox, &oy, M2A.m, M2B.m);
    const size_t panoBytes = (size_t)outW * outH * 3;
    if (panoBytes > c->panoCap) {                            // chỉ xảy ra ở lần warm-up (H xác định => canvas không đổi)
        cudaFree(c->d_pano);
        dmalloc(&c->d_pano, panoBytes);
        c->panoCap = panoBytes;
    }
    if (panoBytes > c->hPanoCap) {
        if (c->h_pano) CUDA_CHECK(cudaFreeHost(c->h_pano));
        CUDA_CHECK(cudaMallocHost((void**)&c->h_pano, panoBytes));      // bộ nhớ pinned
        c->hPanoCap = panoBytes;
    }
    CUDA_CHECK(cudaMemset(c->d_gainSums, 0, 7 * sizeof(unsigned long long)));
    {
        const int sw = (outW + GAIN_SAMPLE_STRIDE - 1) / GAIN_SAMPLE_STRIDE;
        const int sh = (outH + GAIN_SAMPLE_STRIDE - 1) / GAIN_SAMPLE_STRIDE;
        k3_gain_sums<<<grid2d(sw, sh), dim3(BLK_X, BLK_Y)>>>(c->d_rgbA, wA, hA, c->d_rgbB, wB, hB, M2A, M2B,
                                                            outW, outH, ox, oy, c->d_gainSums);       CUDA_CHECK_LAUNCH();
        k3_gain_finalize<<<1, 1>>>(c->d_gainSums, c->d_gain);                                          CUDA_CHECK_LAUNCH();
        k3_warp_blend<<<grid2d(outW, outH), dim3(BLK_X, BLK_Y)>>>(c->d_rgbA, wA, hA, c->d_rgbB, wB, hB, M2A, M2B,
                                                                 c->d_gain, c->d_pano, outW, outH, ox, oy);
        CUDA_CHECK_LAUNCH();
    }
    CUDA_CHECK(cudaEventRecord(c->evStage[5][1]));

    // ---- D2H: panorama ----
    CUDA_CHECK(cudaEventRecord(c->evD2H[0]));
    CUDA_CHECK(cudaMemcpy(c->h_pano, c->d_pano, panoBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(c->evD2H[1]));
    CUDA_CHECK(cudaEventRecord(c->evEnd));

    // ---- Thu thập thời gian ----
    times->h2d_ms = event_ms(c->evH2D[0], c->evH2D[1]);
    for (int s = 0; s < NUM_STAGES; ++s) {
        times->stage_ms[s] = event_ms(c->evStage[s][0], c->evStage[s][1]);
        times->kernel_ms += times->stage_ms[s];
    }
    times->d2h_ms = event_ms(c->evD2H[0], c->evD2H[1]);
    times->total_ms = event_ms(c->evBegin, c->evEnd);

    out->numA = numA; out->numB = numB; out->numMatches = numMatches; out->inliers = res.inliers;
    for (int i = 0; i < 9; ++i) out->H[i] = res.H[i];
    out->outW = outW; out->outH = outH;
    out->canvasFallback = canvasOk ? 0 : 1;
    out->pano = c->h_pano;
    return 1;
}