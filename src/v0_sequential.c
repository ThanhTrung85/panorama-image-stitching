// Author: Nhóm 15
// Description: C implementation of 6 image stitching stages for V0 Midterm
// Note: All 2D and 3D arrays are flattened to 1D Row-major order arrays.

#include "versions.h"
#include <math.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>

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


// STAGE 1: PREPROCESS 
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



static const int GAUSS_WT[7] = { 7, 27, 57, 74, 57, 27, 7 };

// Lọc mờ Gaussian Blur 2 chiều tách rời (Horizontal + Vertical)
void v0_stage1_gaussian_blur(unsigned char* img_gray, int width, int height) {
    const size_t npix = (size_t)width * height;
    unsigned char* tmp = (unsigned char*)malloc(npix);
    if (!tmp) return;

    // Pass 1: Quét ngang (Horizontal)
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int sum = 0;
            for (int k = -3; k <= 3; ++k) {
                int px = x + k;
                if (px < 0) px = 0;
                if (px >= width) px = width - 1;
                sum += (int)img_gray[y * width + px] * GAUSS_WT[k + 3];
            }
            tmp[y * width + x] = (unsigned char)(sum >> 8);
        }
    }

    // Pass 2: Quét dọc (Vertical)
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int sum = 0;
            for (int k = -3; k <= 3; ++k) {
                int py = y + k;
                if (py < 0) py = 0;
                if (py >= height) py = height - 1;
                sum += (int)tmp[py * width + x] * GAUSS_WT[k + 3];
            }
            img_gray[y * width + x] = (unsigned char)(sum >> 8);
        }
    }

    free(tmp);
}
// Function chính gọi toàn bộ quy trình Stage 1
void v0_preprocess(unsigned char* img_in_rgb, unsigned char* img_out_gray, int width, int height) {
    // 1. Chuyển sang Grayscale
    v0_stage1_rgb_to_gray(img_in_rgb, img_out_gray, width, height);

    // 2. Làm mượt bằng Gaussian Blur
    v0_stage1_gaussian_blur(img_out_gray, width, height);
}

 //STAGE 2: KEYPOINT DETECTION 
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
// Hàm so sánh dùng cho qsort (Sắp xếp Keypoint theo response giảm dần)
static int compare_keypoints(const void* a, const void* b) {
    const Keypoint* kp1 = (const Keypoint*)a;
    const Keypoint* kp2 = (const Keypoint*)b;
    if (kp1->response < kp2->response) return 1;
    if (kp1->response > kp2->response) return -1;
    return 0;
}
// Thuật toán Harris Corner Detector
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

    // Mảng tạm thời để lưu TẤT CẢ các điểm thỏa mãn (không giới hạn bởi max_kpts)
    // Cấp phát kích thước tối đa là toàn bộ ảnh (để đảm bảo an toàn, dù thực tế ít hơn nhiều)
    Keypoint* temp_kpts = (Keypoint*)malloc(num_pixels * sizeof(Keypoint));
    int temp_count = 0;

    if (!temp_kpts || !Ixx || !Iyy || !Ixy || !Sxx || !Syy || !Sxy || !R) {
        // Xử lý lỗi cấp phát bộ nhớ (nên free các mảng đã cấp phát trước khi return)
        if(temp_kpts) free(temp_kpts);
        if(Ixx) free(Ixx); if(Iyy) free(Iyy); if(Ixy) free(Ixy);
        if(Sxx) free(Sxx); if(Syy) free(Syy); if(Sxy) free(Sxy);
        if(R) free(R);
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

    // 5. Thresholding và Triệt tiêu cực đại cục bộ 
    float threshold = 70000.0f; // Ngưỡng thực nghiệm
    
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

                // Nếu là cực đại cục bộ, lưu vào mảng
                if (is_local_max == 1) {
                    temp_kpts[temp_count].x = (float)col;
                    temp_kpts[temp_count].y = (float)row;
                    temp_kpts[temp_count].response = R[idx];
                    temp_count++;
                }
            }
        }
    }
    // 6. Sắp xếp và chọn Top-K
    // Sắp xếp giảm dần theo response
    if (temp_count > 0) {
        qsort(temp_kpts, temp_count, sizeof(Keypoint), compare_keypoints);
    }
    // Chỉ copy max_kpts điểm tốt nhất vào mảng kết quả out_kpts
    kpt_count = (temp_count < max_kpts) ? temp_count : max_kpts;
    for (int i = 0; i < kpt_count; i++) {
        out_kpts[i] = temp_kpts[i];
    }

    // 7. Giải phóng bộ nhớ tạm
    free(Ixx); free(Iyy); free(Ixy);
    free(Sxx); free(Syy); free(Sxy);
    free(R);

    return kpt_count; // Trả về số lượng thực tế tìm được
}

// STAGE 3: COMPUTE DESCRIPTORS
void v0_compute_descriptors(unsigned char* img_gray, int width, int height, Keypoint* kpts, int num_kpts, unsigned char* out_desc) {
    int keypoint_index;

    // 1. Kiểm tra dữ liệu đầu vào trước khi tính descriptor
    if (img_gray == NULL || kpts == NULL || out_desc == NULL ||
        width <= 0 || height <= 0 || num_kpts <= 0) {
        return;
    }

    // 2. Duyệt qua từng keypoint để tạo descriptor BRIEF
    for (keypoint_index = 0; keypoint_index < num_kpts; ++keypoint_index) {
        int comparison;
        int base_x = (int)lroundf(kpts[keypoint_index].x);
        int base_y = (int)lroundf(kpts[keypoint_index].y);
        unsigned char* descriptor = out_desc + keypoint_index * DESC_LENGTH;

        // 3. So sánh các cặp điểm ảnh được định nghĩa sẵn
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
            // Giới hạn tọa độ để các điểm so sánh luôn nằm trong ảnh
            first_x = clamp_int(base_x + ax, 0, width - 1);
            first_y = clamp_int(base_y + ay, 0, height - 1);
            second_x = clamp_int(base_x + bx, 0, width - 1);
            second_y = clamp_int(base_y + by, 0, height - 1);
            first_value = img_gray[first_y * width + first_x];
            second_value = img_gray[second_y * width + second_x];

            // 4. Mã hóa kết quả so sánh thành từng bit nhị phân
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

// STAGE 4: MATCH FEATURES
int v0_match_features(unsigned char* descA, int numA, unsigned char* descB, int numB, Match* out_matches, int max_matches) {
    int match_count = 0;
    int query_index;

    // 1. Kiểm tra dữ liệu đầu vào trước khi ghép cặp
    if (descA == NULL || descB == NULL || out_matches == NULL ||
        numA <= 0 || numB <= 0 || max_matches <= 0) {
        return 0;
    }

    // 2. Tìm descriptor tương ứng tốt nhất cho từng keypoint
    for (query_index = 0; query_index < numA && match_count < max_matches; ++query_index) {
        int train_index;
        int best_index = -1;
        int best_distance = DESC_LENGTH * 8 + 1;
        int second_best_distance = DESC_LENGTH * 8 + 1;
        const unsigned char* query_descriptor = descA + query_index * DESC_LENGTH;

        // 3. So sánh khoảng cách Hamming với toàn bộ descriptor ảnh B
        for (train_index = 0; train_index < numB; ++train_index) {
            int distance = hamming_distance(
                query_descriptor,
                descB + train_index * DESC_LENGTH
            );

            if (distance < best_distance) {
                second_best_distance = best_distance;
                best_distance = distance;
                best_index = train_index;
            } else if (distance < second_best_distance) {
                second_best_distance = distance;
            }
        }

        // 4. Dùng kiểm tra tỷ lệ để lọc các ghép cặp không đáng tin cậy
        if (best_index >= 0 && second_best_distance > 0 &&
            (float)best_distance < MATCH_RATIO_THRESHOLD * (float)second_best_distance) {
            out_matches[match_count].queryIdx = query_index;
            out_matches[match_count].trainIdx = best_index;
            out_matches[match_count].distance = (float)best_distance;
            ++match_count;
        }
    }

    return match_count;
}

// 5. ESTIMATE HOMOGRAPHY (RANSAC)
void v0_estimate_homography(Keypoint* kptsA, Keypoint* kptsB, Match* matches, int num_matches, float* out_H) {
    // 1. Mặc định khởi tạo ma trận đơn vị 3x3
    out_H[0] = 1.0f; out_H[1] = 0.0f; out_H[2] = 0.0f;
    out_H[3] = 0.0f; out_H[4] = 1.0f; out_H[5] = 0.0f;
    out_H[6] = 0.0f; out_H[7] = 0.0f; out_H[8] = 1.0f;

    if (num_matches < 4) return;

    const int MAX_ITERS = 1000;
    const double THRESH_SQ = 3.0 * 3.0; // Sai số khoảng cách 3.0 pixels
    uint32_t rng = 12345u;              // Seed xác định (deterministic)

    int best_inliers = 0;
    double best_H[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };

    // 2. Vòng lặp RANSAC 1000 lần
    for (int iter = 0; iter < MAX_ITERS; ++iter) {
        // 2.1 Bốc ngẫu nhiên 4 cặp điểm không trùng nhau từ matches
        int sample_idx[4];
        int picked = 0;
        while (picked < 4) {
            rng = rng * 1664525u + 1013904223u; // Bộ sinh số ngẫu nhiên LCG
            int cand = (int)(rng % (uint32_t)num_matches);
            bool dup = false;
            for (int k = 0; k < picked; ++k) {
                if (sample_idx[k] == cand) { dup = true; break; }
            }
            if (!dup) sample_idx[picked++] = cand;
        }

        // 2.2 Thiết lập hệ phương trình tuyến tính 8x8 cho DLT (Ah = b)
        // Ánh xạ từ ảnh B (trainIdx) sang ảnh A (queryIdx)
        double M[8][9];
        for (int k = 0; k < 4; ++k) {
            const Match* m = &matches[sample_idx[k]];
            double xs = (double)kptsB[m->trainIdx].x; // Điểm nguồn: Ảnh B
            double ys = (double)kptsB[m->trainIdx].y;
            double xd = (double)kptsA[m->queryIdx].x; // Điểm đích : Ảnh A
            double yd = (double)kptsA[m->queryIdx].y;

            // Hàng 2k
            M[2 * k][0] = xs;      M[2 * k][1] = ys;      M[2 * k][2] = 1.0;
            M[2 * k][3] = 0.0;     M[2 * k][4] = 0.0;     M[2 * k][5] = 0.0;
            M[2 * k][6] = -xd*xs;  M[2 * k][7] = -xd*ys;  M[2 * k][8] = xd;

            // Hàng 2k + 1
            M[2 * k + 1][0] = 0.0;     M[2 * k + 1][1] = 0.0;     M[2 * k + 1][2] = 0.0;
            M[2 * k + 1][3] = xs;      M[2 * k + 1][4] = ys;      M[2 * k + 1][5] = 1.0;
            M[2 * k + 1][6] = -yd*xs;  M[2 * k + 1][7] = -yd*ys;  M[2 * k + 1][8] = yd;
        }

        // 2.3 Khử Gauss 8x8 với Partial Pivoting để tìm h[0..7]
        bool singular = false;
        for (int i = 0; i < 8; ++i) {
            int max_row = i;
            double max_val = fabs(M[i][i]);
            for (int r = i + 1; r < 8; ++r) {
                double val = fabs(M[r][i]);
                if (val > max_val) { max_val = val; max_row = r; }
            }
            if (max_val < 1e-12) { singular = true; break; }

            // Đổi hàng
            if (max_row != i) {
                for (int c = i; c < 9; ++c) {
                    double tmp = M[i][c];
                    M[i][c] = M[max_row][c];
                    M[max_row][c] = tmp;
                }
            }

            // Chuẩn hóa hàng pivot
            double pivot = M[i][i];
            for (int c = i; c < 9; ++c) M[i][c] /= pivot;

            // Khử các hàng khác
            for (int r = 0; r < 8; ++r) {
                if (r == i) continue;
                double factor = M[r][i];
                for (int c = i; c < 9; ++c) M[r][c] -= factor * M[i][c];
            }
        }
        if (singular) continue; // Bỏ qua nếu bộ 4 điểm suy biến

        // 2.4 Tạo ma trận Homography ứng viên 3x3 (chuẩn hóa H[8] = 1.0)
        double cur_H[9];
        for (int i = 0; i < 8; ++i) cur_H[i] = M[i][8];
        cur_H[8] = 1.0;

        // 2.5 Đếm số lượng Inliers trên toàn bộ các cặp điểm matches
        int cur_inliers = 0;
        for (int j = 0; j < num_matches; ++j) {
            const Match* m = &matches[j];
            double xb = (double)kptsB[m->trainIdx].x;
            double yb = (double)kptsB[m->trainIdx].y;
            double xa = (double)kptsA[m->queryIdx].x;
            double ya = (double)kptsA[m->queryIdx].y;

            double w = cur_H[6] * xb + cur_H[7] * yb + cur_H[8];
            if (fabs(w) < 1e-7) continue;

            double u = (cur_H[0] * xb + cur_H[1] * yb + cur_H[2]) / w;
            double v = (cur_H[3] * xb + cur_H[4] * yb + cur_H[5]) / w;

            double dx = u - xa;
            double dy = v - ya;
            if (dx * dx + dy * dy <= THRESH_SQ) {
                cur_inliers++;
            }
        }

        // 2.6 Lưu lại ma trận tốt nhất
        if (cur_inliers > best_inliers) {
            best_inliers = cur_inliers;
            for (int i = 0; i < 9; ++i) best_H[i] = cur_H[i];
        }
    }

    // 3. Trả về ma trận Homography float tốt nhất cho Stage 6
    if (best_inliers >= 4) {
        for (int i = 0; i < 9; ++i) {
            out_H[i] = (float)best_H[i];
        }
    }
}

//STAGE 6: WARP AND BLEND
void helper_invert_3x3(float* H, float* H_inv) {
    // Tính định thức (Determinant)
    float det = H[0]*(H[4]*H[8] - H[5]*H[7]) 
              - H[1]*(H[3]*H[8] - H[5]*H[6]) 
              + H[2]*(H[3]*H[7] - H[4]*H[6]);
              
    // Nếu định thức quá nhỏ (ma trận suy biến), fallback về ma trận đơn vị
    if (fabs(det) < 1e-6f) {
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
    
    // 1. Tìm ma trận nghịch đảo H^-1
    float H_inv[9];
    helper_invert_3x3(H, H_inv);

    // 2. Quét qua toàn bộ điểm ảnh của bức ảnh Panorama đầu ra
    for (int y = 0; y < out_h; y++) {
        for (int x = 0; x < out_w; x++) {
            int out_idx = (y * out_w + x) * 3;

            // ẢNH A Reference Image
            unsigned char colorA[3] = {0, 0, 0};
            int in_A = 0; // Cờ đánh dấu điểm này có nằm trong ảnh A không
            
            // Giả định Ảnh A được đặt ở tọa độ gốc (0,0) của canvas
            if (x < wA && y < hA) {
                int a_idx = (y * wA + x) * 3;
                colorA[0] = imgA_rgb[a_idx];
                colorA[1] = imgA_rgb[a_idx + 1];
                colorA[2] = imgA_rgb[a_idx + 2];
                in_A = 1;
            }

            // ẢNH B Warped Image
            unsigned char colorB[3] = {0, 0, 0};
            int in_B = 0; // Cờ đánh dấu điểm này có nằm trong ảnh B không
            
            // Nhân ma trận H^-1 với vector cột [x, y, 1]^T
            float w_B = H_inv[6] * x + H_inv[7] * y + H_inv[8];
            
            if (fabs(w_B) > 1e-6f) { // Tránh chia cho 0
                // Homogeneous coordinates
                float x_B = (H_inv[0] * x + H_inv[1] * y + H_inv[2]) / w_B;
                float y_B = (H_inv[3] * x + H_inv[4] * y + H_inv[5]) / w_B;

                // Nếu tọa độ dò ngược rơi vào bên trong khung của Ảnh B
                if (x_B >= 0 && x_B < wB - 1 && y_B >= 0 && y_B < hB - 1) {
                    helper_bilinear_interpolate(imgB_rgb, wB, hB, x_B, y_B, colorB);
                    in_B = 1;
                }
            }

            // BLENDING 
            if (in_A && in_B) {
                // Vùng chồng lấp: Dùng thuật toán Average Blending
                img_out_panorama[out_idx]     = (colorA[0] + colorB[0]) / 2;
                img_out_panorama[out_idx + 1] = (colorA[1] + colorB[1]) / 2;
                img_out_panorama[out_idx + 2] = (colorA[2] + colorB[2]) / 2;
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