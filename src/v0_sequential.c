// Author: Nhóm 15
// Description: C implementation of 6 image stitching stages for V0 Midterm
// Note: All 2D and 3D arrays are flattened to 1D Row-major order arrays.

#include "versions.h"
#include <math.h>
#include <stdlib.h>

// STAGE 1: PREPROCESS 
void v0_preprocess(unsigned char* img_in_rgb, unsigned char* img_out_gray, int width, int height) {
    // 1.1 RGB to Grayscale
    for (int row = 0; row < height; row++) {
        for (int col = 0; col < width; col++) {
            // Tính index 1D
            int rgb_idx = (row * width + col) * 3;
            int gray_idx = row * width + col;
            
            // Công thức chuẩn Grayscale
            img_out_gray[gray_idx] = (unsigned char)(
                0.299f * img_in_rgb[rgb_idx] + 
                0.587f * img_in_rgb[rgb_idx + 1] + 
                0.114f * img_in_rgb[rgb_idx + 2]
            );
        }
    }

    // 1.2 TODO: Viết thêm đoạn xử lý Gaussian Blur 2D hoặc 1D.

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
    float threshold = 1000000.0f; // Ngưỡng thực nghiệm
    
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
                if (is_local_max == 1 && kpt_count < max_kpts) {
                    out_kpts[kpt_count].x = (float)col;
                    out_kpts[kpt_count].y = (float)row;
                    out_kpts[kpt_count].response = R[idx];
                    kpt_count++;
                }
            }
        }
    }

    // 6. Giải phóng bộ nhớ tạm
    free(Ixx); free(Iyy); free(Ixy);
    free(Sxx); free(Syy); free(Sxy);
    free(R);

    return kpt_count; // Trả về số lượng thực tế tìm được
}

// STAGE 3: COMPUTE DESCRIPTORS
void v0_compute_descriptors(unsigned char* img_gray, int width, int height, Keypoint* kpts, int num_kpts, unsigned char* out_desc) {
    // TODO
}

// STAGE 4: MATCH FEATURES
int v0_match_features(unsigned char* descA, int numA, unsigned char* descB, int numB, Match* out_matches, int max_matches) {
    int match_count = 0;

    // TODO: 
    
    return match_count;
}

// 5. ESTIMATE HOMOGRAPHY (RANSAC)
void v0_estimate_homography(Keypoint* kptsA, Keypoint* kptsB, Match* matches, int num_matches, float* out_H) {
    // TODO

    // Gán tạm H ma trận đơn vị để code compile không lỗi Logic trước khi làm:
    out_H[0] = 1.0f; out_H[1] = 0.0f; out_H[2] = 0.0f;
    out_H[3] = 0.0f; out_H[4] = 1.0f; out_H[5] = 0.0f;
    out_H[6] = 0.0f; out_H[7] = 0.0f; out_H[8] = 1.0f;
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