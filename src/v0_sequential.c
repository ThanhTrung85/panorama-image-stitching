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
int v0_detect_keypoints(unsigned char* img_gray, int width, int height, Keypoint* out_kpts, int max_kpts) {
    int kpt_count = 0;

    // TODO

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
void v0_warp_and_blend(unsigned char* imgA_rgb, int wA, int hA, 
                       unsigned char* imgB_rgb, int wB, int hB, 
                       float* H, unsigned char* img_out_panorama, int out_w, int out_h) {
    
    // TODO
}