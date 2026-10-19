// Author: Nhóm 15
// Description: C implementation of 6 image stitching stages for V0 Midterm
// Note: All 2D and 3D arrays are flattened to 1D Row-major order arrays.

#include "versions.h"
#include <math.h>
#include <stdlib.h>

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
            first_x = clamp_int(base_x + ax, 0, width - 1);
            first_y = clamp_int(base_y + ay, 0, height - 1);
            second_x = clamp_int(base_x + bx, 0, width - 1);
            second_y = clamp_int(base_y + by, 0, height - 1);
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

// STAGE 4: MATCH FEATURES
int v0_match_features(unsigned char* descA, int numA, unsigned char* descB, int numB, Match* out_matches, int max_matches) {
    int match_count = 0;
    int query_index;

    if (descA == NULL || descB == NULL || out_matches == NULL ||
        numA <= 0 || numB <= 0 || max_matches <= 0) {
        return 0;
    }

    for (query_index = 0; query_index < numA && match_count < max_matches; ++query_index) {
        int train_index;
        int best_index = -1;
        int best_distance = DESC_LENGTH * 8 + 1;
        int second_best_distance = DESC_LENGTH * 8 + 1;
        const unsigned char* query_descriptor = descA + query_index * DESC_LENGTH;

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