#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono> 
#include <iostream>

// Bao gồm các header của dự án
#include "versions.h"
#include "cuda_utils.cuh" 
#include "stb_image.h"
#include "stb_image_write.h"

// Forward declaration của v0_compute_canvas (nội bộ trong v0_sequential.c)
extern "C" void v0_compute_canvas(int wA, int hA, int wB, int hB, const float* H,
                                  int max_dim,
                                  int* out_w, int* out_h, float* off_x, float* off_y);

using namespace std;
using namespace std::chrono;

// Macro tiện ích in thời gian
#define PRINT_TIME(stage, duration) \
    printf("Stage %s: %.3f ms\n", stage, duration)

void printUsage(const char* progName) {
    printf("Usage: %s <left_image> <right_image> <output_image> --version <0|1|2|...> [--runs N]\n", progName);
}

int main(int argc, char** argv) {
    // 1. Phân tích đối số dòng lệnh (CLI parsing)
    if (argc < 6) {
        printUsage(argv[0]);
        return EXIT_FAILURE;
    }

    char* leftImgPath = argv[1];
    char* rightImgPath = argv[2];
    char* outImgPath = argv[3];
    int version = -1;
    int runs = 5; // Mặc định chạy 5 lần theo yêu cầu

    for (int i = 4; i < argc; i++) {
        if (strcmp(argv[i], "--version") == 0 && i + 1 < argc) {
            version = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) {
            runs = atoi(argv[++i]);
        }
    }

    if (version == -1) {
        printf("Error: Missing or invalid --version argument.\n");
        printUsage(argv[0]);
        return EXIT_FAILURE;
    }
    
    printf("Configuration:\n");
    printf("- Left Image : %s\n", leftImgPath);
    printf("- Right Image: %s\n", rightImgPath);
    printf("- Output     : %s\n", outImgPath);
    printf("- Version    : %d\n", version);
    printf("- Runs       : %d\n\n", runs);

    // 2. Đọc ảnh đầu vào bằng stb_image
    int wA, hA, cA;
    int wB, hB, cB;
    // Yêu cầu thư viện stb ép đọc ảnh về dạng 3 kênh (RGB) dù ảnh gốc có là gì
    unsigned char* imgA_rgb = stbi_load(leftImgPath, &wA, &hA, &cA, 3);
    unsigned char* imgB_rgb = stbi_load(rightImgPath, &wB, &hB, &cB, 3);

    if (!imgA_rgb || !imgB_rgb) {
        printf("Error: Could not load input images.\n");
        if(imgA_rgb) stbi_image_free(imgA_rgb);
        if(imgB_rgb) stbi_image_free(imgB_rgb);
        return EXIT_FAILURE;
    }
    
    printf("Image A loaded: %dx%d (3 channels)\n", wA, hA);
    printf("Image B loaded: %dx%d (3 channels)\n", wB, hB);

    // 3. Cấp phát bộ nhớ cho mảng 1D
    // - Ảnh xám A và B
    unsigned char* imgA_gray = (unsigned char*)malloc(wA * hA);
    unsigned char* imgB_gray = (unsigned char*)malloc(wB * hB);
    
    // - Keypoints 
    Keypoint* kptsA = (Keypoint*)malloc(MAX_KEYPOINTS * sizeof(Keypoint));
    Keypoint* kptsB = (Keypoint*)malloc(MAX_KEYPOINTS * sizeof(Keypoint));
    int num_kptsA = 0;
    int num_kptsB = 0;

    // - Descriptors (Mảng 1D trải phẳng)
    unsigned char* descA = (unsigned char*)malloc(MAX_KEYPOINTS * DESC_LENGTH);
    unsigned char* descB = (unsigned char*)malloc(MAX_KEYPOINTS * DESC_LENGTH);

    // - Matches
    Match* matches = (Match*)malloc(MAX_MATCHES * sizeof(Match));
    int num_matches = 0;

    // - Ma trận Homography (Mảng 1D 9 phần tử)
    float H[9] = {0};

    // - Ảnh Panorama đầu ra (sẽ được tự động tính toán kích thước vừa vặn ở Stage 5/6)
    int out_w = 0; 
    int out_h = 0;
    unsigned char* img_out_panorama = NULL;

    // 4. Vòng lặp đếm giờ và thực thi
    double total_time = 0.0;
    // Chạy warm-up 1 lần (i = -1) và không cộng thời gian, sau đó chạy `runs` lần
    for (int i = -1; i < runs; i++) {
        if (i == 0) printf("\nStarting %d measured runs...\n", runs);

        // ĐO TOÀN BỘ CHƯƠNG TRÌNH
        auto start_pipeline = high_resolution_clock::now();

        // Version 0: Sequential C/C++

        if (version == 0) {
            
            //1: Preprocess
            auto start_s1 = high_resolution_clock::now();
            v0_preprocess(imgA_rgb, imgA_gray, wA, hA);
            v0_preprocess(imgB_rgb, imgB_gray, wB, hB);
            auto end_s1 = high_resolution_clock::now();
            double time_s1 = duration_cast<duration<double, milli>>(end_s1 - start_s1).count();
            if (i >= 0) PRINT_TIME("1 (Preprocess)", time_s1);

            //2: Keypoints
            auto start_s2 = high_resolution_clock::now();
            num_kptsA = v0_detect_keypoints(imgA_gray, wA, hA, kptsA, MAX_KEYPOINTS);
            num_kptsB = v0_detect_keypoints(imgB_gray, wB, hB, kptsB, MAX_KEYPOINTS);
            auto end_s2 = high_resolution_clock::now();
            double time_s2 = duration_cast<duration<double, milli>>(end_s2 - start_s2).count();
            if (i >= 0) {
                 PRINT_TIME("2 (Keypoints)", time_s2);
                 printf("    -> Found %d kpts in A, %d kpts in B\n", num_kptsA, num_kptsB);
            }

            // 3: Descriptors
            auto start_s3 = high_resolution_clock::now();
            v0_compute_descriptors(imgA_gray, wA, hA, kptsA, num_kptsA, descA);
            v0_compute_descriptors(imgB_gray, wB, hB, kptsB, num_kptsB, descB);
            auto end_s3 = high_resolution_clock::now();
            double time_s3 = duration_cast<duration<double, milli>>(end_s3 - start_s3).count();
            if (i >= 0) PRINT_TIME("3 (Descriptors)", time_s3);

            // 4: Match Features 
            auto start_s4 = high_resolution_clock::now();
            num_matches = v0_match_features(descA, num_kptsA, descB, num_kptsB, matches, MAX_MATCHES);
            auto end_s4 = high_resolution_clock::now();
            double time_s4 = duration_cast<duration<double, milli>>(end_s4 - start_s4).count();
            if (i >= 0) {
                PRINT_TIME("4 (Matching)", time_s4);
                printf("    -> Found %d matches\n", num_matches);
            }

            // 5: RANSAC Homography 
            auto start_s5 = high_resolution_clock::now();
            v0_estimate_homography(kptsA, kptsB, matches, num_matches, H);
            auto end_s5 = high_resolution_clock::now();
            double time_s5 = duration_cast<duration<double, milli>>(end_s5 - start_s5).count();
            if (i >= 0) PRINT_TIME("5 (RANSAC)", time_s5);

            // Tính toán kích thước canvas chuẩn tự động dựa trên phép chiếu H
            int cur_w = 0, cur_h = 0;
            float off_x = 0.0f, off_y = 0.0f;
            v0_compute_canvas(wA, hA, wB, hB, H, 8000, &cur_w, &cur_h, &off_x, &off_y);
            if (cur_w != out_w || cur_h != out_h || !img_out_panorama) {
                out_w = cur_w;
                out_h = cur_h;
                if (img_out_panorama) free(img_out_panorama);
                img_out_panorama = (unsigned char*)malloc((size_t)out_w * out_h * 3);
            }

            // 6: Warp & Blend 
            auto start_s6 = high_resolution_clock::now();
            v0_warp_and_blend(imgA_rgb, wA, hA, imgB_rgb, wB, hB, H, img_out_panorama, out_w, out_h);
            auto end_s6 = high_resolution_clock::now();
            double time_s6 = duration_cast<duration<double, milli>>(end_s6 - start_s6).count();
            if (i >= 0) PRINT_TIME("6 (Warp/Blend)", time_s6);
            
        } 
        // Version 1: Basic CUDA (Final)
        else if (version == 1) {
            printf("CUDA version not implemented yet.\n");
            break;
        } else {
            printf("Unknown version.\n");
            break;
        }

        auto end_pipeline = high_resolution_clock::now();
        double time_pipeline = duration_cast<duration<double, milli>>(end_pipeline - start_pipeline).count();
        if (i >= 0) {
            printf("--> Total Pipeline Time (Run %d): %.3f ms\n", i+1, time_pipeline);
            total_time += time_pipeline;
        }
    }

    // 5. Tính trung bình và xuất ảnh Panorama hoàn chỉnh
    if (version == 0 && img_out_panorama) {
        printf("ESTIMATED_H: %.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f\n",
               H[0], H[1], H[2], H[3], H[4], H[5], H[6], H[7], H[8]);
        printf("\n--------------------------------\n");
        printf("AVERAGE END-TO-END TIME: %.3f ms\n", total_time / runs);
        printf("--------------------------------\n");

        stbi_write_jpg(outImgPath, out_w, out_h, 3, img_out_panorama, 95);
        printf("Saved panorama to %s (%dx%d px)\n", outImgPath, out_w, out_h);
    }

    // 6. Dọn dẹp RAM
    stbi_image_free(imgA_rgb);
    stbi_image_free(imgB_rgb);
    free(imgA_gray);
    free(imgB_gray);
    free(kptsA);
    free(kptsB);
    free(descA);
    free(descB);
    free(matches);
    if (img_out_panorama) free(img_out_panorama);

    return EXIT_SUCCESS;
}