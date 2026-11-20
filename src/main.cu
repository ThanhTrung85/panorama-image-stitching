// Authors: Nhóm 15
// External sources adapted from: none (đọc/ghi ảnh dùng stb_image.h, stb_image_write.h - Sean Barrett, public domain)
//
// main.cu - chương trình chính: đọc 2 ảnh, chạy pipeline theo --version, đo thời gian từng stage, lưu panorama.
// Cách dùng: ./stitch <left_image> <right_image> <output_image> --version <0|1|2|...> [--runs N]
//
// Quy ước đo thời gian (theo đề): chạy warm-up 1 lần không tính, sau đó đo N lần và lấy trung bình;
// thời gian đọc/ghi ảnh KHÔNG được tính.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>

#include "versions.h"
#ifdef __CUDACC__
#include "cuda_utils.cuh"      // V1 trở đi: CUDA_CHECK, đo thời gian bằng cudaEvent
#endif
#include "stb_image.h"
#include "stb_image_write.h"

using namespace std::chrono;

// ----------------------------------------------------------------------------
// Đo thời gian CPU (V0): std::chrono::high_resolution_clock
// ----------------------------------------------------------------------------
template <typename F>
static double time_ms(F&& fn) {
    const auto t0 = high_resolution_clock::now();
    fn();
    const auto t1 = high_resolution_clock::now();
    return duration_cast<duration<double, std::milli>>(t1 - t0).count();
}

enum { NUM_STAGES = 6 };
static const char* STAGE_NAMES[NUM_STAGES] = {
    "1 (Preprocess)", "2 (Keypoints)", "3 (Descriptors)", "4 (Matching)", "5 (RANSAC)", "6 (Warp/Blend)"
};

// ----------------------------------------------------------------------------
// Toàn bộ dữ liệu của một lần chạy pipeline (host)
// ----------------------------------------------------------------------------
struct Context {
    // ảnh vào (RGB, 3 kênh) và ảnh xám
    unsigned char *rgbA = NULL, *rgbB = NULL;
    int wA = 0, hA = 0, wB = 0, hB = 0;
    unsigned char *grayA = NULL, *grayB = NULL;
    // keypoint + descriptor
    Keypoint *kptsA = NULL, *kptsB = NULL;
    int numA = 0, numB = 0;
    unsigned char *descA = NULL, *descB = NULL;
    // match + homography (B -> A)
    Match* matches = NULL;
    int numMatches = 0;
    float H[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    int inliers = 0;
    // panorama
    unsigned char* pano = NULL;
    int outW = 0, outH = 0;
    bool canvasFallback = false;
};

static bool context_alloc(Context& c) {
    c.grayA = (unsigned char*)malloc((size_t)c.wA * c.hA);
    c.grayB = (unsigned char*)malloc((size_t)c.wB * c.hB);
    c.kptsA = (Keypoint*)malloc(MAX_KEYPOINTS * sizeof(Keypoint));
    c.kptsB = (Keypoint*)malloc(MAX_KEYPOINTS * sizeof(Keypoint));
    c.descA = (unsigned char*)malloc((size_t)MAX_KEYPOINTS * DESC_LENGTH);
    c.descB = (unsigned char*)malloc((size_t)MAX_KEYPOINTS * DESC_LENGTH);
    c.matches = (Match*)malloc(MAX_MATCHES * sizeof(Match));
    return c.grayA && c.grayB && c.kptsA && c.kptsB && c.descA && c.descB && c.matches;
}

static void context_free(Context& c) {
    stbi_image_free(c.rgbA);
    stbi_image_free(c.rgbB);
    free(c.grayA); free(c.grayB);
    free(c.kptsA); free(c.kptsB);
    free(c.descA); free(c.descB);
    free(c.matches);
    free(c.pano);
}

// ----------------------------------------------------------------------------
// V0: pipeline tuần tự. ms[i] = thời gian stage i+1 (mili-giây)
// ----------------------------------------------------------------------------
static void run_v0(Context& c, double ms[NUM_STAGES]) {
    ms[0] = time_ms([&] {
        v0_preprocess(c.rgbA, c.grayA, c.wA, c.hA);
        v0_preprocess(c.rgbB, c.grayB, c.wB, c.hB);
    });
    ms[1] = time_ms([&] {
        c.numA = v0_detect_keypoints(c.grayA, c.wA, c.hA, c.kptsA, MAX_KEYPOINTS);
        c.numB = v0_detect_keypoints(c.grayB, c.wB, c.hB, c.kptsB, MAX_KEYPOINTS);
    });
    ms[2] = time_ms([&] {
        v0_compute_descriptors(c.grayA, c.wA, c.hA, c.kptsA, c.numA, c.descA);
        v0_compute_descriptors(c.grayB, c.wB, c.hB, c.kptsB, c.numB, c.descB);
    });
    ms[3] = time_ms([&] {
        c.numMatches = v0_match_features(c.descA, c.numA, c.descB, c.numB, c.matches, MAX_MATCHES);
    });
    ms[4] = time_ms([&] {
        c.inliers = v0_estimate_homography(c.kptsA, c.kptsB, c.matches, c.numMatches,
                                           ransac_threshold_for_width(c.wA), c.H);
    });
    ms[5] = time_ms([&] {
        int ox = 0, oy = 0, w = 0, h = 0;
        float M2A[9], M2B[9];
        // Canvas dựng ở khung giữa (H^1/2); nếu H không dùng được thì tự rơi về bố cục A | B cạnh nhau
        int longest = c.wA > c.hA ? c.wA : c.hA;
        if (c.wB > longest) longest = c.wB;
        if (c.hB > longest) longest = c.hB;
        const int max_dim = (int)(CANVAS_MAX_SCALE * (float)longest);
        c.canvasFallback = !v0_compute_canvas(c.wA, c.hA, c.wB, c.hB, c.H, max_dim, &w, &h, &ox, &oy, M2A, M2B);
        if (w != c.outW || h != c.outH || !c.pano) {      // chỉ cấp phát lại khi kích thước đổi (lần warm-up)
            free(c.pano);
            c.outW = w; c.outH = h;
            c.pano = (unsigned char*)malloc((size_t)w * h * 3);
        }
        v0_warp_and_blend(c.rgbA, c.wA, c.hA, c.rgbB, c.wB, c.hB, M2A, M2B, c.pano, c.outW, c.outH, ox, oy);
    });
}

// ----------------------------------------------------------------------------
// Tiện ích
// ----------------------------------------------------------------------------
static void print_usage(const char* prog) {
    printf("Usage: %s <left_image> <right_image> <output_image> --version <0|1|2|...> [--runs N]\n", prog);
}

static bool ends_with_ci(const char* s, const char* suffix) {
    const size_t ls = strlen(s), lx = strlen(suffix);
    if (ls < lx) return false;
    for (size_t i = 0; i < lx; ++i) {
        char a = s[ls - lx + i], b = suffix[i];
        if (a >= 'A' && a <= 'Z') a = (char)(a - 'A' + 'a');
        if (a != b) return false;
    }
    return true;
}

int main(int argc, char** argv) {
    // 1. Tham số dòng lệnh
    if (argc < 6) { print_usage(argv[0]); return EXIT_FAILURE; }
    const char* leftPath = argv[1];
    const char* rightPath = argv[2];
    const char* outPath = argv[3];
    int version = -1;
    int runs = 5;
    for (int i = 4; i < argc; ++i) {
        if (strcmp(argv[i], "--version") == 0 && i + 1 < argc) version = atoi(argv[++i]);
        else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) runs = atoi(argv[++i]);
    }
    if (version < 0) { printf("Error: Missing or invalid --version argument.\n"); print_usage(argv[0]); return EXIT_FAILURE; }
    if (runs < 1) runs = 1;
    if (version != 0) { printf("Version %d is not implemented yet.\n", version); return EXIT_FAILURE; }

    printf("Configuration:\n");
    printf("- Left Image : %s\n- Right Image: %s\n- Output     : %s\n- Version    : %d\n- Runs       : %d\n\n",
           leftPath, rightPath, outPath, version, runs);

    // 2. Đọc ảnh (ép về 3 kênh RGB)
    Context ctx;
    int ca, cb;
    ctx.rgbA = stbi_load(leftPath, &ctx.wA, &ctx.hA, &ca, 3);
    ctx.rgbB = stbi_load(rightPath, &ctx.wB, &ctx.hB, &cb, 3);
    if (!ctx.rgbA || !ctx.rgbB) {
        printf("Error: Could not load input images.\n");
        context_free(ctx);
        return EXIT_FAILURE;
    }
    printf("Image A loaded: %dx%d (3 channels)\n", ctx.wA, ctx.hA);
    printf("Image B loaded: %dx%d (3 channels)\n", ctx.wB, ctx.hB);
    if (!context_alloc(ctx)) { printf("Error: out of memory.\n"); context_free(ctx); return EXIT_FAILURE; }

    // 3. Warm-up (i = -1, không tính) rồi `runs` lần đo
    double stage_sum[NUM_STAGES] = { 0 };
    double total_sum = 0.0;
    for (int i = -1; i < runs; ++i) {
        if (i == 0) printf("\nStarting %d measured runs...\n", runs);

        double ms[NUM_STAGES] = { 0 };
        const double total = time_ms([&] { run_v0(ctx, ms); });
        if (i < 0) continue;

        for (int s = 0; s < NUM_STAGES; ++s) {
            printf("Stage %s: %.3f ms\n", STAGE_NAMES[s], ms[s]);
            stage_sum[s] += ms[s];
            if (s == 1) printf("    -> Found %d kpts in A, %d kpts in B\n", ctx.numA, ctx.numB);
            if (s == 3) printf("    -> Found %d matches\n", ctx.numMatches);
            if (s == 4) printf("    -> RANSAC inliers: %d / %d matches\n", ctx.inliers, ctx.numMatches);
        }
        printf("--> Total Pipeline Time (Run %d): %.3f ms\n", i + 1, total);
        total_sum += total;
    }

    // 4. Báo cáo
    if (ctx.inliers < MIN_INLIERS_WARN)
        printf("\nWARNING: only %d inliers - homography is probably unreliable.\n", ctx.inliers);
    if (ctx.canvasFallback)
        printf("WARNING: homography is unusable, B was placed next to A without warping.\n");

    printf("\nAverage per stage over %d runs:\n", runs);
    for (int s = 0; s < NUM_STAGES; ++s)
        printf("  Stage %-16s %9.3f ms  (%4.1f%%)\n", STAGE_NAMES[s], stage_sum[s] / runs,
               100.0 * stage_sum[s] / (total_sum > 0 ? total_sum : 1.0));

    printf("ESTIMATED_H: %.10f %.10f %.10f %.10f %.10f %.10f %.10f %.10f %.10f\n",
           ctx.H[0], ctx.H[1], ctx.H[2], ctx.H[3], ctx.H[4], ctx.H[5], ctx.H[6], ctx.H[7], ctx.H[8]);
    printf("INLIERS: %d\n", ctx.inliers);
    printf("\n--------------------------------\n");
    printf("AVERAGE END-TO-END TIME: %.3f ms\n", total_sum / runs);
    printf("--------------------------------\n");

    // 5. Lưu panorama (.png -> PNG, còn lại -> JPEG chất lượng 95)
    if (ctx.pano) {
        if (ends_with_ci(outPath, ".png"))
            stbi_write_png(outPath, ctx.outW, ctx.outH, 3, ctx.pano, ctx.outW * 3);
        else
            stbi_write_jpg(outPath, ctx.outW, ctx.outH, 3, ctx.pano, 95);
        printf("Saved panorama to %s (%dx%d px)\n", outPath, ctx.outW, ctx.outH);
    }

    v0_cleanup();
    context_free(ctx);
    return EXIT_SUCCESS;
}
