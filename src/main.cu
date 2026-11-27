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
        const int max_dim = canvas_max_dim(c.wA, c.hA, c.wB, c.hB);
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
// GPU (V1 trở đi): các version có chung giao diện create / run / destroy (xem versions.h)
// ----------------------------------------------------------------------------
struct RunStats {
    double stage[NUM_STAGES] = { 0 };
    double h2d = 0, d2h = 0, kernel = 0;     // chỉ có ý nghĩa với bản GPU
    double total = 0;
};

#ifdef __CUDACC__
static bool gpu_version_supported(int version) { return version >= 1 && version <= 3; }

static void* gpu_create(int version, int wA, int hA, int wB, int hB) {
    switch (version) {
        case 1: return v1_create(wA, hA, wB, hB);
        case 2: return v2_create(wA, hA, wB, hB);
        case 3: return v3_create(wA, hA, wB, hB);
        default: return NULL;
    }
}

static int gpu_run(int version, void* g, const unsigned char* A, const unsigned char* B,
                   PipelineOutput* out, GpuTimes* t) {
    switch (version) {
        case 1: return v1_run(g, A, B, out, t);
        case 2: return v2_run(g, A, B, out, t);
        case 3: return v3_run(g, A, B, out, t);
        default: return 0;
    }
}

static void gpu_destroy(int version, void* g) {
    switch (version) {
        case 1: v1_destroy(g); break;
        case 2: v2_destroy(g); break;
        case 3: v3_destroy(g); break;
        default: break;
    }
}
#endif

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
#ifdef __CUDACC__
    const bool versionOk = (version == 0) || gpu_version_supported(version);
#else
    const bool versionOk = (version == 0);
#endif
    if (!versionOk) { printf("Version %d is not implemented yet.\n", version); return EXIT_FAILURE; }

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

    // 3. Chuẩn bị GPU (cấp phát ngoài vùng đo) rồi warm-up (i = -1, không tính) + `runs` lần đo
    const bool gpu = (version != 0);
    void* gctx = NULL;
#ifdef __CUDACC__
    PipelineOutput gout;
    memset(&gout, 0, sizeof(gout));
    if (gpu) {
        print_gpu_info();
        gctx = gpu_create(version, ctx.wA, ctx.hA, ctx.wB, ctx.hB);
    }
#endif

    RunStats sum;
    for (int i = -1; i < runs; ++i) {
        if (i == 0) printf("\nStarting %d measured runs...\n", runs);

        RunStats rs;
        if (!gpu) {
            rs.total = time_ms([&] { run_v0(ctx, rs.stage); });
        } else {
#ifdef __CUDACC__
            GpuTimes gt;
            if (!gpu_run(version, gctx, ctx.rgbA, ctx.rgbB, &gout, &gt)) { printf("Error: GPU pipeline failed.\n"); return EXIT_FAILURE; }
            for (int s = 0; s < NUM_STAGES; ++s) rs.stage[s] = gt.stage_ms[s];
            rs.h2d = gt.h2d_ms; rs.d2h = gt.d2h_ms; rs.kernel = gt.kernel_ms; rs.total = gt.total_ms;
            ctx.numA = gout.numA; ctx.numB = gout.numB; ctx.numMatches = gout.numMatches; ctx.inliers = gout.inliers;
            for (int k = 0; k < 9; ++k) ctx.H[k] = gout.H[k];
            ctx.outW = gout.outW; ctx.outH = gout.outH; ctx.canvasFallback = gout.canvasFallback != 0;
#endif
        }
        if (i < 0) continue;

        for (int s = 0; s < NUM_STAGES; ++s) {
            printf("Stage %s: %.3f ms\n", STAGE_NAMES[s], rs.stage[s]);
            sum.stage[s] += rs.stage[s];
            if (s == 1) printf("    -> Found %d kpts in A, %d kpts in B\n", ctx.numA, ctx.numB);
            if (s == 3) printf("    -> Found %d matches\n", ctx.numMatches);
            if (s == 4) printf("    -> RANSAC inliers: %d / %d matches\n", ctx.inliers, ctx.numMatches);
        }
        if (gpu) {
            printf("Host->Device transfer: %.3f ms\n", rs.h2d);
            printf("Device->Host transfer: %.3f ms\n", rs.d2h);
            printf("Total kernel time (6 stages): %.3f ms\n", rs.kernel);
            sum.h2d += rs.h2d; sum.d2h += rs.d2h; sum.kernel += rs.kernel;
        }
        printf("--> Total Pipeline Time (Run %d): %.3f ms\n", i + 1, rs.total);
        sum.total += rs.total;
    }
    const double total_sum = sum.total;

    // 4. Báo cáo
    if (ctx.inliers < MIN_INLIERS_WARN)
        printf("\nWARNING: only %d inliers - homography is probably unreliable.\n", ctx.inliers);
    if (ctx.canvasFallback)
        printf("WARNING: homography is unusable, B was placed next to A without warping.\n");

    printf("\nAverage per stage over %d runs:\n", runs);
    for (int s = 0; s < NUM_STAGES; ++s)
        printf("  Stage %-16s %9.3f ms  (%4.1f%%)\n", STAGE_NAMES[s], sum.stage[s] / runs,
               100.0 * sum.stage[s] / (total_sum > 0 ? total_sum : 1.0));
    if (gpu) {
        printf("  %-22s %9.3f ms\n", "Total kernel time", sum.kernel / runs);
        printf("  %-22s %9.3f ms\n", "Host->Device transfer", sum.h2d / runs);
        printf("  %-22s %9.3f ms\n", "Device->Host transfer", sum.d2h / runs);
    }

    printf("ESTIMATED_H: %.10f %.10f %.10f %.10f %.10f %.10f %.10f %.10f %.10f\n",
           ctx.H[0], ctx.H[1], ctx.H[2], ctx.H[3], ctx.H[4], ctx.H[5], ctx.H[6], ctx.H[7], ctx.H[8]);
    printf("INLIERS: %d\n", ctx.inliers);
    printf("\n--------------------------------\n");
    printf("AVERAGE END-TO-END TIME: %.3f ms\n", total_sum / runs);
    printf("--------------------------------\n");

    // 5. Lưu panorama (.png -> PNG, còn lại -> JPEG chất lượng 95)
    const unsigned char* panoOut = ctx.pano;
#ifdef __CUDACC__
    if (gpu) panoOut = gout.pano;
#endif
    if (panoOut) {
        if (ends_with_ci(outPath, ".png"))
            stbi_write_png(outPath, ctx.outW, ctx.outH, 3, panoOut, ctx.outW * 3);
        else
            stbi_write_jpg(outPath, ctx.outW, ctx.outH, 3, panoOut, 95);
        printf("Saved panorama to %s (%dx%d px)\n", outPath, ctx.outW, ctx.outH);
    }

#ifdef __CUDACC__
    if (gpu) gpu_destroy(version, gctx);
#endif
    v0_cleanup();
    context_free(ctx);
    return EXIT_SUCCESS;
}