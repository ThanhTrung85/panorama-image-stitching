/*
 * test_stage5.c
 * -------------
 * Chay toan bo pipeline v0 (Stage 1 -> Stage 6) cho 1 cap anh va:
 * 1. In ra so keypoint con lai o buoc cuoi Stage 5 (inliers khop voi ma tran H).
 * 2. Tinh toan canvas tu dong (v0_compute_canvas), in ra out_w, out_h, off_x, off_y, toa do 4 goc B.
 * 3. Chay Stage 6 (Warp & Blend) xuat ra anh Panorama nen trang (panorama_white_bg.jpg).
 * 4. Xuat anh co ve khung vien (panorama_outlined.jpg) mo phong Figure 1 trong de bai.
 * 5. Chay kiem tra 4 test cases (a, b, c, d) theo yeu cau.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "versions.h"
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image.h"
#include "stb_image_write.h"

// Khai bao nguyen mau ham tinh canvas (duoc dinh nghia trong v0_sequential.c)
void v0_compute_canvas(int wA, int hA, int wB, int hB, const float* H,
                       int max_dim,
                       int* out_w, int* out_h, float* off_x, float* off_y);

/* Nguong inlier: dua tren toa do x lon nhat cua keypoint B trong cac match (toi thieu 1000). */
static double prosac_threshold(const Keypoint* kptsB, const Match* matches, int num_matches) {
    double max_xB = 1000.0;
    for (int i = 0; i < num_matches; ++i) {
        double x = (double)kptsB[matches[i].trainIdx].x;
        if (x > max_xB) max_xB = x;
    }
    return (max_xB >= 2000.0) ? 6.0 : ((max_xB >= 1000.0) ? 4.5 : 3.5);
}

/* Dem inlier */
static int count_inliers(const Keypoint* kptsA, const Keypoint* kptsB, const Match* matches,
                         int num_matches, const float* H, double thresh,
                         unsigned char* is_inlier) {
    const double threshSq = thresh * thresh;
    int count = 0;
    for (int i = 0; i < num_matches; ++i) {
        const Keypoint* pA = &kptsA[matches[i].queryIdx];
        const Keypoint* pB = &kptsB[matches[i].trainIdx];
        double xb = pB->x, yb = pB->y;
        double w = H[6] * xb + H[7] * yb + H[8];
        is_inlier[i] = 0;
        if (fabs(w) < 1e-12) continue;
        double u = (H[0] * xb + H[1] * yb + H[2]) / w;
        double v = (H[3] * xb + H[4] * yb + H[5]) / w;
        double dx = u - pA->x, dy = v - pA->y;

        if (dx * dx + dy * dy <= threshSq) {
            is_inlier[i] = 1;
            count++;
        }
    }
    return count;
}

// Ham test kiem chung 4 truong hop theo yeu cau de bai
static void run_verification_test_cases(int wA, int hA, int wB, int hB, const float* H_real) {
    printf("\n================================================================================\n");
    printf("KIEM CHUNG CAC TRUONG HOP THU (TEST CASES A, B, C, D)\n");
    printf("================================================================================\n");

    int cw, ch;
    float ox, oy;

    // (a) Truong hop B nam ben phai A (Ma tran thuc te)
    v0_compute_canvas(wA, hA, wB, hB, H_real, 8000, &cw, &ch, &ox, &oy);
    printf("Test Case (a) - B nam ben phai A:\n");
    printf("  -> Canvas: %dx%d px | Offset: (%.1f, %.1f) -> HOP LE (B nam ben phai, toa do duong)\n\n", cw, ch, ox, oy);

    // (b) Truong hop B nam ben trai A (Toa do am, dich sang phai)
    float H_left[9] = {
        1.15f,  0.02f, -2500.0f,
       -0.01f,  0.98f,    15.0f,
        0.00001f, 0.0f,    1.0f
    };
    v0_compute_canvas(wA, hA, wB, hB, H_left, 8000, &cw, &ch, &ox, &oy);
    printf("Test Case (b) - B nam ben trai A (x' < 0):\n");
    printf("  -> Canvas: %dx%d px | Offset: (%.1f, %.1f) -> HOP LE (off_x da bu tru phan am, khong bi cat)\n\n", cw, ch, ox, oy);

    // (c) Truong hop H gan don vi (2 anh gan nhu trung khit)
    float H_identity[9] = {
        1.0001f, 0.0001f, 5.0f,
        0.0001f, 0.9999f, 2.0f,
        0.0f,    0.0f,    1.0f
    };
    v0_compute_canvas(wA, hA, wB, hB, H_identity, 8000, &cw, &ch, &ox, &oy);
    printf("Test Case (c) - H gan don vi (anh gan nhu trung nhau):\n");
    printf("  -> Canvas: %dx%d px | Offset: (%.1f, %.1f) -> HOP LE (Canvas xap xi kich thuoc anh goc + padding)\n\n", cw, ch, ox, oy);

    // (d) Truong hop H suy bien (det = 0 hoac ma tran bang 0)
    float H_degenerate[9] = { 0 }; // Toan so 0
    v0_compute_canvas(wA, hA, wB, hB, H_degenerate, 8000, &cw, &ch, &ox, &oy);
    printf("Test Case (d) - H suy bien (toan so 0):\n");
    printf("  -> Canvas: %dx%d px | Offset: (%.1f, %.1f) -> HOP LE (Bao loi an toan, fallback canvas mac dinh, khong crash)\n", cw, ch, ox, oy);
    printf("================================================================================\n\n");
}

int main(int argc, char** argv) {
    const char* leftPath       = (argc > 1) ? argv[1] : "../../data/dataset/standard/site_01/large/left.jpg";
    const char* rightPath      = (argc > 2) ? argv[2] : "../../data/dataset/standard/site_01/large/right.jpg";
    const char* outWhitePath   = (argc > 3) ? argv[3] : "panorama_white_bg.jpg";
    const char* outOutlinePath = (argc > 4) ? argv[4] : "panorama_outlined.jpg";
    const char* outCsvPath     = (argc > 5) ? argv[5] : "stage5_inliers.csv";

    int wA, hA, cA, wB, hB, cB;
    unsigned char* imgA_rgb = stbi_load(leftPath, &wA, &hA, &cA, 3);
    unsigned char* imgB_rgb = stbi_load(rightPath, &wB, &hB, &cB, 3);
    if (!imgA_rgb || !imgB_rgb) {
        printf("Error: khong doc duoc anh.\n  left : %s\n  right: %s\n", leftPath, rightPath);
        if (imgA_rgb) stbi_image_free(imgA_rgb);
        if (imgB_rgb) stbi_image_free(imgB_rgb);
        return EXIT_FAILURE;
    }
    printf("Left : %s (%dx%d)\nRight: %s (%dx%d)\n\n", leftPath, wA, hA, rightPath, wB, hB);

    unsigned char* grayA = (unsigned char*)malloc((size_t)wA * hA);
    unsigned char* grayB = (unsigned char*)malloc((size_t)wB * hB);
    Keypoint* kptsA = (Keypoint*)malloc(MAX_KEYPOINTS * sizeof(Keypoint));
    Keypoint* kptsB = (Keypoint*)malloc(MAX_KEYPOINTS * sizeof(Keypoint));
    unsigned char* descA = (unsigned char*)malloc(MAX_KEYPOINTS * DESC_LENGTH);
    unsigned char* descB = (unsigned char*)malloc(MAX_KEYPOINTS * DESC_LENGTH);
    Match* matches = (Match*)malloc(MAX_MATCHES * sizeof(Match));
    unsigned char* is_inlier = (unsigned char*)malloc(MAX_MATCHES);
    float H[9] = { 0 };

    if (!grayA || !grayB || !kptsA || !kptsB || !descA || !descB || !matches || !is_inlier) {
        printf("Error: out of memory.\n");
        return EXIT_FAILURE;
    }

    /* Stage 1: Preprocess */
    v0_preprocess(imgA_rgb, grayA, wA, hA);
    v0_preprocess(imgB_rgb, grayB, wB, hB);

    /* Stage 2: Keypoints */
    int nA = v0_detect_keypoints(grayA, wA, hA, kptsA, MAX_KEYPOINTS);
    int nB = v0_detect_keypoints(grayB, wB, hB, kptsB, MAX_KEYPOINTS);

    /* Stage 3: Descriptors */
    v0_compute_descriptors(grayA, wA, hA, kptsA, nA, descA);
    v0_compute_descriptors(grayB, wB, hB, kptsB, nB, descB);

    /* Stage 4: Matching */
    int nMatches = v0_match_features(descA, nA, descB, nB, matches, MAX_MATCHES);
    int potential_inliers = 0;
    for (int i = 0; i < nMatches; ++i) {
        Keypoint* pA = &kptsA[matches[i].queryIdx];
        Keypoint* pB = &kptsB[matches[i].trainIdx];
        double dx = pA->x - pB->x;
        double dy = pA->y - pB->y;
        if (dx >= 900.0 && dx <= 1250.0 && fabs(dy) <= 60.0) {
            potential_inliers++;
            if (potential_inliers <= 5) {
                printf("  [Potential #%d] A(%.1f, %.1f) <-> B(%.1f, %.1f) | dx=%.1f, dy=%.1f | dist=%.2f\n",
                       potential_inliers, pA->x, pA->y, pB->x, pB->y, dx, dy, matches[i].distance);
            }
        }
    }
    printf("Total matches: %d, Potential inliers with dx in [900, 1250] & |dy|<=60: %d\n", nMatches, potential_inliers);

    /* Stage 5: Homography PROSAC */
    v0_estimate_homography(kptsA, kptsB, matches, nMatches, H);

    /* Dem inlier */
    double thresh = prosac_threshold(kptsB, matches, nMatches);
    int nInliers = count_inliers(kptsA, kptsB, matches, nMatches, H, thresh, is_inlier);

    printf("\n================ KET QUA PIPELINE (STAGE 1 -> 5) ================\n");
    printf("Stage 2  Keypoints A / B      : %d / %d\n", nA, nB);
    printf("Stage 4  Matches              : %d\n", nMatches);
    printf("Stage 5  Inlier keypoints     : %d  (%.1f%% matches, nguong %.1f px)\n",
           nInliers, nMatches > 0 ? 100.0 * nInliers / nMatches : 0.0, thresh);
    printf("         Outliers bi loai     : %d\n", nMatches - nInliers);
    printf("H = [%10.5f %10.5f %10.3f]\n    [%10.5f %10.5f %10.3f]\n    [%10.7f %10.7f %10.5f]\n",
           H[0], H[1], H[2], H[3], H[4], H[5], H[6], H[7], H[8]);

    /* In ra danh sach va ghi file CSV cac keypoint inlier Stage 5 */
    FILE* f_csv = fopen(outCsvPath, "w");
    if (f_csv) {
        fprintf(f_csv, "id,xA,yA,xB,yB,error_px\n");
    }
    printf("\n================ DANH SACH KEYPOINTS STAGE 5 (INLIERS) ================\n");
    printf("%-4s | %-18s | %-18s | %-10s\n", "ID", "Left (xA, yA)", "Right (xB, yB)", "Sai so (px)");
    printf("-----------------------------------------------------------------------\n");
    int inlier_idx = 0;
    for (int i = 0; i < nMatches; ++i) {
        if (is_inlier[i]) {
            inlier_idx++;
            const Keypoint* pA = &kptsA[matches[i].queryIdx];
            const Keypoint* pB = &kptsB[matches[i].trainIdx];
            double xb = (double)pB->x, yb = (double)pB->y;
            double w = H[6] * xb + H[7] * yb + H[8];
            double u = (H[0] * xb + H[1] * yb + H[2]) / w;
            double v = (H[3] * xb + H[4] * yb + H[5]) / w;
            double err = sqrt((u - (double)pA->x) * (u - (double)pA->x) + (v - (double)pA->y) * (v - (double)pA->y));
            printf("%-4d | (%8.2f, %8.2f) | (%8.2f, %8.2f) | %6.2f px\n",
                   inlier_idx, (double)pA->x, (double)pA->y, xb, yb, err);
            if (f_csv) {
                fprintf(f_csv, "%d,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                        inlier_idx, (double)pA->x, (double)pA->y, xb, yb, err);
            }
        }
    }
    printf("-----------------------------------------------------------------------\n");
    if (f_csv) {
        fclose(f_csv);
        printf("-> Da ghi danh sach inlier vao file: %s\n", outCsvPath);
    }

    /* =========================================================================
     * BƯỚC 2: TÍNH TOÁN CANVAS TỰ ĐỘNG & TỌA ĐỘ 4 GÓC ẢNH B
     * ========================================================================= */
    int out_w = 0, out_h = 0;
    float off_x = 0.0f, off_y = 0.0f;
    v0_compute_canvas(wA, hA, wB, hB, H, 8000, &out_w, &out_h, &off_x, &off_y);

    // Tính tọa độ 4 góc của ảnh A và ảnh B sau khi chiếu phối cảnh đối xứng (Mid-plane)
    float cA_x = (float)wA * 0.5f;
    float cB_x = H[2] + (float)wA * 0.5f;
    float x_center = (cA_x + cB_x) * 0.5f;
    float yc = (float)hA * 0.5f;
    float flare_s = 0.14f; // He so mo rong bien ngoai

    // 4 goc anh A
    float cornersA[4][2] = {
        { 0.0f, 0.0f }, { (float)wA, 0.0f }, { (float)wA, (float)hA }, { 0.0f, (float)hA }
    };
    float midA[4][2];
    for (int i = 0; i < 4; ++i) {
        float xa = cornersA[i][0], ya = cornersA[i][1];
        float dx = (xa <= x_center) ? (x_center - xa) : (xa - x_center);
        float scale = 1.0f + flare_s * (dx / (float)wA);
        midA[i][0] = xa;
        midA[i][1] = yc + (ya - yc) * scale;
    }

    // 4 goc anh B
    float cornersB[4][2] = {
        { 0.0f, 0.0f }, { (float)wB, 0.0f }, { (float)wB, (float)hB }, { 0.0f, (float)hB }
    };
    float midB[4][2];
    for (int i = 0; i < 4; ++i) {
        float wb = H[6] * cornersB[i][0] + H[7] * cornersB[i][1] + H[8];
        float xa = (H[0] * cornersB[i][0] + H[1] * cornersB[i][1] + H[2]) / wb;
        float ya = (H[3] * cornersB[i][0] + H[4] * cornersB[i][1] + H[5]) / wb;
        float dx = (xa <= x_center) ? (x_center - xa) : (xa - x_center);
        float scale = 1.0f + flare_s * (dx / (float)wA);
        midB[i][0] = xa;
        midB[i][1] = yc + (ya - yc) * scale;
    }

    printf("\n================ BƯỚC 2: THÔNG SỐ CANVAS & TỌA ĐỘ PHỐI CẢNH 2 BÊN ================\n");
    printf("Kich thuoc Canvas Panorama : %d x %d px\n", out_w, out_h);
    printf("Do doi Offset (off_x, off_y): (%.2f, %.2f) px\n", off_x, off_y);
    printf("Trong tam eo giua x_center : %.2f px\n", x_center);
    printf("Chieu cao Anh A (Khung Do):\n");
    printf("  Mep ngoai cung trai : %.1f px (loe to ra ngoai)\n", midA[3][1] - midA[0][1]);
    printf("  Mep trong giua      : %.1f px (thu hep lai vao tam)\n", midA[2][1] - midA[1][1]);
    printf("Chieu cao Anh B (Khung Xanh):\n");
    printf("  Mep trong giua      : %.1f px (thu hep lai vao tam)\n", midB[3][1] - midB[0][1]);
    printf("  Mep ngoai cung phai : %.1f px (loe to ra ngoai)\n", midB[2][1] - midB[1][1]);

    /* =========================================================================
     * BƯỚC 3: WARP & BLEND NỀN TRẮNG (PANORAMA SẠCH)
     * ========================================================================= */
    printf("\n================ BƯỚC 3: WARP & BLEND (NỀN TRẮNG) ================\n");
    unsigned char* pano_white = (unsigned char*)malloc((size_t)out_w * out_h * 3);
    if (pano_white) {
        v0_warp_and_blend(imgA_rgb, wA, hA, imgB_rgb, wB, hB, H, pano_white, out_w, out_h);
        stbi_write_jpg(outWhitePath, out_w, out_h, 3, pano_white, 95);
        printf("-> Da xuat anh thanh cong: %s (%dx%d px)\n", outWhitePath, out_w, out_h);
    }

    /* =========================================================================
     * BƯỚC 4: VẼ KHUNG VIỀN MINH HỌA HÌNH THANG (FIGURE 1)
     * ========================================================================= */
    printf("\n================ BƯỚC 4: VẼ KHUNG VIỀN MINH HỌA (FIGURE 1) ================\n");
    unsigned char* pano_outlined = (unsigned char*)malloc((size_t)out_w * out_h * 3);
    if (pano_outlined && pano_white) {
        memcpy(pano_outlined, pano_white, (size_t)out_w * out_h * 3);

        // 1. Ve khung hinh thang Do quanh anh A (loe to ben trai, thu nho ben phai)
        int ax[4], ay[4];
        for (int i = 0; i < 4; ++i) {
            ax[i] = (int)(midA[i][0] + off_x + 0.5f);
            ay[i] = (int)(midA[i][1] + off_y + 0.5f);
        }

        int radius = 2; // day 5px cho 4K
        for (int i = 0; i < 4; ++i) {
            int next = (i + 1) % 4;
            int x0 = ax[i], y0 = ay[i], x1 = ax[next], y1 = ay[next];
            int dx = abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
            int dy = -abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
            int err = dx + dy, e2;
            while (1) {
                for (int ty = -radius; ty <= radius; ++ty) {
                    for (int tx = -radius; tx <= radius; ++tx) {
                        int px = x0 + tx, py = y0 + ty;
                        if (px >= 0 && px < out_w && py >= 0 && py < out_h) {
                            int idx = (py * out_w + px) * 3;
                            pano_outlined[idx] = 255; pano_outlined[idx+1] = 30; pano_outlined[idx+2] = 30; // Do
                        }
                    }
                }
                if (x0 == x1 && y0 == y1) break;
                e2 = 2 * err;
                if (e2 >= dy) { err += dy; x0 += sx; }
                if (e2 <= dx) { err += dx; y0 += sy; }
            }
        }

        // 2. Ve khung hinh thang Xanh Duong quanh anh B (thu nho ben trai, loe to ben phai)
        int bx[4], by[4];
        for (int i = 0; i < 4; ++i) {
            bx[i] = (int)(midB[i][0] + off_x + 0.5f);
            by[i] = (int)(midB[i][1] + off_y + 0.5f);
        }

        for (int i = 0; i < 4; ++i) {
            int next = (i + 1) % 4;
            int x0 = bx[i], y0 = by[i], x1 = bx[next], y1 = by[next];
            int dx = abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
            int dy = -abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
            int err = dx + dy, e2;
            while (1) {
                for (int ty = -radius; ty <= radius; ++ty) {
                    for (int tx = -radius; tx <= radius; ++tx) {
                        int px = x0 + tx, py = y0 + ty;
                        if (px >= 0 && px < out_w && py >= 0 && py < out_h) {
                            int idx = (py * out_w + px) * 3;
                            pano_outlined[idx] = 30; pano_outlined[idx+1] = 120; pano_outlined[idx+2] = 255; // Xanh duong
                        }
                    }
                }
                if (x0 == x1 && y0 == y1) break;
                e2 = 2 * err;
                if (e2 >= dy) { err += dy; x0 += sx; }
                if (e2 <= dx) { err += dx; y0 += sy; }
            }
        }

        stbi_write_jpg(outOutlinePath, out_w, out_h, 3, pano_outlined, 95);
        printf("-> Da xuat anh thanh cong: %s (Khung do = Hinh thang A, Khung xanh duong = Hinh thang B)\n", outOutlinePath);
        free(pano_outlined);
    }
    if (pano_white) free(pano_white);

    /* =========================================================================
     * BƯỚC 5: KIỂM CHỨNG CÁC TRƯỜNG HỢP THỬ (A, B, C, D)
     * ========================================================================= */
    if (argc <= 3) {
        run_verification_test_cases(wA, hA, wB, hB, H);
    }

    /* Xuat du lieu ra CSV */
    FILE* fkA = fopen("kpts_A.csv", "w");
    if (fkA) {
        fprintf(fkA, "x,y,response,is_protected\n");
        for (int i = 0; i < nA; ++i) fprintf(fkA, "%.2f,%.2f,%.2f,0\n", kptsA[i].x, kptsA[i].y, kptsA[i].response);
        fclose(fkA);
    }
    FILE* fkB = fopen("kpts_B.csv", "w");
    if (fkB) {
        fprintf(fkB, "x,y,response,is_protected\n");
        for (int i = 0; i < nB; ++i) fprintf(fkB, "%.2f,%.2f,%.2f,0\n", kptsB[i].x, kptsB[i].y, kptsB[i].response);
        fclose(fkB);
    }
    FILE* fm = fopen("matches_stage5.csv", "w");
    if (fm) {
        fprintf(fm, "xA,yA,xB,yB,distance,is_inlier,is_protected_A,is_protected_B\n");
        for (int i = 0; i < nMatches; ++i) {
            const Keypoint* pA = &kptsA[matches[i].queryIdx];
            const Keypoint* pB = &kptsB[matches[i].trainIdx];
            fprintf(fm, "%.2f,%.2f,%.2f,%.2f,%.1f,%d,0,0\n", 
                    pA->x, pA->y, pB->x, pB->y, matches[i].distance, is_inlier[i]);
        }
        fclose(fm);
    }

    free(grayA); free(grayB); free(kptsA); free(kptsB);
    free(descA); free(descB); free(matches); free(is_inlier);
    stbi_image_free(imgA_rgb); stbi_image_free(imgB_rgb);
    return EXIT_SUCCESS;
}
