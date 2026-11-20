// Authors: Nhóm 15
// External sources adapted from: none
//
// common.h - kiểu dữ liệu và THAM SỐ DÙNG CHUNG cho mọi version (V0, V1, V2, ...).
// Quy tắc đồ án: "same methods and parameters in every version" => mọi hằng số của
// thuật toán nằm ở đây; các file .cu chỉ #include và dùng lại, không tự định nghĩa lại.
#ifndef COMMON_H
#define COMMON_H

// ----------------------------------------------------------------------------
// Kiểu dữ liệu
// ----------------------------------------------------------------------------
typedef struct {
    float x, y;        // toạ độ pixel (nguyên, lưu dạng float)
    float response;    // điểm Harris
} Keypoint;

typedef struct {
    int   queryIdx;    // chỉ số keypoint ở ảnh A (ảnh trái, ảnh tham chiếu)
    int   trainIdx;    // chỉ số keypoint ở ảnh B (ảnh phải, được warp)
    float distance;    // khoảng cách Hamming
} Match;

// ----------------------------------------------------------------------------
// Giới hạn kích thước
// ----------------------------------------------------------------------------
#define MAX_KEYPOINTS   3024      // tối đa mỗi ảnh (= 144 ô lưới x 21 điểm)
#define MAX_MATCHES     MAX_KEYPOINTS
#define DESC_LENGTH     32        // byte/descriptor (BRIEF 256 bit), phải chia hết cho 8

// ----------------------------------------------------------------------------
// Stage 1: tiền xử lý. Gaussian 7 tap nguyên, tổng trọng số = 256 (sigma ~ 1.4)
// ----------------------------------------------------------------------------
#define GAUSS_RADIUS    3
#define GAUSS_WEIGHTS   { 7, 27, 57, 74, 57, 27, 7 }

// ----------------------------------------------------------------------------
// Stage 2: Harris + NMS + chọn keypoint theo lưới
// ----------------------------------------------------------------------------
#define HARRIS_K              0.04f
#define HARRIS_REL_THRESH     0.005f   // ngưỡng = HARRIS_REL_THRESH * R_max (độc lập độ phân giải)
#define NMS_RADIUS            2        // cửa sổ NMS (2r+1)^2 ; 1 = 3x3, 2 = 5x5
#define GRID_COLS             16       // lưới chọn keypoint: mỗi ô giữ top-N điểm mạnh nhất
#define GRID_ROWS             9
// Không lấy keypoint sát biên: patch BRIEF phải nằm trọn trong ảnh
#define BRIEF_PATCH_RADIUS    15       // patch 31x31
#define KEYPOINT_BORDER       (BRIEF_PATCH_RADIUS + 1)

// ----------------------------------------------------------------------------
// Stage 3: BRIEF ngẫu nhiên (cặp điểm lấy mẫu Gaussian, seed cố định)
// ----------------------------------------------------------------------------
#define BRIEF_COMPARISONS     (DESC_LENGTH * 8)
#define BRIEF_SEED            0x14159265u

// ----------------------------------------------------------------------------
// Stage 4: ghép cặp
// ----------------------------------------------------------------------------
#define MATCH_RATIO_THRESHOLD 0.80f    // Lowe: best < ratio * second_best
#define MATCH_MAX_DISTANCE    96       // loại match có khoảng cách Hamming tuyệt đối quá lớn
// Cross-check luôn bật: match (i -> j) chỉ giữ nếu j cũng chọn i là tốt nhất

// ----------------------------------------------------------------------------
// Stage 5: RANSAC + DLT 4 điểm + tinh chỉnh least-squares
// ----------------------------------------------------------------------------
#define RANSAC_ITERS          2000
#define RANSAC_SEED           12345u
#define RANSAC_THRESH_PX      3.0f     // ngưỡng inlier (px) tại độ phân giải <= 1920 px ngang
#define RANSAC_MIN_TRIPLE_AREA2 0.02f  // loại mẫu có 3 điểm gần thẳng hàng (toạ độ đã chuẩn hoá)
#define REFINE_PASSES         3        // số vòng "chọn inlier -> LS"
#define REFINE_SHRINK         0.75f    // mỗi vòng siết ngưỡng inlier lại 25%
#define MIN_INLIERS_WARN      15       // cảnh báo nếu ít inlier hơn mức này

// ----------------------------------------------------------------------------
// Stage 6: warp + blend
// ----------------------------------------------------------------------------
#define CANVAS_MAX_SCALE      4.0f       // cạnh canvas tối đa = 4 x cạnh lớn nhất của ảnh vào (tự scale theo độ phân giải)
#define CANVAS_MAX_PIXELS     100000000  // tối đa 100 Mpixel (~300 MB RGB) để tránh H phi lý làm tràn bộ nhớ
#define CANVAS_MIN_W          0.15f    // góc ảnh có w <= ngưỡng này (kéo giãn > ~6.7 lần) => H không dùng được
#define GAIN_SAMPLE_STRIDE    4        // bù sáng: chỉ lấy mẫu 1/16 pixel vùng chồng lấn
#define GAIN_MIN              0.70f
#define GAIN_MAX              1.40f
#define GAIN_MIN_SAMPLES      500

#endif // COMMON_H
