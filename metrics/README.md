# Metrics Evaluation Suite

Bộ công cụ đánh giá chất lượng và tính đúng đắn cho đồ án Panorama Image Stitching (CSC14120).

## 1. Công cụ chính

### 1.1 `evaluate_metrics.py` - Đánh giá chất lượng ảnh (PSNR & SSIM)
Tính toán 2 chỉ số chất lượng ảnh giữa vùng ảnh tham chiếu gốc (`left.jpg`) và ảnh panorama kết quả:
- **PSNR (dB)**: Peak Signal-to-Noise Ratio (Càng cao càng tốt).
- **SSIM**: Structural Similarity Index theo cửa sổ Gaussian 11x11, sigma 1.5 (Càng cao càng tốt, tiệm cận 1.0).

**Cách chạy:**
```bash
python metrics/evaluate_metrics.py <output_dir>
# Ví dụ:
python metrics/evaluate_metrics.py ../../output_new_s6 --dataset ../../data/dataset --out ket_qua.csv
```

### 1.2 `compare_metrics.py` - So sánh đối đầu giữa 2 phiên bản
So sánh kết quả giữa 2 file CSV từ `evaluate_metrics.py` (ví dụ: so sánh bản V0 vs V1, hoặc Feathering vs Multi-band Blending):
```bash
python metrics/compare_metrics.py run1.csv run2.csv
```

### 1.3 `synthetic_generator.py` - Kiểm chứng tính đúng đắn (Homography Error)
Tạo cặp ảnh tổng hợp kèm ma trận ground truth $H_{gt}$ theo yêu cầu Mục 3.5 (Correctness) của đề bài để đo sai số homography.

**Cách chạy:**
```bash
python metrics/synthetic_generator.py --src ../../data/dataset/standard/site_01/large/left.jpg --out synthetic_output --difficulty medium
```
