# Hướng Dẫn Thiết Kế & Sử Dụng Bộ Metrics Đánh Giá (Ground Truth Evaluation)

Gói công cụ này giải quyết mục **3.5 V0 results and profiling (Correctness: the homography error on the synthetic pair, compared against the ground truth)** theo đúng yêu cầu đồ án môn học và hướng dẫn của thầy Trần Chấn Hiệp.

---

## 1. Cấu trúc thư mục `metrics/`

```text
metrics/
├── __init__.py               # Khởi tạo Python package
├── metrics_calculator.py     # Module tính toán các metric: MRE góc, Frobenius error, PSNR, SSIM
├── synthetic_generator.py   # Module sinh Synthetic Image Pairs với ma trận Ground Truth H_gt toán học
├── evaluate.py               # Công cụ CLI tự động chạy kiểm thử & xuất báo cáo CSV/JSON
└── README.md                 # Tài liệu hướng dẫn chi tiết
```

---

## 2. Cơ sở lý thuyết các Metric (Evaluation Metrics)

### 2.1. Mean Corner Reprojection Error (MRE) - Sai số hình học (Pixels)
Thay vì so sánh trực tiếp các con số trừu tượng trong ma trận $H$, ta lấy **4 điểm góc** của ảnh B:
$$P = \{(0, 0), (W-1, 0), (W-1, H-1), (0, H-1)\}$$
- Chiếu 4 góc qua ma trận Ground Truth $H_{GT} \rightarrow p_k^{GT}$.
- Chiếu 4 góc qua ma trận nhóm ước lượng $H_{pred} \rightarrow p_k^{pred}$.
- **Sai số MRE góc**:
  $$\text{MRE} = \frac{1}{4} \sum_{k=1}^{4} \left\| p_k^{pred} - p_k^{GT} \right\|_2$$
> **Ý nghĩa thực tế**: Nếu $\text{MRE} < 2 - 3\text{ px}$, nghĩa là sai số biến dạng mắt thường không nhận ra được, ảnh ghép chuẩn xác.

### 2.2. Normalized Homography Matrix Error (Frobenius Norm)
Do tính chất xạ ảnh $c \cdot H \equiv H$, ma trận được chuẩn hóa $H_{22} = 1.0$ trước khi tính chuẩn Frobenius:
$$\bar{H} = \frac{H}{H_{22}}, \quad \text{Error}_H = \left\| \bar{H}_{pred} - \bar{H}_{GT} \right\|_F = \sqrt{\sum_{i=0}^{2}\sum_{j=0}^{2} (\bar{H}_{ij}^{pred} - \bar{H}_{ij}^{GT})^2}$$

### 2.3. Chất lượng ảnh ghép trên vùng chồng lấn (PSNR & SSIM)
- **PSNR (Peak Signal-to-Noise Ratio)**: Đánh giá độ sai lệch pixel trên vùng overlap ($> 28\text{ dB}$ là rất tốt).
- **SSIM (Structural Similarity Index)**: Đánh giá độ tương đồng cấu trúc nét ảnh ($0.85 \to 1.0$).

---

## 3. Cách sử dụng

### 3.1. Chạy đánh giá tự động toàn bộ (Automated Synthetic Benchmark)
Từ thư mục `raw/panorama-image-stitching`, chạy:
```powershell
python metrics/evaluate.py --exe ./main.exe --src-photo ../../data/raw_photos/site_01/1.jpg --out-dir ./evaluation_output
```
Chương trình sẽ tự động:
1. Tạo các cặp ảnh nhân tạo (`easy`, `medium`, `hard`) với $H_{GT}$ biết trước.
2. Gọi `main.exe` để ghép ảnh và trích xuất ma trận $H_{pred}$.
3. Tính toán toàn bộ các metric và in bảng tổng hợp ra màn hình.
4. Xuất file `metrics_report.csv` và `metrics_report.json`.

### 3.2. So sánh trực tiếp 2 ma trận Homography bất kỳ
```powershell
python metrics/evaluate.py --compare-h path/to/H_pred.txt path/to/H_gt.txt --width 1280 --height 720
```

### 3.3. Sử dụng trực tiếp trong Jupyter Notebook (`.ipynb`)
```python
from metrics.synthetic_generator import generate_synthetic_pair
from metrics.metrics_calculator import corner_reprojection_error, homography_frobenius_error

# 1. Tạo synthetic pair có ground truth
meta = generate_synthetic_pair("path/to/photo.jpg", "test_synthetic", difficulty="medium")
H_gt = meta["H_ground_truth"]

# 2. Chạy pipeline lấy H_pred
# ... (gọi main.exe hoặc hàm v0_estimate_homography)

# 3. Đánh giá độ chính xác
frob = homography_frobenius_error(H_pred, H_gt)
res = corner_reprojection_error(H_pred, H_gt, width=1280, height=720)
print(f"MRE Corner Error: {res['mean_corner_error_px']:.3f} px")
print(f"Frobenius Norm  : {frob:.6f}")
```
