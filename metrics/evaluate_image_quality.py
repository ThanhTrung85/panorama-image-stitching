"""
evaluate_image_quality.py
-------------------------
Comprehensive Image Quality Assessment for Panorama Image Stitching:
1. FULL-IMAGE METRICS (Toàn bộ bức ảnh panorama):
   - Tenengrad Gradient Energy (Độ sắc nét biên cạnh toàn ảnh)
   - Laplacian Variance (Độ tương phản vi mô / Chỉ số chống nhòe)
   - Shannon Information Entropy (Độ phong phú thông tin chi tiết)
   - Hasler-Süsstrunk Colorfulness (Độ sống động và tương phản màu sắc)
   - Content Coverage Ratio (% diện tích pixel có nội dung thực tế)

2. OVERLAP-SPECIFIC METRICS (Khu vực chồng lấn giữa 2 ảnh):
   - Overlap Area (Số pixel và % diện tích vùng giao thoa)
   - Overlap PSNR (dB) & SSIM (Chất lượng cấu trúc so với ảnh quy chiếu)
   - Ghosting / Double-Edge Discrepancy Index (Mức độ sai lệch biên cạnh / Hiện tượng bóng ma)
   - Normalized Cross-Correlation (NCC in Overlap - Độ ăn khớp quang học giữa 2 góc nhìn)
   - Overlap MAE (Độ lệch pixel trung bình tại vùng giao thoa)
"""

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
import numpy as np
from PIL import Image

CURRENT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = CURRENT_DIR.parents[2]


# ============================================================================
# 1. CORE FULL-IMAGE METRICS
# ============================================================================

def to_grayscale(img_rgb: np.ndarray) -> np.ndarray:
    """Converts (H, W, 3) RGB float array to (H, W) grayscale float array."""
    if img_rgb.ndim == 2:
        return img_rgb
    return 0.299 * img_rgb[:, :, 0] + 0.587 * img_rgb[:, :, 1] + 0.114 * img_rgb[:, :, 2]


def compute_gradient_sobel(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes Sobel Gx, Gy and gradient magnitude."""
    h, w = gray.shape
    # Sobel kernels
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)

    # Fast 2D convolution with padding
    pad = np.pad(gray, ((1, 1), (1, 1)), mode="edge")
    gx = (
        kx[0, 0] * pad[:-2, :-2] + kx[0, 2] * pad[:-2, 2:] +
        kx[1, 0] * pad[1:-1, :-2] + kx[1, 2] * pad[1:-1, 2:] +
        kx[2, 0] * pad[2:, :-2] + kx[2, 2] * pad[2:, 2:]
    )
    gy = (
        ky[0, 0] * pad[:-2, :-2] + ky[0, 1] * pad[:-2, 1:-1] + ky[0, 2] * pad[:-2, 2:] +
        ky[2, 0] * pad[2:, :-2] + ky[2, 1] * pad[2:, 1:-1] + ky[2, 2] * pad[2:, 2:]
    )
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return gx, gy, mag


def compute_tenengrad_sharpness(gray: np.ndarray, mask: np.ndarray | None = None) -> float:
    """
    Tenengrad Sharpness: Mean squared Sobel gradient magnitude.
    Higher value indicates sharper details across the image.
    """
    _, _, mag = compute_gradient_sobel(gray)
    mag_sq = mag ** 2
    if mask is not None and np.any(mask):
        return float(np.mean(mag_sq[mask]))
    return float(np.mean(mag_sq))


def compute_laplacian_variance(gray: np.ndarray, mask: np.ndarray | None = None) -> float:
    """
    Laplacian Variance: Standard blur detection metric.
    Computes variance of the discrete Laplacian operator.
    """
    pad = np.pad(gray, ((1, 1), (1, 1)), mode="edge")
    lap = (
        pad[:-2, 1:-1] + pad[2:, 1:-1] +
        pad[1:-1, :-2] + pad[1:-1, 2:] - 4.0 * gray
    )
    if mask is not None and np.any(mask):
        valid = lap[mask]
        return float(np.var(valid)) if len(valid) > 1 else 0.0
    return float(np.var(lap))


def compute_shannon_entropy(gray: np.ndarray, mask: np.ndarray | None = None) -> float:
    """
    Shannon Information Entropy: Measures rich texture/information content (0 to 8 bits).
    """
    if mask is not None and np.any(mask):
        pixels = np.round(np.clip(gray[mask], 0, 255)).astype(np.int32)
    else:
        pixels = np.round(np.clip(gray.ravel(), 0, 255)).astype(np.int32)

    if len(pixels) == 0:
        return 0.0

    counts = np.bincount(pixels, minlength=256)
    probs = counts[counts > 0] / len(pixels)
    return float(-np.sum(probs * np.log2(probs)))


def compute_colorfulness(img_rgb: np.ndarray, mask: np.ndarray | None = None) -> float:
    """
    Hasler & Süsstrunk Colorfulness Metric.
    Higher value indicates vibrant, high-dynamic-range color reproduction.
    """
    r = img_rgb[:, :, 0]
    g = img_rgb[:, :, 1]
    b = img_rgb[:, :, 2]

    rg = np.abs(r - g)
    yb = np.abs(0.5 * (r + g) - b)

    if mask is not None and np.any(mask):
        rg_val = rg[mask]
        yb_val = yb[mask]
    else:
        rg_val = rg.ravel()
        yb_val = yb.ravel()

    if len(rg_val) == 0:
        return 0.0

    std_rg, mean_rg = float(np.std(rg_val)), float(np.mean(rg_val))
    std_yb, mean_yb = float(np.std(yb_val)), float(np.mean(yb_val))

    std_root = math.sqrt(std_rg ** 2 + std_yb ** 2)
    mean_root = math.sqrt(mean_rg ** 2 + mean_yb ** 2)
    return float(std_root + 0.3 * mean_root)


# ============================================================================
# 2. OVERLAP-SPECIFIC METRICS
# ============================================================================

def extract_overlap_region(
    img_pano: np.ndarray,
    img_ref_a: np.ndarray,
    thresh_diff: float = 2.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extracts the overlapping region between Image A and Warped Image B on the Panorama.
    
    Inside the overlap region:
        I_pano = (I_A + I_warped_B) / 2
        => I_warped_B = 2 * I_pano - I_A
        => |I_pano - I_A| > 0
    Outside the overlap region (pure A):
        I_pano == I_A
    Outside both:
        I_pano is black margin.

    Returns:
        (overlap_mask, crop_pano_overlap, crop_a_overlap)
    """
    h_a, w_a = img_ref_a.shape[:2]
    h_p, w_p = img_pano.shape[:2]

    comp_h = min(h_a, h_p)
    comp_w = min(w_a, w_p)

    crop_pano = img_pano[:comp_h, :comp_w]
    crop_a = img_ref_a[:comp_h, :comp_w]

    # Difference between panorama and image A
    diff = np.mean(np.abs(crop_pano - crop_a), axis=2)
    # Content must not be background black
    content = np.mean(crop_pano, axis=2) > 5.0

    # Overlap occurs where both A and B contribute (diff > threshold)
    overlap_mask = (diff >= thresh_diff) & content

    return overlap_mask, crop_pano, crop_a


def compute_overlap_psnr(crop_pano: np.ndarray, crop_a: np.ndarray, overlap_mask: np.ndarray) -> float:
    """Computes PSNR specifically within the pixels of the overlap mask."""
    if not np.any(overlap_mask):
        return 0.0
    p_valid = crop_pano[overlap_mask]
    a_valid = crop_a[overlap_mask]
    mse = float(np.mean((p_valid - a_valid) ** 2))
    if mse < 1e-10:
        return 100.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def compute_overlap_ssim(crop_pano: np.ndarray, crop_a: np.ndarray, overlap_mask: np.ndarray) -> float:
    """Computes SSIM specifically within the overlap mask."""
    if not np.any(overlap_mask):
        return 0.0
    gray_p = to_grayscale(crop_pano)[overlap_mask]
    gray_a = to_grayscale(crop_a)[overlap_mask]

    mu_p, mu_a = float(np.mean(gray_p)), float(np.mean(gray_a))
    var_p, var_a = float(np.var(gray_p)), float(np.var(gray_a))
    cov_pa = float(np.cov(gray_p, gray_a)[0, 1]) if len(gray_p) > 1 else 0.0

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    num = (2.0 * mu_p * mu_a + c1) * (2.0 * cov_pa + c2)
    den = (mu_p ** 2 + mu_a ** 2 + c1) * (var_p + var_a + c2)
    return float(num / den) if den > 1e-12 else 0.0


def compute_overlap_ghosting_and_ncc(
    crop_pano: np.ndarray,
    crop_a: np.ndarray,
    overlap_mask: np.ndarray
) -> tuple[float, float, float]:
    """
    Computes:
    1. Ghosting / Edge Discrepancy Index:
       Reconstructs I_warped_B = 2 * I_pano - I_A.
       Measures mean absolute difference of Sobel gradient magnitudes between I_A and I_warped_B.
       A lower Ghosting Index indicates sharper, perfectly aligned seams without ghosting.
    2. Normalized Cross-Correlation (NCC):
       Measures structural alignment between I_A and I_warped_B (ranges from -1.0 to 1.0).
    3. Overlap MAE:
       Mean absolute pixel error between I_A and I_warped_B.
    """
    if not np.any(overlap_mask):
        return 0.0, 0.0, 0.0

    # Reconstruct Warped Image B in overlap zone
    reconstructed_b = np.clip(2.0 * crop_pano - crop_a, 0.0, 255.0)

    # MAE between A and Warped B
    overlap_mae = float(np.mean(np.abs(crop_a[overlap_mask] - reconstructed_b[overlap_mask])))

    # Grayscale
    gray_a = to_grayscale(crop_a)
    gray_b = to_grayscale(reconstructed_b)

    # Sobel Gradients
    _, _, mag_a = compute_gradient_sobel(gray_a)
    _, _, mag_b = compute_gradient_sobel(gray_b)

    # Ghosting Index: gradient difference on edges
    ghosting_idx = float(np.mean(np.abs(mag_a[overlap_mask] - mag_b[overlap_mask])))

    # NCC
    va = gray_a[overlap_mask]
    vb = gray_b[overlap_mask]
    ma = va - np.mean(va)
    mb = vb - np.mean(vb)
    denom = math.sqrt(float(np.sum(ma ** 2)) * float(np.sum(mb ** 2)))
    ncc = float(np.sum(ma * mb) / denom) if denom > 1e-9 else 0.0

    return ghosting_idx, ncc, overlap_mae


# ============================================================================
# 3. EVALUATION RUNNER
# ============================================================================

def evaluate_single_panorama(
    pano_path: Path,
    left_path: Path,
    right_path: Path | None = None
) -> dict:
    """Evaluates full-image and overlap-specific quality for one panorama."""
    img_p = np.array(Image.open(pano_path).convert("RGB"), dtype=np.float64)
    img_a = np.array(Image.open(left_path).convert("RGB"), dtype=np.float64)

    # Non-black mask for panorama content
    valid_content_mask = np.mean(img_p, axis=2) > 3.0
    total_pano_pixels = img_p.shape[0] * img_p.shape[1]
    content_pixels = int(np.sum(valid_content_mask))
    content_ratio_pct = (content_pixels / total_pano_pixels) * 100.0

    # 1. Full-image metrics
    gray_p = to_grayscale(img_p)
    tenengrad = compute_tenengrad_sharpness(gray_p, valid_content_mask)
    lap_var = compute_laplacian_variance(gray_p, valid_content_mask)
    entropy = compute_shannon_entropy(gray_p, valid_content_mask)
    colorfulness = compute_colorfulness(img_p, valid_content_mask)

    # 2. Overlap-specific metrics
    overlap_mask, crop_p, crop_a = extract_overlap_region(img_p, img_a)
    overlap_px = int(np.sum(overlap_mask))
    overlap_pct = (overlap_px / (crop_a.shape[0] * crop_a.shape[1])) * 100.0

    overlap_psnr = compute_overlap_psnr(crop_p, crop_a, overlap_mask)
    overlap_ssim = compute_overlap_ssim(crop_p, crop_a, overlap_mask)
    ghosting_idx, ncc_val, overlap_mae = compute_overlap_ghosting_and_ncc(crop_p, crop_a, overlap_mask)

    return {
        # Full Image
        "full_w": img_p.shape[1],
        "full_h": img_p.shape[0],
        "full_content_ratio_pct": round(content_ratio_pct, 1),
        "full_tenengrad_sharpness": round(tenengrad, 1),
        "full_laplacian_var": round(lap_var, 1),
        "full_entropy_bits": round(entropy, 3),
        "full_colorfulness": round(colorfulness, 2),
        # Overlap Specific
        "overlap_area_px": overlap_px,
        "overlap_pct_of_imgA": round(overlap_pct, 1),
        "overlap_psnr_db": round(overlap_psnr, 2),
        "overlap_ssim": round(overlap_ssim, 4),
        "overlap_ncc": round(ncc_val, 4),
        "overlap_ghosting_index": round(ghosting_idx, 2),
        "overlap_mae_px": round(overlap_mae, 2),
    }


def evaluate_dataset_quality(
    dataset_dir: Path,
    output_dir: Path
) -> list[dict]:
    """Scans and evaluates all stitched panoramas in output_dir against dataset_dir."""
    pairs = []
    for root, dirs, files in os.walk(dataset_dir):
        if "left.jpg" in files and "right.jpg" in files:
            rel = os.path.relpath(root, dataset_dir)
            pairs.append(rel)

    pairs.sort()
    results = []

    print("=" * 140)
    print("                    COMPREHENSIVE FULL-IMAGE & OVERLAP QUALITY BENCHMARK REPORT                    ")
    print("=" * 140)

    for idx, rel in enumerate(pairs, 1):
        left_path = dataset_dir / rel / "left.jpg"
        right_path = dataset_dir / rel / "right.jpg"
        pano_path = output_dir / rel / "panorama.jpg"

        if not pano_path.exists():
            continue

        parts = rel.replace("\\", "/").split("/")
        group = parts[0] if len(parts) > 0 else ""
        site = parts[1] if len(parts) > 1 else ""
        size = parts[2] if len(parts) > 2 else ""

        metrics = evaluate_single_panorama(pano_path, left_path, right_path)
        row = {
            "group": group,
            "site": site,
            "resolution_name": size,
            **metrics
        }
        results.append(row)

        print(
            f"[{idx:2d}/{len(pairs)}] {group[:4]}.|{site}|{size:<6} "
            f"| FULL: Sharp={row['full_tenengrad_sharpness']:<6.1f} LapVar={row['full_laplacian_var']:<6.1f} "
            f"Entr={row['full_entropy_bits']:<4.2f} Color={row['full_colorfulness']:<5.1f} "
            f"| OVERLAP: {row['overlap_pct_of_imgA']:4.1f}% | PSNR={row['overlap_psnr_db']:5.2f}dB "
            f"SSIM={row['overlap_ssim']:<6.4f} NCC={row['overlap_ncc']:<6.4f} Ghosting={row['overlap_ghosting_index']:<5.2f}"
        )

    return results


def print_ascii_summary_table(results: list[dict]):
    """Prints a beautiful summary table of all quality metrics."""
    print("\n" + "=" * 145)
    print(
        f"{'DATASET PAIR':<26} | {'FULL RES':<10} | {'SHARPNESS':<9} | {'ENTROPY':<7} | {'COLOR':<6} "
        f"| {'OVERLAP':<8} | {'PSNR(dB)':<8} | {'SSIM':<7} | {'NCC(CORR)':<9} | {'GHOSTING':<8}"
    )
    print("-" * 145)
    for r in results:
        pair_str = f"{r['group'][:4]}/{r['site']}/{r['resolution_name']}"
        res_str = f"{r['full_w']}x{r['full_h']}"
        print(
            f"{pair_str:<26} | {res_str:<10} | {r['full_tenengrad_sharpness']:<9.1f} | {r['full_entropy_bits']:<7.2f} | {r['full_colorfulness']:<6.1f} "
            f"| {r['overlap_pct_of_imgA']:<6.1f}% | {r['overlap_psnr_db']:<8.2f} | {r['overlap_ssim']:<7.4f} | {r['overlap_ncc']:<9.4f} | {r['overlap_ghosting_index']:<8.2f}"
        )
    print("=" * 145 + "\n")


# ============================================================================
# MAIN ENTRYPOINT
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Full-Image and Overlap Quality Metrics")
    parser.add_argument("--output", type=str, default=None, help="Path to stitched panoramas folder (e.g., ../../raw/output_1_6)")
    parser.add_argument("--dataset", type=str, default=None, help="Path to dataset root folder (e.g., ../../data/dataset)")
    parser.add_argument("--left", type=str, default=None, help="Path to single left image")
    parser.add_argument("--pano", type=str, default=None, help="Path to single panorama image")
    parser.add_argument("--right", type=str, default=None, help="Path to single right image (optional)")
    args = parser.parse_args()

    # Case 1: Evaluate a single panorama
    if args.pano and args.left:
        pano_file = Path(args.pano).resolve()
        left_file = Path(args.left).resolve()
        right_file = Path(args.right).resolve() if args.right else None
        res = evaluate_single_panorama(pano_file, left_file, right_file)
        print("\n" + json.dumps(res, indent=4))
        sys.exit(0)

    # Case 2: Evaluate whole dataset directory
    dataset_root = Path(args.dataset).resolve() if args.dataset else WORKSPACE_ROOT / "data" / "dataset"
    output_root = Path(args.output).resolve() if args.output else WORKSPACE_ROOT / "raw" / "output_1_6"

    print(f"Dataset root: {dataset_root}")
    print(f"Output root:  {output_root}\n")

    results = evaluate_dataset_quality(dataset_root, output_root)
    if results:
        print_ascii_summary_table(results)

        csv_out = output_root / "detailed_quality_report.csv"
        json_out = output_root / "detailed_quality_report.json"

        with open(csv_out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4)

        print(f"Quality metric reports successfully exported:")
        print(f" -> CSV:  {csv_out}")
        print(f" -> JSON: {json_out}\n")
