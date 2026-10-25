"""
evaluate_dataset.py
Computes comprehensive metrics for the entire project dataset (data/dataset -> raw/output):
- Per-stage execution times (Stage 1 to 6, Total)
- Feature statistics: Keypoints A, Keypoints B, Matches
- Homography matrix extracted (H00 to H22)
- Canvas Auto-crop efficiency (pixels & % black border eliminated)
- Overlap quality metrics: PSNR (dB), SSIM, MAE against input reference
"""

import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from metrics_calculator import compute_psnr, compute_ssim


def parse_pipeline_output(stdout_text: str) -> dict:
    """Parses timing, keypoints, matches, and Homography from main.exe stdout."""
    res = {
        "kptsA": 0,
        "kptsB": 0,
        "matches": 0,
        "time_s1": 0.0,
        "time_s2": 0.0,
        "time_s3": 0.0,
        "time_s4": 0.0,
        "time_s5": 0.0,
        "time_s6": 0.0,
        "total_time": 0.0,
        "H": None,
        "cropped_w": 0,
    }

    # Timings
    for stage, key in [
        (r"Stage 1 \(Preprocess\):\s*([\d\.]+)\s*ms", "time_s1"),
        (r"Stage 2 \(Keypoints\):\s*([\d\.]+)\s*ms", "time_s2"),
        (r"Stage 3 \(Descriptors\):\s*([\d\.]+)\s*ms", "time_s3"),
        (r"Stage 4 \(Matching\):\s*([\d\.]+)\s*ms", "time_s4"),
        (r"Stage 5 \(RANSAC\):\s*([\d\.]+)\s*ms", "time_s5"),
        (r"Stage 6 \(Warp/Blend\):\s*([\d\.]+)\s*ms", "time_s6"),
        (r"AVERAGE END-TO-END TIME:\s*([\d\.]+)\s*ms", "total_time"),
    ]:
        m = re.search(stage, stdout_text)
        if m:
            res[key] = float(m.group(1))

    # Keypoints
    m_kpts = re.search(r"Found (\d+) kpts in A, (\d+) kpts in B", stdout_text)
    if m_kpts:
        res["kptsA"] = int(m_kpts.group(1))
        res["kptsB"] = int(m_kpts.group(2))

    # Matches
    m_matches = re.search(r"Found (\d+) matches", stdout_text)
    if m_matches:
        res["matches"] = int(m_matches.group(1))

    # Cropped width
    m_crop = re.search(r"Cropped width:\s*(\d+)\s*px", stdout_text)
    if m_crop:
        res["cropped_w"] = int(m_crop.group(1))

    # Homography
    m_h = re.search(r"ESTIMATED_H:\s*([0-9eE\.\-\+\s]+)", stdout_text)
    if m_h:
        nums = [float(x) for x in m_h.group(1).split()[:9]]
        if len(nums) == 9:
            res["H"] = nums

    return res


def evaluate_dataset(
    dataset_dir: Path,
    output_dir: Path,
    exe_path: Path,
) -> list[dict]:
    pairs = []
    for root, dirs, files in os.walk(dataset_dir):
        if "left.jpg" in files and "right.jpg" in files:
            rel = os.path.relpath(root, dataset_dir)
            pairs.append(rel)

    pairs.sort()
    print("=" * 125)
    print(f"             BENCHMARK & METRIC EVALUATION ON DATASET ({len(pairs)} PAIRS)             ")
    print("=" * 125)

    results = []
    t_start = time.time()

    for idx, rel in enumerate(pairs, 1):
        left_path = dataset_dir / rel / "left.jpg"
        right_path = dataset_dir / rel / "right.jpg"
        dest_dir = output_dir / rel
        dest_dir.mkdir(parents=True, exist_ok=True)
        pano_path = dest_dir / "panorama.jpg"

        # Image dimensions
        img_a = Image.open(left_path).convert("RGB")
        wA, hA = img_a.size
        img_b = Image.open(right_path).convert("RGB")
        wB, hB = img_b.size

        # Run pipeline
        cmd = [str(exe_path), str(left_path), str(right_path), str(pano_path), "--version", "0", "--runs", "1"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        stdout = proc.stdout + "\n" + proc.stderr

        parsed = parse_pipeline_output(stdout)

        # Compute Overlap Quality against reference Image A
        psnr_val, ssim_val, mae_val = 0.0, 0.0, 0.0
        if pano_path.exists():
            try:
                pano_img = Image.open(pano_path).convert("RGB")
                arr_a = np.array(img_a, dtype=np.float64)
                arr_pano = np.array(pano_img, dtype=np.float64)

                # Reference Image A resides in top-left (0..wA, 0..hA)
                comp_h = min(arr_a.shape[0], arr_pano.shape[0])
                comp_w = min(arr_a.shape[1], arr_pano.shape[1])

                crop_pano = arr_pano[:comp_h, :comp_w]
                crop_a = arr_a[:comp_h, :comp_w]

                psnr_val = compute_psnr(crop_pano, crop_a)
                ssim_val = compute_ssim(crop_pano, crop_a)
                mae_val = float(np.mean(np.abs(crop_pano - crop_a)))
            except Exception:
                pass

        # Canvas cropping metrics
        initial_canvas_w = wA + wB
        final_w = parsed["cropped_w"] if parsed["cropped_w"] > 0 else initial_canvas_w
        border_removed_px = initial_canvas_w - final_w
        crop_reduction_pct = (border_removed_px / initial_canvas_w) * 100.0 if initial_canvas_w > 0 else 0.0

        # Parse difficulty, site, size
        parts = rel.replace("\\", "/").split("/")
        diff_name = parts[0] if len(parts) > 0 else ""
        site_name = parts[1] if len(parts) > 1 else ""
        size_name = parts[2] if len(parts) > 2 else ""

        row = {
            "group": diff_name,
            "site": site_name,
            "resolution_name": size_name,
            "width": wA,
            "height": hA,
            "kpts_A": parsed["kptsA"],
            "kpts_B": parsed["kptsB"],
            "matches": parsed["matches"],
            "time_s1_preprocess_ms": round(parsed["time_s1"], 2),
            "time_s2_keypoints_ms": round(parsed["time_s2"], 2),
            "time_s3_descriptors_ms": round(parsed["time_s3"], 2),
            "time_s4_matching_ms": round(parsed["time_s4"], 2),
            "time_s5_homography_ms": round(parsed["time_s5"], 2),
            "time_s6_warp_blend_ms": round(parsed["time_s6"], 2),
            "total_pipeline_time_ms": round(parsed["total_time"], 2),
            "psnr_overlap_db": round(psnr_val, 2),
            "ssim_overlap": round(ssim_val, 4),
            "mae_overlap_px": round(mae_val, 2),
            "initial_canvas_w": initial_canvas_w,
            "final_cropped_w": final_w,
            "border_removed_px": border_removed_px,
            "crop_efficiency_pct": round(crop_reduction_pct, 1),
        }
        results.append(row)

        print(
            f"[{idx:2d}/{len(pairs)}] {diff_name[:4]}. | {site_name} | {size_name:<6} "
            f"| Time: {row['total_pipeline_time_ms']:7.2f} ms "
            f"| Kpts: {row['kpts_A']:4d}/{row['kpts_B']:4d} | Matches: {row['matches']:3d} "
            f"| PSNR: {row['psnr_overlap_db']:5.2f} dB | SSIM: {row['ssim_overlap']:6.4f} "
            f"| Cropped: {final_w}px (-{row['crop_efficiency_pct']}%)"
        )

    print(f"\nCompleted in {time.time()-t_start:.2f}s")
    return results


def print_ascii_table(results: list[dict]):
    print("\n" + "=" * 135)
    print(
        f"{'DATASET PAIR':<28} {'SIZE':<10} {'TIME(ms)':<10} {'KPTS(A/B)':<12} {'MATCH':<8} "
        f"{'PSNR(dB)':<10} {'SSIM':<8} {'CANVAS (W)':<14} {'CROP SAVED':<12}"
    )
    print("-" * 135)
    for r in results:
        pair_str = f"{r['group']}/{r['site']}/{r['resolution_name']}"
        kpts_str = f"{r['kpts_A']}/{r['kpts_B']}"
        canvas_str = f"{r['initial_canvas_w']}->{r['final_cropped_w']}"
        crop_saved = f"-{r['border_removed_px']}px ({r['crop_efficiency_pct']}%)"
        print(
            f"{pair_str:<28} {r['width']}x{r['height']:<5} {r['total_pipeline_time_ms']:<10.2f} "
            f"{kpts_str:<12} {r['matches']:<8} {r['psnr_overlap_db']:<10.2f} {r['ssim_overlap']:<8.4f} "
            f"{canvas_str:<14} {crop_saved:<12}"
        )
    print("=" * 135 + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate panorama stitching on dataset")
    parser.add_argument("--out", type=str, default=None, help="Output directory path")
    args = parser.parse_args()

    workspace_root = CURRENT_DIR.parents[2]
    dataset_dir = workspace_root / "data" / "dataset"
    if args.out:
        output_dir = Path(args.out).resolve()
    else:
        output_dir = workspace_root / "raw" / "output"
    exe_file = CURRENT_DIR.parent / "main.exe"

    res = evaluate_dataset(dataset_dir, output_dir, exe_file)

    if res:
        print_ascii_table(res)

        csv_path = output_dir / "dataset_metrics_report.csv"
        json_path = output_dir / "dataset_metrics_report.json"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(res[0].keys()))
            writer.writeheader()
            writer.writerows(res)

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=4)

        print(f"Detailed metric reports exported to:")
        print(f" - {csv_path}")
        print(f" - {json_path}")
