"""
benchmark_new_dataset.py
Automated evaluation on the newly generated dataset (new_data / new_output).

Since new_data was generated from the raw photos (pic_01 .. pic_04) using a known 40% overlap horizontal crop:
- Ground Truth translation Tx is mathematically known:
    large:  Tx = 1512 px, Ty = 0
    medium: Tx = 540 px,  Ty = 0
    small:  Tx = 360 px,  Ty = 0
- Ground Truth Homography H_gt:
    [[1.0, 0.0, Tx],
     [0.0, 1.0, 0.0],
     [0.0, 0.0, 1.0]]

Metrics computed for each pair:
1. MRE Corner (px) vs H_gt
2. MRE Dense Grid (px) vs H_gt
3. Homography Frobenius Error vs H_gt
4. Overlap PSNR (dB) and SSIM vs Original Reference Photo
5. Pure Runtime (ms)
"""

import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
from PIL import Image

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from metrics_calculator import (
    corner_reprojection_error,
    grid_reprojection_error,
    homography_frobenius_error,
    compute_psnr,
    compute_ssim,
    normalize_homography,
)


def get_ground_truth_h(resolution: str) -> np.ndarray:
    """Returns exact mathematical H_gt based on crop parameters."""
    if resolution == "large":
        tx = 1512.0
    elif resolution == "medium":
        tx = 540.0
    elif resolution == "small":
        tx = 360.0
    else:
        tx = 0.0

    return np.array([
        [1.0, 0.0, tx],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)


def parse_estimated_homography(stdout_text: str) -> np.ndarray | None:
    match = re.search(r"ESTIMATED_H:\s*([0-9eE\.\-\+\s]+)", stdout_text)
    if match:
        numbers = [float(x) for x in match.group(1).split()[:9]]
        if len(numbers) == 9:
            return np.array(numbers, dtype=np.float64).reshape((3, 3))

    block_match = re.findall(r"\[\s*([\-\d\.eE]+)\s+([\-\d\.eE]+)\s+([\-\d\.eE]+)\s*\]", stdout_text)
    if len(block_match) >= 3:
        nums = []
        for row in block_match[:3]:
            nums.extend([float(x) for x in row])
        return np.array(nums, dtype=np.float64).reshape((3, 3))
    return None


def run_benchmark_on_new_data(
    exe_path: Path,
    data_dir: Path,
    output_dir: Path,
    raw_dir: Path,
) -> list[dict]:
    pics = ["pic_01", "pic_02", "pic_03", "pic_04"]
    resolutions = ["small", "medium", "large"]
    results = []

    print("=" * 115)
    print("           BENCHMARK & METRIC EVALUATION ON NEW DATASET (GROUND TRUTH COMPARISON)           ")
    print("=" * 115)

    for p in pics:
        for r in resolutions:
            pair_name = f"{p}_{r}"
            left_img = data_dir / p / r / "left.jpg"
            right_img = data_dir / p / r / "right.jpg"
            out_pano = output_dir / p / r / "panorama.jpg"

            if not left_img.exists() or not right_img.exists():
                print(f"[!] Skipping {pair_name}: inputs not found.")
                continue

            # Load image dimensions
            img_left_pil = Image.open(left_img)
            w_sub, h_sub = img_left_pil.size

            H_gt = get_ground_truth_h(r)

            # Run main.exe
            cmd = [str(exe_path), str(left_img), str(right_img), str(out_pano), "--version", "0", "--runs", "1"]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            stdout = proc.stdout + "\n" + proc.stderr

            time_ms = 0.0
            time_match = re.search(r"AVERAGE END-TO-END TIME:\s*([\d\.]+)\s*ms", stdout)
            if time_match:
                time_ms = float(time_match.group(1))

            H_pred = parse_estimated_homography(stdout)

            if H_pred is None:
                print(f"[X] {pair_name}: Failed to extract Homography.")
                continue

            # Compute metrics
            corner_res = corner_reprojection_error(H_pred, H_gt, width=w_sub, height=h_sub)
            grid_res = grid_reprojection_error(H_pred, H_gt, width=w_sub, height=h_sub, step=30)
            frob_err = homography_frobenius_error(H_pred, H_gt)

            # Compare stitched panorama against original raw image
            # Find matching raw photo (case insensitive extension)
            raw_candidates = list(raw_dir.glob(f"{p}.*")) + list(raw_dir.glob(f"{p.upper()}.*"))
            psnr_val, ssim_val = 0.0, 0.0
            if raw_candidates and out_pano.exists():
                try:
                    raw_img = Image.open(raw_candidates[0]).convert("RGB")
                    pano_img = Image.open(out_pano).convert("RGB")
                    # Resize raw image to match target height if small/medium
                    if r != "large":
                        target_w = int(round(raw_img.width * (h_sub / float(raw_img.height))))
                        raw_img = raw_img.resize((target_w, h_sub), Image.Resampling.LANCZOS)

                    arr_raw = np.array(raw_img)
                    arr_pano = np.array(pano_img)

                    # Compare on the overlapping valid area
                    comp_h = min(arr_raw.shape[0], arr_pano.shape[0])
                    comp_w = min(arr_raw.shape[1], arr_pano.shape[1])
                    psnr_val = compute_psnr(arr_pano[:comp_h, :comp_w], arr_raw[:comp_h, :comp_w])
                    ssim_val = compute_ssim(arr_pano[:comp_h, :comp_w], arr_raw[:comp_h, :comp_w])
                except Exception as e:
                    pass

            # Classification
            mre = corner_res["mean_corner_error_px"]
            status = "EXCELLENT" if mre < 3.0 else ("GOOD" if mre < 10.0 else "POOR")

            row = {
                "pair": f"{p}/{r}",
                "resolution": f"{w_sub}x{h_sub}",
                "runtime_ms": round(time_ms, 2),
                "mre_corner_px": round(mre, 3),
                "max_corner_px": round(corner_res["max_corner_error_px"], 3),
                "mre_grid_px": round(grid_res["mean_grid_error_px"], 3),
                "frobenius_err": round(frob_err, 6),
                "psnr_raw_db": round(psnr_val, 2),
                "ssim_raw": round(ssim_val, 4),
                "status": status,
            }
            results.append(row)

            print(f"[{len(results):2d}/12] {p:<7} | {r:<6} | Time: {row['runtime_ms']:7.2f} ms | MRE: {row['mre_corner_px']:6.3f} px | Frob: {row['frobenius_err']:8.4f} | PSNR: {row['psnr_raw_db']:5.2f} dB | SSIM: {row['ssim_raw']:6.4f} | {status}")

    return results


def print_table(results: list[dict]):
    print("\n" + "=" * 115)
    print(f"{'PAIR':<16} {'SIZE':<12} {'TIME(ms)':<10} {'MRE(px)':<10} {'MAX_ERR':<10} {'FROB_ERR':<12} {'PSNR(dB)':<10} {'SSIM':<8} {'STATUS':<10}")
    print("-" * 115)
    for r in results:
        print(f"{r['pair']:<16} {r['resolution']:<12} {r['runtime_ms']:<10.2f} {r['mre_corner_px']:<10.3f} {r['max_corner_px']:<10.3f} {r['frobenius_err']:<12.4f} {r['psnr_raw_db']:<10.2f} {r['ssim_raw']:<8.4f} {r['status']:<10}")
    print("=" * 115 + "\n")


if __name__ == "__main__":
    exe_file = CURRENT_DIR.parent / "main.exe"
    workspace_root = CURRENT_DIR.parents[2]
    data_dir = workspace_root / "new_data"
    output_dir = workspace_root / "new_output"
    raw_dir = workspace_root / "raw"

    res = run_benchmark_on_new_data(exe_file, data_dir, output_dir, raw_dir)

    if res:
        print_table(res)

        csv_path = output_dir / "metrics_benchmark.csv"
        json_path = output_dir / "metrics_benchmark.json"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(res[0].keys()))
            w.writeheader()
            w.writerows(res)

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=4)

        print(f"Exported benchmark reports to:")
        print(f" - {csv_path}")
        print(f" - {json_path}")
