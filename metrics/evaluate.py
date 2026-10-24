"""
evaluate.py
Main evaluation script for Panorama Image Stitching against Ground Truth.

Features:
1. Automated Synthetic Benchmark:
   - Generates synthetic test pairs (Easy, Medium, Hard)
   - Runs `main.exe` to estimate Homography
   - Evaluates:
       * Corner Mean Reprojection Error (MRE) in pixels
       * Max Corner Error in pixels
       * Dense Grid MRE in pixels
       * Normalized Frobenius Matrix Error
       * Output Image Quality (PSNR & SSIM)
2. Direct Homography Matrix Comparator:
   - Compare any estimated H against Ground Truth or OpenCV baseline
3. Formats and exports results to Terminal, CSV, and JSON reports.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
from PIL import Image

# Import local modules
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
from synthetic_generator import generate_synthetic_pair


def parse_estimated_homography(stdout_text: str) -> np.ndarray | None:
    """Extracts 3x3 Homography from main.exe stdout."""
    # Look for ESTIMATED_H: h0 h1 h2 h3 h4 h5 h6 h7 h8
    match = re.search(r"ESTIMATED_H:\s*([0-9eE\.\-\+\s]+)", stdout_text)
    if match:
        numbers = [float(x) for x in match.group(1).split()[:9]]
        if len(numbers) == 9:
            return np.array(numbers, dtype=np.float64).reshape((3, 3))

    # Fallback: look for 3x3 block format e.g., Computed H:\n [ h0 h1 h2 ]
    block_match = re.findall(r"\[\s*([\-\d\.eE]+)\s+([\-\d\.eE]+)\s+([\-\d\.eE]+)\s*\]", stdout_text)
    if len(block_match) >= 3:
        nums = []
        for row in block_match[:3]:
            nums.extend([float(x) for x in row])
        return np.array(nums, dtype=np.float64).reshape((3, 3))

    return None


def run_pipeline(
    exe_path: str | Path,
    left_img: str | Path,
    right_img: str | Path,
    out_img: str | Path,
    version: int = 0,
    runs: int = 1,
) -> tuple[np.ndarray | None, float, str]:
    """Runs main.exe and parses runtime and estimated homography."""
    cmd = [
        str(exe_path),
        str(left_img),
        str(right_img),
        str(out_img),
        "--version", str(version),
        "--runs", str(runs),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    stdout = proc.stdout + "\n" + proc.stderr

    H_est = parse_estimated_homography(stdout)

    # Parse runtime if available
    time_ms = 0.0
    time_match = re.search(r"AVERAGE END-TO-END TIME:\s*([\d\.]+)\s*ms", stdout)
    if time_match:
        time_ms = float(time_match.group(1))

    return H_est, time_ms, stdout


def evaluate_synthetic_benchmark(
    exe_path: str | Path,
    base_image: str | Path,
    work_dir: str | Path,
    resolutions: list[tuple[int, int]] = [(1280, 720)],
    difficulties: list[str] = ["easy", "medium", "hard"],
) -> list[dict]:
    """
    Runs full synthetic evaluation across resolutions and difficulties.
    """
    work_path = Path(work_dir).resolve()
    work_path.mkdir(parents=True, exist_ok=True)
    results = []

    print("=" * 80)
    print("       PANORAMA HOMOGRAPHY EVALUATION WITH GROUND TRUTH BENCHMARK       ")
    print("=" * 80)

    for w, h in resolutions:
        res_label = f"{w}x{h}"
        for diff in difficulties:
            test_name = f"synthetic_{res_label}_{diff}"
            pair_dir = work_path / test_name
            print(f"\n[+] Generating {test_name}...")
            meta = generate_synthetic_pair(base_image, pair_dir, difficulty=diff, target_size=(w, h))

            H_gt = np.array(meta["H_ground_truth"], dtype=np.float64)
            left_img = pair_dir / "left.jpg"
            right_img = pair_dir / "right.jpg"
            out_img = pair_dir / "panorama_pred.jpg"

            print(f"    Running main.exe on {test_name}...")
            H_pred, time_ms, stdout = run_pipeline(exe_path, left_img, right_img, out_img, version=0, runs=1)

            if H_pred is None:
                print(f"    [!] Warning: Failed to extract H from {test_name}. Check stdout.")
                continue

            # Evaluate metrics
            frob_err = homography_frobenius_error(H_pred, H_gt)
            corner_res = corner_reprojection_error(H_pred, H_gt, width=w, height=h)
            grid_res = grid_reprojection_error(H_pred, H_gt, width=w, height=h, step=40)

            # Check image quality if panorama was created
            psnr_val, ssim_val = 0.0, 0.0
            if out_img.exists():
                try:
                    stitched = np.array(Image.open(out_img).convert("RGB"))
                    ref_left = np.array(Image.open(left_img).convert("RGB"))
                    # Overlap with Image A on left canvas:
                    comp_w = min(stitched.shape[1], ref_left.shape[1])
                    comp_h = min(stitched.shape[0], ref_left.shape[0])
                    psnr_val = compute_psnr(stitched[:comp_h, :comp_w], ref_left[:comp_h, :comp_w])
                    ssim_val = compute_ssim(stitched[:comp_h, :comp_w], ref_left[:comp_h, :comp_w])
                except Exception as e:
                    pass

            row = {
                "test_case": test_name,
                "resolution": res_label,
                "difficulty": diff,
                "runtime_ms": round(time_ms, 2),
                "mre_corner_px": round(corner_res["mean_corner_error_px"], 3),
                "max_corner_px": round(corner_res["max_corner_error_px"], 3),
                "mre_grid_px": round(grid_res["mean_grid_error_px"], 3),
                "frobenius_error": round(frob_err, 6),
                "psnr_overlap_db": round(psnr_val, 2),
                "ssim_overlap": round(ssim_val, 4),
                "status": "PASS" if corner_res["mean_corner_error_px"] < 5.0 else "POOR_FIT",
            }
            results.append(row)

            print(f"    --> MRE (Corner Error) : {row['mre_corner_px']} px")
            print(f"    --> Frobenius H Error  : {row['frobenius_error']}")
            print(f"    --> PSNR Overlap       : {row['psnr_overlap_db']} dB | SSIM: {row['ssim_overlap']}")
            print(f"    --> Status             : {row['status']}")

    return results


def print_summary_table(results: list[dict]):
    """Prints a clean ASCII table of the results."""
    headers = [
        "Test Case", "Res", "Diff", "Runtime (ms)", "MRE Corner (px)",
        "MRE Grid (px)", "Frobenius Err", "PSNR (dB)", "SSIM", "Status"
    ]
    print("\n" + "=" * 110)
    print(f"{'TEST CASE':<26} {'RES':<10} {'DIFF':<8} {'TIME(ms)':<10} {'MRE(px)':<10} {'FROB_ERR':<12} {'PSNR(dB)':<10} {'SSIM':<8} {'STATUS':<8}")
    print("-" * 110)
    for r in results:
        print(f"{r['test_case']:<26} {r['resolution']:<10} {r['difficulty']:<8} {r['runtime_ms']:<10.2f} {r['mre_corner_px']:<10.3f} {r['frobenius_error']:<12.6f} {r['psnr_overlap_db']:<10.2f} {r['ssim_overlap']:<8.4f} {r['status']:<8}")
    print("=" * 110 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Panorama Stitching Ground Truth Evaluation Suite")
    parser.add_argument("--exe", type=str, default="./main.exe", help="Path to main.exe binary")
    parser.add_argument("--src-photo", type=str, default="../../data/raw_photos/site_01/1.jpg", help="Source base image for synthetic generation")
    parser.add_argument("--out-dir", type=str, default="./evaluation_output", help="Output directory for evaluation artifacts")
    parser.add_argument("--compare-h", nargs=2, metavar=("PRED_H", "GT_H"), help="Compare two 3x3 homography files directly")
    parser.add_argument("--width", type=int, default=1280, help="Image width for corner error calculation")
    parser.add_argument("--height", type=int, default=720, help="Image height for corner error calculation")
    args = parser.parse_args()

    # Mode 1: Direct comparison between two H files
    if args.compare_h:
        h_pred_path, h_gt_path = args.compare_h
        H_pred = np.loadtxt(h_pred_path)
        H_gt = np.loadtxt(h_gt_path)

        frob_err = homography_frobenius_error(H_pred, H_gt)
        corner_res = corner_reprojection_error(H_pred, H_gt, width=args.width, height=args.height)
        grid_res = grid_reprojection_error(H_pred, H_gt, width=args.width, height=args.height)

        print("=" * 60)
        print("          HOMOGRAPHY COMPARISON REPORT          ")
        print("=" * 60)
        print(f"Mean Corner Reprojection Error (MRE) : {corner_res['mean_corner_error_px']:.4f} pixels")
        print(f"Max Corner Reprojection Error        : {corner_res['max_corner_error_px']:.4f} pixels")
        print(f"Mean Dense Grid Reprojection Error   : {grid_res['mean_grid_error_px']:.4f} pixels")
        print(f"Normalized Frobenius Norm Error      : {frob_err:.6f}")
        print("=" * 60)
        return

    # Mode 2: Full automated synthetic benchmark
    exe_file = Path(args.exe).resolve()
    if not exe_file.exists():
        # Try local folder
        exe_file = CURRENT_DIR.parent / "main.exe"

    base_photo = Path(args.src_photo).resolve()
    if not base_photo.exists():
        # Search for alternative base photos in project
        candidates = list(CURRENT_DIR.parents[1].glob("**/pic_01.JPG")) + list(CURRENT_DIR.parents[1].glob("**/left.jpg"))
        if candidates:
            base_photo = candidates[0]
            print(f"Using found base photo: {base_photo}")
        else:
            print(f"Error: Base photo not found at {args.src_photo}")
            return

    results = evaluate_synthetic_benchmark(
        exe_path=exe_file,
        base_image=base_photo,
        work_dir=args.out_dir,
        resolutions=[(1280, 720)],
        difficulties=["easy", "medium", "hard"],
    )

    if results:
        print_summary_table(results)

        # Save CSV and JSON
        out_p = Path(args.out_dir)
        csv_file = out_p / "metrics_report.csv"
        json_file = out_p / "metrics_report.json"

        import csv
        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4)

        print(f"Exported detailed metrics to:\n - {csv_file}\n - {json_file}")


if __name__ == "__main__":
    main()
