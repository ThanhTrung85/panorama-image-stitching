"""
run_batch_quality_evaluation.py
--------------------------------
Runs evaluate_image_quality.py across multiple benchmark runs:
  - raw/output_1_3
  - raw/output_1_4
  - raw/output_1_5
  - raw/output_1_6

Saves `detailed_quality_report.csv` inside each respective directory,
and prints an aggregated comparative summary.
"""

import csv
import json
import sys
import time
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = CURRENT_DIR.parents[2]
DATASET_DIR = WORKSPACE_ROOT / "data" / "dataset"

# Import functions from evaluate_image_quality
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from evaluate_image_quality import evaluate_dataset_quality


TARGET_RUNS = ["output_1_3", "output_1_4", "output_1_5", "output_1_6"]


def main():
    print("=" * 120)
    print(f"BATCH QUALITY EVALUATION ACROSS {len(TARGET_RUNS)} BENCHMARK RUNS")
    print(f"Dataset root: {DATASET_DIR}")
    print("=" * 120)

    summary_stats = []

    for run_name in TARGET_RUNS:
        run_dir = WORKSPACE_ROOT / "raw" / run_name
        if not run_dir.exists():
            print(f"\n[SKIP] Directory not found: {run_dir}")
            continue

        print(f"\n>>> PROCESSING: {run_name} ...")
        t0 = time.time()
        results = evaluate_dataset_quality(DATASET_DIR, run_dir)
        elapsed = time.time() - t0

        if not results:
            print(f"No results found for {run_name}")
            continue

        # Save individual CSV and JSON inside each output folder
        csv_path = run_dir / "detailed_quality_report.csv"
        json_path = run_dir / "detailed_quality_report.json"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4)

        print(f" -> Saved: {csv_path} ({len(results)} rows)")
        print(f" -> Saved: {json_path}")

        # Compute summary averages
        avg_sharp = sum(r["full_tenengrad_sharpness"] for r in results) / len(results)
        avg_lap = sum(r["full_laplacian_var"] for r in results) / len(results)
        avg_entropy = sum(r["full_entropy_bits"] for r in results) / len(results)
        avg_color = sum(r["full_colorfulness"] for r in results) / len(results)
        avg_psnr = sum(r["overlap_psnr_db"] for r in results) / len(results)
        avg_ssim = sum(r["overlap_ssim"] for r in results) / len(results)
        avg_ncc = sum(r["overlap_ncc"] for r in results) / len(results)
        avg_ghosting = sum(r["overlap_ghosting_index"] for r in results) / len(results)

        summary_stats.append({
            "run": run_name,
            "pairs_evaluated": len(results),
            "avg_sharpness": round(avg_sharp, 1),
            "avg_laplacian_var": round(avg_lap, 1),
            "avg_entropy": round(avg_entropy, 3),
            "avg_colorfulness": round(avg_color, 2),
            "avg_overlap_psnr_db": round(avg_psnr, 2),
            "avg_overlap_ssim": round(avg_ssim, 4),
            "avg_overlap_ncc": round(avg_ncc, 4),
            "avg_overlap_ghosting": round(avg_ghosting, 2),
            "time_sec": round(elapsed, 1),
        })

    # Print comparative overview
    print("\n" + "=" * 135)
    print("                              OVERALL BENCHMARK COMPARISON ACROSS RUNS                              ")
    print("=" * 135)
    print(
        f"{'RUN NAME':<14} | {'PAIRS':<6} | {'AVG SHARPNESS':<13} | {'ENTROPY':<8} | {'COLOR':<6} "
        f"| {'OVERLAP PSNR':<13} | {'OVERLAP SSIM':<12} | {'OVERLAP NCC':<11} | {'GHOSTING':<9}"
    )
    print("-" * 135)
    for s in summary_stats:
        print(
            f"{s['run']:<14} | {s['pairs_evaluated']:<6} | {s['avg_sharpness']:<13.1f} | {s['avg_entropy']:<8.3f} | {s['avg_colorfulness']:<6.1f} "
            f"| {s['avg_overlap_psnr_db']:<13.2f} | {s['avg_overlap_ssim']:<12.4f} | {s['avg_overlap_ncc']:<11.4f} | {s['avg_overlap_ghosting']:<9.2f}"
        )
    print("=" * 135 + "\n")


if __name__ == "__main__":
    main()
