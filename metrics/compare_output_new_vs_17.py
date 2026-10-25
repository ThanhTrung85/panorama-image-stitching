"""
compare_output_new_vs_17.py
---------------------------
Calculates comprehensive full-image and overlap quality metrics for:
1. raw/output_new/output/standard (panoramas named 'result.jpg')
2. raw/output_1_7/standard (panoramas named 'panorama.jpg')

Against reference ground truth in data/dataset/standard.
Generates:
- Individual CSV reports
- Side-by-side comparison CSV
- Formatted Terminal summary
"""

import csv
import json
import os
import sys
from pathlib import Path
import numpy as np
from PIL import Image

CURRENT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = CURRENT_DIR.parents[2]
DATASET_DIR = WORKSPACE_ROOT / "data" / "dataset" / "standard"
RUN_NEW_DIR = WORKSPACE_ROOT / "raw" / "output_new" / "output" / "standard"
RUN_17_DIR = WORKSPACE_ROOT / "raw" / "output_1_7" / "standard"

# Import evaluation logic
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from evaluate_image_quality import evaluate_single_panorama


def main():
    print("=" * 130)
    print("      COMPREHENSIVE QUALITY COMPARISON: output_new (result.jpg) vs output_1_7 (panorama.jpg)")
    print(f"Dataset reference: {DATASET_DIR}")
    print(f"Set 1 (output_new): {RUN_NEW_DIR}")
    print(f"Set 2 (output_1_7): {RUN_17_DIR}")
    print("=" * 130)

    # Discover all standard pairs
    sites = sorted([d.name for d in DATASET_DIR.iterdir() if d.is_dir()])
    resolutions = ["small", "medium", "large"]

    rows_new = []
    rows_17 = []
    comparison_rows = []

    for site in sites:
        for res_name in resolutions:
            left_path = DATASET_DIR / site / res_name / "left.jpg"
            if not left_path.exists():
                continue

            pano_new = RUN_NEW_DIR / site / res_name / "result.jpg"
            pano_17 = RUN_17_DIR / site / res_name / "panorama.jpg"

            pair_id = f"{site}/{res_name}"

            m_new = None
            m_17 = None

            if pano_new.exists():
                m_new = evaluate_single_panorama(pano_new, left_path)
                rows_new.append({
                    "group": "standard",
                    "site": site,
                    "resolution_name": res_name,
                    **m_new
                })

            if pano_17.exists():
                m_17 = evaluate_single_panorama(pano_17, left_path)
                rows_17.append({
                    "group": "standard",
                    "site": site,
                    "resolution_name": res_name,
                    **m_17
                })

            if m_new and m_17:
                comparison_rows.append({
                    "pair": pair_id,
                    "size": res_name,
                    # Output_new metrics
                    "res_new": f"{m_new['full_w']}x{m_new['full_h']}",
                    "psnr_new": m_new["overlap_psnr_db"],
                    "ssim_new": m_new["overlap_ssim"],
                    "ncc_new": m_new["overlap_ncc"],
                    "ghost_new": m_new["overlap_ghosting_index"],
                    "sharp_new": m_new["full_tenengrad_sharpness"],
                    # Output_1_7 metrics
                    "res_17": f"{m_17['full_w']}x{m_17['full_h']}",
                    "psnr_17": m_17["overlap_psnr_db"],
                    "ssim_17": m_17["overlap_ssim"],
                    "ncc_17": m_17["overlap_ncc"],
                    "ghost_17": m_17["overlap_ghosting_index"],
                    "sharp_17": m_17["full_tenengrad_sharpness"],
                    # Delta
                    "diff_psnr": round(m_17["overlap_psnr_db"] - m_new["overlap_psnr_db"], 2),
                    "diff_ssim": round(m_17["overlap_ssim"] - m_new["overlap_ssim"], 4),
                    "diff_ncc": round(m_17["overlap_ncc"] - m_new["overlap_ncc"], 4),
                    "diff_ghost": round(m_17["overlap_ghosting_index"] - m_new["overlap_ghosting_index"], 2),
                })

    # Save detailed CSVs
    csv_new_path = WORKSPACE_ROOT / "raw" / "output_new" / "output" / "detailed_quality_report.csv"
    csv_17_path = WORKSPACE_ROOT / "raw" / "output_1_7" / "detailed_quality_report_standard.csv"
    csv_comp_path = CURRENT_DIR / "comparison_output_new_vs_17.csv"

    if rows_new:
        with open(csv_new_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_new[0].keys()))
            w.writeheader()
            w.writerows(rows_new)
        print(f"\nSaved output_new metrics -> {csv_new_path}")

    if rows_17:
        with open(csv_17_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_17[0].keys()))
            w.writeheader()
            w.writerows(rows_17)
        print(f"Saved output_1_7 metrics   -> {csv_17_path}")

    if comparison_rows:
        with open(csv_comp_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(comparison_rows[0].keys()))
            w.writeheader()
            w.writerows(comparison_rows)
        print(f"Saved comparison report    -> {csv_comp_path}")

    # Print ASCII Comparison Table
    print("\n" + "=" * 140)
    print(
        f"{'PAIR':<18} | {'RES (NEW / 1_7)':<21} | {'OVERLAP PSNR (dB)':<19} | {'OVERLAP SSIM':<17} | "
        f"{'OVERLAP NCC (CORR)':<20} | {'GHOSTING INDEX':<17}"
    )
    print(
        f"{'':<18} | {'NEW -> 1_7':<21} | {'NEW    1_7   (DIFF)':<19} | {'NEW    1_7    (DIFF)':<17} | "
        f"{'NEW    1_7    (DIFF)':<20} | {'NEW    1_7   (DIFF)':<17}"
    )
    print("-" * 140)

    for c in comparison_rows:
        res_str = f"{c['res_new'][:9]} | {c['res_17'][:9]}"
        p_diff_sign = f"+{c['diff_psnr']}" if c['diff_psnr'] >= 0 else f"{c['diff_psnr']}"
        s_diff_sign = f"+{c['diff_ssim']:.4f}" if c['diff_ssim'] >= 0 else f"{c['diff_ssim']:.4f}"
        n_diff_sign = f"+{c['diff_ncc']:.4f}" if c['diff_ncc'] >= 0 else f"{c['diff_ncc']:.4f}"
        g_diff_sign = f"+{c['diff_ghost']}" if c['diff_ghost'] >= 0 else f"{c['diff_ghost']}"

        p_str = f"{c['psnr_new']:5.2f}  {c['psnr_17']:5.2f} ({p_diff_sign:>6})"
        s_str = f"{c['ssim_new']:6.4f} {c['ssim_17']:6.4f} ({s_diff_sign:>7})"
        n_str = f"{c['ncc_new']:6.4f} {c['ncc_17']:6.4f} ({n_diff_sign:>7})"
        g_str = f"{c['ghost_new']:5.1f}  {c['ghost_17']:5.1f}  ({g_diff_sign:>6})"

        print(f"{c['pair']:<18} | {res_str:<21} | {p_str:<19} | {s_str:<17} | {n_str:<20} | {g_str:<17}")

    print("=" * 140)

    # Average stats
    avg_p_new = sum(c["psnr_new"] for c in comparison_rows) / len(comparison_rows)
    avg_p_17 = sum(c["psnr_17"] for c in comparison_rows) / len(comparison_rows)
    avg_s_new = sum(c["ssim_new"] for c in comparison_rows) / len(comparison_rows)
    avg_s_17 = sum(c["ssim_17"] for c in comparison_rows) / len(comparison_rows)
    avg_n_new = sum(c["ncc_new"] for c in comparison_rows) / len(comparison_rows)
    avg_n_17 = sum(c["ncc_17"] for c in comparison_rows) / len(comparison_rows)
    avg_g_new = sum(c["ghost_new"] for c in comparison_rows) / len(comparison_rows)
    avg_g_17 = sum(c["ghost_17"] for c in comparison_rows) / len(comparison_rows)
    avg_sh_new = sum(c["sharp_new"] for c in comparison_rows) / len(comparison_rows)
    avg_sh_17 = sum(c["sharp_17"] for c in comparison_rows) / len(comparison_rows)

    print("\n[OVERALL SUMMARY - STANDARD SCENARIOS (15 PAIRS)]")
    print(f" * OVERLAP PSNR:  output_new = {avg_p_new:.2f} dB  -->  output_1_7 = {avg_p_17:.2f} dB  (Diff: {avg_p_17 - avg_p_new:+.2f} dB)")
    print(f" * OVERLAP SSIM:  output_new = {avg_s_new:.4f}     -->  output_1_7 = {avg_s_17:.4f}     (Diff: {avg_s_17 - avg_s_new:+.4f})")
    print(f" * OVERLAP NCC:   output_new = {avg_n_new:.4f}     -->  output_1_7 = {avg_n_17:.4f}     (Diff: {avg_n_17 - avg_n_new:+.4f})")
    print(f" * GHOSTING IDX:  output_new = {avg_g_new:.2f}      -->  output_1_7 = {avg_g_17:.2f}      (Diff: {avg_g_17 - avg_g_new:+.2f})")
    print(f" * SHARPNESS:     output_new = {avg_sh_new:.1f}     -->  output_1_7 = {avg_sh_17:.1f}    (Diff: {avg_sh_17 - avg_sh_new:+.1f})")


if __name__ == "__main__":
    main()
