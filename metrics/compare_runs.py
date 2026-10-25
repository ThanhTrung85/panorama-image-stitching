import csv
import json
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
workspace_root = CURRENT_DIR.parents[2]

import sys

if len(sys.argv) >= 3:
    f_old = Path(sys.argv[1]).resolve()
    if f_old.is_dir():
        f_old = f_old / "dataset_metrics_report.csv"
    f_new = Path(sys.argv[2]).resolve()
    if f_new.is_dir():
        f_new = f_new / "dataset_metrics_report.csv"
else:
    f_old = workspace_root / "raw" / "output" / "dataset_metrics_report.csv"
    f_new = workspace_root / "raw" / "output_improved" / "dataset_metrics_report.csv"

with open(f_old, encoding="utf-8") as f:
    old_rows = {(r["group"], r["site"], r["resolution_name"]): r for r in csv.DictReader(f)}

with open(f_new, encoding="utf-8") as f:
    new_rows = {(r["group"], r["site"], r["resolution_name"]): r for r in csv.DictReader(f)}

print("=" * 120)
print(f"{'PAIR':<28} | {'KPTS OLD':<11} | {'KPTS NEW':<11} | {'MATCH O/N':<11} | {'PSNR OLD':<8} | {'PSNR NEW':<8} | {'TIME OLD':<9} | {'TIME NEW':<9}")
print("-" * 120)

for k in sorted(old_rows.keys()):
    ro = old_rows[k]
    rn = new_rows[k]
    pair_str = f"{k[0][:4]}/{k[1]}/{k[2]}"
    ko = f"{ro['kpts_A']}/{ro['kpts_B']}"
    kn = f"{rn['kpts_A']}/{rn['kpts_B']}"
    match_str = f"{ro['matches']} -> {rn['matches']}"
    po = f"{float(ro['psnr_overlap_db']):.2f}"
    pn = f"{float(rn['psnr_overlap_db']):.2f}"
    to = f"{float(ro['total_pipeline_time_ms']):.1f}ms"
    tn = f"{float(rn['total_pipeline_time_ms']):.1f}ms"
    print(f"{pair_str:<28} | {ko:<11} | {kn:<11} | {match_str:<11} | {po:<8} | {pn:<8} | {to:<9} | {tn:<9}")

print("=" * 120)

old_times = [float(r["total_pipeline_time_ms"]) for r in old_rows.values()]
new_times = [float(r["total_pipeline_time_ms"]) for r in new_rows.values()]
old_s1 = [float(r["time_s1_preprocess_ms"]) for r in old_rows.values()]
new_s1 = [float(r["time_s1_preprocess_ms"]) for r in new_rows.values()]

print(f"\n[SUMMARY BENCHMARK]")
print(f"Average Stage 1 Preprocess Time: OLD = {sum(old_s1)/len(old_s1):.2f} ms  -->  NEW = {sum(new_s1)/len(new_s1):.2f} ms")
print(f"Average Total Pipeline Time:    OLD = {sum(old_times)/len(old_times):.2f} ms  -->  NEW = {sum(new_times)/len(new_times):.2f} ms")
