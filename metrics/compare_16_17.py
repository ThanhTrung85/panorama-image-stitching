import csv
from pathlib import Path

root = Path(__file__).resolve().parents[2]
f6 = root / "output_1_6" / "detailed_quality_report.csv"
f7 = root / "output_1_7" / "detailed_quality_report.csv"

with open(f6, encoding="utf-8") as f:
    d6 = {(r["group"], r["site"], r["resolution_name"]): r for r in csv.DictReader(f)}
with open(f7, encoding="utf-8") as f:
    d7 = {(r["group"], r["site"], r["resolution_name"]): r for r in csv.DictReader(f)}

print("=" * 115)
print(f"{'DATASET PAIR':<26} | {'PSNR 1_6':<8} | {'PSNR 1_7':<8} | {'SSIM 1_6':<8} | {'SSIM 1_7':<8} | {'NCC 1_6':<8} | {'NCC 1_7':<8}")
print("-" * 115)

for k in sorted(d6.keys()):
    r6, r7 = d6[k], d7[k]
    pair = f"{k[0][:4]}/{k[1]}/{k[2]}"
    p6, p7 = float(r6["overlap_psnr_db"]), float(r7["overlap_psnr_db"])
    s6, s7 = float(r6["overlap_ssim"]), float(r7["overlap_ssim"])
    n6, n7 = float(r6["overlap_ncc"]), float(r7["overlap_ncc"])
    print(f"{pair:<26} | {p6:<8.2f} | {p7:<8.2f} | {s6:<8.4f} | {s7:<8.4f} | {n6:<8.4f} | {n7:<8.4f}")

print("=" * 115)
avg_p6 = sum(float(r["overlap_psnr_db"]) for r in d6.values()) / len(d6)
avg_p7 = sum(float(r["overlap_psnr_db"]) for r in d7.values()) / len(d7)
avg_s6 = sum(float(r["overlap_ssim"]) for r in d6.values()) / len(d6)
avg_s7 = sum(float(r["overlap_ssim"]) for r in d7.values()) / len(d7)
avg_n6 = sum(float(r["overlap_ncc"]) for r in d6.values()) / len(d6)
avg_n7 = sum(float(r["overlap_ncc"]) for r in d7.values()) / len(d7)

print(f"\n[SUMMARY BENCHMARK OVERLAP QUALITY]")
print(f"AVERAGE PSNR: 1_6 = {avg_p6:.2f} dB  -->  1_7 = {avg_p7:.2f} dB (+{avg_p7 - avg_p6:.2f} dB)")
print(f"AVERAGE SSIM: 1_6 = {avg_s6:.4f}     -->  1_7 = {avg_s7:.4f} (+{avg_s7 - avg_s6:.4f})")
print(f"AVERAGE NCC:  1_6 = {avg_n6:.4f}     -->  1_7 = {avg_n7:.4f} (+{avg_n7 - avg_n6:.4f})")
