import csv
from pathlib import Path

f = Path(__file__).resolve().parent / "comparison_output_new_vs_17.csv"
with open(f, encoding="utf-8") as fp:
    rows = list(csv.DictReader(fp))

# Filter out site_05 and site_06
filtered = [r for r in rows if "site_05" not in r["pair"] and "site_06" not in r["pair"]]

print("=" * 115)
print(f"{'PAIR':<18} | {'PSNR (NEW -> 1_7)':<20} | {'SSIM (NEW -> 1_7)':<20} | {'NCC (NEW -> 1_7)':<20} | {'GHOSTING':<15}")
print("-" * 115)
for r in filtered:
    p = f"{float(r['psnr_new']):5.2f} -> {float(r['psnr_17']):5.2f} ({float(r['diff_psnr']):+5.2f})"
    s = f"{float(r['ssim_new']):6.4f} -> {float(r['ssim_17']):6.4f} ({float(r['diff_ssim']):+6.4f})"
    n = f"{float(r['ncc_new']):6.4f} -> {float(r['ncc_17']):6.4f} ({float(r['diff_ncc']):+6.4f})"
    g = f"{float(r['ghost_new']):5.1f} -> {float(r['ghost_17']):5.1f} ({float(r['diff_ghost']):+5.1f})"
    print(f"{r['pair']:<18} | {p:<20} | {s:<20} | {n:<20} | {g:<15}")

print("=" * 115)
avg_p_new = sum(float(r['psnr_new']) for r in filtered) / len(filtered)
avg_p_17  = sum(float(r['psnr_17']) for r in filtered) / len(filtered)
avg_s_new = sum(float(r['ssim_new']) for r in filtered) / len(filtered)
avg_s_17  = sum(float(r['ssim_17']) for r in filtered) / len(filtered)
avg_n_new = sum(float(r['ncc_new']) for r in filtered) / len(filtered)
avg_n_17  = sum(float(r['ncc_17']) for r in filtered) / len(filtered)
avg_g_new = sum(float(r['ghost_new']) for r in filtered) / len(filtered)
avg_g_17  = sum(float(r['ghost_17']) for r in filtered) / len(filtered)
avg_sh_new = sum(float(r['sharp_new']) for r in filtered) / len(filtered)
avg_sh_17  = sum(float(r['sharp_17']) for r in filtered) / len(filtered)

print(f"\n[SUMMARY BENCHMARK - EXCLUDING SITE 05 & 06 (9 PAIRS)]")
print(f" * OVERLAP PSNR:  output_new = {avg_p_new:.2f} dB  -->  output_1_7 = {avg_p_17:.2f} dB  ({avg_p_17 - avg_p_new:+.2f} dB)")
print(f" * OVERLAP SSIM:  output_new = {avg_s_new:.4f}     -->  output_1_7 = {avg_s_17:.4f}     ({avg_s_17 - avg_s_new:+.4f})")
print(f" * OVERLAP NCC:   output_new = {avg_n_new:.4f}     -->  output_1_7 = {avg_n_17:.4f}     ({avg_n_17 - avg_n_new:+.4f})")
print(f" * GHOSTING IDX:  output_new = {avg_g_new:.2f}      -->  output_1_7 = {avg_g_17:.2f}      ({avg_g_17 - avg_g_new:+.2f})")
print(f" * SHARPNESS:     output_new = {avg_sh_new:.1f}     -->  output_1_7 = {avg_sh_17:.1f}    ({avg_sh_17 - avg_sh_new:+.1f})")
