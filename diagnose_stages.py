"""
diagnose_stages.py
Thong ke so luong va phan bo theo 10 cot chieu ngang cua keypoints:
- Stage 2 (Detected Keypoints)
- Stage 3 (Descriptors)
- Stage 4 (Matched Keypoints)
- Stage 5 (Inlier Keypoints)
"""

import csv
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent

def load_kpts(p):
    pts = []
    with open(p, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            pts.append((float(r["x"]), float(r["y"])))
    return pts

def load_matches(p):
    matches = []
    with open(p, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            matches.append({
                "xA": float(r["xA"]),
                "yA": float(r["yA"]),
                "xB": float(r["xB"]),
                "yB": float(r["yB"]),
                "is_inlier": int(r["is_inlier"]) == 1
            })
    return matches

def hist10(pts, width):
    bins = [0] * 10
    for x, y in pts:
        col = int(x / width * 10)
        if col < 0: col = 0
        if col > 9: col = 9
        bins[col] += 1
    return bins

def main():
    kptsA = load_kpts(REPO_ROOT / "kpts_A.csv")
    kptsB = load_kpts(REPO_ROOT / "kpts_B.csv")
    matches = load_matches(REPO_ROOT / "matches_stage5.csv")

    wA = 3840
    wB = 3840

    # Stage 2
    s2_A = kptsA
    s2_B = kptsB

    # Stage 3 (v0_compute_descriptors doesn't reject, keeps all num_kpts)
    s3_A = s2_A
    s3_B = s2_B

    # Stage 4: keypoints participating in matches
    s4_A = [(m["xA"], m["yA"]) for m in matches]
    s4_B = [(m["xB"], m["yB"]) for m in matches]

    # Stage 5: inliers
    inliers = [m for m in matches if m["is_inlier"]]
    s5_A = [(m["xA"], m["yA"]) for m in inliers]
    s5_B = [(m["xB"], m["yB"]) for m in inliers]

    print("=" * 115)
    print("PHAN BO KEYPOINTS THEO 10 COT CHIEU NGANG (0% -> 100% WIDTH)")
    print("=" * 115)
    headers = [f"Col{i} ({i*10}-{(i+1)*10}%)" for i in range(10)]
    header_str = " | ".join(f"{h:>12}" for h in headers)
    print(f"{'STAGE / ANH':<16} | {'TOTAL':<6} | {header_str}")
    print("-" * 155)

    def print_row(name, total, bins):
        cols_str = " | ".join(f"{b:>12}" for b in bins)
        print(f"{name:<16} | {total:<6} | {cols_str}")

    print_row("Stage 2 - Anh A", len(s2_A), hist10(s2_A, wA))
    print_row("Stage 4 - Anh A", len(s4_A), hist10(s4_A, wA))
    print_row("Stage 5 - Anh A", len(s5_A), hist10(s5_A, wA))
    print("-" * 155)
    print_row("Stage 2 - Anh B", len(s2_B), hist10(s2_B, wB))
    print_row("Stage 4 - Anh B", len(s4_B), hist10(s4_B, wB))
    print_row("Stage 5 - Anh B", len(s5_B), hist10(s5_B, wB))
    print("=" * 155)

    # Calculate retention rate at edge columns (Col 0 and Col 9)
    bins_s2_A = hist10(s2_A, wA)
    bins_s5_A = hist10(s5_A, wA)
    bins_s2_B = hist10(s2_B, wB)
    bins_s5_B = hist10(s5_B, wB)

    print("\nTY LE CON LAI (SURVIVAL RATE) STAGE 2 -> STAGE 5 THEO TUNG COT:")
    print("Cot 0 (Bien trai 0-10%):")
    print(f"  Anh A: {bins_s5_A[0]}/{bins_s2_A[0]} ({bins_s5_A[0]/max(1, bins_s2_A[0])*100:.1f}%) | Anh B: {bins_s5_B[0]}/{bins_s2_B[0]} ({bins_s5_B[0]/max(1, bins_s2_B[0])*100:.1f}%)")
    print("Cot 9 (Bien phai 90-100%):")
    print(f"  Anh A: {bins_s5_A[9]}/{bins_s2_A[9]} ({bins_s5_A[9]/max(1, bins_s2_A[9])*100:.1f}%) | Anh B: {bins_s5_B[9]}/{bins_s2_B[9]} ({bins_s5_B[9]/max(1, bins_s2_B[9])*100:.1f}%)")

if __name__ == "__main__":
    main()
