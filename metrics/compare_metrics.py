"""
compare_metrics.py
------------------
So sanh 2 file CSV sinh ra boi evaluate_metrics.py.

Su dung:
    python metrics/compare_metrics.py ../output_1_3/output_1_3.csv ../output_1_7/output_1_7.csv
    -> sinh file  output_1_3_compare_output_1_7.csv  (cung thu muc voi file thu nhat,
       hoac chi dinh bang --out-dir)

Moi metric co 4 cot: <metric>_1, <metric>_2, <metric>_delta (= 2 - 1), <metric>_better (data1/data2/tie).
PSNR, SSIM: cao hon = tot hon.   Blur (0..1): thap hon = net hon (it nhoe / rung).
Dong cuoi AVERAGE tinh tren cac cap co mat o ca 2 file.
"""

import argparse
import csv
from pathlib import Path

# metric -> True neu cao hon la tot hon
METRICS = {"psnr_db": True, "ssim": True, "blur": False}
TIE_EPS = {"psnr_db": 0.01, "ssim": 0.0001, "blur": 0.0005}


def load(path: Path) -> dict:
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["group"], r["site"], r["size"]): r for r in csv.DictReader(f)}


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def better(m, v1, v2, n1, n2):
    if v1 is None or v2 is None:
        return ""
    if abs(v2 - v1) <= TIE_EPS[m]:
        return "tie"
    second_wins = v2 > v1 if METRICS[m] else v2 < v1
    return n2 if second_wins else n1


def main():
    ap = argparse.ArgumentParser(description="Compare two evaluate_metrics.py CSV files")
    ap.add_argument("csv1", type=str)
    ap.add_argument("csv2", type=str)
    ap.add_argument("--out-dir", type=str, default=None, help="Thu muc luu ket qua (mac dinh: thu muc cua csv1)")
    args = ap.parse_args()

    p1, p2 = Path(args.csv1).resolve(), Path(args.csv2).resolve()
    n1, n2 = p1.stem, p2.stem
    out_dir = Path(args.out_dir).resolve() if args.out_dir else p1.parent
    out_path = out_dir / f"{n1}_compare_{n2}.csv"

    d1, d2 = load(p1), load(p2)
    keys = sorted(set(d1) | set(d2))

    fields = ["group", "site", "size", "pano_w_1", "pano_w_2"]
    for m in METRICS:
        fields += [f"{m}_1", f"{m}_2", f"{m}_delta", f"{m}_better"]

    rows = []
    sums = {m: [0.0, 0.0, 0] for m in METRICS}
    wins = {m: {n1: 0, n2: 0, "tie": 0} for m in METRICS}

    for k in keys:
        r1, r2 = d1.get(k, {}), d2.get(k, {})
        row = {"group": k[0], "site": k[1], "size": k[2],
               "pano_w_1": r1.get("pano_w", ""), "pano_w_2": r2.get("pano_w", "")}
        for m in METRICS:
            v1, v2 = to_float(r1.get(m)), to_float(r2.get(m))
            row[f"{m}_1"] = "" if v1 is None else v1
            row[f"{m}_2"] = "" if v2 is None else v2
            row[f"{m}_delta"] = "" if v1 is None or v2 is None else round(v2 - v1, 4)
            b = better(m, v1, v2, n1, n2)
            row[f"{m}_better"] = b
            if b:
                wins[m][b] += 1
                sums[m][0] += v1
                sums[m][1] += v2
                sums[m][2] += 1
        rows.append(row)

    avg = {"group": "AVERAGE", "site": "", "size": "", "pano_w_1": "", "pano_w_2": ""}
    for m in METRICS:
        s1, s2, n = sums[m]
        if n:
            a1, a2 = s1 / n, s2 / n
            avg[f"{m}_1"], avg[f"{m}_2"] = round(a1, 4), round(a2, 4)
            avg[f"{m}_delta"] = round(a2 - a1, 4)
            w = wins[m]
            avg[f"{m}_better"] = f"{n1}:{w[n1]} | {n2}:{w[n2]} | tie:{w['tie']}"
    rows.append(avg)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'METRIC':<15}{n1:>14}{n2:>14}{'DELTA':>10}   WINS")
    for m in METRICS:
        if f"{m}_1" in avg:
            print(f"{m:<15}{avg[f'{m}_1']:>14}{avg[f'{m}_2']:>14}{avg[f'{m}_delta']:>10}   {avg[f'{m}_better']}")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
