"""
run_dataset_s6_multiband.py
---------------------------
Chạy toàn bộ dataset (15 cặp ảnh) với Stage 6: Seamline + Multi-band Blending (Burt & Adelson).
Lưu kết quả vào output_new_s6 (cả ở thư mục doan/ và doan/raw/).
Đánh giá chất lượng bằng evaluate_metrics.py và so sánh với Feathering.
"""

import os
import sys
import time
import subprocess
from pathlib import Path
import pandas as pd

CURRENT_DIR = Path(__file__).resolve().parent
DATASET_DIR = CURRENT_DIR.parents[1] / "data" / "dataset"
EXE_PATH = CURRENT_DIR / "test_stage5.exe"

OUTPUT_MAIN = CURRENT_DIR.parents[1] / "output_new_s6"
OUTPUT_RAW  = CURRENT_DIR.parent / "output_new_s6"

def main():
    if not EXE_PATH.exists():
        print(f"Error: {EXE_PATH} khong ton tai!")
        sys.exit(1)

    pairs = []
    for left_file in sorted(DATASET_DIR.rglob("left.jpg")):
        pair_dir = left_file.parent
        right_file = pair_dir / "right.jpg"
        if right_file.exists():
            rel_dir = pair_dir.relative_to(DATASET_DIR)
            pairs.append((rel_dir, left_file, right_file))

    print("================================================================================")
    print(f"CHẠY DATASET VỚI STAGE 6: SEAMLINE + MULTI-BAND BLENDING (BURT & ADELSON)")
    print(f"Tổng cộng: {len(pairs)} cặp ảnh | Output: {OUTPUT_MAIN}")
    print("================================================================================\n")

    summary_records = []

    for idx, (rel_dir, left_path, right_path) in enumerate(pairs, 1):
        print(f"[{idx:2d}/{len(pairs)}] Đang xử lý: {rel_dir} ...")
        
        target_dir = OUTPUT_RAW / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        
        out_pano = target_dir / "panorama.jpg"
        out_outline = target_dir / "panorama_outlined.jpg"
        
        start_t = time.time()
        cmd = [
            str(EXE_PATH),
            str(left_path.resolve()),
            str(right_path.resolve()),
            str(out_pano.resolve()),
            str(out_outline.resolve())
        ]
        
        proc = subprocess.run(cmd, cwd=str(CURRENT_DIR), capture_output=True, text=True)
        elapsed = time.time() - start_t
        
        kpts_A = 0
        matches = 0
        inliers = 0
        canvas_dim = "N/A"
        
        for line in proc.stdout.splitlines():
            if "Stage 2  Keypoints A / B" in line:
                parts = line.split(":")[-1].strip().split("/")
                if len(parts) == 2:
                    kpts_A = int(parts[0].strip())
            elif "Stage 4  Matches" in line:
                matches = int(line.split(":")[-1].strip())
            elif "Stage 5  Inlier keypoints" in line:
                inliers = int(line.split(":")[1].split("(")[0].strip())
            elif "Kich thuoc Canvas Panorama" in line:
                canvas_dim = line.split(":")[-1].strip()

        is_success = (proc.returncode == 0 and out_pano.exists())
        print(f"   -> Thời gian: {elapsed:.2f}s | Keypoints: {kpts_A} | Matches: {matches} | Inliers: {inliers} | Canvas: {canvas_dim}")
        
        summary_records.append({
            "group": rel_dir.parts[0] if len(rel_dir.parts) > 0 else "",
            "site": rel_dir.parts[1] if len(rel_dir.parts) > 1 else "",
            "size": rel_dir.parts[2] if len(rel_dir.parts) > 2 else "",
            "keypoints": kpts_A,
            "matches": matches,
            "inliers": inliers,
            "canvas": canvas_dim,
            "time_sec": round(elapsed, 2),
            "status": "SUCCESS" if is_success else "FAILED"
        })

    # Lưu bảng summary
    df_summary = pd.DataFrame(summary_records)
    csv_path = OUTPUT_RAW / "dataset_summary_output_new_s6.csv"
    df_summary.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # Đồng bộ sang doan/output_new_s6
    print(f"\n-> Đồng bộ kết quả sang {OUTPUT_MAIN} ...")
    OUTPUT_MAIN.mkdir(parents=True, exist_ok=True)
    subprocess.run(f'powershell -Command "Copy-Item -Path \'{OUTPUT_RAW}\\*\' -Destination \'{OUTPUT_MAIN}\' -Recurse -Force"', shell=True)

    # Đánh giá chất lượng metrics
    eval_script = CURRENT_DIR / "metrics" / "evaluate_metrics.py"
    if eval_script.exists():
        print("\n================================================================================")
        print("ĐÁNH GIÁ CHẤT LƯỢNG PANORAMA (PSNR, SSIM, BLUR) CHO OUTPUT_NEW_S6...")
        print("================================================================================")
        eval_csv = OUTPUT_RAW / "metrics_evaluation_output_new_s6.csv"
        eval_cmd = [
            sys.executable,
            str(eval_script),
            str(OUTPUT_RAW),
            "--dataset", str(DATASET_DIR),
            "--out", str(eval_csv)
        ]
        subprocess.run(eval_cmd, cwd=str(CURRENT_DIR))
        # Copy file csv đánh giá sang doan/output_new_s6
        subprocess.run(f'powershell -Command "Copy-Item \'{eval_csv}\' \'{OUTPUT_MAIN / eval_csv.name}\' -Force"', shell=True)

    print("\nHOÀN TẤT CHẠY TOÀN BỘ DATASET CHO STAGE 6 MULTI-BAND BLENDING!")

if __name__ == "__main__":
    main()
