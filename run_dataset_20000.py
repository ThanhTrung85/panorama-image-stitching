"""
run_dataset_20000.py
--------------------
Chạy toàn bộ dataset (15 cặp ảnh) với cấu hình MAX_KEYPOINTS = 20,000.
Lưu kết quả vào output_20000_kp (cả ở thư mục gốc doan/ và doan/raw/).
Đánh giá chất lượng bằng evaluate_metrics.py.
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

OUTPUT_DIRS = [
    CURRENT_DIR / "output_20000_kp",
    CURRENT_DIR.parent / "output_20000_kp",
    CURRENT_DIR.parents[1] / "output_20000_kp"
]

def main():
    if not EXE_PATH.exists():
        print(f"Error: {EXE_PATH} khong ton tai!")
        sys.exit(1)

    # Tìm tất cả các cặp ảnh trong dataset
    pairs = []
    for left_file in sorted(DATASET_DIR.rglob("left.jpg")):
        pair_dir = left_file.parent
        right_file = pair_dir / "right.jpg"
        if right_file.exists():
            rel_dir = pair_dir.relative_to(DATASET_DIR)
            pairs.append((rel_dir, left_file, right_file))

    print(f"================================================================================")
    print(f"CHẠY DATASET TỔNG CỘNG: {len(pairs)} CẶP ẢNH (MAX_KEYPOINTS = 20,000)")
    print(f"Dataset root: {DATASET_DIR}")
    print(f"================================================================================\n")

    summary_records = []

    for idx, (rel_dir, left_path, right_path) in enumerate(pairs, 1):
        print(f"[{idx}/{len(pairs)}] Đang xử lý: {rel_dir} ...")
        
        # Thư mục đích chính
        target_dir = CURRENT_DIR / "output_20000_kp" / rel_dir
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
        
        # Parse output logs
        output_text = proc.stdout
        kpts_A = 0
        kpts_B = 0
        matches = 0
        inliers = 0
        canvas_dim = "N/A"
        
        for line in output_text.splitlines():
            if "Stage 2  Keypoints A / B" in line:
                parts = line.split(":")[-1].strip().split("/")
                if len(parts) == 2:
                    kpts_A = int(parts[0].strip())
                    kpts_B = int(parts[1].strip())
            elif "Stage 4  Matches" in line:
                matches = int(line.split(":")[-1].strip())
            elif "Stage 5  Inlier keypoints" in line:
                inliers = int(line.split(":")[1].split("(")[0].strip())
            elif "Kich thuoc Canvas Panorama" in line:
                canvas_dim = line.split(":")[-1].strip()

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
            "status": "SUCCESS" if proc.returncode == 0 and out_pano.exists() else "FAILED"
        })

    # Lưu bảng tổng hợp kết quả chạy
    df_summary = pd.DataFrame(summary_records)
    csv_path = CURRENT_DIR / "output_20000_kp" / "dataset_summary_20000_kp.csv"
    df_summary.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n-> Đã lưu bảng tổng hợp: {csv_path}")

    # Đồng bộ sang các thư mục output khác theo yêu cầu người dùng
    for out_root in OUTPUT_DIRS:
        if out_root != CURRENT_DIR / "output_20000_kp":
            out_root.mkdir(parents=True, exist_ok=True)
            print(f"-> Đồng bộ sang: {out_root}")
            subprocess.run(f'powershell -Command "Copy-Item -Path \'{CURRENT_DIR / "output_20000_kp"}\\*\' -Destination \'{out_root}\' -Recurse -Force"', shell=True)

    # Chạy evaluate_metrics.py nếu có
    eval_script = CURRENT_DIR / "metrics" / "evaluate_metrics.py"
    if eval_script.exists():
        print(f"\n================================================================================")
        print("ĐÁNH GIÁ CHẤT LƯỢNG PANORAMA (PSNR, SSIM, BLUR)...")
        print(f"================================================================================")
        eval_cmd = [
            sys.executable,
            str(eval_script),
            str(CURRENT_DIR / "output_20000_kp"),
            "--dataset", str(DATASET_DIR),
            "--out", str(CURRENT_DIR / "output_20000_kp" / "metrics_evaluation_20000_kp.csv")
        ]
        subprocess.run(eval_cmd, cwd=str(CURRENT_DIR))

    print("\nHOÀN TẤT CHẠY TOÀN BỘ DATASET VỚI 20,000 KEYPOINTS!")

if __name__ == "__main__":
    main()
