import os
import re
import sys
import subprocess
import csv
from pathlib import Path

DATASET_ROOT = Path(r"D:\University\fourth_year\LtSS\doan\data\dataset")
OUTPUT_ROOT = Path(r"D:\University\fourth_year\LtSS\doan\raw\output_mid")
EXE_PATH = Path(r"D:\University\fourth_year\LtSS\doan\raw\panorama-image-stitching\panorama_main.exe")

def parse_output(stdout_text):
    data = {
        "img_A_dim": "",
        "img_B_dim": "",
        "kpts_A": 0,
        "kpts_B": 0,
        "matches": 0,
        "stage1_ms": 0.0,
        "stage2_ms": 0.0,
        "stage3_ms": 0.0,
        "stage4_ms": 0.0,
        "stage5_ms": 0.0,
        "stage6_ms": 0.0,
        "total_time_ms": 0.0,
        "estimated_H": "",
        "out_dim": ""
    }
    
    # Image A loaded: 3840x2160 (3 channels)
    m = re.search(r"Image A loaded:\s*(\d+x\d+)", stdout_text)
    if m: data["img_A_dim"] = m.group(1)
    
    m = re.search(r"Image B loaded:\s*(\d+x\d+)", stdout_text)
    if m: data["img_B_dim"] = m.group(1)
    
    # Stage 1 (Preprocess): 88.120 ms
    m = re.search(r"Stage 1 \(Preprocess\):\s*([\d\.]+)\s*ms", stdout_text)
    if m: data["stage1_ms"] = float(m.group(1))
    
    # Stage 2 (Keypoints): 107.321 ms
    m = re.search(r"Stage 2 \(Keypoints\):\s*([\d\.]+)\s*ms", stdout_text)
    if m: data["stage2_ms"] = float(m.group(1))
    
    # -> Found 755 kpts in A, 547 kpts in B
    m = re.search(r"Found\s*(\d+)\s*kpts in A,\s*(\d+)\s*kpts in B", stdout_text)
    if m:
        data["kpts_A"] = int(m.group(1))
        data["kpts_B"] = int(m.group(2))
        
    # Stage 3 (Descriptors): 3.613 ms
    m = re.search(r"Stage 3 \(Descriptors\):\s*([\d\.]+)\s*ms", stdout_text)
    if m: data["stage3_ms"] = float(m.group(1))
    
    # Stage 4 (Matching): 46.888 ms
    m = re.search(r"Stage 4 \(Matching\):\s*([\d\.]+)\s*ms", stdout_text)
    if m: data["stage4_ms"] = float(m.group(1))
    
    # -> Found 379 matches
    m = re.search(r"Found\s*(\d+)\s*matches", stdout_text)
    if m: data["matches"] = int(m.group(1))
    
    # Stage 5 (RANSAC): 0.036 ms
    m = re.search(r"Stage 5 \(RANSAC\):\s*([\d\.]+)\s*ms", stdout_text)
    if m: data["stage5_ms"] = float(m.group(1))
    
    # Stage 6 (Warp/Blend): 694.008 ms
    m = re.search(r"Stage 6 \(Warp/Blend\):\s*([\d\.]+)\s*ms", stdout_text)
    if m: data["stage6_ms"] = float(m.group(1))
    
    # Total Pipeline Time (Run 1): 940.055 ms or AVERAGE END-TO-END TIME: 940.055 ms
    m = re.search(r"AVERAGE END-TO-END TIME:\s*([\d\.]+)\s*ms", stdout_text)
    if m: data["total_time_ms"] = float(m.group(1))
    elif (m := re.search(r"Total Pipeline Time.*:\s*([\d\.]+)\s*ms", stdout_text)):
        data["total_time_ms"] = float(m.group(1))
        
    # ESTIMATED_H: ...
    m = re.search(r"ESTIMATED_H:\s*([^\r\n]+)", stdout_text)
    if m: data["estimated_H"] = m.group(1).strip()
    
    # Saved panorama to ... (6174x2432 px)
    m = re.search(r"Saved panorama to [^\(]+\(([\d\w\s]+) px\)", stdout_text)
    if m: data["out_dim"] = m.group(1).strip()
    
    return data

def main():
    if not EXE_PATH.exists():
        print(f"Error: Executable not found at {EXE_PATH}")
        sys.exit(1)
        
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    csv_file = OUTPUT_ROOT / "benchmark_results.csv"
    
    pairs = []
    for left_path in DATASET_ROOT.rglob("left.jpg"):
        pair_dir = left_path.parent
        right_path = pair_dir / "right.jpg"
        if right_path.exists():
            rel_dir = pair_dir.relative_to(DATASET_ROOT)
            pairs.append((rel_dir, left_path, right_path))
            
    # Sort pairs alphabetically for clean ordering
    pairs.sort(key=lambda x: str(x[0]))
    print(f"Found {len(pairs)} image pairs to process.")
    
    fieldnames = [
        "category", "site", "scale", "relative_path",
        "img_A_dim", "img_B_dim", "out_dim",
        "kpts_A", "kpts_B", "matches",
        "stage1_ms", "stage2_ms", "stage3_ms", "stage4_ms", "stage5_ms", "stage6_ms",
        "total_time_ms", "estimated_H", "output_image", "status"
    ]
    
    results = []
    
    for idx, (rel_dir, left_p, right_p) in enumerate(pairs, 1):
        parts = rel_dir.parts
        category = parts[0] if len(parts) > 0 else ""
        site = parts[1] if len(parts) > 1 else ""
        scale = parts[2] if len(parts) > 2 else ""
        
        target_out_dir = OUTPUT_ROOT / rel_dir
        target_out_dir.mkdir(parents=True, exist_ok=True)
        out_image_path = target_out_dir / "panorama.jpg"
        
        print(f"\n[{idx}/{len(pairs)}] Processing: {rel_dir} ...")
        cmd = [
            str(EXE_PATH),
            str(left_p),
            str(right_p),
            str(out_image_path),
            "--version", "0",
            "--runs", "1"
        ]
        
        try:
            res = subprocess.run(
                cmd,
                cwd=str(EXE_PATH.parent),
                capture_output=True,
                text=True,
                timeout=120
            )
            stdout = res.stdout
            status = "SUCCESS" if res.returncode == 0 else f"FAILED(code={res.returncode})"
            if res.returncode != 0:
                print(f"    Warning: Process exited with code {res.returncode}")
                if res.stderr:
                    print(f"    Stderr: {res.stderr[:200]}")
            else:
                print(f"    Done -> Saved: {out_image_path}")
                
            metrics = parse_output(stdout)
            row = {
                "category": category,
                "site": site,
                "scale": scale,
                "relative_path": str(rel_dir).replace("\\", "/"),
                "img_A_dim": metrics["img_A_dim"],
                "img_B_dim": metrics["img_B_dim"],
                "out_dim": metrics["out_dim"],
                "kpts_A": metrics["kpts_A"],
                "kpts_B": metrics["kpts_B"],
                "matches": metrics["matches"],
                "stage1_ms": metrics["stage1_ms"],
                "stage2_ms": metrics["stage2_ms"],
                "stage3_ms": metrics["stage3_ms"],
                "stage4_ms": metrics["stage4_ms"],
                "stage5_ms": metrics["stage5_ms"],
                "stage6_ms": metrics["stage6_ms"],
                "total_time_ms": metrics["total_time_ms"],
                "estimated_H": metrics["estimated_H"],
                "output_image": str(out_image_path.relative_to(OUTPUT_ROOT)).replace("\\", "/"),
                "status": status
            }
            results.append(row)
            print(f"    Timing: S1={row['stage1_ms']}ms, S2={row['stage2_ms']}ms, S3={row['stage3_ms']}ms, S4={row['stage4_ms']}ms, S5={row['stage5_ms']}ms, S6={row['stage6_ms']}ms | Total={row['total_time_ms']}ms")
            
            # Flush CSV after every pair so results are saved progressively
            with open(csv_file, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(results)
                
        except Exception as e:
            print(f"    Error running pair {rel_dir}: {e}")
            row = {
                "category": category,
                "site": site,
                "scale": scale,
                "relative_path": str(rel_dir).replace("\\", "/"),
                "status": f"ERROR({e})"
            }
            results.append(row)
            
    print(f"\n==========================================")
    print(f"Benchmark completed! All results saved to: {csv_file}")
    print(f"==========================================")

if __name__ == "__main__":
    main()
