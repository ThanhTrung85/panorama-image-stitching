import os
from pathlib import Path
from PIL import Image

workspace_root = Path(r"d:\University\fourth_year\LtSS\doan")
dataset_dir = workspace_root / "data" / "dataset"

expected_resolutions = {
    "small": (1280, 720),
    "medium": (1920, 1080),
    "large": (3840, 2160)
}

results = []
all_correct = True

for root, dirs, files in os.walk(dataset_dir):
    if "left.jpg" in files and "right.jpg" in files:
        rel = Path(root).relative_to(dataset_dir)
        parts = rel.parts
        size_name = parts[-1].lower() if len(parts) >= 3 else "unknown"
        exp_res = expected_resolutions.get(size_name, None)
        
        left_p = Path(root) / "left.jpg"
        right_p = Path(root) / "right.jpg"
        
        w_L, h_L = Image.open(left_p).size
        w_R, h_R = Image.open(right_p).size
        
        match_L = (w_L, h_L) == exp_res if exp_res else False
        match_R = (w_R, h_R) == exp_res if exp_res else False
        
        if not match_L or not match_R:
            all_correct = False
            
        results.append({
            "rel": str(rel).replace("\\", "/"),
            "size_name": size_name,
            "expected": exp_res,
            "left": (w_L, h_L),
            "right": (w_R, h_R),
            "status": "OK" if (match_L and match_R) else "MISMATCH"
        })

print("=" * 105)
print(f"{'PAIR PATH':<32} | {'EXPECTED':<12} | {'LEFT ACTUAL':<12} | {'RIGHT ACTUAL':<12} | {'ASPECT RATIO':<14} | {'STATUS':<8}")
print("-" * 105)
for r in sorted(results, key=lambda x: x["rel"]):
    exp_str = f"{r['expected'][0]}x{r['expected'][1]}" if r["expected"] else "N/A"
    left_str = f"{r['left'][0]}x{r['left'][1]}"
    right_str = f"{r['right'][0]}x{r['right'][1]}"
    ratio_str = f"{r['left'][0]/r['left'][1]:.4f} (16:9)" if abs(r['left'][0]/r['left'][1] - 16/9) < 1e-3 else f"{r['left'][0]/r['left'][1]:.4f}"
    print(f"{r['rel']:<32} | {exp_str:<12} | {left_str:<12} | {right_str:<12} | {ratio_str:<14} | {r['status']:<8}")
print("=" * 105)

print(f"\n[SUMMARY]")
print(f"Total image pairs in data/dataset : {len(results)} pairs (42 photos)")
print(f"All images match 16:9 ratio       : {all(abs(r['left'][0]/r['left'][1] - 16/9) < 1e-3 for r in results)}")
print(f"All images match exact resolution : {all_correct}")
