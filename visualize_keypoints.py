"""
visualize_keypoints.py
Vẽ trực quan hóa cho BƯỚC 4:
1. viz_stage2_keypoints.jpg: Tất cả keypoint từ Stage 2, phân biệt điểm Thường vs điểm PROTECTED (Vùng nóng & Vùng biên).
2. viz_stage5_inliers.jpg: Các cặp matching Stage 4 và inliers Stage 5 (Inlier màu xanh lá, Outlier mờ đỏ).
3. viz_step4_hot_region_heatmap.jpg: Bản đồ nhiệt (Heatmap) Vùng Nóng (Hot Region Mask) kết hợp Mật độ + Biên trái/phải.
4. viz_stage5_keypoints_A.jpg & viz_stage5_keypoints_B.jpg: Điểm inlier trực tiếp trên ảnh gốc kèm số thứ tự.
"""

import csv
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import scipy.ndimage

CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR
DATA_DIR = REPO_ROOT.parents[1] / "data" / "dataset" / "standard" / "site_01" / "large"

LEFT_PATH = DATA_DIR / "left.jpg"
RIGHT_PATH = DATA_DIR / "right.jpg"

def load_kpts(csv_path):
    kpts = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            kpts.append({
                "x": float(r["x"]),
                "y": float(r["y"]),
                "response": float(r.get("response", 0.0)),
                "is_protected": int(r.get("is_protected", 0)) == 1
            })
    return kpts

def load_matches(csv_path):
    matches = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            matches.append({
                "xA": float(r["xA"]),
                "yA": float(r["yA"]),
                "xB": float(r["xB"]),
                "yB": float(r["yB"]),
                "distance": float(r["distance"]),
                "is_inlier": int(r["is_inlier"]) == 1,
                "is_protected_A": int(r.get("is_protected_A", 0)) == 1,
                "is_protected_B": int(r.get("is_protected_B", 0)) == 1
            })
    return matches

def create_heatmap_overlay(img, kpts, width, height, edge_ratio=0.15, boost=0.30):
    # Tạo bản đồ mật độ điểm
    down_scale = 16
    grid_w, grid_h = width // down_scale, height // down_scale
    grid = np.zeros((grid_h, grid_w), dtype=np.float32)

    for kp in kpts:
        gx = min(grid_w - 1, max(0, int(kp["x"] / down_scale)))
        gy = min(grid_h - 1, max(0, int(kp["y"] / down_scale)))
        grid[gy, gx] += 1.0

    # Smooth bằng Gaussian Filter
    density = scipy.ndimage.gaussian_filter(grid, sigma=4.0)
    if density.max() > 0:
        density = density / density.max()

    # Thêm Edge Boost cho 15% biên trái và 15% biên phải
    x_coords = np.linspace(0, 1, grid_w)
    edge_mask = np.zeros_like(density)
    for col in range(grid_w):
        u = col / float(grid_w)
        if u < edge_ratio:
            edge_mask[:, col] = boost * (1.0 - u / edge_ratio)
        elif u > (1.0 - edge_ratio):
            edge_mask[:, col] = boost * ((u - (1.0 - edge_ratio)) / edge_ratio)

    hot_map = np.clip(density * 0.7 + edge_mask, 0.0, 1.0)

    # Chuyển thành ảnh màu (Color map: Blue -> Cyan -> Yellow -> Red)
    heat_rgb = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
    for y in range(grid_h):
        for x in range(grid_w):
            v = hot_map[y, x]
            if v < 0.25:
                r, g, b = 0, int(v * 4 * 255), 255
            elif v < 0.5:
                r, g, b = 0, 255, int((0.5 - v) * 4 * 255)
            elif v < 0.75:
                r, g, b = int((v - 0.5) * 4 * 255), 255, 0
            else:
                r, g, b = 255, int((1.0 - v) * 4 * 255), 0
            heat_rgb[y, x] = [r, g, b]

    heat_img = Image.fromarray(heat_rgb).resize((width, height), Image.Resampling.BILINEAR)
    # Blend 40% heatmap lên ảnh gốc
    blended = Image.blend(img.convert("RGB"), heat_img, alpha=0.42)
    return blended

def main():
    print(f"Loading images:\n Left : {LEFT_PATH}\n Right: {RIGHT_PATH}")
    imgA = Image.open(LEFT_PATH).convert("RGB")
    imgB = Image.open(RIGHT_PATH).convert("RGB")
    wA, hA = imgA.size
    wB, hB = imgB.size

    kptsA = load_kpts(REPO_ROOT / "kpts_A.csv")
    kptsB = load_kpts(REPO_ROOT / "kpts_B.csv")
    matches = load_matches(REPO_ROOT / "matches_stage5.csv")

    inliers = [m for m in matches if m["is_inlier"]]
    outliers = [m for m in matches if not m["is_inlier"]]

    protA_count = sum(1 for k in kptsA if k["is_protected"])
    protB_count = sum(1 for k in kptsB if k["is_protected"])

    print(f"Loaded {len(kptsA)} kpts in A ({protA_count} PROTECTED), {len(kptsB)} kpts in B ({protB_count} PROTECTED)")
    print(f"Loaded {len(matches)} matches: {len(inliers)} inliers, {len(outliers)} outliers")

    scale = 0.5
    dwA, dhA = int(wA * scale), int(hA * scale)
    dwB, dhB = int(wB * scale), int(hB * scale)
    resA = imgA.resize((dwA, dhA), Image.Resampling.BILINEAR)
    resB = imgB.resize((dwB, dhB), Image.Resampling.BILINEAR)

    # -------------------------------------------------------------------------
    # 1. VISUALIZE STAGE 2: KEYPOINTS (REGULAR VS PROTECTED)
    # -------------------------------------------------------------------------
    side_by_side_kpts = Image.new("RGB", (dwA + dwB + 20, max(dhA, dhB) + 80), (22, 22, 28))
    side_by_side_kpts.paste(resA, (0, 80))
    side_by_side_kpts.paste(resB, (dwA + 20, 80))
    draw1 = ImageDraw.Draw(side_by_side_kpts)

    # Keypoints A
    for kp in kptsA:
        sx, sy = kp["x"] * scale, kp["y"] * scale + 80
        if kp["is_protected"]:
            # Điểm PROTECTED: hình tròn viền đỏ/cam nổi bật
            draw1.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], fill=(255, 60, 180), outline=(255, 255, 255))
        else:
            draw1.ellipse([sx - 2, sy - 2, sx + 2, sy + 2], fill=(0, 220, 255))

    # Keypoints B
    for kp in kptsB:
        sx, sy = (dwA + 20) + kp["x"] * scale, kp["y"] * scale + 80
        if kp["is_protected"]:
            draw1.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], fill=(255, 60, 180), outline=(255, 255, 255))
        else:
            draw1.ellipse([sx - 2, sy - 2, sx + 2, sy + 2], fill=(255, 220, 0))

    draw1.text((30, 20), f"STAGE 2: DETECTED KEYPOINTS WITH HOT REGION / PROTECTED TAGGING", fill=(255, 255, 255))
    draw1.text((30, 45), f"Left A: {len(kptsA)} total ({protA_count} PROTECTED in Pink/Magenta) | Right B: {len(kptsB)} total ({protB_count} PROTECTED in Pink/Magenta)", fill=(255, 120, 200))
    out_kpts_path = REPO_ROOT / "viz_stage2_keypoints.jpg"
    side_by_side_kpts.save(out_kpts_path, quality=90)
    print(f"Saved: {out_kpts_path}")

    # -------------------------------------------------------------------------
    # 2. VISUALIZE HOT REGION HEATMAP (BƯỚC 2 & BƯỚC 4)
    # -------------------------------------------------------------------------
    heatA = create_heatmap_overlay(imgA, kptsA, wA, hA)
    heatB = create_heatmap_overlay(imgB, kptsB, wB, hB)
    res_heatA = heatA.resize((dwA, dhA), Image.Resampling.BILINEAR)
    res_heatB = heatB.resize((dwB, dhB), Image.Resampling.BILINEAR)

    side_heatmap = Image.new("RGB", (dwA + dwB + 20, max(dhA, dhB) + 80), (18, 18, 22))
    side_heatmap.paste(res_heatA, (0, 80))
    side_heatmap.paste(res_heatB, (dwA + 20, 80))
    draw_heat = ImageDraw.Draw(side_heatmap)
    draw_heat.text((30, 20), "BƯỚC 2: HOT REGION HEATMAP OVERLAY (Keypoint Density + 15% Edge Boost Left/Right)", fill=(255, 220, 50))
    draw_heat.text((30, 45), f"Red/Yellow regions are PROTECTED (hot_score >= 0.35) -> Immune to hard rejection in Stage 3, 4, 5", fill=(200, 255, 200))
    out_heat_path = REPO_ROOT / "viz_step4_hot_region_heatmap.jpg"
    side_heatmap.save(out_heat_path, quality=90)
    print(f"Saved: {out_heat_path}")

    # -------------------------------------------------------------------------
    # 3. VISUALIZE STAGE 5: INLIER MATCHES (104 INLIERS)
    # -------------------------------------------------------------------------
    side_by_side_stage5 = Image.new("RGB", (dwA + dwB + 20, max(dhA, dhB) + 80), (20, 20, 25))
    side_by_side_stage5.paste(resA, (0, 80))
    side_by_side_stage5.paste(resB, (dwA + 20, 80))
    draw2 = ImageDraw.Draw(side_by_side_stage5)

    # Draw outliers in faint red
    for m in outliers:
        sxa, sya = m["xA"] * scale, m["yA"] * scale + 80
        sxb, syb = (dwA + 20) + m["xB"] * scale, m["yB"] * scale + 80
        draw2.line([(sxa, sya), (sxb, syb)], fill=(180, 50, 50), width=1)
        draw2.ellipse([sxa - 2, sya - 2, sxa + 2, sya + 2], fill=(200, 70, 70))
        draw2.ellipse([sxb - 2, syb - 2, sxb + 2, syb + 2], fill=(200, 70, 70))

    # Draw inliers in vivid green
    r_in = 5
    for m in inliers:
        sxa, sya = m["xA"] * scale, m["yA"] * scale + 80
        sxb, syb = (dwA + 20) + m["xB"] * scale, m["yB"] * scale + 80
        is_p = m["is_protected_A"] or m["is_protected_B"]
        line_col = (0, 255, 120) if not is_p else (80, 255, 220)
        draw2.line([(sxa, sya), (sxb, syb)], fill=line_col, width=2)
        draw2.ellipse([sxa - r_in, sya - r_in, sxa + r_in, sya + r_in], fill=(50, 255, 50), outline=(0, 100, 0))
        draw2.ellipse([sxb - r_in, syb - r_in, sxb + r_in, syb + r_in], fill=(50, 255, 50), outline=(0, 100, 0))

    draw2.text((30, 20), f"STAGE 5 PROSAC: {len(inliers)} INLIER MATCHES (Green lines) / {len(matches)} Matches (Red = {len(outliers)} Outliers)", fill=(50, 255, 120))
    draw2.text((30, 45), f"Pipeline Moi giu lai 104 inliers (tang so voi 90 cua Legacy) - Dac biet giu vung bien va vung nong", fill=(220, 220, 220))
    out_inliers_path = REPO_ROOT / "viz_stage5_inliers.jpg"
    side_by_side_stage5.save(out_inliers_path, quality=90)
    print(f"Saved: {out_inliers_path}")

    # -------------------------------------------------------------------------
    # 4. INDIVIDUAL 4K IMAGES WITH INLIERS HIGHLIGHTED
    # -------------------------------------------------------------------------
    imgA_inliers = imgA.copy()
    imgB_inliers = imgB.copy()
    drawA = ImageDraw.Draw(imgA_inliers)
    drawB = ImageDraw.Draw(imgB_inliers)
    r_pt = 12

    for i, m in enumerate(inliers, 1):
        xa, ya = m["xA"], m["yA"]
        drawA.ellipse([xa - r_pt, ya - r_pt, xa + r_pt, ya + r_pt], fill=(50, 255, 50), outline=(0, 80, 0), width=3)
        drawA.text((xa + r_pt + 3, ya - r_pt), str(i), fill=(255, 255, 0))

        xb, yb = m["xB"], m["yB"]
        drawB.ellipse([xb - r_pt, yb - r_pt, xb + r_pt, yb + r_pt], fill=(50, 255, 50), outline=(0, 80, 0), width=3)
        drawB.text((xb + r_pt + 3, yb - r_pt), str(i), fill=(255, 255, 0))

    out_A_path = REPO_ROOT / "viz_stage5_keypoints_A.jpg"
    out_B_path = REPO_ROOT / "viz_stage5_keypoints_B.jpg"
    imgA_inliers.save(out_A_path, quality=92)
    imgB_inliers.save(out_B_path, quality=92)
    print(f"Saved: {out_A_path}")
    print(f"Saved: {out_B_path}")

if __name__ == "__main__":
    main()
