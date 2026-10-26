import csv
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

def render_keypoints(site="site_02", size="small"):
    dataset_dir = Path(f"../../data/dataset/standard/{site}/{size}")
    left_path = dataset_dir / "left.jpg"
    right_path = dataset_dir / "right.jpg"
    csv_path = Path(f"stage5_inliers_{site}_{size}.csv")

    if not left_path.exists() or not right_path.exists() or not csv_path.exists():
        print(f"Missing input files for {site}/{size}: left={left_path.exists()}, right={right_path.exists()}, csv={csv_path.exists()}")
        return

    imgA = Image.open(left_path).convert("RGB")
    imgB = Image.open(right_path).convert("RGB")
    wA, hA = imgA.size
    wB, hB = imgB.size

    inliers = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            inliers.append({
                "id": int(r["id"]),
                "xA": float(r["xA"]),
                "yA": float(r["yA"]),
                "xB": float(r["xB"]),
                "yB": float(r["yB"]),
                "err": float(r["error_px"])
            })

    # 1. Render Left Keypoints
    drawA = ImageDraw.Draw(imgA)
    r = 6 if size == "small" else (8 if size == "medium" else 12)
    for p in inliers:
        xa, ya = p["xA"], p["yA"]
        drawA.ellipse([xa - r, ya - r, xa + r, ya + r], fill=(0, 255, 100), outline=(0, 80, 0), width=2)
        drawA.text((xa + r + 2, ya - r), str(p["id"]), fill=(255, 255, 0))
    imgA.save(f"viz_stage5_kpts_left_{site}_{size}.jpg", quality=95)

    # 2. Render Right Keypoints
    drawB = ImageDraw.Draw(imgB)
    for p in inliers:
        xb, yb = p["xB"], p["yB"]
        drawB.ellipse([xb - r, yb - r, xb + r, yb + r], fill=(0, 255, 100), outline=(0, 80, 0), width=2)
        drawB.text((xb + r + 2, yb - r), str(p["id"]), fill=(255, 255, 0))
    imgB.save(f"viz_stage5_kpts_right_{site}_{size}.jpg", quality=95)

    # 3. Side-by-side with connection lines
    gap = 40
    combo_w = wA + wB + gap
    combo_h = max(hA, hB) + 60
    combo = Image.new("RGB", (combo_w, combo_h), (25, 25, 30))
    combo.paste(Image.open(left_path), (0, 60))
    combo.paste(Image.open(right_path), (wA + gap, 60))
    draw_c = ImageDraw.Draw(combo)

    # Title
    draw_c.text((20, 20), f"STAGE 5: {len(inliers)} INLIER KEYPOINTS MATCHED (LEFT <-> RIGHT) [{site}/{size}]", fill=(255, 255, 255))

    for p in inliers:
        xa, ya = p["xA"], p["yA"] + 60
        xb, yb = p["xB"] + wA + gap, p["yB"] + 60
        draw_c.line([(xa, ya), (xb, yb)], fill=(0, 255, 128), width=2)
        draw_c.ellipse([xa - r, ya - r, xa + r, ya + r], fill=(0, 255, 0), outline=(0, 100, 0))
        draw_c.ellipse([xb - r, yb - r, xb + r, yb + r], fill=(0, 255, 0), outline=(0, 100, 0))
        draw_c.text((xa - 15, ya - 15), str(p["id"]), fill=(255, 255, 0))
        draw_c.text((xb + 8, yb - 15), str(p["id"]), fill=(255, 255, 0))

    combo.save(f"viz_stage5_matches_{site}_{size}.jpg", quality=92)
    print(f"Generated viz_stage5_kpts_left_{site}_{size}.jpg, viz_stage5_kpts_right_{site}_{size}.jpg, viz_stage5_matches_{site}_{size}.jpg successfully.")

if __name__ == "__main__":
    site = sys.argv[1] if len(sys.argv) > 1 else "site_02"
    size = sys.argv[2] if len(sys.argv) > 2 else "small"
    render_keypoints(site, size)
