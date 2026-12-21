from pathlib import Path
from collections import Counter
import csv
import json
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")
EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

DATA = EXP / "data" / "derived" / "fracture_detection_B_500pedia_v1"
MODEL = ROOT / "models" / "anatomy_yolo" / "anatomy_yolov8s_seg_v2" / "weights" / "best.pt"
OUT = EXP / "results" / "B_anatomy_v2_audit"

OUT.mkdir(parents=True, exist_ok=True)

IMAGES = DATA / "images" / "train"
LABELS = DATA / "labels" / "train"

assert IMAGES.exists(), f"Nerastas vaizdu katalogas: {IMAGES}"
assert LABELS.exists(), f"Nerastas anotaciju katalogas: {LABELS}"
assert MODEL.exists(), f"Nerastas anatomijos modelis: {MODEL}"

print("=" * 75)
print("B RINKINIO ANATOMINIU ZONU ANALIZE")
print("=" * 75)
print("Modelis:", MODEL)
print("Duomenys:", DATA)
print("Rezultatai:", OUT)

model = YOLO(str(MODEL))

ZONE_NAMES = {
    0: "Distal",
    1: "Proximal",
    2: "Shaft"
}

def load_boxes(label_path):
    boxes = []

    if not label_path.exists():
        return boxes

    with open(label_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) != 5:
                continue

            try:
                cls, xc, yc, bw, bh = map(float, parts)
            except ValueError:
                continue

            if cls != 0:
                continue

            if bw <= 0 or bh <= 0:
                continue

            boxes.append((xc, yc, bw, bh))

    return boxes


def bbox_to_pixels(box, width, height):
    xc, yc, bw, bh = box

    x1 = max(0, int((xc - bw / 2) * width))
    y1 = max(0, int((yc - bh / 2) * height))
    x2 = min(width, int(np.ceil((xc + bw / 2) * width)))
    y2 = min(height, int(np.ceil((yc + bh / 2) * height)))

    return x1, y1, x2, y2


def analyze_box(box, masks, width, height):
    x1, y1, x2, y2 = bbox_to_pixels(box, width, height)

    if x2 <= x1 or y2 <= y1:
        return "Uncertain", 0.0, {}, "invalid_bbox"

    cx = min(width - 1, max(0, int((x1 + x2) / 2)))
    cy = min(height - 1, max(0, int((y1 + y2) / 2)))

    scores = {}
    center_zones = []

    for zone in ZONE_NAMES.values():
        mask = masks.get(zone)

        if mask is None:
            scores[zone] = 0.0
            continue

        crop = mask[y1:y2, x1:x2]
        scores[zone] = float(crop.mean()) if crop.size else 0.0

        if mask[cy, cx]:
            center_zones.append(zone)

    best_zone = max(scores, key=scores.get)
    best_score = scores[best_zone]

    if len(center_zones) == 1:
        return center_zones[0], best_score, scores, "center"

    if best_score >= 0.05:
        return best_zone, best_score, scores, "overlap"

    return "Uncertain", best_score, scores, "no_overlap"


image_paths = sorted(
    p for p in IMAGES.iterdir()
    if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
)

rows = []
counts = Counter()
errors = 0

print(f"\nRasta vaizdu: {len(image_paths)}")

for index, image_path in enumerate(image_paths, start=1):

    try:
        label_path = LABELS / (image_path.stem + ".txt")
        boxes = load_boxes(label_path)

        if not boxes:
            rows.append({
                "image": image_path.name,
                "bbox_index": "",
                "zone": "Uncertain",
                "method": "missing_or_invalid_label",
                "overlap": 0.0,
                "distal_overlap": 0.0,
                "proximal_overlap": 0.0,
                "shaft_overlap": 0.0,
                "review": True
            })
            counts["Uncertain"] += 1
            continue

        with Image.open(image_path) as im:
            width, height = im.size

        results = model.predict(
            source=str(image_path),
            imgsz=640,
            conf=0.25,
            verbose=False
        )

        prediction = results[0]
        masks = {}

        if prediction.masks is not None and prediction.boxes is not None:

            mask_data = prediction.masks.data.cpu().numpy()
            classes = prediction.boxes.cls.cpu().numpy().astype(int)

            for zone in ZONE_NAMES.values():
                masks[zone] = np.zeros((height, width), dtype=bool)

            for mask, cls in zip(mask_data, classes):

                if cls not in ZONE_NAMES:
                    continue

                zone = ZONE_NAMES[cls]

                mask_image = Image.fromarray(
                    (mask * 255).astype(np.uint8)
                ).resize(
                    (width, height),
                    resample=Image.Resampling.NEAREST
                )

                masks[zone] |= np.asarray(mask_image) > 127

        for bbox_index, box in enumerate(boxes):

            zone, overlap, scores, method = analyze_box(
                box, masks, width, height
            )

            review = (
                zone == "Uncertain"
                or method != "center"
                or overlap < 0.05
            )

            rows.append({
                "image": image_path.name,
                "bbox_index": bbox_index,
                "zone": zone,
                "method": method,
                "overlap": round(overlap, 6),
                "distal_overlap": round(scores.get("Distal", 0), 6),
                "proximal_overlap": round(scores.get("Proximal", 0), 6),
                "shaft_overlap": round(scores.get("Shaft", 0), 6),
                "review": review
            })

            counts[zone] += 1

    except Exception as exc:
        errors += 1

        rows.append({
            "image": image_path.name,
            "bbox_index": "",
            "zone": "Uncertain",
            "method": f"error: {exc}",
            "overlap": 0.0,
            "distal_overlap": 0.0,
            "proximal_overlap": 0.0,
            "shaft_overlap": 0.0,
            "review": True
        })

        counts["Uncertain"] += 1

    if index % 25 == 0 or index == len(image_paths):
        print(f"Apdorota: {index}/{len(image_paths)}")


fields = [
    "image",
    "bbox_index",
    "zone",
    "method",
    "overlap",
    "distal_overlap",
    "proximal_overlap",
    "shaft_overlap",
    "review"
]

with open(OUT / "B_anatomy_all.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

review_rows = [r for r in rows if r["review"]]

with open(OUT / "B_anatomy_review.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(review_rows)

summary = {
    "total_images": len(image_paths),
    "total_bbox_records": len(rows),
    "errors": errors,
    "zones": dict(counts),
    "review_records": len(review_rows)
}

with open(OUT / "summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

zones = ["Proximal", "Shaft", "Distal", "Uncertain"]
values = [counts[z] for z in zones]

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(zones, values)

for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        str(value),
        ha="center"
    )

ax.set_title("B dataset: preliminary fracture anatomical zones")
ax.set_ylabel("Number of fracture records")
ax.set_ylim(0, max(values + [1]) * 1.15)

plt.tight_layout()
plt.savefig(OUT / "B_anatomy_distribution.png", dpi=300)
plt.close()

summary_text = f"""
B DATASET ANATOMY V2 AUDIT
=========================

Total images: {len(image_paths)}
Total bbox records: {len(rows)}

Proximal: {counts["Proximal"]}
Shaft: {counts["Shaft"]}
Distal: {counts["Distal"]}
Uncertain: {counts["Uncertain"]}

Errors: {errors}
Needs review: {len(review_rows)}

Output:
{OUT}
"""

(OUT / "summary.txt").write_text(summary_text, encoding="utf-8")

print(summary_text)
print("ANALIZE BAIGTA. PRADINIAI DUOMENYS IR MODELIAI NEPAKEISTI.")
