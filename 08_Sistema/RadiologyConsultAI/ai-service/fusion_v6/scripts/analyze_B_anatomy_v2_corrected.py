from pathlib import Path
from collections import Counter
import csv
import json
import numpy as np
from PIL import Image
from ultralytics import YOLO

ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")
EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

DATA = EXP / "data" / "derived" / "fracture_detection_B_500pedia_v1"

MODEL = (
    ROOT / "models" / "anatomy_yolo"
    / "anatomy_yolov8s_seg_v2" / "weights" / "best.pt"
)

OLD_CSV = (
    EXP / "results" / "B_anatomy_v2_audit"
    / "B_anatomy_all.csv"
)

OUT = EXP / "results" / "B_anatomy_v2_corrected"
OUT.mkdir(parents=True, exist_ok=True)

IMAGES = DATA / "images" / "train"
LABELS = DATA / "labels" / "train"

assert MODEL.is_file(), f"Nerastas modelis: {MODEL}"
assert IMAGES.is_dir(), f"Nerastas vaizdu katalogas: {IMAGES}"
assert LABELS.is_dir(), f"Nerastas anotaciju katalogas: {LABELS}"
assert OLD_CSV.is_file(), f"Nerastas ankstesnis CSV: {OLD_CSV}"

ZONE_NAMES = {
    0: "Distal",
    1: "Proximal",
    2: "Shaft"
}

ZONES = ["Proximal", "Shaft", "Distal"]

print("=" * 75)
print("B RINKINIO ANATOMIJOS ANALIZE - PATAISYTOS KAUKIU KOORDINATES")
print("=" * 75)

model = YOLO(str(MODEL))

with OLD_CSV.open(
    encoding="utf-8-sig",
    newline=""
) as f:
    old_rows = list(csv.DictReader(f))

old_results = {}

for row in old_rows:
    if row["bbox_index"] != "":
        old_results[(row["image"], int(row["bbox_index"]))] = row


def load_boxes(path):
    boxes = []

    if not path.exists():
        return boxes

    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()

        if len(parts) != 5:
            continue

        try:
            values = list(map(float, parts))
        except ValueError:
            continue

        if (
            values[0] == 0
            and values[3] > 0
            and values[4] > 0
        ):
            boxes.append(values[1:])

    return boxes


def bbox_pixels(box, width, height):
    xc, yc, bw, bh = box

    x1 = max(0, int(np.floor((xc - bw / 2) * width)))
    y1 = max(0, int(np.floor((yc - bh / 2) * height)))

    x2 = min(width, int(np.ceil((xc + bw / 2) * width)))
    y2 = min(height, int(np.ceil((yc + bh / 2) * height)))

    return x1, y1, x2, y2


def classify(box, masks, width, height):
    x1, y1, x2, y2 = bbox_pixels(box, width, height)

    if x2 <= x1 or y2 <= y1:
        return "Uncertain", "invalid_bbox", {}, 0.0, True

    xc, yc, _, _ = box

    cx = min(width - 1, max(0, int(xc * width)))
    cy = min(height - 1, max(0, int(yc * height)))

    overlaps = {}
    center_zones = []

    for zone in ZONES:
        mask = masks[zone]

        crop = mask[y1:y2, x1:x2]

        overlaps[zone] = (
            float(crop.mean()) if crop.size else 0.0
        )

        if mask[cy, cx]:
            center_zones.append(zone)

    ranked = sorted(
        overlaps.items(),
        key=lambda item: item[1],
        reverse=True
    )

    best_zone, best_overlap = ranked[0]
    second_overlap = ranked[1][1]

    if len(center_zones) == 1:
        zone = center_zones[0]
        method = "center"

    elif best_overlap >= 0.05:
        zone = best_zone
        method = "overlap"

    else:
        zone = "Uncertain"
        method = "no_overlap"

    ambiguous = (
        zone == "Uncertain"
        or method != "center"
        or best_overlap < 0.05
        or (
            second_overlap > 0
            and best_overlap - second_overlap < 0.05
        )
    )

    return zone, method, overlaps, best_overlap, ambiguous


image_paths = sorted(
    p for p in IMAGES.iterdir()
    if p.suffix.lower() in {
        ".png", ".jpg", ".jpeg", ".bmp", ".webp"
    }
)

rows = []
counts = Counter()
methods = Counter()
changed = Counter()
errors = 0
positive_images = 0

for image_index, image_path in enumerate(image_paths, start=1):

    label_path = LABELS / f"{image_path.stem}.txt"
    boxes = load_boxes(label_path)

    # Analizuojame tik vaizdus, kuriuose yra luzio anotacija.
    if not boxes:
        continue

    positive_images += 1

    try:
        with Image.open(image_path) as image:
            width, height = image.size

        prediction = model.predict(
            source=str(image_path),
            imgsz=640,
            conf=0.25,
            retina_masks=True,
            verbose=False
        )[0]

        masks = {
            zone: np.zeros((height, width), dtype=bool)
            for zone in ZONES
        }

        if prediction.masks is not None:

            mask_data = prediction.masks.data.cpu().numpy()

            classes = (
                prediction.boxes.cls
                .cpu()
                .numpy()
                .astype(int)
            )

            for mask, cls in zip(mask_data, classes):

                if cls not in ZONE_NAMES:
                    continue

                if mask.shape != (height, width):
                    raise ValueError(
                        f"Mask shape {mask.shape} != "
                        f"image shape {(height, width)}"
                    )

                zone = ZONE_NAMES[cls]
                masks[zone] |= mask > 0.5

        for bbox_index, box in enumerate(boxes):

            zone, method, overlaps, score, review = classify(
                box, masks, width, height
            )

            old = old_results.get(
                (image_path.name, bbox_index), {}
            )

            old_zone = old.get("zone", "Missing")
            is_changed = old_zone != zone

            rows.append({
                "image": image_path.name,
                "bbox_index": bbox_index,
                "old_zone": old_zone,
                "new_zone": zone,
                "changed": is_changed,
                "method": method,
                "proximal_overlap": round(
                    overlaps["Proximal"], 6
                ),
                "shaft_overlap": round(
                    overlaps["Shaft"], 6
                ),
                "distal_overlap": round(
                    overlaps["Distal"], 6
                ),
                "best_overlap": round(score, 6),
                "review": review,
                "error": ""
            })

            counts[zone] += 1
            methods[method] += 1

            if is_changed:
                changed[(old_zone, zone)] += 1

    except Exception as exc:
        errors += 1

        for bbox_index, _ in enumerate(boxes):
            old = old_results.get(
                (image_path.name, bbox_index), {}
            )

            rows.append({
                "image": image_path.name,
                "bbox_index": bbox_index,
                "old_zone": old.get("zone", "Missing"),
                "new_zone": "Uncertain",
                "changed": "",
                "method": "error",
                "proximal_overlap": "",
                "shaft_overlap": "",
                "distal_overlap": "",
                "best_overlap": "",
                "review": True,
                "error": str(exc)
            })

            counts["Uncertain"] += 1
            methods["error"] += 1

    if image_index % 50 == 0 or image_index == len(image_paths):
        print(
            f"Patikrinta {image_index}/{len(image_paths)} "
            f"| Teigiami: {positive_images}"
        )


fields = [
    "image",
    "bbox_index",
    "old_zone",
    "new_zone",
    "changed",
    "method",
    "proximal_overlap",
    "shaft_overlap",
    "distal_overlap",
    "best_overlap",
    "review",
    "error"
]

def save_csv(path, data):
    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(data)


save_csv(
    OUT / "B_anatomy_corrected_all.csv",
    rows
)

review_rows = [
    row for row in rows
    if row["review"]
]

save_csv(
    OUT / "B_anatomy_corrected_review.csv",
    review_rows
)

changed_rows = [
    row for row in rows
    if row["changed"] is True
]

save_csv(
    OUT / "B_anatomy_changed_cases.csv",
    changed_rows
)

summary = {
    "total_images_in_train": len(image_paths),
    "positive_images": positive_images,
    "fracture_bbox_records": len(rows),
    "zones": dict(counts),
    "methods": dict(methods),
    "changed_records": len(changed_rows),
    "review_records": len(review_rows),
    "errors": errors
}

(OUT / "summary.json").write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n" + "=" * 75)
print("GALUTINE PATAISYTOS ANALIZES SUVESTINE")
print("=" * 75)

print("TRAIN vaizdai:", len(image_paths))
print("Teigiami vaizdai:", positive_images)
print("Luzio BBox irasai:", len(rows))

print("\nANATOMINES ZONOS:")
for zone in ZONES + ["Uncertain"]:
    print(f"{zone}: {counts[zone]}")

print("\nNUSTATYMO METODAI:")
for method, count in sorted(methods.items()):
    print(f"{method}: {count}")

print("\nPOKYCIAI:")
print("Pasikeite zonu:", len(changed_rows))
print("Papildomai perziureti:", len(review_rows))
print("Klaidos:", errors)

print("\nDAZNIAUSI ZONU POKYCIAI:")
for (old_zone, new_zone), count in changed.most_common(10):
    print(f"{old_zone} -> {new_zone}: {count}")

print("\nRezultatai:", OUT)
print("PRADINIAI DUOMENYS IR MODELIAI NEPAKEISTI.")
