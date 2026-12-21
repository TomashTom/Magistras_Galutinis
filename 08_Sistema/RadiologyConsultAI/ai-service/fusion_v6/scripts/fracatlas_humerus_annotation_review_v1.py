from pathlib import Path
import csv
import math
import hashlib
from collections import Counter
from PIL import Image, ImageDraw, ImageFont

EXP = Path.cwd() / "Magistras_Naujas_Nepriklausomas_Tyrimas"

ATLAS = EXP / "data/external/FracAtlas/extracted/FracAtlas"

AUDIT = (
    EXP / "results/dataset_audit"
    / "fracatlas_shoulder_screen_v1"
    / "fracatlas_shoulder_candidates.csv"
)

OUT = (
    EXP / "results/dataset_audit"
    / "fracatlas_humerus_annotation_review_v1"
)

if OUT.exists():
    raise SystemExit(
        f"STOP: katalogas jau egzistuoja: {OUT}\n"
        "Ankstesniu rezultatu neperrasome."
    )

with AUDIT.open("r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

# PATAISYMAS: naudojame audit_status, o ne review_status.
selected = sorted(
    [
        r for r in rows
        if r["audit_status"].strip() == "REVIEW_POSITIVE_HUMERUS"
    ],
    key=lambda r: r["image_id"]
)

if len(selected) != 42:
    raise SystemExit(
        f"STOP: tiketasi 42 kandidatu, rasta {len(selected)}."
    )

print("=" * 65)
print("FRACATLAS - 42 TEIGIAMU KANDIDATU PERZIURA")
print("=" * 65)
print("Atrinkta:", len(selected))

OUT.mkdir(parents=True, exist_ok=False)
SHEETS = OUT / "review_sheets"
SHEETS.mkdir()

def get_font(size):
    for name in [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf"
    ]:
        if Path(name).exists():
            return ImageFont.truetype(name, size)
    return ImageFont.load_default()

FONT = get_font(24)
SMALL = get_font(17)

def read_boxes(label_path):
    boxes = []
    issues = []

    if not label_path.is_file():
        return boxes, ["MISSING_LABEL"]

    for i, line in enumerate(
        label_path.read_text(encoding="utf-8-sig").splitlines(), 1
    ):
        line = line.strip()
        if not line:
            continue

        parts = line.split()

        if len(parts) != 5:
            issues.append(f"INVALID_LINE_{i}")
            continue

        try:
            values = [float(x) for x in parts]
            cls, x, y, w, h = values

            if not all(math.isfinite(v) for v in values):
                raise ValueError("nonfinite")

            if cls != 0:
                issues.append(f"CLASS_{cls}_LINE_{i}")

            if not (
                0 <= x <= 1 and 0 <= y <= 1
                and 0 < w <= 1 and 0 < h <= 1
            ):
                issues.append(f"INVALID_COORD_LINE_{i}")
                continue

            x1, y1 = x - w / 2, y - h / 2
            x2, y2 = x + w / 2, y + h / 2

            if min(x1, y1) < -1e-5 or max(x2, y2) > 1 + 1e-5:
                issues.append(f"OUTSIDE_IMAGE_LINE_{i}")
                continue

            boxes.append((x1, y1, x2, y2))

        except Exception:
            issues.append(f"PARSE_ERROR_LINE_{i}")

    if not boxes:
        issues.append("NO_VALID_BOXES")

    return boxes, issues

cards = []
records = []

for index, row in enumerate(selected, 1):
    image_id = row["image_id"]

    image_path = ATLAS / "images/Fractured" / image_id

    label_path = (
        ATLAS / "Annotations/YOLO"
        / (Path(image_id).stem + ".txt")
    )

    boxes, issues = read_boxes(label_path)

    card = Image.new("RGB", (850, 730), "white")
    draw = ImageDraw.Draw(card)

    draw.text((20, 15), image_id, font=FONT, fill="black")
    draw.text(
        (20, 55),
        f"Anotacijos: {len(boxes)}",
        font=SMALL,
        fill="black"
    )

    sha = ""

    try:
        sha = hashlib.sha256(image_path.read_bytes()).hexdigest()

        with Image.open(image_path) as source:
            source.load()
            image = source.convert("RGB")

        iw, ih = image.size

        painter = ImageDraw.Draw(image)

        for j, (x1, y1, x2, y2) in enumerate(boxes, 1):
            box = (
                round(x1 * iw),
                round(y1 * ih),
                round(x2 * iw),
                round(y2 * ih)
            )

            painter.rectangle(
                box,
                outline="red",
                width=max(3, min(iw, ih) // 150)
            )

            painter.text(
                (box[0] + 5, max(0, box[1] - 25)),
                str(j),
                fill="red",
                stroke_width=2,
                stroke_fill="white"
            )

        image.thumbnail((810, 585), Image.Resampling.LANCZOS)

        x = (850 - image.width) // 2
        y = 95 + (585 - image.height) // 2

        card.paste(image, (x, y))

    except Exception as exc:
        issues.append(f"IMAGE_ERROR: {exc}")

        draw.text(
            (30, 200),
            "VAIZDO KLAIDA",
            font=FONT,
            fill="red"
        )

    if issues:
        draw.text(
            (20, 695),
            "; ".join(issues)[:100],
            font=SMALL,
            fill="red"
        )

    cards.append(card)

    records.append({
        "image_id": image_id,
        "sha256": sha,
        "image_path": str(image_path),
        "label_path": str(label_path),
        "box_count": len(boxes),
        "technical_status": "REVIEW" if issues else "OK",
        "technical_issues": "; ".join(issues),
        "humerus_visible": "",
        "fracture_in_humerus": "",
        "annotation_correct": "",
        "same_patient_or_study_review": "",
        "final_decision": "PENDING_REVIEW",
        "review_notes": ""
    })

    print(
        f"[{index:02d}/42] {image_id} "
        f"| BBox={len(boxes)} "
        f"| klaidos={len(issues)}"
    )

for start in range(0, len(cards), 4):
    sheet = Image.new("RGB", (1740, 1500), "#e8e8e8")

    for j, card in enumerate(cards[start:start + 4]):
        x = 15 + (j % 2) * 870
        y = 15 + (j // 2) * 745
        sheet.paste(card, (x, y))

    number = start // 4 + 1

    output = SHEETS / f"sheet_{number:02d}.jpg"
    sheet.save(output, quality=94, subsampling=0)

    print("Sukurta:", output.name)

csv_path = OUT / "fracatlas_42_humerus_review.csv"

with csv_path.open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
    writer.writeheader()
    writer.writerows(records)

counts = Counter(r["technical_status"] for r in records)

print("\n" + "=" * 65)
print("BAIGTA")
print("=" * 65)

print("Teigiami kandidatai:", len(records))
print("Techniskai tvarkingi:", counts["OK"])
print("Reikalauja papildomos perziuros:", counts["REVIEW"])
print("Perziuros lapai:", len(cards) // 4 + (len(cards) % 4 > 0))
print("Rezultatu katalogas:", OUT)

print("\nAnkstesni duomenys ir modeliai nepakeisti.")
