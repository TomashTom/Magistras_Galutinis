from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from collections import Counter
import csv
import math
import os

EXP = Path(__file__).resolve().parent

SPLITS = EXP / "data/splits/classification_v5_mixed_v2"

LABELS = EXP / "data/annotations_v5_bonefract_bbox/labels"

OUT = EXP / "results/detection_v5_bbox_review/visual_audit"

if OUT.exists():
    raise RuntimeError(
        "Vizualinio audito katalogas jau egzistuoja: "
        + str(OUT)
    )

def load(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

items = []

for split in ["train", "val"]:
    for row in load(SPLITS / f"{split}.csv"):
        if (
            row["previous_split"].strip().lower() == "v5_manual_review"
            and row["source"].strip().lower() == "bonefract"
            and row["class_id"].strip() == "1"
        ):
            items.append({
                "sha": row["sha256"].strip().lower(),
                "path": Path(row["image_path"]),
                "split": split.upper()
            })

items.sort(key=lambda x: (x["split"], x["sha"]))

if len(items) != 216:
    raise RuntimeError(
        f"Tiketasi 216 vaizdu, rasta {len(items)}"
    )

CELL_W = 450
CELL_H = 390

COLS = 3
ROWS = 4

PER_PAGE = COLS * ROWS

PAGES = math.ceil(len(items) / PER_PAGE)

try:
    FONT = ImageFont.truetype("arial.ttf", 17)
    FONT_SMALL = ImageFont.truetype("arial.ttf", 14)
except OSError:
    FONT = ImageFont.load_default()
    FONT_SMALL = ImageFont.load_default()

OUT.mkdir(parents=True, exist_ok=False)

total_boxes = 0
warnings = []

print("=" * 80)
print("V5 - BBOX VIZUALINIS AUDITAS")
print("=" * 80)

print("Vaizdai:", len(items))
print("Puslapiai:", PAGES)
print("Vaizdu viename puslapyje:", PER_PAGE)

for page_index in range(PAGES):

    sheet = Image.new(
        "RGB",
        (COLS * CELL_W, ROWS * CELL_H),
        "#252a30"
    )

    draw = ImageDraw.Draw(sheet)

    batch = items[
        page_index * PER_PAGE:
        (page_index + 1) * PER_PAGE
    ]

    for local_index, item in enumerate(batch):

        col = local_index % COLS
        row = local_index // COLS

        left = col * CELL_W
        top = row * CELL_H

        image_path = item["path"]
        label_path = LABELS / f"{item['sha']}.txt"

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        if not label_path.is_file():
            raise FileNotFoundError(label_path)

        image = Image.open(image_path).convert("RGB")
        iw, ih = image.size

        lines = [
            x.strip()
            for x in label_path.read_text(
                encoding="utf-8-sig"
            ).splitlines()
            if x.strip()
        ]

        if not lines:
            raise RuntimeError(
                "Tuscia teigiamo vaizdo anotacija: "
                + str(label_path)
            )

        boxes = []

        for line in lines:
            parts = line.split()

            if len(parts) != 5 or parts[0] != "0":
                raise RuntimeError(
                    "Netinkamas BBox formatas: "
                    + str(label_path)
                )

            x, y, w, h = map(float, parts[1:])

            if not all(math.isfinite(v) for v in (x, y, w, h)):
                raise RuntimeError("Netinkamos BBox reiksmes")

            if not (
                0 <= x <= 1 and 0 <= y <= 1
                and 0 < w <= 1 and 0 < h <= 1
                and x-w/2 >= -1e-6
                and x+w/2 <= 1+1e-6
                and y-h/2 >= -1e-6
                and y+h/2 <= 1+1e-6
            ):
                raise RuntimeError(
                    "BBox iseina uz vaizdo ribu: "
                    + str(label_path)
                )

            boxes.append((x, y, w, h))

        total_boxes += len(boxes)

        available_w = CELL_W - 24
        available_h = CELL_H - 75

        scale = min(
            available_w / iw,
            available_h / ih
        )

        new_w = max(1, round(iw * scale))
        new_h = max(1, round(ih * scale))

        image = image.resize(
            (new_w, new_h),
            Image.Resampling.LANCZOS
        )

        image_draw = ImageDraw.Draw(image)

        for box_number, (x, y, w, h) in enumerate(boxes, 1):

            x1 = (x - w/2) * new_w
            y1 = (y - h/2) * new_h
            x2 = (x + w/2) * new_w
            y2 = (y + h/2) * new_h

            image_draw.rectangle(
                (x1, y1, x2, y2),
                outline="#00ff55",
                width=3
            )

            image_draw.text(
                (x1 + 3, max(0, y1 - 17)),
                str(box_number),
                fill="#00ff55",
                font=FONT_SMALL
            )

        image_x = left + (CELL_W - new_w)//2
        image_y = top + 36 + (available_h - new_h)//2

        sheet.paste(image, (image_x, image_y))

        global_index = (
            page_index * PER_PAGE
            + local_index + 1
        )

        title = (
            f"{global_index:03d}/216 | "
            f"{item['split']} | "
            f"BBox: {len(boxes)}"
        )

        draw.text(
            (left + 12, top + 10),
            title,
            fill="white",
            font=FONT
        )

        draw.text(
            (left + 12, top + CELL_H - 33),
            image_path.name[:48],
            fill="#dddddd",
            font=FONT_SMALL
        )

    output = OUT / (
        f"V5_BBox_review_page_{page_index+1:02d}.jpg"
    )

    sheet.save(output, quality=94)

    print(
        f"Puslapis {page_index+1:02d}/{PAGES}: "
        f"{len(batch)} vaizdu"
    )

print("\n" + "=" * 80)
print("AUDITAS SUGENERUOTAS")
print("=" * 80)

print("Vaizdai:", len(items))
print("BBox:", total_boxes)
print("Puslapiai:", PAGES)
print("Katalogas:", OUT)

print("\nV4 duomenys: NEPAKEISTI")
print("V5 anotacijos: NEPAKEISTOS")
print("GPU: NENAUDOTAS")

first = OUT / "V5_BBox_review_page_01.jpg"

os.startfile(str(first))
