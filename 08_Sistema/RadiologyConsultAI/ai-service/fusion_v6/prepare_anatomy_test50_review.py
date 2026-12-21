from pathlib import Path
from collections import Counter
from PIL import Image, ImageOps, ImageDraw, ImageFont
import csv
import hashlib
import math
import re

EXP = Path(__file__).resolve().parent

TEST = (
    EXP
    / "data/splits/classification_v5_mixed_v2/test.csv"
)

ANATOMY = (
    EXP
    / "data/anatomy_segmentation_v5_final/source_manifest.csv"
)

OUT = EXP / "results/anatomy_test50_candidate_review"

OUT.mkdir(parents=True, exist_ok=True)

def read_csv(path):
    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:
        return list(csv.DictReader(f))

def norm(value):
    return str(value or "").strip().lower()

def region(path):
    match = re.search(
        r"[/\\](XR_[A-Z_]+)[/\\]",
        str(path).upper()
    )
    return match.group(1) if match else "OTHER"

def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

test = read_csv(TEST)
anatomy = read_csv(ANATOMY)

annotated = {
    norm(r["original_sha256"])
    for r in anatomy
}

candidates = []

for row in test:
    sha = norm(row["sha256"])

    if sha in annotated:
        continue

    anatomy_region = region(row["image_path"])

    if anatomy_region not in ("XR_HUMERUS", "XR_SHOULDER"):
        continue

    path = Path(row["image_path"])

    if not path.is_file():
        raise FileNotFoundError(path)

    if file_sha(path) != sha:
        raise RuntimeError(f"SHA neatitinka: {path}")

    candidates.append({
        "region": anatomy_region,
        "sha256": sha,
        "class_id": row["class_id"],
        "previous_split": row.get("previous_split", ""),
        "patient_group": row.get("patient_group", ""),
        "source": row.get("source", ""),
        "image_path": str(path),
        "review_status": "PENDING",
    })

candidates.sort(
    key=lambda r: (
        0 if r["region"] == "XR_HUMERUS" else 1,
        r["class_id"],
        r["sha256"]
    )
)

# Numeracija pagal perziuros tvarka.
for i, row in enumerate(candidates, 1):
    row["review_id"] = f"T{i:03d}"

csv_path = OUT / "all_candidates.csv"

fields = [
    "review_id",
    "region",
    "sha256",
    "class_id",
    "previous_split",
    "patient_group",
    "source",
    "image_path",
    "review_status",
]

with csv_path.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(candidates)

# Atskirai issaugome visus XR_HUMERUS.
humerus = [
    r for r in candidates
    if r["region"] == "XR_HUMERUS"
]

shoulder = [
    r for r in candidates
    if r["region"] == "XR_SHOULDER"
]

def save_csv(rows, name):
    with (OUT / name).open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

save_csv(humerus, "humerus_47.csv")
save_csv(shoulder, "shoulder_candidates.csv")

# Perziuros lapai: 12 vaizdu viename.
CARD_W = 360
CARD_H = 430
COLS = 3
ROWS = 4

def make_pages(rows, prefix):

    for start in range(0, len(rows), COLS * ROWS):

        batch = rows[start:start + COLS * ROWS]

        sheet = Image.new(
            "RGB",
            (COLS * CARD_W, ROWS * CARD_H),
            "white"
        )

        draw = ImageDraw.Draw(sheet)

        for j, row in enumerate(batch):

            x = (j % COLS) * CARD_W
            y = (j // COLS) * CARD_H

            path = Path(row["image_path"])

            with Image.open(path) as raw:
                img = ImageOps.exif_transpose(raw)
                img = img.convert("RGB")
                img.thumbnail((CARD_W - 20, 350))

            px = x + (CARD_W - img.width) // 2
            py = y + 40 + (350 - img.height) // 2

            sheet.paste(img, (px, py))

            cls = (
                "FRACTURE"
                if row["class_id"] == "1"
                else "NO_FRACTURE"
            )

            draw.text(
                (x + 10, y + 8),
                f"{row['review_id']} | {row['region']}",
                fill="black"
            )

            draw.text(
                (x + 10, y + 392),
                f"{cls} | {row['previous_split']}",
                fill="black"
            )

            draw.text(
                (x + 10, y + 410),
                row["sha256"][:24],
                fill="black"
            )

        page_number = start // (COLS * ROWS) + 1

        output = OUT / f"{prefix}_page_{page_number:02d}.jpg"

        sheet.save(output, quality=92)

        print("Sukurta:", output.name)

make_pages(humerus, "HUMERUS")
make_pages(shoulder, "SHOULDER")

print("\n" + "=" * 80)
print("ANATOMIJOS TEST50 - KANDIDATU PERZIURA")
print("=" * 80)

print("XR_HUMERUS:", len(humerus))
print("XR_SHOULDER:", len(shoulder))
print("Visi kandidatai:", len(candidates))

print("\nHUMERUS klases:")
print(dict(Counter(r["class_id"] for r in humerus)))

print("\nSHOULDER klases:")
print(dict(Counter(r["class_id"] for r in shoulder)))

print("\nAnkstesne istorija:")
print(dict(Counter(r["previous_split"] for r in candidates)))

print("\nRezultatai:", OUT)
print("Manifestas:", csv_path)

print("\nPASTABA:")
print("Tai vizualines perziuros kandidatai, o ne patvirtintas")
print("nepriklausomas TEST rinkinys.")
print("GPU nenaudotas. Originalus duomenys nepakeisti.")
