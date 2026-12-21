from pathlib import Path
from collections import Counter
from PIL import Image, ImageDraw, ImageFont
import csv
import hashlib
import random
import math
import os

EXP = Path(__file__).resolve().parent

SEG = EXP / "data/anatomy_segmentation_v5"

V5 = EXP / "data/splits/classification_v5_mixed_v2"

LOCKED = (
    EXP / "data/splits/locked_test_212/locked_test_212.csv"
)

OUT = EXP / "results/anatomy_v5_bonefract_candidates_v1"

SEED = 20261209

TARGETS = {
    "train": {1: 48, 0: 24},
    "val": {1: 8, 0: 4},
}

def load_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def norm(x):
    return str(x or "").strip().lower()

def sha_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()

print("=" * 90)
print("V5 ANATOMIJOS SEGMENTAVIMO PAPILDYMO PARUOSIMAS")
print("=" * 90)

if OUT.exists():
    raise RuntimeError(
        "Kandidatu katalogas jau egzistuoja. "
        "Nieko neperrasome: " + str(OUT)
    )

# ---------------------------------------------------------
# 1. ESAMU V5 ANATOMIJOS KAUKIU ANALIZE
# ---------------------------------------------------------

print("\n1. ESAMAS V5 ANATOMIJOS RINKINYS")
print("-" * 90)

class_names = {
    0: "Distal",
    1: "Proximal",
    2: "Shaft"
}

seg_stats = Counter()

for split in ["train", "val"]:

    image_dir = SEG / "images" / split
    label_dir = SEG / "labels" / split

    images = [
        p for p in image_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in (
            ".png", ".jpg", ".jpeg",
            ".bmp", ".tif", ".tiff", ".webp"
        )
    ]

    print(f"\n{split.upper()}: {len(images)} vaizdu")

    for image_path in images:

        label = label_dir / f"{image_path.stem}.txt"

        if not label.is_file():
            raise FileNotFoundError(label)

        classes_in_image = set()

        for line in label.read_text(
            encoding="utf-8-sig"
        ).splitlines():

            if not line.strip():
                continue

            parts = line.split()
            cls = int(parts[0])

            if cls not in class_names:
                raise RuntimeError(
                    "Nezinoma anatomijos klase: " + str(cls)
                )

            seg_stats[f"{split}_{cls}_polygons"] += 1
            classes_in_image.add(cls)

        for cls in classes_in_image:
            seg_stats[f"{split}_{cls}_images"] += 1

for cls, name in class_names.items():

    train_images = seg_stats[f"train_{cls}_images"]
    val_images = seg_stats[f"val_{cls}_images"]

    print(
        f"{name:10s}: "
        f"TRAIN images={train_images:3d} | "
        f"VAL images={val_images:3d} | "
        f"TOTAL={train_images + val_images}"
    )

print("\nPoligonu skaicius:")

for cls, name in class_names.items():
    count = (
        seg_stats[f"train_{cls}_polygons"]
        + seg_stats[f"val_{cls}_polygons"]
    )

    print(f"{name:10s}: {count}")

# ---------------------------------------------------------
# 2. TEST APSAUGA
# ---------------------------------------------------------

print("\n2. TEST APSAUGA")
print("-" * 90)

train = load_csv(V5 / "train.csv")
val = load_csv(V5 / "val.csv")
test = load_csv(V5 / "test.csv")
locked = load_csv(LOCKED)

protected_sha = {
    norm(r["sha256"])
    for r in test + locked
}

protected_patients = {
    norm(r.get("patient_group"))
    for r in test
    if norm(r.get("patient_group"))
}

for row in locked:
    patient = norm(row.get("mura_patient_id"))

    if patient:
        protected_patients.add("mura:" + patient)

# Taip pat atmetame jau turimas V5 anatomijos anotacijas.
seg_manifest = load_csv(SEG / "source_manifest.csv")

existing_anatomy_sha = set()

for row in seg_manifest:
    existing_anatomy_sha.add(
        norm(row["original_sha256"])
    )

    existing_anatomy_sha.add(
        norm(row["actual_sha256"])
    )

print("Apsaugoti TEST SHA:", len(protected_sha))
print("Apsaugotos zinomos pacientu grupes:", len(protected_patients))
print("Esamos anatomijos anotacijos:", len(seg_manifest))

# ---------------------------------------------------------
# 3. NAUJU BONEFRACT KANDIDATU ATRANKA
# ---------------------------------------------------------

print("\n3. BONEFRACT KANDIDATU ATRANKA")
print("-" * 90)

rng = random.Random(SEED)

selected = []

for split, rows in [
    ("train", train),
    ("val", val)
]:

    for class_id, amount in TARGETS[split].items():

        pool = []

        for row in rows:

            if norm(row.get("source")) != "bonefract":
                continue

            if (
                norm(row.get("previous_split"))
                != "v5_manual_review"
            ):
                continue

            if str(row["class_id"]).strip() != str(class_id):
                continue

            sha = norm(row["sha256"])

            if sha in protected_sha:
                continue

            if sha in existing_anatomy_sha:
                continue

            patient = norm(row.get("patient_group"))

            if patient and patient in protected_patients:
                continue

            image_path = Path(row["image_path"])

            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            pool.append(row)

        pool.sort(key=lambda r: r["sha256"])
        rng.shuffle(pool)

        if len(pool) < amount:
            raise RuntimeError(
                f"Nepakanka kandidatu: {split} "
                f"class={class_id}, "
                f"rasta={len(pool)}, reikia={amount}"
            )

        chosen = []
        used_patients = set()

        for row in pool:

            patient = norm(row.get("patient_group"))

            if patient and patient in used_patients:
                continue

            chosen.append(row)

            if patient:
                used_patients.add(patient)

            if len(chosen) == amount:
                break

        if len(chosen) != amount:
            raise RuntimeError(
                "Nepavyko atrinkti pakankamai "
                "skirtingu pacientu."
            )

        for row in chosen:

            selected.append({
                "split": split,
                "class_id": class_id,
                "sha256": norm(row["sha256"]),
                "patient_group": norm(
                    row.get("patient_group")
                ),
                "image_path": str(Path(row["image_path"])),
                "source": "BoneFract"
            })

        print(
            f"{split.upper():5s} | "
            f"{'fracture' if class_id else 'no_fracture':12s} | "
            f"atrinkta {len(chosen)}"
        )

if len(selected) != 84:
    raise RuntimeError(
        "Tiketasi 84 kandidatu, rasta "
        + str(len(selected))
    )

# Galutine visos atrankos nepriklausomumo patikra.
selected_sha = [r["sha256"] for r in selected]

if len(selected_sha) != len(set(selected_sha)):
    raise RuntimeError(
        "Atrankoje yra SHA256 dublikatu."
    )

selected_patients = [
    r["patient_group"]
    for r in selected
    if r["patient_group"]
]

if len(selected_patients) != len(set(selected_patients)):
    raise RuntimeError(
        "Atrankoje kartojasi zinomi pacientai."
    )

if set(selected_sha) & protected_sha:
    raise RuntimeError(
        "TEST vaizdas pateko i atranka."
    )

if set(selected_patients) & protected_patients:
    raise RuntimeError(
        "TEST pacientas pateko i atranka."
    )

# Patikriname faktiniu failu SHA256.
for row in selected:

    path = Path(row["image_path"])

    actual_sha = sha_file(path)

    if actual_sha != row["sha256"]:
        raise RuntimeError(
            "Failo SHA neatitinka manifesto: "
            + str(path)
        )

# ---------------------------------------------------------
# 4. ISSAUGOME ATRANKA IR PERZIUROS LAPUS
# ---------------------------------------------------------

OUT.mkdir(parents=True, exist_ok=False)

review_dir = OUT / "review_sheets"
review_dir.mkdir()

manifest_path = OUT / "candidates.csv"

selected.sort(
    key=lambda r: (
        0 if r["split"] == "train" else 1,
        r["sha256"]
    )
)

for i, row in enumerate(selected, 1):
    row["review_id"] = f"{i:03d}"
    row["review_status"] = "PENDING_VISUAL_REVIEW"

fields = [
    "review_id",
    "split",
    "class_id",
    "sha256",
    "patient_group",
    "image_path",
    "source",
    "review_status"
]

with manifest_path.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fields
    )

    writer.writeheader()
    writer.writerows(selected)

try:
    font = ImageFont.truetype("arial.ttf", 17)
    small_font = ImageFont.truetype("arial.ttf", 14)
except OSError:
    font = ImageFont.load_default()
    small_font = ImageFont.load_default()

CELL_W = 450
CELL_H = 390

COLS = 3
ROWS = 4
PER_PAGE = COLS * ROWS

pages = math.ceil(len(selected) / PER_PAGE)

for page_index in range(pages):

    sheet = Image.new(
        "RGB",
        (COLS * CELL_W, ROWS * CELL_H),
        "#252a30"
    )

    draw = ImageDraw.Draw(sheet)

    batch = selected[
        page_index * PER_PAGE:
        (page_index + 1) * PER_PAGE
    ]

    for local_index, item in enumerate(batch):

        col = local_index % COLS
        row = local_index // COLS

        left = col * CELL_W
        top = row * CELL_H

        image_path = Path(item["image_path"])

        with Image.open(image_path) as im:
            image = im.convert("RGB")

        iw, ih = image.size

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

        image_x = left + (CELL_W - new_w)//2
        image_y = top + 36 + (available_h - new_h)//2

        sheet.paste(image, (image_x, image_y))

        title = (
            f"{item['review_id']} | "
            f"{item['split'].upper()} | "
            f"{'FRACTURE' if item['class_id'] else 'NO FRACTURE'}"
        )

        draw.text(
            (left + 12, top + 10),
            title,
            fill="white",
            font=font
        )

        draw.text(
            (left + 12, top + CELL_H - 33),
            image_path.name[:46],
            fill="#dddddd",
            font=small_font
        )

    output = (
        review_dir /
        f"V5_anatomy_candidates_page_{page_index+1:02d}.jpg"
    )

    sheet.save(output, quality=94)

    print(
        f"Perziuros lapas {page_index+1:02d}/{pages}"
    )

print("\n" + "=" * 90)
print("V5 ANATOMIJOS PAPILDYMO KANDIDATAI PARUOSTI")
print("=" * 90)

print("Kandidatai:", len(selected))
print("TRAIN:", sum(r["split"] == "train" for r in selected))
print("VALID:", sum(r["split"] == "val" for r in selected))
print("Perziuros lapai:", pages)
print("Manifestas:", manifest_path)
print("Katalogas:", review_dir)

print("\nEsamos V4/V5 anotacijos nepakeistos.")
print("TEST515 ir TEST212 neitraukti.")
print("GPU nenaudotas.")

first = review_dir / "V5_anatomy_candidates_page_01.jpg"

os.startfile(str(first))
