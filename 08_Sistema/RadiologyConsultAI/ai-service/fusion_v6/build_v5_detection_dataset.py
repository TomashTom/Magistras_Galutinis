from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import math
import shutil
import os

EXP = Path(__file__).resolve().parent

SPLITS = EXP / "data/splits/classification_v5_mixed_v2"

V4_MANIFEST = (
    EXP / "data/derived/detection_v4_mixed_v1/source_manifest.csv"
)

NEW_LABELS = (
    EXP / "data/annotations_v5_bonefract_bbox/labels"
)

NEW_REVIEWS = (
    EXP / "data/annotations_v5_bonefract_bbox/reviews"
)

LOCKED212 = (
    EXP / "data/splits/locked_test_212/locked_test_212.csv"
)

OUTPUT = EXP / "data/derived/detection_v5_mixed_v1"
TEMP = EXP / "data/derived/detection_v5_mixed_v1_BUILDING"

EXCLUDED_SHA = (
    "5fca78b2f4cebc4c39c1d43be5e25c026ed95d9dcc89c2bbf186356883c4cfd0"
)

def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def file_hash(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()

def norm(x):
    return str(x or "").strip().lower()

def resolve_path(value):
    p = Path(str(value).strip())

    if p.is_absolute():
        return p

    for base in (EXP, EXP.parent):
        candidate = base / p
        if candidate.is_file():
            return candidate

    return EXP / p

def validate_label(path, positive):
    if not path.is_file():
        raise FileNotFoundError(path)

    text = path.read_text(
        encoding="utf-8-sig",
        errors="replace"
    )

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    if positive and not lines:
        raise RuntimeError(
            f"Teigiamas vaizdas be BBox: {path}"
        )

    if not positive and lines:
        raise RuntimeError(
            f"Neigiamas vaizdas turi BBox: {path}"
        )

    for line in lines:
        parts = line.split()

        if len(parts) != 5 or parts[0] != "0":
            raise RuntimeError(
                f"Netinkamas YOLO formatas: {path}"
            )

        try:
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            raise RuntimeError(
                f"Netinkami BBox skaiciai: {path}"
            )

        if not all(math.isfinite(v) for v in (x, y, w, h)):
            raise RuntimeError(
                f"NaN/Inf BBox: {path}"
            )

        if not (
            0 <= x <= 1
            and 0 <= y <= 1
            and 0 < w <= 1
            and 0 < h <= 1
            and x-w/2 >= -1e-5
            and x+w/2 <= 1+1e-5
            and y-h/2 >= -1e-5
            and y+h/2 <= 1+1e-5
        ):
            raise RuntimeError(
                f"BBox uz vaizdo ribu: {path}"
            )

    return len(lines)

print("=" * 85)
print("V5 DETEKCIJOS RINKINIO PARUOSIMAS")
print("=" * 85)

if OUTPUT.exists():
    raise RuntimeError(
        "Galutinis V5 katalogas jau egzistuoja. "
        "Nieko neperrasome: " + str(OUTPUT)
    )

if TEMP.exists():
    raise RuntimeError(
        "Yra ankstesnis nebaigtas BUILDING katalogas. "
        "Patikrinkite ji pries kartodami: " + str(TEMP)
    )

train = read_csv(SPLITS / "train.csv")
val = read_csv(SPLITS / "val.csv")
test = read_csv(SPLITS / "test.csv")
locked = read_csv(LOCKED212)

if (len(train), len(val), len(test), len(locked)) != (
    5132, 634, 515, 212
):
    raise RuntimeError("Pasikeite apsaugotu rinkiniu dydziai.")

v4_rows = read_csv(V4_MANIFEST)

v4_by_sha = {}

for row in v4_rows:
    sha = norm(row["sha256"])

    if sha in v4_by_sha:
        raise RuntimeError(
            "Pasikartojantis V4 SHA: " + sha
        )

    v4_by_sha[sha] = row

protected_test515 = {
    norm(r["sha256"])
    for r in test
}

protected_test212 = {
    norm(r["sha256"])
    for r in locked
}

split_rows = {
    "train": train,
    "val": val,
    "test": test
}

split_sha = {}

for split, rows in split_rows.items():
    hashes = [norm(r["sha256"]) for r in rows]

    if len(hashes) != len(set(hashes)):
        raise RuntimeError(
            f"Pasikartojantys SHA rinkinyje: {split}"
        )

    split_sha[split] = set(hashes)

for a, b in [
    ("train", "val"),
    ("train", "test"),
    ("val", "test")
]:
    overlap = split_sha[a] & split_sha[b]

    if overlap:
        raise RuntimeError(
            f"SHA sutapimas {a}/{b}: {len(overlap)}"
        )

if (split_sha["train"] | split_sha["val"]) & protected_test212:
    raise RuntimeError(
        "TRAIN arba VAL sutampa su TEST212."
    )

if EXCLUDED_SHA not in split_sha["train"]:
    raise RuntimeError(
        "train_1044.jpg neberastas V5 TRAIN."
    )

if EXCLUDED_SHA in protected_test515 | protected_test212:
    raise RuntimeError(
        "Atmetamas vaizdas priklauso apsaugotam TEST."
    )

# Patikriname nauju anotaciju pilnuma PRIES kopijavima.

new_positive = []

for split in ("train", "val"):
    for row in split_rows[split]:
        if (
            norm(row.get("previous_split")) == "v5_manual_review"
            and norm(row.get("source")) == "bonefract"
            and str(row["class_id"]).strip() == "1"
        ):
            new_positive.append((split, row))

if len(new_positive) != 216:
    raise RuntimeError(
        f"Tiketasi 216 nauju teigiamu vaizdu, rasta {len(new_positive)}"
    )

new_boxes = 0

for split, row in new_positive:
    sha = norm(row["sha256"])
    label = NEW_LABELS / f"{sha}.txt"

    if (NEW_REVIEWS / f"{sha}.json").exists():
        raise RuntimeError(
            f"Anotacija dar pazymeta REVIEW: {sha}"
        )

    new_boxes += validate_label(label, True)

if new_boxes != 254:
    raise RuntimeError(
        f"Tiketasi 254 nauju BBox, rasta {new_boxes}"
    )

# Pradedame kurti tik nauja kataloga.

TEMP.mkdir(parents=True, exist_ok=False)

stats = Counter()
manifest = []
annotation_snapshot = []

try:
    snapshot_labels = TEMP / "annotation_snapshot_v1/labels"
    snapshot_labels.mkdir(parents=True, exist_ok=True)

    for split, row in new_positive:
        sha = norm(row["sha256"])
        src = NEW_LABELS / f"{sha}.txt"
        dst = snapshot_labels / f"{sha}.txt"

        shutil.copy2(src, dst)

        if file_hash(src) != file_hash(dst):
            raise RuntimeError(
                "Anotacijos kopijos SHA neatitinka."
            )

        annotation_snapshot.append({
            "sha256": sha,
            "split": split,
            "label_sha256": file_hash(dst),
        })

    for split, rows in split_rows.items():

        image_dir = TEMP / "images" / split
        label_dir = TEMP / "labels" / split

        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        print(f"\nRuosiamas {split.upper()}...", flush=True)

        for row in rows:

            sha = norm(row["sha256"])

            if sha == EXCLUDED_SHA:
                stats["excluded_train_1044"] += 1
                continue

            positive = str(row["class_id"]).strip() == "1"

            original_image = resolve_path(
                row["image_path"]
            )

            if not original_image.is_file():
                raise FileNotFoundError(original_image)

            if file_hash(original_image) != sha:
                raise RuntimeError(
                    "Vaizdo SHA neatitinka manifesto: "
                    + str(original_image)
                )

            original_v4 = v4_by_sha.get(sha)

            if original_v4 is not None:

                if (
                    str(original_v4["class_id"]).strip()
                    != str(row["class_id"]).strip()
                ):
                    raise RuntimeError(
                        "V4/V5 klasiu neatitikimas: " + sha
                    )

                source_label = resolve_path(
                    original_v4["label_path"]
                )

                if not source_label.is_file():
                    raise FileNotFoundError(source_label)

                label_text = source_label.read_text(
                    encoding="utf-8-sig"
                )

                origin = "V4_REUSED"

            else:

                if (
                    norm(row.get("previous_split"))
                    != "v5_manual_review"
                    or norm(row.get("source")) != "bonefract"
                ):
                    raise RuntimeError(
                        "Nezinomas naujas V5 vaizdas: " + sha
                    )

                if positive:

                    source_label = (
                        snapshot_labels / f"{sha}.txt"
                    )

                    label_text = source_label.read_text(
                        encoding="utf-8-sig"
                    )

                    origin = "V5_BONEFRACT_MANUAL_V1"

                else:

                    label_text = ""
                    origin = "V5_BONEFRACT_NEGATIVE"

            ext = original_image.suffix.lower()

            if ext not in (
                ".jpg", ".jpeg", ".png", ".bmp",
                ".tif", ".tiff", ".webp"
            ):
                raise RuntimeError(
                    f"Netinkamas vaizdo formatas: {ext}"
                )

            target_image = image_dir / f"{sha}{ext}"
            target_label = label_dir / f"{sha}.txt"

            shutil.copy2(original_image, target_image)

            if file_hash(target_image) != sha:
                raise RuntimeError(
                    "Kopijuoto vaizdo SHA neatitinka: " + sha
                )

            target_label.write_text(
                label_text,
                encoding="utf-8"
            )

            bbox_count = validate_label(
                target_label, positive
            )

            stats[f"{split}_total"] += 1

            if positive:
                stats[f"{split}_positive"] += 1
            else:
                stats[f"{split}_negative"] += 1

            stats[f"{split}_boxes"] += bbox_count
            stats[f"origin_{origin}"] += 1

            manifest.append({
                "sha256": sha,
                "split": split,
                "class_id": int(positive),
                "source": row.get("source", ""),
                "image_path": str(target_image),
                "label_path": str(target_label),
                "bbox_count": bbox_count,
                "annotation_origin": origin,
                "original_image_path": str(original_image),
            })

    expected = {
        "train_total": 5131,
        "train_positive": 2266,
        "train_negative": 2865,
        "val_total": 634,
        "val_positive": 282,
        "val_negative": 352,
        "test_total": 515,
        "test_positive": 255,
        "test_negative": 260,
        "excluded_train_1044": 1,
        "origin_V4_REUSED": 5187,
        "origin_V5_BONEFRACT_MANUAL_V1": 216,
        "origin_V5_BONEFRACT_NEGATIVE": 877,
    }

    for key, value in expected.items():
        if stats[key] != value:
            raise RuntimeError(
                f"{key}: gauta {stats[key]}, tiketasi {value}"
            )

    if sum(
        stats[f"{s}_total"]
        for s in ("train", "val", "test")
    ) != 6280:
        raise RuntimeError(
            "Galutinis V5 detekcijos dydis neteisingas."
        )

    # Tikriname jau suformuoto rinkinio SHA atskyrima.

    final_sha = {}

    for split in ("train", "val", "test"):
        final_sha[split] = {
            r["sha256"]
            for r in manifest
            if r["split"] == split
        }

    if final_sha["train"] & final_sha["val"]:
        raise RuntimeError("TRAIN/VAL sutapimas.")

    if final_sha["train"] & final_sha["test"]:
        raise RuntimeError("TRAIN/TEST sutapimas.")

    if final_sha["val"] & final_sha["test"]:
        raise RuntimeError("VAL/TEST sutapimas.")

    if (
        final_sha["train"] | final_sha["val"]
    ) & protected_test212:
        raise RuntimeError(
            "Aptiktas TEST212 sutapimas."
        )

    if final_sha["test"] != protected_test515:
        raise RuntimeError(
            "V5 TEST515 sudetis pasikeite."
        )

    if EXCLUDED_SHA in (
        final_sha["train"]
        | final_sha["val"]
        | final_sha["test"]
    ):
        raise RuntimeError(
            "train_1044.jpg pateko i V5 detekcija."
        )

    # Manifesto keliai perrasomi i galutini kataloga.

    for row in manifest:
        row["image_path"] = row["image_path"].replace(
            str(TEMP), str(OUTPUT)
        )

        row["label_path"] = row["label_path"].replace(
            str(TEMP), str(OUTPUT)
        )

    fieldnames = [
        "sha256",
        "split",
        "class_id",
        "source",
        "image_path",
        "label_path",
        "bbox_count",
        "annotation_origin",
        "original_image_path",
    ]

    with (
        TEMP / "source_manifest.csv"
    ).open("w", encoding="utf-8", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(manifest)

    with (
        TEMP / "annotation_snapshot_v1/snapshot_manifest.csv"
    ).open("w", encoding="utf-8", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sha256",
                "split",
                "label_sha256"
            ]
        )

        writer.writeheader()
        writer.writerows(annotation_snapshot)

    yaml_text = f"""path: '{OUTPUT.as_posix()}'
train: images/train
val: images/val
test: images/test

nc: 1
names:
  0: fracture
"""

    (TEMP / "data.yaml").write_text(
        yaml_text,
        encoding="utf-8"
    )

    summary = {
        "experiment": "detection_v5_mixed_v1",
        "total_images": 6280,
        "excluded": {
            "image": "train_1044.jpg",
            "sha256": EXCLUDED_SHA,
            "reason": "original_bbox_invalid_classes",
            "scope": "V5_detection_only",
        },
        "new_annotations": {
            "images": 216,
            "boxes": new_boxes,
            "status": "manual_preliminary_accepted",
            "snapshot": "annotation_snapshot_v1",
        },
        "test515_unchanged": True,
        "test212_train_val_sha_overlap": 0,
        "stats": dict(stats),
        "limitations": [
            "Manual BBox anatomical accuracy not fully expert-reviewed",
            "BoneFract contains mixed upper-limb anatomical regions",
            "TEST515 is an internal repartitioned test, not an external holdout"
        ],
    }

    (TEMP / "build_summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # Katalogas paskelbiamas tik po visu patikru.
    TEMP.rename(OUTPUT)

except Exception:
    print(
        "\nKLAIDA: galutinis katalogas nesukurtas.",
        flush=True
    )

    print(
        "Jeigu liko BUILDING katalogas, "
        "patikrinkite ji pries kartodami."
    )

    raise

print("\n" + "=" * 85)
print("V5 DETEKCIJOS RINKINYS PARUOSTAS")
print("=" * 85)

for split in ("train", "val", "test"):
    print(
        f"{split.upper():5s}: "
        f"{stats[f'{split}_total']:4d} vaizdu | "
        f"fracture={stats[f'{split}_positive']} | "
        f"no_fracture={stats[f'{split}_negative']} | "
        f"bbox={stats[f'{split}_boxes']}"
    )

print("\nNaujos rankines anotacijos:", 216)
print("Nauji rankiniai BBox:", new_boxes)
print("Pasalintas train_1044.jpg:", stats["excluded_train_1044"])
print("TEST515 sudetis nepakito: TAIP")
print("TEST212 SHA sutapimai su TRAIN/VAL: 0")

print("\nRinkinys:", OUTPUT)
print("Konfiguracija:", OUTPUT / "data.yaml")
print("Manifestas:", OUTPUT / "source_manifest.csv")
print("Anotaciju V1 kopija:", OUTPUT / "annotation_snapshot_v1")

print("\nV4 duomenys nepakeisti.")
print("V5 klasifikavimo duomenys nepakeisti.")
print("GPU mokymas nepaleistas.")
