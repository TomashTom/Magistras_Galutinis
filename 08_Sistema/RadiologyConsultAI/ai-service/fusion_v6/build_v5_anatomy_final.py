from pathlib import Path
from collections import Counter
import csv
import hashlib
import io
import json
import math
import re
import shutil
import zipfile

EXP = Path(__file__).resolve().parent
DATA = EXP / "data"

BASE = DATA / "anatomy_segmentation_v5"
SPLITS = DATA / "splits/classification_v5_mixed_v2"

CANDIDATES = (
    EXP / "results/anatomy_v5_bonefract_candidates_v1/candidates.csv"
)

ZIP = Path.home() / "Downloads" / "v5.v1i.yolov8.zip"

OUT = DATA / "anatomy_segmentation_v5_final"
TEMP = DATA / "anatomy_segmentation_v5_final_BUILDING"

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

def load_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def norm(value):
    return str(value or "").strip().lower()

def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()

def sha_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()

def check_label_text(text):
    lines = [x.strip() for x in text.splitlines() if x.strip()]

    if not lines:
        raise RuntimeError("Tuscia segmentavimo anotacija")

    classes = Counter()

    for line in lines:
        parts = line.split()

        if len(parts) < 7 or len(parts) % 2 != 1:
            raise RuntimeError("Netinkamas poligono formatas")

        try:
            cls = int(parts[0])
            coordinates = [float(x) for x in parts[1:]]
        except ValueError:
            raise RuntimeError("Netinkamos poligono reiksmes")

        if cls not in (0, 1, 2):
            raise RuntimeError(f"Netinkama klase: {cls}")

        if not all(
            math.isfinite(x) and 0 <= x <= 1
            for x in coordinates
        ):
            raise RuntimeError("Netinkamos koordinates")

        points = list(zip(coordinates[::2], coordinates[1::2]))
        area = abs(sum(
            points[i][0] * points[(i+1) % len(points)][1]
            - points[(i+1) % len(points)][0] * points[i][1]
            for i in range(len(points))
        )) / 2

        if area <= 1e-10:
            raise RuntimeError("Nulinio ploto poligonas")

        classes[cls] += 1

    return classes

def canonical_patient(value):
    p = norm(value)

    if p in ("", "unknown", "none", "null", "nan", "-", "n/a"):
        return ""

    return p

print("=" * 90)
print("V5 ANATOMIJOS SEGMENTAVIMO - GALUTINIS SUJUNGIMAS")
print("=" * 90)

if OUT.exists() or TEMP.exists():
    raise RuntimeError(
        "Galutinis arba BUILDING katalogas jau egzistuoja. "
        "Nieko neperrasome."
    )

if not ZIP.is_file():
    raise FileNotFoundError(ZIP)

base_manifest = load_csv(BASE / "source_manifest.csv")
candidates = load_csv(CANDIDATES)

v5_rows = {
    split: load_csv(SPLITS / f"{split}.csv")
    for split in ("train", "val", "test")
}

if len(base_manifest) != 480:
    raise RuntimeError("Pasikeite esamas anatomijos manifestas")

if len(candidates) != 84:
    raise RuntimeError("Pasikeite nauju kandidatu skaicius")

if tuple(len(v5_rows[s]) for s in ("train", "val", "test")) != (
    5132, 634, 515
):
    raise RuntimeError("Pasikeite V5 klasifikavimo paskirstymas")

candidate_by_sha = {}

for row in candidates:
    sha = norm(row["sha256"])

    if sha in candidate_by_sha:
        raise RuntimeError("Kandidatu SHA kartojasi")

    candidate_by_sha[sha] = row

protected = {
    norm(r["sha256"])
    for r in v5_rows["test"]
}

v5_roles = {}

for split, rows in v5_rows.items():
    for row in rows:
        sha = norm(row["sha256"])

        if sha in v5_roles:
            raise RuntimeError("V5 SHA kartojasi")

        v5_roles[sha] = split

base_orig_sha = {
    norm(r["original_sha256"])
    for r in base_manifest
}

if base_orig_sha & set(candidate_by_sha):
    raise RuntimeError(
        "Nauji kandidatai dubliuojasi su esama anatomija"
    )

for row in candidates:
    sha = norm(row["sha256"])
    split = norm(row["split"])

    if split not in ("train", "val"):
        raise RuntimeError("Netinkamas kandidato split")

    if v5_roles.get(sha) != split:
        raise RuntimeError("Kandidato split neatitinka V5")

    if sha in protected:
        raise RuntimeError("TEST vaizdas pateko i kandidatus")

    source = Path(row["image_path"])

    if not source.is_file() or sha_file(source) != sha:
        raise RuntimeError(
            "Originalaus vaizdo SHA neatitinka: " + str(source)
        )

# ---------------------------------------------------------
# 1. ROBOFLOW FAILU SUSIEJIMAS
# ---------------------------------------------------------

print("\n1. ROBOFLOW EKSPORTO SUSIEJIMAS")
print("-" * 90)

rf_records = {}
rf_stats = Counter()

with zipfile.ZipFile(ZIP) as z:

    bad = z.testzip()

    if bad:
        raise RuntimeError("ZIP sugadintas: " + bad)

    names = z.namelist()

    image_names = [
        n for n in names
        if re.search(
            r"(^|/)(train|valid|val|test)/images/[^/]+\.(jpg|jpeg|png)$",
            n,
            re.I
        )
    ]

    for image_name in image_names:
        match = re.search(
            r"(?:^|/)(train|valid|val|test)/images/"
            r"([0-9a-f]{64})_"
            r"(png|jpg|jpeg|bmp|webp|tif|tiff)"
            r"\.rf\.[^.]+\.(jpg|jpeg|png)$",
            image_name,
            re.I
        )

        if not match:
            raise RuntimeError(
                "Neatpazintas Roboflow failo vardas: "
                + image_name
            )

        rf_split = match.group(1).lower()
        original_sha = match.group(2).lower()

        if original_sha not in candidate_by_sha:
            raise RuntimeError(
                "Nezinomas Roboflow kandidatas: " + original_sha
            )

        if original_sha in rf_records:
            raise RuntimeError(
                "Roboflow dubliuoja kandidata: " + original_sha
            )

        relative_label = image_name.replace(
            "/images/", "/labels/"
        ).rsplit(".", 1)[0] + ".txt"

        if relative_label not in names:
            raise RuntimeError(
                "Nerasta Roboflow anotacija: " + relative_label
            )

        label_text = z.read(relative_label).decode(
            "utf-8-sig"
        )

        class_counts = check_label_text(label_text)

        original_role = norm(
            candidate_by_sha[original_sha]["split"]
        )

        # Roboflow eksportuotas TRAIN/VALID paskirstymas
        # privalo sutapti su musu manifestu.
        normalized_rf_split = (
            "val" if rf_split in ("valid", "val") else rf_split
        )

        if normalized_rf_split != original_role:
            raise RuntimeError(
                "Roboflow split nesutampa su V5: "
                + original_sha
            )

        rf_records[original_sha] = {
            "image_bytes": z.read(image_name),
            "label_text": label_text,
            "original_split": original_role,
            "image_extension": Path(image_name).suffix.lower(),
            "classes": class_counts,
            "roboflow_name": image_name
        }

        rf_stats[original_role] += 1
        rf_stats["polygons"] += sum(class_counts.values())

if len(rf_records) != 84:
    raise RuntimeError(
        f"Roboflow vaizdu {len(rf_records)}, tiketasi 84"
    )

if rf_stats["train"] != 72 or rf_stats["val"] != 12:
    raise RuntimeError("Netinkamas Roboflow paskirstymas")

print("Susieti vaizdai:", len(rf_records))
print("TRAIN:", rf_stats["train"])
print("VALID:", rf_stats["val"])
print("Poligonai:", rf_stats["polygons"])

# ---------------------------------------------------------
# 2. KURIAME ATSKIRA GALUTINI KATALOGA
# ---------------------------------------------------------

TEMP.mkdir(parents=True, exist_ok=False)

stats = Counter()
manifest = []
used_original = set()
patient_split = {}

try:
    for split in ("train", "val", "protected_test"):
        (TEMP / "images" / split).mkdir(parents=True, exist_ok=True)
        (TEMP / "labels" / split).mkdir(parents=True, exist_ok=True)

    def register_patient(patient, split):
        if not patient or split == "protected_test":
            return

        previous = patient_split.get(patient)

        if previous is not None and previous != split:
            raise RuntimeError(
                "Paciento TRAIN/VAL konfliktas: " + patient
            )

        patient_split[patient] = split

    def add_record(
        original_sha, actual_bytes, extension, label_text,
        split, origin, source, patient, source_name
    ):
        if original_sha in used_original:
            raise RuntimeError(
                "Pasikartojantis originalus SHA: " + original_sha
            )

        used_original.add(original_sha)

        check = check_label_text(label_text)

        image_name = original_sha + extension

        image_path = TEMP / "images" / split / image_name
        label_path = TEMP / "labels" / split / (original_sha + ".txt")

        image_path.write_bytes(actual_bytes)
        label_path.write_text(label_text, encoding="utf-8")

        register_patient(patient, split)

        actual_sha = sha_bytes(actual_bytes)

        stats[split] += 1
        stats["polygons"] += sum(check.values())
        stats["origin_" + origin] += 1

        manifest.append({
            "original_sha256": original_sha,
            "actual_sha256": actual_sha,
            "split": split,
            "origin": origin,
            "source": source,
            "patient_group": patient,
            "polygon_count": sum(check.values()),
            "image_path": str(
                OUT / "images" / split / image_name
            ),
            "annotation_path": str(
                OUT / "labels" / split / (original_sha + ".txt")
            ),
            "source_filename": source_name
        })

    # Esamos V4 / V5 anotacijos
    for row in base_manifest:

        sha = norm(row["original_sha256"])
        split = norm(row["new_split"])

        if split not in ("train", "val", "protected_test"):
            raise RuntimeError(
                "Nezinomas ankstesnes anatomijos split: " + split
            )

        image_path = Path(row["image_path"])
        label_path = Path(row["annotation_path"])

        if not image_path.is_file() or not label_path.is_file():
            raise FileNotFoundError(
                str(image_path) + " / " + str(label_path)
            )

        image_bytes = image_path.read_bytes()

        if sha_bytes(image_bytes) != norm(row["actual_sha256"]):
            raise RuntimeError(
                "Ankstesnio vaizdo SHA neatitinka: " + sha
            )

        if split != "protected_test" and sha in protected:
            raise RuntimeError(
                "Apsaugotas TEST pateko i mokyma: " + sha
            )

        label_text = label_path.read_text(
            encoding="utf-8-sig"
        )

        patient = canonical_patient(row.get("patient_keys"))

        add_record(
            sha,
            image_bytes,
            image_path.suffix.lower(),
            label_text,
            split,
            "V4_REUSED",
            row.get("source", ""),
            patient,
            image_path.name
        )

    # Naujos 84 Roboflow anotacijos
    for sha, record in rf_records.items():

        row = candidate_by_sha[sha]

        add_record(
            sha,
            record["image_bytes"],
            record["image_extension"],
            record["label_text"],
            record["original_split"],
            "V5_BONEFRACT_MANUAL_ROBOFLOW",
            "BoneFract",
            canonical_patient(row.get("patient_group")),
            record["roboflow_name"]
        )

    expected = {
        "train": 484,
        "val": 66,
        "protected_test": 14,
        "origin_V4_REUSED": 480,
        "origin_V5_BONEFRACT_MANUAL_ROBOFLOW": 84
    }

    for key, value in expected.items():
        if stats[key] != value:
            raise RuntimeError(
                f"{key}: gauta {stats[key]}, tiketasi {value}"
            )

    train_sha = {
        r["original_sha256"]
        for r in manifest
        if r["split"] == "train"
    }

    val_sha = {
        r["original_sha256"]
        for r in manifest
        if r["split"] == "val"
    }

    test_sha = {
        r["original_sha256"]
        for r in manifest
        if r["split"] == "protected_test"
    }

    if train_sha & val_sha:
        raise RuntimeError("TRAIN/VAL dubliavimas")

    if (train_sha | val_sha) & test_sha:
        raise RuntimeError("TRAIN/TEST dubliavimas")

    if (train_sha | val_sha) & protected:
        raise RuntimeError("V5 TEST515 pateko i segmentavimo mokyma")

    with (TEMP / "source_manifest.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(manifest[0].keys())
        )
        writer.writeheader()
        writer.writerows(manifest)

    yaml_text = f"""path: '{OUT.as_posix()}'
train: images/train
val: images/val

names:
  0: Distal
  1: Proximal
  2: Shaft
"""

    (TEMP / "data.yaml").write_text(
        yaml_text, encoding="utf-8"
    )

    summary = {
        "dataset": "anatomy_segmentation_v5_final",
        "total_including_protected": 564,
        "train": 484,
        "val": 66,
        "protected_test": 14,
        "training_validation_total": 550,
        "new_roboflow_images": 84,
        "new_roboflow_polygons": rf_stats["polygons"],
        "total_polygons_including_protected": stats["polygons"],
        "classes": {
            "0": "Distal",
            "1": "Proximal",
            "2": "Shaft"
        },
        "roboflow_zip_sha256": sha_file(ZIP),
        "limitations": [
            "Existing V4 annotation masks reused without modification",
            "New Roboflow annotation geometry requires visual quality review",
            "Some patient IDs unknown",
            "Roboflow exported images may be transformed or re-encoded"
        ]
    }

    (TEMP / "build_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    TEMP.rename(OUT)

except Exception:
    print("\nKLAIDA: sujungimas nebaigtas.")
    print("Patikrinkite BUILDING kataloga:", TEMP)
    raise

print("\n" + "=" * 90)
print("V5 ANATOMIJOS SEGMENTAVIMO RINKINYS PARUOSTAS")
print("=" * 90)

print("TRAIN:", stats["train"])
print("VALID:", stats["val"])
print("Apsaugotos TEST anotacijos:", stats["protected_test"])
print("Is viso TRAIN + VALID:", stats["train"] + stats["val"])
print("Visi segmentavimo poligonai:", stats["polygons"])

print("\nNaujos Roboflow anotacijos:", 84)
print("Nauji Roboflow poligonai:", rf_stats["polygons"])

print("\nRinkinys:", OUT)
print("Konfiguracija:", OUT / "data.yaml")
print("Manifestas:", OUT / "source_manifest.csv")

print("\nV4 detektoriu mokymas nepakeistas.")
print("V4 ir V5 ankstesni duomenys nepakeisti.")
print("GPU nenaudotas.")
