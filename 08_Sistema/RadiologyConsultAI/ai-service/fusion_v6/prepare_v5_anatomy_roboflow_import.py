from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import shutil
import zipfile

EXP = Path(__file__).resolve().parent

CANDIDATES = (
    EXP
    / "results/anatomy_v5_bonefract_candidates_v1/candidates.csv"
)

V5_SPLITS = (
    EXP / "data/splits/classification_v5_mixed_v2"
)

LOCKED212 = (
    EXP / "data/splits/locked_test_212/locked_test_212.csv"
)

OUT = (
    EXP
    / "results/anatomy_v5_bonefract_roboflow_import_v1"
)

PACKAGE = OUT / "V5_BoneFract_Anatomy_Roboflow_Import"

ZIP_PATH = (
    OUT / "V5_BoneFract_Anatomy_Roboflow_Import.zip"
)

def load_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def sha_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()

def norm(x):
    return str(x or "").strip().lower()

print("=" * 85)
print("V5 ANATOMIJOS - ROBOFLOW IMPORTO PARUOSIMAS")
print("=" * 85)

if OUT.exists():
    raise RuntimeError(
        "Importo katalogas jau egzistuoja. "
        "Nieko neperrasome: " + str(OUT)
    )

candidates = load_csv(CANDIDATES)

train = load_csv(V5_SPLITS / "train.csv")
val = load_csv(V5_SPLITS / "val.csv")
test = load_csv(V5_SPLITS / "test.csv")
locked = load_csv(LOCKED212)

if (len(candidates), len(train), len(val), len(test), len(locked)) != (
    84, 5132, 634, 515, 212
):
    raise RuntimeError(
        "Pasikeite kandidatu arba V5/TEST rinkiniu dydziai."
    )

v5_roles = {}

for split, rows in (
    ("train", train),
    ("val", val),
    ("test", test)
):
    for row in rows:
        sha = norm(row["sha256"])

        if sha in v5_roles:
            raise RuntimeError("V5 SHA kartojasi: " + sha)

        v5_roles[sha] = split

protected = {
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

seen = set()
selected_patients = set()
stats = Counter()

# Visos patikros pries kuriant naujus failus.
for row in candidates:
    sha = norm(row["sha256"])
    split = norm(row["split"])
    patient = norm(row.get("patient_group"))

    if sha in seen:
        raise RuntimeError("Kandidatas kartojasi: " + sha)

    seen.add(sha)

    if split not in ("train", "val"):
        raise RuntimeError("Netinkamas split: " + split)

    if v5_roles.get(sha) != split:
        raise RuntimeError(
            "Kandidato split neatitinka V5: " + sha
        )

    if sha in protected:
        raise RuntimeError(
            "TEST vaizdas pateko i Roboflow importa: " + sha
        )

    if patient:
        if patient in protected_patients:
            raise RuntimeError(
                "TEST pacientas pateko i Roboflow importa: "
                + patient
            )

        if patient in selected_patients:
            raise RuntimeError(
                "Kartojasi atrinktas pacientas: " + patient
            )

        selected_patients.add(patient)

    source = Path(row["image_path"])

    if not source.is_file():
        raise FileNotFoundError(source)

    if sha_file(source) != sha:
        raise RuntimeError(
            "Vaizdo turinys neatitinka SHA: " + str(source)
        )

    stats[split] += 1
    stats[(split, norm(row["class_id"]))] += 1

if stats["train"] != 72 or stats["val"] != 12:
    raise RuntimeError(
        "Netinkamas TRAIN/VALID kandidatu skaicius."
    )

if (
    stats[("train", "1")] != 48
    or stats[("train", "0")] != 24
    or stats[("val", "1")] != 8
    or stats[("val", "0")] != 4
):
    raise RuntimeError(
        "Pasikeite atrinktu klasiu pasiskirstymas."
    )

OUT.mkdir(parents=True, exist_ok=False)

(PACKAGE / "train").mkdir(parents=True)
(PACKAGE / "valid").mkdir(parents=True)

manifest = []

for row in candidates:
    sha = norm(row["sha256"])
    split = norm(row["split"])
    source = Path(row["image_path"])

    # Unikalus failo vardas, kad Roboflow
    # nesupainiotu vienodu pavadinimu.
    filename = f"{sha}{source.suffix.lower()}"

    target = PACKAGE / (
        "train" if split == "train" else "valid"
    ) / filename

    shutil.copy2(source, target)

    if sha_file(target) != sha:
        raise RuntimeError(
            "Kopijuoto vaizdo SHA neatitinka: " + sha
        )

    manifest.append({
        "review_id": row["review_id"],
        "split": split,
        "sha256": sha,
        "filename": filename,
        "class_id": row["class_id"],
        "patient_group": row.get("patient_group", ""),
        "original_image_path": str(source),
        "review_status": row.get("review_status", "")
    })

with (PACKAGE / "manifest.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(manifest[0].keys())
    )
    writer.writeheader()
    writer.writerows(manifest)

readme = """V5 BONEFRACT ANATOMY SEGMENTATION - ROBOFLOW IMPORT

Images: 84
TRAIN: 72
VALID: 12

Task: Instance Segmentation
Classes:
  0: Distal
  1: Proximal
  2: Shaft

IMPORTANT:
- Images do not contain segmentation annotations yet.
- Mark only HUMERUS anatomical structures.
- Do NOT mark radius, ulna or other bones as humerus.
- Use polygon annotations, not bounding boxes.
- Annotate only visible anatomical regions.
- Keep the provided TRAIN/VALID split.
- Do not use TEST images.
- Do not apply Roboflow augmentations or preprocessing
  before exporting the reviewed annotations.
- Export as YOLOv8 Instance Segmentation.
- Keep original image names for SHA mapping.

These images are from the approved V5 candidate set.
"""

(PACKAGE / "README.txt").write_text(
    readme, encoding="utf-8"
)

metadata = {
    "dataset": "V5_BoneFract_Anatomy_Roboflow_Import",
    "images": len(manifest),
    "train": stats["train"],
    "val": stats["val"],
    "classes": {
        "0": "Distal",
        "1": "Proximal",
        "2": "Shaft"
    },
    "annotation_status": "UNLABELED",
    "test_protected": True
}

(PACKAGE / "metadata.json").write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8"
)

with zipfile.ZipFile(
    ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED,
    compresslevel=4
) as z:
    for p in PACKAGE.rglob("*"):
        if p.is_file():
            z.write(
                p,
                p.relative_to(PACKAGE)
            )

print("\n" + "=" * 85)
print("ROBOFLOW IMPORTAS PARUOSTAS")
print("=" * 85)

print("TRAIN:", stats["train"])
print("VALID:", stats["val"])
print("IS VISO:", len(manifest))

print("\nZIP:", ZIP_PATH)
print("ZIP dydis:", round(ZIP_PATH.stat().st_size/1024**2, 2), "MB")
print("Manifestas:", PACKAGE / "manifest.csv")

print("\nV4 ir V5 duomenys nepakeisti.")
print("TEST515 ir TEST212 neitraukti.")
print("GPU nenaudotas.")
