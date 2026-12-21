from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import zipfile

EXP = Path(__file__).resolve().parent

SELECTED = (
    EXP
    / "results/anatomy_test50_final_selection/"
    "test50_selected_candidates.csv"
)

DUPLICATES = (
    EXP
    / "results/anatomy_test50_visual_duplicate_audit/"
    "candidate_status.csv"
)

TEST515 = (
    EXP
    / "data/splits/classification_v5_mixed_v2/test.csv"
)

OUT = (
    EXP
    / "results/anatomy_test50_roboflow_import_v1"
)

OUT.mkdir(parents=True, exist_ok=True)

ZIP_PATH = OUT / "Anatomy_V5_TEST50_Roboflow_Import.zip"
MANIFEST_PATH = OUT / "test50_import_manifest.csv"
SUMMARY_PATH = OUT / "import_summary.json"

def load_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:
        return list(csv.DictReader(f))

def sha_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()

def norm(value):
    return str(value or "").strip().lower()

selected = load_csv(SELECTED)
duplicate_status = load_csv(DUPLICATES)
test515 = load_csv(TEST515)

print("=" * 90)
print("V5 ANATOMIJOS TEST50 - ROBOFLOW IMPORTO PARUOSIMAS")
print("=" * 90)

if len(selected) != 50:
    raise RuntimeError(
        f"Atrinkta {len(selected)} vaizdu, reikia 50"
    )

if len(duplicate_status) != 50:
    raise RuntimeError(
        "Vizualiniu dublikatu auditas nepilnas"
    )

if ZIP_PATH.exists() or MANIFEST_PATH.exists():
    raise RuntimeError(
        "Importo failai jau egzistuoja. "
        "Nieko neperrasome."
    )

test_sha = {
    norm(r["sha256"])
    for r in test515
}

duplicate_map = {
    r["review_id"]: r
    for r in duplicate_status
}

manifest = []
used_sha = set()
used_names = set()
patients = set()

for row in selected:

    rid = row["review_id"]
    sha = norm(row["sha256"])

    source = Path(row["image_path"])

    if row.get("audit_status") != "PASS_BASIC_CHECKS":
        raise RuntimeError(
            f"{rid}: nepraejo pradinio audito"
        )

    if rid not in duplicate_map:
        raise RuntimeError(
            f"{rid}: truksta dublikatu audito"
        )

    duplicate = duplicate_map[rid]

    if int(duplicate["suspicious_pairs"]) != 0:
        raise RuntimeError(
            f"{rid}: yra itartinu dublikatu"
        )

    if sha not in test_sha:
        raise RuntimeError(
            f"{rid}: nera TEST515 rinkinyje"
        )

    if not source.is_file():
        raise FileNotFoundError(source)

    actual_sha = sha_file(source)

    if actual_sha != sha:
        raise RuntimeError(
            f"{rid}: originalaus vaizdo SHA neatitinka"
        )

    if sha in used_sha:
        raise RuntimeError(
            f"{rid}: kartojasi SHA256"
        )

    used_sha.add(sha)

    extension = source.suffix.lower()

    if extension not in {
        ".png", ".jpg", ".jpeg", ".bmp", ".webp",
        ".tif", ".tiff"
    }:
        raise RuntimeError(
            f"{rid}: nepalaikomas formatas {extension}"
        )

    # SHA pavadinimas leidzia atkurti originalia
    # rentgenograma po Roboflow eksporto.
    filename = sha + extension

    if filename in used_names:
        raise RuntimeError(
            "Kartojasi eksportuojamas pavadinimas"
        )

    used_names.add(filename)

    patient = row["patient_group"].strip()

    if patient:
        patients.add(patient.lower())

    manifest.append({
        "review_id": rid,
        "sha256": sha,
        "class_id": row["class_id"],
        "region": row["region"],
        "patient_group": patient,
        "previous_split": row["previous_split"],
        "original_image_path": str(source),
        "roboflow_filename": filename,
        "intended_split": "test",
        "annotation_status": "PENDING_MANUAL"
    })

if len(manifest) != 50:
    raise RuntimeError("Neteisingas manifestas")

# -------------------------------------------------------
# ZIP: TIK ORIGINALIOS RENTGENOGRAMOS
# -------------------------------------------------------

with zipfile.ZipFile(
    ZIP_PATH,
    "w",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=6
) as z:

    for record in manifest:

        source = Path(record["original_image_path"])

        # Jokio resize, augmentavimo ar konvertavimo.
        z.write(
            source,
            arcname=record["roboflow_filename"]
        )

with zipfile.ZipFile(ZIP_PATH) as z:

    if z.testzip() is not None:
        raise RuntimeError("ZIP vientisumo klaida")

    image_names = [
        n for n in z.namelist()
        if not n.endswith("/")
    ]

    if len(image_names) != 50:
        raise RuntimeError(
            "ZIP neturi tiksliai 50 vaizdu"
        )

    for record in manifest:
        name = record["roboflow_filename"]

        if name not in image_names:
            raise RuntimeError(
                "ZIP truksta vaizdo: " + name
            )

        packed_sha = hashlib.sha256(
            z.read(name)
        ).hexdigest()

        if packed_sha != record["sha256"]:
            raise RuntimeError(
                "ZIP viduje vaizdo SHA neatitinka: " + name
            )

# -------------------------------------------------------
# CSV MANIFESTAS
# -------------------------------------------------------

with MANIFEST_PATH.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(manifest[0].keys())
    )

    writer.writeheader()
    writer.writerows(manifest)

summary = {
    "dataset": "Anatomy_V5_TEST50",
    "images": len(manifest),
    "unique_patients": len(patients),
    "regions": dict(
        Counter(r["region"] for r in manifest)
    ),
    "fracture_classes": dict(
        Counter(r["class_id"] for r in manifest)
    ),
    "split": "TEST_ONLY",
    "training_allowed": False,
    "validation_for_tuning_allowed": False,
    "manual_anatomy_masks_required": True,
    "classes": {
        "0": "Distal",
        "1": "Proximal",
        "2": "Shaft"
    },
    "zip_sha256": sha_file(ZIP_PATH),
    "historical_v3_exposure": True,
    "fully_independent_of_previous_models": False,
    "limitations": [
        "V3 TRAIN/VALID historical exposure",
        "pHash/dHash audit does not guarantee all near-duplicates were detected",
        "Manual anatomical annotation quality requires review",
        "Patient-level independence from every historical model is not fully proven"
    ]
}

SUMMARY_PATH.write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n" + "=" * 90)
print("ROBOFLOW TEST50 IMPORTAS PARUOSTAS")
print("=" * 90)

print("Vaizdai:", len(manifest))
print("Unikalus pacientai:", len(patients))

print("\nAnatomines sritys:")
print(summary["regions"])

print("\nLuzio klases:")
print(summary["fracture_classes"])

print("\nZIP:", ZIP_PATH)
print("ZIP dydis:", round(
    ZIP_PATH.stat().st_size / 1024**2, 2
), "MB")

print("\nManifestas:", MANIFEST_PATH)
print("Suvestine:", SUMMARY_PATH)

print("\nVisi 50 originaliu failu patikrinti SHA256.")
print("ZIP vientisumas patikrintas.")
print("Originalus vaizdai nepakeisti.")
print("V5 TRAIN/VALID/TEST515 nepakeisti.")
print("GPU nenaudotas.")

print("=" * 90)
