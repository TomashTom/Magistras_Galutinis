from pathlib import Path
from collections import Counter
import csv
import hashlib
import json

EXP = Path(__file__).resolve().parent

REVIEW = (
    EXP / "results/anatomy_test50_candidate_review/all_candidates.csv"
)

SPLITS = EXP / "data/splits/classification_v5_mixed_v2"

ANATOMY = (
    EXP / "data/anatomy_segmentation_v5_final/source_manifest.csv"
)

OUT = EXP / "results/anatomy_test50_final_selection"
OUT.mkdir(parents=True, exist_ok=True)

EXCLUDE = {
    "T006", "T007", "T010",
    "T011", "T029", "T034"
}

SHOULDER = {
    "T049", "T051", "T054",
    "T061", "T085", "T107",
    "T140", "T141", "T142"
}

SELECTED = (
    {f"T{i:03d}" for i in range(1, 48)} - EXCLUDE
) | SHOULDER

def load(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def norm(value):
    return str(value or "").strip().lower()

def patient(value):
    p = norm(value)
    return "" if p in {
        "", "unknown", "none", "null", "nan", "-", "n/a"
    } else p

def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

review = load(REVIEW)
train = load(SPLITS / "train.csv")
valid = load(SPLITS / "val.csv")
test = load(SPLITS / "test.csv")
anatomy = load(ANATOMY)

selected = [
    dict(row) for row in review
    if row["review_id"] in SELECTED
]

if len(selected) != 50:
    raise RuntimeError(
        f"Atrinkta {len(selected)}, o reikia 50."
    )

if len({r["review_id"] for r in selected}) != 50:
    raise RuntimeError("Kartojasi kandidatu ID.")

test_sha = {norm(r["sha256"]) for r in test}

trainval_sha = {
    norm(r["sha256"]) for r in train + valid
}

anatomy_trainval_sha = {
    norm(r["original_sha256"])
    for r in anatomy
    if norm(r["split"]) in ("train", "val")
}

all_anatomy_sha = {
    norm(r["original_sha256"])
    for r in anatomy
}

trainval_patients = {
    patient(r.get("patient_group"))
    for r in train + valid
}
trainval_patients.discard("")

anatomy_patients = {
    patient(r.get("patient_group"))
    for r in anatomy
    if norm(r["split"]) in ("train", "val")
}
anatomy_patients.discard("")

errors = []
warnings = []
verified = []

for row in selected:

    rid = row["review_id"]
    sha = norm(row["sha256"])
    p = patient(row.get("patient_group"))
    path = Path(row["image_path"])

    issues = []

    if not path.is_file():
        issues.append("MISSING_FILE")
    elif sha_file(path) != sha:
        issues.append("SHA_MISMATCH")

    if sha not in test_sha:
        issues.append("NOT_IN_TEST515")

    if sha in trainval_sha:
        issues.append("CLASSIFICATION_TRAINVAL_SHA")

    if sha in anatomy_trainval_sha:
        issues.append("ANATOMY_TRAINVAL_SHA")

    if sha in all_anatomy_sha:
        issues.append("ALREADY_HAS_ANATOMY_MASK")

    if p and p in trainval_patients:
        issues.append("CLASSIFICATION_PATIENT_OVERLAP")

    if p and p in anatomy_patients:
        issues.append("ANATOMY_PATIENT_OVERLAP")

    if not p:
        warnings.append(f"{rid}: UNKNOWN_PATIENT")

    if issues:
        errors.append((rid, issues))

    row["patient_check"] = "KNOWN" if p else "UNKNOWN"
    row["audit_status"] = (
        "FAILED" if issues else "PASS_BASIC_CHECKS"
    )

    verified.append(row)

print("=" * 85)
print("V5 ANATOMIJOS TEST50 - GALUTINIS KANDIDATU AUDITAS")
print("=" * 85)

print("\n1. ATRANKA")
print("-" * 85)

print("Atrinkta vaizdu:", len(verified))

print("Anatomines sritys:")
print(dict(Counter(r["region"] for r in verified)))

print("\nLuzio klases:")
print(dict(Counter(r["class_id"] for r in verified)))

print("\nAnkstesne istorija:")
print(dict(Counter(r["previous_split"] for r in verified)))

patients = {
    patient(r["patient_group"])
    for r in verified
    if patient(r["patient_group"])
}

print("\nUnikalus zinomi pacientai:", len(patients))
print(
    "Vaizdai be zinomo paciento:",
    sum(not patient(r["patient_group"]) for r in verified)
)

print("\n2. TIESIOGINIAI SUTAPIMAI")
print("-" * 85)

print("Kritines klaidos:", len(errors))
print("Perspejimai:", len(warnings))

for rid, issues in errors:
    print("KLAIDA:", rid, ",".join(issues))

for warning in warnings[:15]:
    print("PERSPĖJIMAS:", warning)

fields = list(verified[0].keys())

output_csv = OUT / "test50_selected_candidates.csv"

with output_csv.open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(verified)

summary = {
    "selected_images": len(verified),
    "regions": dict(Counter(r["region"] for r in verified)),
    "classes": dict(Counter(r["class_id"] for r in verified)),
    "known_unique_patients": len(patients),
    "errors": errors,
    "warnings": warnings,
    "historical_v3_exposure": True,
    "independent_of_all_previous_models": False,
    "status": (
        "BASIC_CHECKS_PASSED"
        if not errors else "FAILED"
    ),
    "limitations": [
        "V3 TRAIN/VALID history prevents claiming full historical independence.",
        "Visual near-duplicate audit is not yet completed.",
        "Original images require final visual suitability review.",
        "Full historical model exposure has not been exhaustively audited."
    ]
}

(OUT / "audit_summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n3. REZULTATAS")
print("-" * 85)

if errors:
    print("AUDITAS NEPRAEITAS.")
    print("ZIP NEGALIMA RUOSTI, KOL KLAIDOS NEISPRESTOS.")
else:
    print("PIRMINES TIESIOGINIU SUTAPIMU PATIKROS PRAEITOS.")
    print("VISISKAS TEST NEPRIKLAUSOMUMAS DAR NEIRODYTAS.")

print("\nManifestas:", output_csv)
print("Suvestine:", OUT / "audit_summary.json")
print("\nDuomenys nepakeisti. GPU nenaudotas.")
print("=" * 85)
