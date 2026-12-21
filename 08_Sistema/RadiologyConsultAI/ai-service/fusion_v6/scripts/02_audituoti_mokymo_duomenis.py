from pathlib import Path
import json
import re
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent

assert ROOT.name == "Magistras_v2"
assert EXP.name == "Magistras_Naujas_Nepriklausomas_Tyrimas"

LOCKED = (
    EXP / "data/splits/locked_test_212/locked_test_212.csv"
)

OUT = EXP / "data/metadata"

EXCLUSIONS = OUT / "locked_test_exclusions.json"
AUDIT = OUT / "existing_training_data_audit.csv"


def read(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )


def clean(value):
    return str(value).strip().lower()


def mura_patients(row):
    found = set()

    fields = (
        "canonical_source_ref",
        "source_ref",
        "all_source_refs",
        "image_path",
        "resolved_image_path",
        "dataset_image",
    )

    for field in fields:
        value = str(row.get(field, ""))
        value = value.replace("\\", "/")

        matches = re.findall(
            r"MURA-v1\.1/(?:train|valid)/"
            r"XR_[^/]+/(patient\d+)",
            value,
            flags=re.I,
        )

        found.update(p.lower() for p in matches)

    source = clean(
        row.get(
            "canonical_source",
            row.get("source", "")
        )
    )

    patient = clean(row.get("patient_id", ""))

    if source == "mura":
        if re.fullmatch(r"patient\d+", patient):
            found.add(patient)

    return found


print("\n=== 1. REZERVUOTAS TESTAS ===")

locked = read(LOCKED)

assert len(locked) == 212
assert locked["sha256"].nunique() == 212

test_sha = set(
    locked["sha256"].map(clean)
)

test_patients = set()

for value in locked["mura_patient_id"]:
    for patient in str(value).split(";"):
        patient = clean(patient)

        if re.fullmatch(r"patient\d+", patient):
            test_patients.add(patient)

print("Rezervuotu vaizdu:", len(test_sha))
print("Rezervuotu MURA pacientu:", len(test_patients))


print("\n=== 2. ANKSTESNI MODELIU DUOMENYS ===")

datasets = []

dense = ROOT / (
    "data/splits/densenet161_mura_baseline_clean"
)

for split in ("train", "val", "test"):

    path = dense / f"{split}.csv"

    if path.is_file():
        datasets.append(
            (f"DenseNet_{split}", path)
        )


datasets.extend([
    (
        "Fracture_YOLO",
        ROOT / "data/splits/fracture_yolo_v3/all_samples.csv"
    ),
    (
        "Anatomy_YOLO",
        ROOT / "data/splits/anatomy_yolo_v2/all_samples.csv"
    ),
])


rows = []

for name, path in datasets:

    df = read(path)

    print(f"\n{name}: {len(df)} irasu")

    if "split" in df.columns:
        splits = df.groupby("split", dropna=False)
    else:
        splits = [("all", df)]

    for split_name, subset in splits:

        blocked_sha = 0
        blocked_patient = 0
        blocked_total = 0

        for _, row in subset.iterrows():

            sha_match = (
                clean(row.get("sha256", ""))
                in test_sha
            )

            patient_match = bool(
                mura_patients(row) & test_patients
            )

            if sha_match:
                blocked_sha += 1

            if patient_match:
                blocked_patient += 1

            if sha_match or patient_match:
                blocked_total += 1

        remaining = len(subset) - blocked_total

        record = {
            "dataset": name,
            "split": split_name,
            "total": len(subset),
            "blocked_sha256": blocked_sha,
            "blocked_mura_patient": blocked_patient,
            "blocked_total": blocked_total,
            "remaining": remaining,
        }

        rows.append(record)

        print(
            f"  {split_name}: "
            f"viso={len(subset)}, "
            f"blokuojami={blocked_total}, "
            f"lieka={remaining}"
        )


print("\n=== 3. ESAMI MOKYMO SKRIPTAI ===")

scripts_dir = ROOT / "scripts"

training_scripts = sorted(
    p for p in scripts_dir.glob("*.py")
    if (
        "train" in p.name.lower()
        or "training" in p.name.lower()
        or "finetune" in p.name.lower()
    )
    and any(
        word in p.name.lower()
        for word in (
            "dense",
            "yolo",
            "faster",
            "anatomy",
            "fracture",
        )
    )
)

for path in training_scripts:
    print(path.name)

print(
    "\nRasta galimu mokymo skriptu:",
    len(training_scripts)
)


print("\n=== 4. ISSAUGOME AUDITO REZULTATUS ===")

for path in (EXCLUSIONS, AUDIT):
    if path.exists():
        raise FileExistsError(
            f"Failas jau egzistuoja: {path}"
        )

OUT.mkdir(parents=True, exist_ok=True)

exclusions = {
    "locked_test_images": len(test_sha),
    "locked_mura_patients": len(test_patients),
    "blocked_sha256": sorted(test_sha),
    "blocked_mura_patients": sorted(test_patients),
    "rules": [
        "Exclude exact SHA256 matches",
        "Exclude all reserved MURA patients",
        "Audit cross-source duplicate images",
        "Audit near-duplicates before training",
        "Do not reuse old study-trained checkpoints",
        "Never select training data using locked test predictions"
    ]
}

EXCLUSIONS.write_text(
    json.dumps(
        exclusions,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

pd.DataFrame(rows).to_csv(
    AUDIT,
    index=False,
    encoding="utf-8-sig"
)

print("\n=== AUDITAS BAIGTAS ===")

print("\nApsaugos sarasas:")
print(EXCLUSIONS)

print("\nMokymo duomenu auditas:")
print(AUDIT)

print("\nPagrindinio projekto failai nepakeisti.")
print("Mokymo duomenys dar neperskirstyti.")
print("Modeliai dar nepradeti mokyti.")
