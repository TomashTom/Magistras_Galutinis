from pathlib import Path
from collections import defaultdict
import hashlib
import json
import random
import re

import pandas as pd


# =====================================================
# 1. KELIAI
# =====================================================

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent

assert ROOT.name == "Magistras_v2"
assert EXP.name == "Magistras_Naujas_Nepriklausomas_Tyrimas"

MURA = ROOT / "data/raw/MURA-v1.1"

OLD_MANIFEST = ROOT / (
    "data/splits/end_to_end_manual_212_v2/"
    "end_to_end_manual_212_v2_locked.csv"
)

NEW_MANIFEST = ROOT / (
    "data/splits/end_to_end_corrected_212_v3/"
    "end_to_end_corrected_212_v3_PRELIMINARUS.csv"
)

OUT = EXP / "data/splits/locked_test_212"

TEST_CSV = OUT / "locked_test_212.csv"
NEGATIVE_CSV = OUT / "negative_106.csv"
SUMMARY_JSON = OUT / "selection_summary.json"

SEED = 20261126


# =====================================================
# 2. FUNKCIJOS
# =====================================================

def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )


def mura_patients(text):
    text = str(text).replace("\\", "/")

    matches = re.findall(
        r"MURA-v1\.1/(?:train|valid)/XR_[A-Z_]+/"
        r"(patient\d+)",
        text,
        flags=re.I
    )

    return {p.lower() for p in matches}


# =====================================================
# 3. PATIKRINAME ORIGINALIUS 106 LUZIUS
# =====================================================

print("\n=== 1. ORIGINALUS 106 LUZIO ATVEJAI ===")

old = read_csv(OLD_MANIFEST)
new = read_csv(NEW_MANIFEST)

old_pos = old[old["gt_fracture"] == "1"].copy()
new_pos = new[new["gt_fracture"] == "1"].copy()

assert len(old_pos) == 106
assert len(new_pos) == 106

assert new_pos["gt_zone"].value_counts().to_dict() == {
    "Proximal": 28,
    "Shaft": 24,
    "Distal": 54
}

a = old_pos.sort_values("end_to_end_id").reset_index(drop=True)
b = new_pos.sort_values("end_to_end_id").reset_index(drop=True)

if not a.equals(b):
    raise RuntimeError(
        "Originalus 106 luzio irasai nesutampa!"
    )

positive_records = []
positive_hashes = set()
positive_patients = set()

for _, row in old_pos.iterrows():

    path = Path(row["resolved_image_path"])

    if not path.is_file():
        raise FileNotFoundError(path)

    sha = sha256_file(path)

    if sha != row["sha256"].strip().lower():
        raise RuntimeError(
            f"SHA256 neatitikimas: {row['end_to_end_id']}"
        )

    positive_hashes.add(sha)

    patients = set()

    for field in (
        "source_ref",
        "resolved_image_path",
        "all_source_refs",
    ):
        patients.update(
            mura_patients(row.get(field, ""))
        )

    positive_patients.update(patients)

    positive_records.append({
        "test_id": row["end_to_end_id"],
        "sha256": sha,
        "gt_fracture": 1,
        "gt_zone": row["gt_zone"],
        "source": row["source"],
        "source_ref": row["source_ref"],
        "image_path": str(path.resolve()),
        "mura_patient_id": ";".join(sorted(patients)),
        "selection_group": "ORIGINAL_106_FRACTURE",
    })

assert len(positive_hashes) == 106

print("Patikrinta:", len(positive_records))
print("106 originalus atvejai nepakite: TAIP")


# =====================================================
# 4. PATIKRINAME MURA PACIENTU TAPATYBES
# =====================================================

print("\n=== 2. MURA ORIGINALIU VAIZDU AUDITAS ===")

# Itraukiame ir Mendeley vaizdu atitikmenis MURA,
# jeigu ju SHA256 sutampa.

mura_sha_patients = defaultdict(set)
negative_candidates = defaultdict(list)

total_negative = 0

for split in ("train", "valid"):

    folder = MURA / split / "XR_HUMERUS"

    if not folder.is_dir():
        raise FileNotFoundError(folder)

    for path in sorted(folder.glob("patient*/study*/*.png")):

        patient = path.parent.parent.name.lower()
        sha = sha256_file(path)

        mura_sha_patients[sha].add(patient)

        if path.parent.name.lower().endswith("_negative"):

            total_negative += 1

            negative_candidates[patient].append(
                (path, sha)
            )


# MURA pacientai, kuriu vaizdai sutampa
# su 106 originaliu luzio atveju.

for sha in positive_hashes:
    positive_patients.update(
        mura_sha_patients.get(sha, set())
    )


print("Visos MURA XR_HUMERUS negative:", total_negative)

print(
    "Unikalus negative pacientai:",
    len(negative_candidates)
)

print(
    "MURA pacientai susieti su teigiamais atvejais:",
    len(positive_patients)
)


# =====================================================
# 5. ATSITIKTINE 106 NEGATIVE ATRANKA
# =====================================================

print("\n=== 3. ATRINKIMAS ===")

rng = random.Random(SEED)

available_patients = sorted(
    set(negative_candidates) - positive_patients
)

rng.shuffle(available_patients)

if len(available_patients) < 106:
    raise RuntimeError(
        "Nepakanka 106 skirtingu pacientu."
    )

negative_records = []
used_hashes = set(positive_hashes)

for patient in available_patients:

    options = sorted(
        negative_candidates[patient],
        key=lambda x: str(x[0])
    )

    rng.shuffle(options)

    for path, sha in options:

        if sha in used_hashes:
            continue

        used_hashes.add(sha)

        source_ref = path.relative_to(
            ROOT / "data/raw"
        ).as_posix()

        negative_records.append({
            "test_id": (
                f"NEW_MURA_N{len(negative_records) + 1:03d}"
            ),
            "sha256": sha,
            "gt_fracture": 0,
            "gt_zone": "No fracture",
            "source": "MURA",
            "source_ref": source_ref,
            "image_path": str(path.resolve()),
            "mura_patient_id": patient,
            "selection_group": "NEW_MURA_NEGATIVE",
        })

        break

    if len(negative_records) == 106:
        break


if len(negative_records) != 106:
    raise RuntimeError(
        f"Atrinkta tik {len(negative_records)} is 106."
    )


# =====================================================
# 6. GALUTINES PATIKROS
# =====================================================

result = pd.DataFrame(
    positive_records + negative_records
)

assert len(result) == 212
assert result["sha256"].nunique() == 212
assert result["test_id"].nunique() == 212

assert result["gt_zone"].value_counts().to_dict() == {
    "No fracture": 106,
    "Distal": 54,
    "Proximal": 28,
    "Shaft": 24
}

negative_patients = {
    r["mura_patient_id"]
    for r in negative_records
}

assert len(negative_patients) == 106

assert not (
    positive_patients & negative_patients
)

assert all(
    Path(p).is_file()
    for p in result["image_path"]
)


# =====================================================
# 7. ISSAUGOME TIK NAUJAME APLANKE
# =====================================================

outputs = [TEST_CSV, NEGATIVE_CSV, SUMMARY_JSON]

for path in outputs:
    if path.exists():
        raise FileExistsError(
            f"Failas jau egzistuoja: {path}"
        )

OUT.mkdir(parents=True, exist_ok=True)

result.to_csv(
    TEST_CSV,
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(negative_records).to_csv(
    NEGATIVE_CSV,
    index=False,
    encoding="utf-8-sig"
)

summary = {
    "seed": SEED,
    "total": 212,
    "fracture": 106,
    "no_fracture": 106,
    "negative_source": "MURA XR_HUMERUS study_negative",
    "negative_unique_patients": 106,
    "positive_original_cases_unchanged": True,
    "selection_used_model_predictions": False,
    "new_training_started": False,
    "status": "RESERVED_PENDING_FULL_LEAKAGE_AUDIT",
    "limitations": [
        "Positive 106 cases used in previous experiments",
        "MURA negative is a source label, not independent clinical verification"
    ]
}

SUMMARY_JSON.write_text(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)


# =====================================================
# 8. REZULTATAI
# =====================================================

print("\n=== 4. REZERVUOTAS 212 RINKINYS ===")

print(result["gt_zone"].value_counts().to_string())

print("\n=== PATIKROS ===")

print("Viso rentgenogramu:", len(result))
print("Unikalus SHA256:", result["sha256"].nunique())

print(
    "106 originalus luziai nepakite: TAIP"
)

print(
    "106 negative is skirtingu MURA pacientu: TAIP"
)

print(
    "Teigiamu ir neigiamu MURA pacientu persidengimas: 0"
)

print(
    "Atranka pagal modeliu prognozes: NE"
)

print("\n=== ISSAUGOTI FAILAI ===")

print(TEST_CSV)
print(NEGATIVE_CSV)
print(SUMMARY_JSON)

print("\n=== BAIGTA ===")

print("Pagrindinio projekto failai nepakeisti.")
print("Nauju modeliu mokymas dar nepradetas.")
print("Dar reikalingas pilnas duomenu nutekejimo auditas.")
