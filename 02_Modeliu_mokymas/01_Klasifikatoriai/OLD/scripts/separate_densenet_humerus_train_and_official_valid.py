from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(
    r"C:\Users\smols\Documents\Magistras_v2"
)

INPUT_CSV = (
    PROJECT_ROOT
    / "reports"
    / "tables"
    / "densenet_classification_candidates_audit.csv"
)

BASELINE_CSV = (
    PROJECT_ROOT
    / "reports"
    / "tables"
    / "densenet_humerus_train_candidates.csv"
)

MURA_VALID_EVAL_CSV = (
    PROJECT_ROOT
    / "reports"
    / "tables"
    / "densenet_humerus_mura_valid_evaluation.csv"
)


# ============================================================
# LOAD
# ============================================================

df = pd.read_csv(
    INPUT_CSV,
    keep_default_na=False,
)


# ============================================================
# TIK MURA XR_HUMERUS
# ============================================================

humerus = df[
    (df["canonical_source"] == "MURA")
    &
    (
        df["canonical_source_ref"]
        .str.contains(
            "XR_HUMERUS",
            case=False,
            regex=False,
        )
    )
].copy()


# ============================================================
# MURA TRAIN -> BASELINE DEVELOPMENT DATA
# ============================================================

baseline = humerus[
    humerus["canonical_source_split"]
    == "train"
].copy()


# ============================================================
# MURA VALID -> ATSKIRAS EVALUATION SUBSET
# ============================================================

valid_eval = humerus[
    humerus["canonical_source_split"]
    == "valid"
].copy()


# ============================================================
# SAUGUMO PATIKROS
# ============================================================

if len(humerus) != 1013:
    raise RuntimeError(
        f"Tikėtasi 1013 XR_HUMERUS įrašų, "
        f"bet rasta {len(humerus)}."
    )


if len(baseline) + len(valid_eval) != len(humerus):
    raise RuntimeError(
        "Yra XR_HUMERUS įrašų, kurie nėra nei train, nei valid."
    )


if set(baseline["sha256"]) & set(valid_eval["sha256"]):
    raise RuntimeError(
        "TRAIN ir VALID evaluation turi bendrų SHA."
    )


train_patients = set(
    baseline["patient_id"]
)

valid_patients = set(
    valid_eval["patient_id"]
)

patient_overlap = (
    train_patients
    & valid_patients
)

if patient_overlap:
    raise RuntimeError(
        f"MURA train ir valid turi "
        f"{len(patient_overlap)} bendrų pacientų."
    )


# ============================================================
# PASKIRTIS
# ============================================================

baseline["dataset_role"] = (
    "densenet_baseline_development"
)

baseline["training_eligible"] = True


valid_eval["dataset_role"] = (
    "mura_official_valid_labeled_subset"
)

valid_eval["training_eligible"] = False


# ============================================================
# SAVE
# ============================================================

BASELINE_CSV.parent.mkdir(
    parents=True,
    exist_ok=True,
)

baseline.to_csv(
    BASELINE_CSV,
    index=False,
    encoding="utf-8-sig",
)

valid_eval.to_csv(
    MURA_VALID_EVAL_CSV,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# RESULT
# ============================================================

print()
print("=" * 100)
print("DENSENET161 MURA HUMERUS SEPARATION")
print("=" * 100)

print()
print("BASELINE DEVELOPMENT – MURA TRAIN")
print("-" * 100)

print(
    "Images:",
    len(baseline),
)

print(
    "Patients:",
    baseline["patient_id"].nunique(),
)

print(
    baseline["class_label"]
    .value_counts()
    .reindex(
        ["Fracture", "No fracture"],
        fill_value=0,
    )
    .to_string()
)


print()
print("MURA VALID – ATSKIRAS EVALUATION SUBSET")
print("-" * 100)

print(
    "Images:",
    len(valid_eval),
)

print(
    "Patients:",
    valid_eval["patient_id"].nunique(),
)

print(
    valid_eval["class_label"]
    .value_counts()
    .reindex(
        ["Fracture", "No fracture"],
        fill_value=0,
    )
    .to_string()
)

print()
print("EVIDENCE")

print(
    valid_eval["evidence"]
    .value_counts()
    .to_string()
)


print()
print("LEAKAGE CHECK")
print("-" * 100)

print(
    "TRAIN ↔ VALID SHA:",
    len(
        set(baseline["sha256"])
        &
        set(valid_eval["sha256"])
    ),
)

print(
    "TRAIN ↔ VALID patients:",
    len(patient_overlap),
)


print()
print("FAILAI")
print("-" * 100)

print(BASELINE_CSV)
print(MURA_VALID_EVAL_CSV)

print()
print("=" * 100)
print("DONE")
print("=" * 100)