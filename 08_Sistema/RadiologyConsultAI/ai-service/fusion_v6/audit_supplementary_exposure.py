from pathlib import Path
import json
import re
import hashlib
import pandas as pd

ROOT = Path.cwd()
P = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

A = P / (
    "results/original_vs_fusion_v6/"
    "training_exposure_audit"
)

OUT = A / "supplementary_audit"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("SUPPLEMENTARY TRAINING EXPOSURE AUDIT")
print("=" * 70)

# ============================================================
# 1. REFERENCE POPULATIONS
# ============================================================

old = pd.read_csv(
    ROOT / (
        "results/MAGISTRINIO_TYRIMO_REZULTATAI_ATSISKAITYMUI/"
        "07_END_TO_END_GALUTINIS_TESTAS/lenteles/"
        "01_end_to_end_manual_212_v2_predictions.csv"
    ),
    low_memory=False
)

new = pd.read_csv(
    P / (
        "results/fusion_v6/final_test_evaluation/"
        "TEST1016/component_analysis/"
        "fusion_v6_test1016_components.csv"
    ),
    low_memory=False
)

new = new[new["evaluation_subset"] == "TEST212"].copy()

for df in [old, new]:

    df["sha256"] = (
        df["sha256"].astype(str)
        .str.strip().str.lower()
    )

    assert len(df) == 212
    assert df["sha256"].is_unique

old_hashes = set(old["sha256"])
new_hashes = set(new["sha256"])

shared = old_hashes & new_hashes

assert len(shared) == 117

populations = {
    "OLD212": old_hashes,
    "NEW212": new_hashes,
    "SHARED117": shared,
    "OLD95": old_hashes - shared,
    "NEW95": new_hashes - shared
}

ref = pd.concat([
    old[["sha256", "gt_fracture"]],
    new[["sha256", "gt_fracture"]]
]).drop_duplicates("sha256")

gt_lookup = ref.set_index("sha256")["gt_fracture"].to_dict()

print("[1/7] Reference populations verified")

# ============================================================
# 2. MISSING DATASETS
# ============================================================

audit = pd.read_csv(A / "dataset_scan_audit.csv")

missing = audit[
    audit["status"] == "NO_HASH_EVIDENCE"
].copy()

assert len(missing) == 8

records = []
patient_records = []
file_audit = []

HASH_RE = re.compile(r"^[0-9a-f]{64}$")
PATIENT_RE = re.compile(r"patient\d+", re.I)

def normalize_split(value):

    value = str(value).strip().lower()

    return {
        "train": "TRAIN",
        "training": "TRAIN",
        "val": "VALID",
        "valid": "VALID",
        "validation": "VALID",
        "test": "TEST",
        "calibration": "CALIBRATION",
        "calib": "CALIBRATION",
        "dev": "DEV",
        "secondary": "SECONDARY"
    }.get(value, "UNKNOWN")


def file_role(path, dataset):

    stem = path.stem.lower()

    direct = normalize_split(stem)

    if direct != "UNKNOWN":
        return direct

    if dataset == "fusion_dev_v1":
        return "DEV"

    if stem == "secondary_evaluation":
        return "SECONDARY"

    if stem == "development_filtered":
        return "CANDIDATE_POOL"

    if stem == "secondary_filtered":
        return "SECONDARY"

    return "UNKNOWN"


def normalize_patient(value):

    match = PATIENT_RE.search(str(value))

    return match.group(0).lower() if match else None


# ============================================================
# 3. READ ALL MISSING CSV FILES
# ============================================================

for _, ds in missing.iterrows():

    folder = Path(ds["path"])

    for path in sorted(folder.rglob("*.csv")):

        df = pd.read_csv(path, low_memory=False)

        if "sha256" not in df.columns:
            continue

        role = file_role(path, ds["dataset"])

        valid = 0

        for _, row in df.iterrows():

            image_hash = str(
                row["sha256"]
            ).strip().lower()

            if not HASH_RE.fullmatch(image_hash):
                continue

            valid += 1

            split = role

            if split == "UNKNOWN" and "split" in df.columns:

                split = normalize_split(row["split"])

            records.append({
                "generation": ds["generation"],
                "component": ds["component"],
                "dataset": ds["dataset"],
                "split": split,
                "sha256": image_hash,
                "evidence": "SUPPLEMENTARY_MANIFEST",
                "hash_field": "sha256",
                "evidence_path": str(path)
            })

            patient = None

            for col in [
                "patient_id",
                "patient_group",
                "image_path",
                "source_image_path",
                "canonical_source_ref"
            ]:

                if col in df.columns:

                    patient = normalize_patient(row[col])

                    if patient:
                        break

            if patient:

                patient_records.append({
                    "generation": ds["generation"],
                    "component": ds["component"],
                    "dataset": ds["dataset"],
                    "split": split,
                    "patient_id": patient,
                    "sha256": image_hash
                })

        file_audit.append({
            "dataset": ds["dataset"],
            "file": path.name,
            "role": role,
            "rows": len(df),
            "valid_hashes": valid
        })

supplement = pd.DataFrame(records)

assert not supplement.empty

supplement.to_csv(
    OUT / "supplementary_hash_registry.csv",
    index=False
)

file_audit = pd.DataFrame(file_audit)

file_audit.to_csv(
    OUT / "supplementary_file_audit.csv",
    index=False
)

print("[2/7] Previously missed CSV files scanned")

# ============================================================
# 4. COMBINE ORIGINAL AND SUPPLEMENTARY EVIDENCE
# ============================================================

original = pd.read_csv(
    A / "dataset_hash_registry.csv",
    low_memory=False
)

combined = pd.concat(
    [original, supplement],
    ignore_index=True
)

combined = combined.drop_duplicates([
    "generation",
    "component",
    "dataset",
    "split",
    "sha256"
])

combined.to_csv(
    OUT / "combined_hash_registry.csv",
    index=False
)

rows = []

for keys, part in combined.groupby([
    "generation", "component", "dataset", "split"
]):

    hashes = set(part["sha256"])

    result = {
        "generation": keys[0],
        "component": keys[1],
        "dataset": keys[2],
        "split": keys[3],
        "unique_hashes": len(hashes)
    }

    for name, reference_hashes in populations.items():

        result[name] = len(hashes & reference_hashes)

    rows.append(result)

summary = pd.DataFrame(rows)

summary.to_csv(
    OUT / "combined_overlap_summary.csv",
    index=False
)

print("[3/7] Original and supplementary evidence combined")

# ============================================================
# 5. SHARED117 EXPOSURE
# ============================================================

exposure_roles = {
    "TRAIN", "VALID", "DEV", "CALIBRATION"
}

exposed = combined[
    combined["sha256"].isin(shared)
    & combined["split"].isin(exposure_roles)
].copy()

exposed["gt_fracture"] = exposed["sha256"].map(gt_lookup)

exposed.to_csv(
    OUT / "shared117_exposure_evidence.csv",
    index=False
)

exposed_hashes = set(exposed["sha256"])

remaining = shared - exposed_hashes

remaining_df = ref[
    ref["sha256"].isin(remaining)
].copy()

remaining_df.to_csv(
    OUT / "shared_no_detected_exact_exposure.csv",
    index=False
)

print("[4/7] Shared exposure registry updated")

# ============================================================
# 6. PARTIAL PATIENT EXPOSURE AUDIT
# ============================================================

patient_registry = pd.DataFrame(
    patient_records,
    columns=[
        "generation", "component", "dataset",
        "split", "patient_id", "sha256"
    ]
).drop_duplicates()

patient_registry.to_csv(
    OUT / "supplementary_patient_registry.csv",
    index=False
)

shared_mura = old[
    old["sha256"].isin(shared)
    & (old["source"] == "MURA")
].copy()

shared_mura["normalized_patient"] = (
    shared_mura["patient_id"].map(normalize_patient)
)

test_patients = set(
    shared_mura["normalized_patient"].dropna()
)

patient_hits = patient_registry[
    patient_registry["patient_id"].isin(test_patients)
    & patient_registry["split"].isin(exposure_roles)
]

patient_hits.to_csv(
    OUT / "supplementary_patient_overlap.csv",
    index=False
)

print("[5/7] Partial MURA patient audit complete")

# ============================================================
# 7. FROZEN MODEL CONFIGURATION EVIDENCE
# ============================================================

configs = [
    P / "results" / component
    / "final_component" / filename
    for component, filename in [
        ("classifier_mix_v1", "classifier_mix_config.json"),
        ("detector_mix_v1", "detector_mix_config.json"),
        ("anatomy_mix_v1", "anatomy_mix_config.json"),
        ("gradcam_mix_v1", "gradcam_mix_config.json"),
        ("fusion_v6", "fusion_v6_config.json")
    ]
]

config_registry = {}

path_records = []

def extract_paths(obj, prefix=""):

    if isinstance(obj, dict):

        for key, value in obj.items():

            extract_paths(
                value,
                f"{prefix}.{key}" if prefix else key
            )

    elif isinstance(obj, list):

        for i, value in enumerate(obj):

            extract_paths(value, f"{prefix}[{i}]")

    elif isinstance(obj, str):

        if any(
            x in obj.lower()
            for x in [
                ".pt", ".pth", ".ckpt",
                ".csv", ".yaml", ".json"
            ]
        ):

            path_records.append({
                "config": current_config,
                "key": prefix,
                "value": obj
            })


for path in configs:

    if not path.exists():
        continue

    current_config = path.name

    data = json.loads(
        path.read_text(encoding="utf-8-sig")
    )

    config_registry[path.name] = {
        "path": str(path),
        "sha256": hashlib.sha256(
            path.read_bytes()
        ).hexdigest(),
        "configuration": data
    }

    extract_paths(data)

(OUT / "frozen_config_registry.json").write_text(
    json.dumps(config_registry, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

pd.DataFrame(
    path_records,
    columns=["config", "key", "value"]
).to_csv(
    OUT / "frozen_model_path_evidence.csv",
    index=False
)

print("[6/7] Frozen configuration evidence saved")

# ============================================================
# 8. FUSION VALIDATION CANDIDATES
# ============================================================

fusion_files = []

for path in (
    P / "results/fusion_v6"
).rglob("*.csv"):

    name = str(path.relative_to(P)).lower()

    if "final_test_evaluation" in name:
        continue

    if any(k in name for k in [
        "valid", "calibration", "manifest"
    ]):

        try:

            cols = pd.read_csv(
                path, nrows=0
            ).columns

            if "sha256" in cols:

                fusion_files.append({
                    "path": str(path),
                    "columns": ", ".join(cols)
                })

        except Exception:
            pass

pd.DataFrame(
    fusion_files,
    columns=["path", "columns"]
).to_csv(
    OUT / "fusion_validation_candidates.csv",
    index=False
)

print("[7/7] Fusion validation candidates identified")

# ============================================================
# 9. TERMINAL SUMMARY
# ============================================================

print("\n[RECOVERED DATASETS]")

recovered = file_audit.groupby("dataset").agg(
    files=("file", "count"),
    valid_hashes=("valid_hashes", "sum")
)

print(recovered.to_string())

print("\n[SUPPLEMENTARY TRAIN / VALID OVERLAPS]")

part = summary[
    summary["dataset"].isin(missing["dataset"])
    & summary["split"].isin(exposure_roles)
]

print(
    part[[
        "dataset", "split", "unique_hashes",
        "OLD212", "NEW212", "SHARED117"
    ]].to_string(index=False)
)

print("\n[SHARED117 EXACT EXPOSURE]")

for generation in ["OLD", "NEW"]:

    hashes = set(
        exposed.loc[
            exposed["generation"] == generation,
            "sha256"
        ]
    )

    print(
        generation,
        "| exposed:", len(hashes),
        "| positive:", sum(gt_lookup[h] == 1 for h in hashes),
        "| negative:", sum(gt_lookup[h] == 0 for h in hashes)
    )

print("Remaining:", len(remaining))
print("Remaining positive:", int((remaining_df["gt_fracture"] == 1).sum()))
print("Remaining negative:", int((remaining_df["gt_fracture"] == 0).sum()))

print("\n[PARTIAL PATIENT AUDIT]")

print("Known shared MURA patients:", len(test_patients))
print("Overlapping patients:", patient_hits["patient_id"].nunique())

print("\n[FINAL STATUS]")

print("Recovered datasets:", len(recovered))
print("Frozen configurations:", len(config_registry))
print("Model path references:", len(path_records))
print("Fusion validation candidates:", len(fusion_files))
print("Model dataset mapping verified: False")
print("Full patient audit completed: False")
print("New inference: False")
print("New training: False")
print("Output:", OUT)

