from pathlib import Path
import hashlib
import json
import re
import time

import pandas as pd

START = time.perf_counter()

ROOT = Path.cwd()
P = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

OUT = P / "results/original_vs_fusion_v6/training_exposure_audit"
OUT.mkdir(parents=True, exist_ok=True)

OLD = ROOT / (
    "results/MAGISTRINIO_TYRIMO_REZULTATAI_ATSISKAITYMUI/"
    "07_END_TO_END_GALUTINIS_TESTAS/lenteles/"
    "01_end_to_end_manual_212_v2_predictions.csv"
)

NEW = P / (
    "results/fusion_v6/final_test_evaluation/"
    "TEST1016/component_analysis/"
    "fusion_v6_test1016_components.csv"
)

print("=" * 70)
print("OLD VS NEW - DATASET EXACT EXPOSURE AUDIT")
print("=" * 70)

# ============================================================
# 1. REFERENCE POPULATIONS
# ============================================================

old = pd.read_csv(OLD, low_memory=False)
new = pd.read_csv(NEW, low_memory=False)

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
union = old_hashes | new_hashes

populations = {
    "OLD212": old_hashes,
    "NEW212": new_hashes,
    "SHARED117": shared,
    "OLD95": old_hashes - shared,
    "NEW95": new_hashes - shared
}

assert len(shared) == 117
assert len(union) == 307

reference = pd.concat([
    old[["sha256", "gt_fracture"]],
    new[["sha256", "gt_fracture"]]
]).drop_duplicates("sha256")

gt_lookup = reference.set_index(
    "sha256"
)["gt_fracture"].to_dict()

print("[1/6] Reference populations verified")

# ============================================================
# 2. DATASET DISCOVERY
# ============================================================

datasets = []

def add_dataset(name, path, generation, component):

    datasets.append({
        "dataset": name,
        "path": path,
        "generation": generation,
        "component": component
    })


for name in [
    "densenet161_baseline",
    "densenet161_mura_baseline_clean"
]:

    add_dataset(
        name,
        ROOT / "data/splits" / name,
        "OLD",
        "CLASSIFICATION"
    )


for name in [
    "fracture_yolo_v1",
    "fracture_yolo_v2_no_implant",
    "fracture_yolo_v3"
]:

    add_dataset(
        name,
        ROOT / "data/derived" / name,
        "OLD",
        "DETECTION"
    )


for name in [
    "anatomy_yolo_v1",
    "anatomy_yolo_v2"
]:

    add_dataset(
        name,
        ROOT / "data/derived" / name,
        "OLD",
        "ANATOMY"
    )


add_dataset(
    "fusion_dev_v1",
    ROOT / "data/splits/fusion_dev_v1",
    "OLD",
    "FUSION"
)


D = P / "data"

if (D / "splits").exists():

    for path in sorted((D / "splits").iterdir()):

        if path.is_dir() and any(
            k in path.name.lower()
            for k in ["classification", "densenet"]
        ):

            add_dataset(
                path.name,
                path,
                "NEW",
                "CLASSIFICATION"
            )


if (D / "derived").exists():

    for path in sorted((D / "derived").iterdir()):

        if path.is_dir() and any(
            k in path.name.lower()
            for k in ["detection", "fracture"]
        ):

            add_dataset(
                path.name,
                path,
                "NEW",
                "DETECTION"
            )


for path in sorted(D.iterdir()):

    if (
        path.is_dir()
        and path.name.startswith("anatomy_segmentation_")
    ):

        add_dataset(
            path.name,
            path,
            "NEW",
            "ANATOMY"
        )


add_dataset(
    "detection_dataset_v1",
    D / "detection_dataset_v1",
    "NEW",
    "DETECTION"
)

print("[2/6] Candidate datasets:", len(datasets))

# ============================================================
# 3. HELPERS
# ============================================================

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff", ".webp"
}

SPLIT_MAP = {
    "train": "TRAIN",
    "training": "TRAIN",
    "val": "VALID",
    "valid": "VALID",
    "validation": "VALID",
    "test": "TEST",
    "calibration": "CALIBRATION",
    "calib": "CALIBRATION",
    "dev": "DEV"
}

HASH_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def normalize_split(value):

    value = str(value).strip().lower()

    return SPLIT_MAP.get(value, "UNKNOWN")


def split_from_path(path):

    for part in reversed(path.parts[:-1]):

        value = normalize_split(part)

        if value != "UNKNOWN":
            return value

    return "UNKNOWN"


def sha256_file(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


# ============================================================
# 4. SCAN DATASETS
# ============================================================

records = []
audit = []
errors = []

for ds in datasets:

    path = ds["path"]

    if not path.exists():

        audit.append({
            **ds,
            "status": "MISSING",
            "manifest_rows": 0,
            "physical_images": 0,
            "valid_hashes": 0
        })

        continue

    manifest_rows = 0
    physical_images = 0
    valid_hashes = 0

    # Read candidate manifests.

    for csv_path in sorted(path.rglob("*.csv")):

        if not any(
            k in csv_path.name.lower()
            for k in ["manifest", "split", "metadata"]
        ):
            continue

        try:

            df = pd.read_csv(
                csv_path,
                low_memory=False
            )

            columns = {
                c.lower(): c for c in df.columns
            }

            hash_cols = [
                columns[c]
                for c in [
                    "sha256",
                    "image_sha256",
                    "source_sha256",
                    "original_sha256",
                    "file_sha256"
                ]
                if c in columns
            ]

            split_col = next(
                (
                    columns[c]
                    for c in [
                        "split",
                        "dataset_split",
                        "target_split",
                        "assigned_split",
                        "new_split",
                        "output_split",
                        "destination_split"
                    ]
                    if c in columns
                ),
                None
            )

            if not hash_cols:
                continue

            manifest_rows += len(df)

            for _, row in df.iterrows():

                split = (
                    normalize_split(row[split_col])
                    if split_col
                    else split_from_path(
                        csv_path.relative_to(path)
                    )
                )

                for hash_col in hash_cols:

                    image_hash = str(
                        row[hash_col]
                    ).strip().lower()

                    if not HASH_PATTERN.fullmatch(image_hash):
                        continue

                    valid_hashes += 1

                    records.append({
                        "dataset": ds["dataset"],
                        "generation": ds["generation"],
                        "component": ds["component"],
                        "split": split,
                        "sha256": image_hash,
                        "evidence": "MANIFEST",
                        "hash_field": hash_col,
                        "evidence_path": str(csv_path)
                    })

        except Exception as e:

            errors.append({
                "path": str(csv_path),
                "error": str(e)
            })

    # Hash actual dataset images.

    for image_path in path.rglob("*"):

        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        relative = image_path.relative_to(path)

        if any(
            part.lower() in {
                "figures", "plots", "previews",
                "visualizations", "review",
                "annotation_snapshot_v1"
            }
            for part in relative.parts
        ):
            continue

        try:

            image_hash = sha256_file(image_path)

            physical_images += 1
            valid_hashes += 1

            records.append({
                "dataset": ds["dataset"],
                "generation": ds["generation"],
                "component": ds["component"],
                "split": split_from_path(relative),
                "sha256": image_hash,
                "evidence": "PHYSICAL_IMAGE",
                "hash_field": "computed_sha256",
                "evidence_path": str(image_path)
            })

        except Exception as e:

            errors.append({
                "path": str(image_path),
                "error": str(e)
            })

    audit.append({
        **ds,
        "status": (
            "SCANNED"
            if valid_hashes else "NO_HASH_EVIDENCE"
        ),
        "manifest_rows": manifest_rows,
        "physical_images": physical_images,
        "valid_hashes": valid_hashes
    })

print("[3/6] Dataset scanning complete")

# ============================================================
# 5. EXPOSURE ANALYSIS
# ============================================================

registry = pd.DataFrame(records)

assert not registry.empty

registry.to_csv(
    OUT / "dataset_hash_registry.csv",
    index=False
)

hits = registry[
    registry["sha256"].isin(union)
].copy()

hits["gt_fracture"] = hits["sha256"].map(gt_lookup)

for name, hashes in populations.items():

    hits[name] = hits["sha256"].isin(hashes)

hits.to_csv(
    OUT / "all_exact_overlap_evidence.csv",
    index=False
)

unique_registry = registry.drop_duplicates([
    "generation",
    "component",
    "dataset",
    "split",
    "sha256"
])

rows = []

for keys, part in unique_registry.groupby([
    "generation",
    "component",
    "dataset",
    "split"
]):

    hashes = set(part["sha256"])

    row = {
        "generation": keys[0],
        "component": keys[1],
        "dataset": keys[2],
        "split": keys[3],
        "unique_hashes": len(hashes)
    }

    for name, reference_hashes in populations.items():

        row[name] = len(hashes & reference_hashes)

    rows.append(row)

summary = pd.DataFrame(rows)

summary.to_csv(
    OUT / "dataset_overlap_summary.csv",
    index=False
)

pd.DataFrame(audit).to_csv(
    OUT / "dataset_scan_audit.csv",
    index=False
)

pd.DataFrame(
    errors,
    columns=["path", "error"]
).to_csv(
    OUT / "scan_errors.csv",
    index=False
)

print("[4/6] Exact overlap evidence saved")

# ============================================================
# 6. AGGREGATE EXPOSURE
# ============================================================

rows = []

for keys, part in registry.groupby([
    "generation", "component", "split"
]):

    hashes = set(part["sha256"])

    row = {
        "generation": keys[0],
        "component": keys[1],
        "split": keys[2]
    }

    for name, reference_hashes in populations.items():

        row[name] = len(hashes & reference_hashes)

    rows.append(row)

aggregate = pd.DataFrame(rows)

aggregate.to_csv(
    OUT / "aggregate_exposure_summary.csv",
    index=False
)

print("[5/6] Aggregate exposure calculated")

# ============================================================
# 7. FINAL REPORT
# ============================================================

audit_df = pd.DataFrame(audit)

report = {
    "status": "CANDIDATE_DATASET_EXACT_AUDIT_COMPLETE",
    "reference_unique_images": len(union),
    "shared_images": len(shared),
    "candidate_datasets": len(datasets),
    "scanned_datasets": int(
        (audit_df["status"] == "SCANNED").sum()
    ),
    "missing_datasets": int(
        (audit_df["status"] == "MISSING").sum()
    ),
    "datasets_without_hash_evidence": int(
        (audit_df["status"] == "NO_HASH_EVIDENCE").sum()
    ),
    "physical_images_hashed": int(
        audit_df["physical_images"].sum()
    ),
    "hash_registry_rows": len(registry),
    "overlap_evidence_rows": len(hits),
    "scan_errors": len(errors),
    "model_dataset_mapping_verified": False,
    "transformed_duplicate_audit": False,
    "patient_exposure_audit": False,
    "new_inference": False,
    "new_training": False,
    "runtime_seconds": round(
        time.perf_counter() - START, 3
    )
}

(OUT / "exposure_audit_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("[6/6] Audit report saved")

print("\n[AGGREGATE EXACT OVERLAP]")

print(
    aggregate[
        aggregate["split"].isin([
            "TRAIN", "VALID", "CALIBRATION",
            "DEV", "UNKNOWN"
        ])
    ].to_string(index=False)
)

print("\n[DATASETS REQUIRING REVIEW]")

problems = audit_df[
    audit_df["status"] != "SCANNED"
]

if problems.empty:
    print("None")
else:
    print(
        problems[[
            "dataset", "status"
        ]].head(10).to_string(index=False)
    )

print("\n[FINAL REPORT]")

for k, v in report.items():
    print(f"{k}: {v}")

print("\nOutput:", OUT)

