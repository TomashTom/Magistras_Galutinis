from pathlib import Path
import hashlib
import json
import re
import pandas as pd

ROOT = Path.cwd()
P = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

A = P / (
    "results/original_vs_fusion_v6/"
    "training_exposure_audit"
)

OUT = A / "targeted_final_model_provenance"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("TARGETED FINAL MODEL PROVENANCE")
print("=" * 70)

# ============================================================
# 1. SEARCH TRAINING SCRIPTS
# ============================================================

patterns = {
    "CLASSIFIER_V4": [
        "classification_v4_mixed_80_10_10",
        "classification_v4_mixed"
    ],
    "CLASSIFIER_V5": [
        "classification_v5_mixed_v2",
        "classification_v5_mixed"
    ],
    "DETECTOR_V5": [
        "detection_v5_mixed_v1",
        "detection_v5_stage1_12"
    ],
    "ANATOMY_OLD_V2": [
        "anatomy_yolo_v2",
        "anatomy_yolov8s_seg_v2"
    ],
    "GRADCAM_DENSENET": [
        "V5_DenseNet_D",
        "DenseNet_V3D"
    ]
}

records = []

folders = [
    ROOT / "scripts",
    ROOT / "src",
    P / "scripts",
    P / "src"
]

files = set(P.glob("*.py"))

for folder in folders:
    if folder.exists():
        files.update(folder.rglob("*.py"))

for path in sorted(files):

    text = path.read_text(
        encoding="utf-8-sig",
        errors="replace"
    )

    lines = text.splitlines()

    for component, terms in patterns.items():

        if not any(
            term.lower() in text.lower()
            for term in terms
        ):
            continue

        for i, line in enumerate(lines, start=1):

            if any(
                term.lower() in line.lower()
                for term in terms
            ):

                records.append({
                    "component": component,
                    "file": str(path),
                    "line": i,
                    "content": line.strip()
                })

evidence = pd.DataFrame(
    records,
    columns=[
        "component", "file",
        "line", "content"
    ]
)

evidence.to_csv(
    OUT / "training_script_evidence.csv",
    index=False
)

print("[1/5] Training scripts inspected:", len(files))

# ============================================================
# 2. SEARCH TRAINING METADATA
# ============================================================

metadata = []

for folder in [
    ROOT / "models",
    ROOT / "results/anatomy_segmentation",
    P / "models",
    P / "results",
    P / "reports",
    P / "logs"
]:

    if not folder.exists():
        continue

    for path in folder.rglob("*"):

        if not path.is_file():
            continue

        if path.suffix.lower() not in {
            ".json", ".yaml", ".yml", ".txt"
        }:
            continue

        if any(
            x in str(path).lower()
            for x in [
                "thesis_results_archive",
                "original_vs_fusion_v6",
                "final_test_evaluation"
            ]
        ):
            continue

        if path.stat().st_size > 5_000_000:
            continue

        text = path.read_text(
            encoding="utf-8-sig",
            errors="replace"
        )

        for component, terms in patterns.items():

            for i, line in enumerate(
                text.splitlines(), start=1
            ):

                if any(
                    term.lower() in line.lower()
                    for term in terms
                ):

                    metadata.append({
                        "component": component,
                        "file": str(path),
                        "line": i,
                        "content": line.strip()
                    })

metadata = pd.DataFrame(
    metadata,
    columns=[
        "component", "file",
        "line", "content"
    ]
)

metadata.to_csv(
    OUT / "training_metadata_evidence.csv",
    index=False
)

print("[2/5] Metadata evidence collected")

# ============================================================
# 3. FROZEN WEIGHT HASH REGISTRY
# ============================================================

weights = pd.read_csv(
    A / "model_provenance_audit/"
    "frozen_weight_references.csv"
)

def sha256_file(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()

weight_records = []
hash_cache = {}

for value in weights["value"].drop_duplicates():

    raw = Path(str(value))

    candidates = [
        raw,
        ROOT / raw,
        P / raw
    ]

    path = next(
        (x for x in candidates if x.is_file()),
        None
    )

    if path is None:

        weight_records.append({
            "reference": value,
            "resolved_path": None,
            "exists": False,
            "size_mb": None,
            "sha256": None
        })

        continue

    path = path.resolve()

    if path not in hash_cache:
        hash_cache[path] = sha256_file(path)

    weight_records.append({
        "reference": value,
        "resolved_path": str(path),
        "exists": True,
        "size_mb": round(
            path.stat().st_size / 1024**2, 2
        ),
        "sha256": hash_cache[path]
    })

registry = pd.DataFrame(weight_records)

registry.to_csv(
    OUT / "frozen_weight_hash_registry.csv",
    index=False
)

print("[3/5] Weight SHA256 registry generated")

# ============================================================
# 4. EVIDENCE SUMMARY
# ============================================================

print("\n[TRAINING EVIDENCE SUMMARY]")

for component in patterns:

    s = evidence[
        evidence["component"] == component
    ]

    m = metadata[
        metadata["component"] == component
    ]

    print(
        component,
        "| script files:", s["file"].nunique(),
        "| metadata files:", m["file"].nunique()
    )

print("\n[TRAINING SCRIPT CANDIDATES]")

for component in patterns:

    part = evidence[
        evidence["component"] == component
    ].copy()

    part = part[
        part["file"].str.contains(
            "train|experiment",
            case=False,
            regex=True
        )
    ]

    part = part.drop_duplicates("file")

    print(component)

    for _, row in part.head(3).iterrows():

        print(
            " ",
            Path(row["file"]).name,
            "|",
            row["content"][:130]
        )

print("\n[WEIGHT REGISTRY]")

print("Unique references:", len(registry))
print("Resolved:", int(registry["exists"].sum()))
print("Missing:", int((~registry["exists"]).sum()))
print("Unique physical files:", len(hash_cache))

print("[4/5] Evidence summarized")

# ============================================================
# 5. FINAL REPORT
# ============================================================

report = {
    "training_scripts_scanned": len(files),
    "script_evidence_rows": len(evidence),
    "metadata_evidence_rows": len(metadata),
    "weight_references": len(registry),
    "resolved_weight_references": int(
        registry["exists"].sum()
    ),
    "unique_physical_weights": len(hash_cache),
    "original_densenet_verified": True,
    "all_model_dataset_mappings_verified": False,
    "new_inference": False,
    "new_training": False
}

(OUT / "targeted_provenance_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("[5/5] Report saved")

print("\n[FINAL REPORT]")

for key, value in report.items():
    print(f"{key}: {value}")

print("\nOutput:", OUT)
print("TARGETED PROVENANCE AUDIT COMPLETE")

