from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil
import math
import pandas as pd

APP = Path(__file__).resolve().parent
FINAL = APP.parents[1]

SOURCE = (
    FINAL
    / "07_Galutiniai_rezultatai"
    / "01_Pagrindines_lenteles"
)

TARGET = (
    APP
    / "RadiologyConsultAI.Web"
    / "wwwroot"
    / "research"
    / "v6"
)

TABLES = {
    "diagnostic": "verified_fusion_v6_diagnostic_metrics.csv",
    "architecture": "architecture_comparison.csv",
    "paired_comparison": "paired_main_comparison.csv",
    "paired_statistics": "paired_statistical_comparison.csv",
    "classifiers": "classifier_dataset_metrics.csv",
    "classifier_versions": "v4_v5_paired_comparison.csv",
    "detectors": "complete_detector_metrics.csv",
    "detector_ablation": "detector_ablation_metrics.csv",
    "anatomy_ablation": "complete_anatomy_ablation.csv",
    "gradcam": "complete_gradcam_method_metrics.csv",
}

EXPECTED_ROWS = {
    "diagnostic": 7,
    "architecture": 9,
    "paired_comparison": 10,
    "paired_statistics": 28,
    "classifiers": 63,
    "classifier_versions": 28,
    "detectors": 45,
    "detector_ablation": 160,
    "anatomy_ablation": 215,
    "gradcam": 825,
}

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def clean_value(value):
    if pd.isna(value):
        return None

    if hasattr(value, "item"):
        value = value.item()

    if isinstance(value, float) and not math.isfinite(value):
        return None

    return value

def clean_records(df):
    return [
        {key: clean_value(value) for key, value in row.items()}
        for row in df.to_dict(orient="records")
    ]

def write_json(path, data):
    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

require(SOURCE.is_dir(), f"Source not found: {SOURCE}")

available = list(SOURCE.rglob("*.csv"))
prepared = {}

# Read and validate everything before publishing.

for key, filename in TABLES.items():

    matches = [
        p for p in available
        if p.name == filename
    ]

    require(
        len(matches) == 1,
        f"{filename}: found {len(matches)} files"
    )

    source = matches[0]
    df = pd.read_csv(source)

    require(
        len(df) == EXPECTED_ROWS[key],
        f"{filename}: unexpected row count"
    )

    prepared[key] = (source, df)

# Verify diagnostic metrics independently.

diagnostic = prepared["diagnostic"][1]

expected_datasets = {
    "TEST212", "TEST289", "TEST501",
    "TEST515", "TEST514",
    "TEST1016", "TEST1015"
}

require(
    set(diagnostic["dataset"]) == expected_datasets,
    "Unexpected diagnostic datasets"
)

require(
    diagnostic["dataset"].is_unique,
    "Duplicate diagnostic datasets"
)

def ratio(a, b):
    return a / b if b else 0.0

for _, row in diagnostic.iterrows():

    name = row["dataset"]
    tp, tn, fp, fn = [
        int(row[k])
        for k in ("tp", "tn", "fp", "fn")
    ]

    require(
        min(tp, tn, fp, fn) >= 0,
        f"{name}: negative confusion count"
    )

    require(
        tp + tn + fp + fn == row["n"],
        f"{name}: incorrect total"
    )

    require(
        tp + fn == row["positive"],
        f"{name}: incorrect positive count"
    )

    require(
        tn + fp == row["negative"],
        f"{name}: incorrect negative count"
    )

    sensitivity = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)

    calculated = {
        "accuracy": ratio(tp + tn, row["n"]),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": ratio(tp, tp + fp),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "balanced_accuracy": (
            sensitivity + specificity
        ) / 2
    }

    for metric, value in calculated.items():
        require(
            abs(value - float(row[metric])) < 1e-10,
            f"{name}: mismatch in {metric}"
        )

# Verify pooled confusion counts.

by_dataset = diagnostic.set_index("dataset")

for pooled, parts in {
    "TEST501": ["TEST212", "TEST289"],
    "TEST1016": ["TEST212", "TEST289", "TEST515"],
    "TEST1015": ["TEST212", "TEST289", "TEST514"],
}.items():

    for column in [
        "n", "positive", "negative",
        "tp", "tn", "fp", "fn"
    ]:

        expected = sum(
            int(by_dataset.loc[p, column])
            for p in parts
        )

        require(
            int(by_dataset.loc[pooled, column]) == expected,
            f"{pooled}: incorrect pooled {column}"
        )

# Prepare only approved aggregate table types.
# Do not publish case-level prediction files.

DATA = TARGET / "data"
CSV = TARGET / "csv"

DATA.mkdir(parents=True, exist_ok=True)
CSV.mkdir(parents=True, exist_ok=True)

manifest = []

for key, (source, df) in prepared.items():

    public_df = df.drop(
        columns=["source"],
        errors="ignore"
    )

    json_path = DATA / f"{key}.json"
    csv_path = CSV / f"{key}.csv"

    write_json(
        json_path,
        clean_records(public_df)
    )

    public_df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    manifest.append({
        "id": key,
        "source_filename": source.name,
        "source_sha256": sha256(source),
        "rows": len(public_df),
        "columns": list(public_df.columns),
        "json": f"data/{key}.json",
        "csv": f"csv/{key}.csv",
        "json_sha256": sha256(json_path),
        "csv_sha256": sha256(csv_path),
        "review_status": (
            "DIAGNOSTIC_METRICS_RECOMPUTED"
            if key == "diagnostic"
            else "RESEARCH_RESULT_REQUIRES_REVIEW"
        )
    })

metadata = {
    "version": "6.0",
    "generated_at_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "classification_threshold": 0.56,
    "clinical_validation_completed": False,
    "full_independence_established": False,
    "default_dataset": "TEST212",
    "components": {
        "classifier": {
            "method": "MIX_B",
            "models": 8
        },
        "detector": {
            "method": "MIX_FULL_HYBRID",
            "models": 4
        },
        "anatomy": {
            "method": "MIX_E",
            "models": 3
        },
        "gradcam": {
            "method": "CAM_A",
            "models": 1
        },
        "zone_fusion": {
            "method": "Z08_FULL_EQUAL"
        }
    },
    "datasets": {
        "TEST212": {
            "role": "PRIMARY_TEST",
            "description": "Pagrindinis testavimo rinkinys."
        },
        "TEST289": {
            "role": "EXPLORATORY_TEST",
            "description": "Papildomas eksploracinis testavimas."
        },
        "TEST501": {
            "role": "POOLED",
            "parts": ["TEST212", "TEST289"]
        },
        "TEST515": {
            "role": "RETROSPECTIVE_TEST",
            "description": (
                "Retrospektyvus vertinimas. "
                "Visiškas nepriklausomumas nepatvirtintas."
            )
        },
        "TEST514": {
            "role": "SENSITIVITY_SUBSET",
            "parent": "TEST515",
            "excluded_images": 1
        },
        "TEST1016": {
            "role": "POOLED",
            "parts": ["TEST212", "TEST289", "TEST515"]
        },
        "TEST1015": {
            "role": "POOLED_SENSITIVITY",
            "parts": ["TEST212", "TEST289", "TEST514"]
        }
    },
    "tables": manifest
}

write_json(
    TARGET / "research-manifest.json",
    metadata
)

print("\n=== RESEARCH DASHBOARD DATA ===")

for item in manifest:
    print(
        f"{item['id']:<23} "
        f"rows={item['rows']:>4} | OK"
    )

print("\n=== DIAGNOSTIC VERIFICATION ===")
print("Confusion matrix counts: PASS")
print("Six recalculated metrics: PASS")
print("Pooled dataset counts: PASS")
print("Diagnostic datasets: 7")

print("\n=== EXPORT SUMMARY ===")
print(f"Tables: {len(manifest)}")
print(f"Total rows: {sum(x['rows'] for x in manifest)}")
print("JSON files: 10")
print("CSV files: 10")
print("Manifest: OK")
print("Original research files modified: NO")
print("Case-level prediction files exported: NO")
print("STATUS: READY")

