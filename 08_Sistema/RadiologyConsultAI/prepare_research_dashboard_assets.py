from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil
import math
import pandas as pd

APP = Path(__file__).resolve().parent
FINAL = APP.parents[1]

SOURCE = FINAL / "07_Galutiniai_rezultatai"

TARGET = (
    APP
    / "RadiologyConsultAI.Web"
    / "wwwroot"
    / "research"
    / "v6"
)

MANIFEST = TARGET / "research-manifest.json"

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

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

def clean(value):
    if pd.isna(value):
        return None

    if hasattr(value, "item"):
        value = value.item()

    if isinstance(value, float) and not math.isfinite(value):
        return None

    return value

require(MANIFEST.exists(), "Main manifest missing")

manifest = json.loads(
    MANIFEST.read_text(encoding="utf-8")
)

index = pd.read_csv(
    SOURCE / "publication_candidate_index.csv"
)

# ============================================================
# SELECTED FIGURES
# ============================================================

FIGURES = {

    "01_Old_vs_new": [
        "01_paired_roc.png",
        "03_main_performance_comparison.png",
    ],

    "02_Classifier": [
        "classifier_complementarity_TEST1016.png",
        "confusion_matrices_TEST1016.png",
        "roc_TEST212.png",
        "roc_TEST289.png",
        "roc_TEST515.png",
        "roc_TEST1016.png",
    ],

    "03_Detector": [
        "AP_comparison_POOLED804.png",
        "AP_comparison_TEST289.png",
        "AP_comparison_TEST515.png",
    ],

    "04_GradCAM": [
        "02_anatomy_ablation.png",
        "04_classifier_cam_comparison.png",
        "06_cam_layer_comparison.png",
        "08_cam_detector_complementarity.png",
        "10_anatomy_control_comparison.png",
    ],

    "05_Anatomy": [
        "07_final_mix_comparison.png",
        "08_model_ablation.png",
        "09_mechanism_ablation.png",
        "10_accuracy_latency_tradeoff.png",
    ],

    "06_Zone_fusion": [
        "03_test501_zone_ablation.png",
        "05_four_class_confusion_matrix.png",
        "11_zone_margin_reliability.png",
        "12_fn_zone_complementarity.png",
    ],

    "07_Complementarity": [
        "02_detector_cam_complementarity.png",
        "07_margin_error_relationship.png",
        "08_disagreement_error_relationship.png",
        "11_source_complementarity.png",
    ],

    "08_Error_analysis": [
        "06_classifier_generation_complementarity.png",
        "07_fn_localization_complementarity.png",
        "10_model_disagreement_errors.png",
    ],
}

# ============================================================
# ADDITIONAL AGGREGATE TABLES
# ============================================================

TABLES = {

    "positive_errors":
        "positive_error_decomposition.csv",

    "classifier_zones":
        "classifier_zone_metrics.csv",

    "gradcam_anatomy":
        "pooled804_anatomy_ablation_top1.csv",

    "anatomy_methods":
        "complete_ablation_and_timing.csv",

    "zone_methods":
        "test_zone_method_summary.csv",

    "zone_metrics":
        "test_per_zone_metrics.csv",

    "zone_sources":
        "source_specific_zone_metrics.csv",

    "fn_localization":
        "classifier_fn_localization_summary.csv",

    "localization_complementarity":
        "localization_complementarity_summary.csv",

    "pipeline_timing":
        "pipeline_timing_summary.csv",

    "dataset_errors":
        "dataset_diagnostic_error_metrics.csv",

    "source_errors":
        "source_diagnostic_error_metrics.csv",

    "anatomical_errors":
        "anatomical_diagnostic_error_metrics.csv",

    "margin_errors":
        "diagnostic_margin_error_summary.csv",

    "error_taxonomy":
        "observed_error_taxonomy.csv",
}

# ============================================================
# RESOLVE SOURCES
# ============================================================

def resolve(filename, group=None):

    rows = index[index["filename"] == filename]

    if group is not None:
        rows = rows[rows["group"] == group]

    require(
        len(rows) == 1,
        f"{filename}: found {len(rows)} records"
    )

    row = rows.iloc[0]

    path = (
        FINAL / str(row["destination"])
    ).resolve()

    require(
        path.is_relative_to(SOURCE.resolve()),
        f"Unexpected source location: {filename}"
    )

    require(
        path.is_file(),
        f"Missing file: {filename}"
    )

    return path, row

# Validate all sources before copying.

prepared_figures = []
prepared_tables = []

for group, filenames in FIGURES.items():

    for filename in filenames:

        path, row = resolve(filename, group)

        prepared_figures.append(
            (group, filename, path, row)
        )

for key, filename in TABLES.items():

    path, row = resolve(filename)
    df = pd.read_csv(path)

    # Reject obvious case-level identifiers and paths.
    blocked = {
        "patient_id",
        "patient_code",
        "patient_group",
        "patient_name",
        "image_id",
        "case_id",
        "image_path",
        "file_path",
        "filepath",
        "image",
        "filename",
        "sha256",
        "absolute_path",
        "relative_path",
    }

    columns = {
        str(c).strip().lower()
        for c in df.columns
    }

    require(
        not columns.intersection(blocked),
        f"Possible case-level data: {filename}"
    )

    prepared_tables.append(
        (key, path, df)
    )

# ============================================================
# COPY FIGURES
# ============================================================

figure_manifest = []

for group, filename, source, row in prepared_figures:

    destination = (
        TARGET / "figures" / group / filename
    )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(source, destination)

    require(
        sha256(source) == sha256(destination),
        f"Figure hash mismatch: {filename}"
    )

    figure_manifest.append({
        "group": group,
        "filename": filename,
        "path": destination.relative_to(
            TARGET
        ).as_posix(),
        "sha256": sha256(destination),
        "size_bytes": destination.stat().st_size,
        "review_status": "REQUIRES_VISUAL_REVIEW"
    })

# ============================================================
# EXPORT ADDITIONAL TABLES
# ============================================================

additional_manifest = []

for key, source, df in prepared_tables:

    public_df = df.drop(
        columns=["source"],
        errors="ignore"
    )

    json_path = TARGET / "data" / f"{key}.json"
    csv_path = TARGET / "csv" / f"{key}.csv"

    records = [
        {
            k: clean(v)
            for k, v in row.items()
        }
        for row in public_df.to_dict(
            orient="records"
        )
    ]

    write_json(json_path, records)

    public_df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    additional_manifest.append({
        "id": key,
        "source_filename": source.name,
        "source_sha256": sha256(source),
        "rows": len(public_df),
        "columns": list(public_df.columns),
        "json": f"data/{key}.json",
        "csv": f"csv/{key}.csv",
        "json_sha256": sha256(json_path),
        "csv_sha256": sha256(csv_path),
        "review_status":
            "RESEARCH_RESULT_REQUIRES_REVIEW"
    })

# ============================================================
# UPDATE COMMON MANIFEST
# ============================================================

new_ids = {
    item["id"]
    for item in additional_manifest
}

manifest["tables"] = [
    item
    for item in manifest["tables"]
    if item["id"] not in new_ids
] + additional_manifest

manifest["figures"] = figure_manifest

manifest["updated_at_utc"] = datetime.now(
    timezone.utc
).isoformat()

manifest["publication_review_completed"] = False

write_json(MANIFEST, manifest)

# ============================================================
# VERIFY ALL EXPORTED FILES
# ============================================================

for item in manifest["tables"]:

    require(
        sha256(TARGET / item["json"])
        == item["json_sha256"],
        f"JSON integrity failed: {item['id']}"
    )

    require(
        sha256(TARGET / item["csv"])
        == item["csv_sha256"],
        f"CSV integrity failed: {item['id']}"
    )

for item in manifest["figures"]:

    require(
        sha256(TARGET / item["path"])
        == item["sha256"],
        f"Figure integrity failed: {item['filename']}"
    )

# ============================================================
# TERMINAL SUMMARY
# ============================================================

print("\n=== FIGURE INTEGRATION ===")

for group in FIGURES:

    count = sum(
        x["group"] == group
        for x in figure_manifest
    )

    print(f"{group:<24} PNG={count:>2} | OK")

print("\n=== ADDITIONAL TABLES ===")

for item in additional_manifest:

    print(
        f"{item['id']:<32} "
        f"rows={item['rows']:>5} | OK"
    )

print("\n=== FINAL ASSET SUMMARY ===")

print(f"Figures: {len(figure_manifest)}")
print(f"Tables: {len(manifest['tables'])}")

print(
    f"Total table rows: "
    f"{sum(x['rows'] for x in manifest['tables'])}"
)

print(
    f"Figures size: "
    f"{sum(x['size_bytes'] for x in figure_manifest) / 1024**2:.2f} MB"
)

print("SHA256 integrity: PASS")
print("Original research files modified: NO")
print("Publication review completed: NO")
print("STATUS: READY FOR UI")

