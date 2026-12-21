import json
import hashlib
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"
FINAL = FUSION / "final_component"

OUT = FUSION / "ablation"
OUT.mkdir(parents=True, exist_ok=True)

def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )

def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()

def entry(path):
    path = Path(path).resolve()
    return {
        "path": str(path),
        "sha256": sha256_file(path)
    }

def verify(item):
    path = Path(item["path"])
    assert sha256_file(path) == item["sha256"], path
    return path

def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8"
    )

print("=" * 75)
print("FUSION V6 - ABLATION PREPARATION")
print("=" * 75)

# --------------------------------------------------
# Verify completed engineering validation.
# --------------------------------------------------

live_path = (
    FINAL / "live_validation_verification"
    / "live_validation_verification_report.json"
)

audit_path = (
    FINAL / "live_mismatch_audit"
    / "live_mismatch_audit_report.json"
)

live = read_json(live_path)
audit = read_json(audit_path)

assert live["completed_unique_images"] == 456
assert live["all_images_processed"]
assert live["inference_errors"] == 0
assert live["completed_reference_comparisons"] == 502

assert audit["status"] == (
    "FULL_FUSION_V6_LIVE_MISMATCH_AUDIT_COMPLETE"
)

assert audit["failed_comparisons"] == 5
assert audit["passed_comparisons"] == 497
assert audit["case_level_outcome_changes"] == 0
assert not audit["original_tolerances_changed"]

verify(live["component"])
verify(live["configuration"])

for item in audit["outputs"].values():
    verify(item)

print("Live validation integrity: PASS")
print("Mismatch audit integrity: PASS")

acceptance = {
    "status": "TECHNICAL_ACCEPTANCE_PROPOSED_WITH_LIMITATIONS",
    "live_images": 456,
    "reference_comparisons": 502,
    "passed_comparisons": 497,
    "failed_comparisons": 5,
    "case_level_outcome_changes": 0,
    "inference_errors": 0,
    "strict_numeric_reproduction_passed": False,
    "original_tolerances_changed": False,
    "root_cause_confirmed": False,
    "clinical_validation_completed": False,
    "fusion_component_frozen": False,
    "live_validation_report": entry(live_path),
    "mismatch_audit_report": entry(audit_path),
    "component": live["component"],
    "configuration": live["configuration"]
}

acceptance_path = OUT / "engineering_acceptance.json"
save_json(acceptance_path, acceptance)

print("Technical acceptance proposal: SAVED")

# --------------------------------------------------
# Register existing research artifacts.
# --------------------------------------------------

specs = {
    "CLASSIFIER_IMAGE_FEATURES": (
        "image_features/image_features_report.json",
        "FUSION_V6_IMAGE_FEATURES_COMPLETE"
    ),
    "DIAGNOSIS_NESTED": (
        "diagnosis_nested/diagnosis_nested_report.json",
        "FUSION_V6_DIAGNOSIS_NESTED_COMPLETE"
    ),
    "FINAL_ZONE_FEATURES": (
        "final_zone_features/final_zone_features_report.json",
        "FINAL_ZONE_FUSION_FEATURES_COMPLETE"
    ),
    "FINAL_ZONE_EVALUATION": (
        "final_zone_evaluation/final_zone_evaluation_report.json",
        "FINAL_ZONE_METHOD_COMPARISON_COMPLETE"
    ),
    "ZONE_STATISTICS": (
        "final_zone_statistics/zone_statistical_stability_report.json",
        "FINAL_ZONE_STATISTICAL_STABILITY_COMPLETE"
    ),
    "LOCALIZATION_TRANSFER": (
        "localization_transfer/fixed_localization_evaluation/"
        "fixed_localization_evaluation_report.json",
        "FULL348_FIXED_LOCALIZATION_EVALUATION_COMPLETE"
    ),
    "VALIDATION_PREPARATION": (
        "validation_preparation/"
        "fusion_validation_preparation_report.json",
        "FUSION_V6_VALIDATION_PREPARED"
    )
}

registry = {}

for name, (relative_path, expected_status) in specs.items():

    path = FUSION / relative_path
    report = read_json(path)

    assert report["status"] == expected_status

    registry[name] = entry(path)

    print(name, ": PASS")

# --------------------------------------------------
# Register full cached model inference.
# --------------------------------------------------

INFERENCE = FUSION / "final_zone_inference"

for component in [
    "classifier",
    "detector",
    "anatomy",
    "gradcam"
]:

    path = (
        INFERENCE / component
        / f"{component}_inference_report.json"
    )

    report = read_json(path)

    assert report["status"] == (
        f"FINAL_ZONE_{component.upper()}_INFERENCE_COMPLETE"
    )

    verify(report["prediction_manifest"])

    registry[component.upper() + "_CACHE"] = entry(path)

    print(component.upper(), "CACHE: PASS")

# --------------------------------------------------
# Verify protected TEST separation.
# --------------------------------------------------

prep = read_json(
    verify(registry["VALIDATION_PREPARATION"])
)

protected = pd.read_csv(
    verify(prep["protected_test_registry"]),
    dtype=str
)

live_results = pd.read_csv(
    verify(live["outputs"]["image_results"]),
    dtype={"sha256": str}
)

assert len(live_results) == 456
assert live_results.sha256.is_unique

assert not (
    set(live_results.sha256)
    & set(protected.sha256)
)

print("Protected TEST separation: PASS")

# --------------------------------------------------
# Verify available ablation result tables.
# --------------------------------------------------

features = read_json(
    verify(registry["FINAL_ZONE_FEATURES"])
)

zone_eval = read_json(
    verify(registry["FINAL_ZONE_EVALUATION"])
)

tables = {}

for name in [
    "image_level_features",
    "detector_image_metrics",
    "detector_lesion_metrics",
    "gradcam_image_metrics",
    "predicted_bbox_zone_features",
    "gt_bbox_control_features",
    "anatomy_gt_zone_coverage"
]:

    path = verify(features["files"][name])
    frame = pd.read_csv(path)

    tables[name] = {
        "file": entry(path),
        "rows": len(frame),
        "columns": len(frame.columns)
    }

for name in [
    "predicted_bbox_zone_predictions",
    "gt_bbox_oracle_predictions",
    "zone_method_summary"
]:

    path = verify(zone_eval["outputs"][name])
    frame = pd.read_csv(path)

    tables[name] = {
        "file": entry(path),
        "rows": len(frame),
        "columns": len(frame.columns)
    }

print("\nAVAILABLE ABLATION TABLES")

for name, data in tables.items():
    print(
        f"{name:38s}"
        f" | rows={data['rows']:6d}"
        f" | cols={data['columns']:3d}"
    )

# --------------------------------------------------
# Save experiment plan.
# --------------------------------------------------

plan = {
    "status": "FUSION_V6_ABLATION_PREPARED",
    "primary_pipeline": {
        "classifier": "MIX_B",
        "detector": "MIX_FULL_HYBRID",
        "anatomy": "MIX_E",
        "gradcam": "CAM_A",
        "zone": "Z08_FULL_EQUAL"
    },
    "classifier_methods": [
        "INDIVIDUAL",
        "MIX_G",
        "MIX_B"
    ],
    "detector_methods": [
        "YOLOv8s_V5_C",
        "YOLO11s_V5_C",
        "YOLO26s_V5_C",
        "FasterRCNN_V5_A",
        "MIX_FAST",
        "MIX_FULL_RAW",
        "MIX_FULL_NO_ANATOMY",
        "MIX_FULL_PRE",
        "MIX_FULL_HYBRID"
    ],
    "zone_methods": [
        "Z01_CENTER",
        "Z02_OVERLAP",
        "Z03_DISTANCE",
        "Z04_CAM_A_TOP1",
        "Z07_OVERLAP_CAM_ENERGY",
        "Z08_FULL_EQUAL"
    ],
    "evaluation_cohorts": [
        "PRIMARY154",
        "FULL348",
        "BALANCED228",
        "NEW_UNUSED116"
    ],
    "paired_patient_group_bootstrap": {
        "iterations": 10000,
        "seed": 20261216
    },
    "new_model_training": False,
    "new_parameter_optimization": False,
    "protected_test_images_used": False,
    "fusion_component_frozen": False,
    "engineering_acceptance": entry(acceptance_path),
    "research_registry": registry,
    "available_tables": tables
}

plan_path = OUT / "ablation_plan.json"
save_json(plan_path, plan)

print("\nFINAL SUMMARY")

print(json.dumps({
    "status": plan["status"],
    "registered_research_reports": len(registry),
    "available_ablation_tables": len(tables),
    "live_validation_images": len(live_results),
    "engineering_comparisons_passed": 497,
    "engineering_comparisons_failed": 5,
    "case_level_outcome_changes": 0,
    "new_model_training": False,
    "new_parameter_optimization": False,
    "protected_test_images_used": False,
    "fusion_component_frozen": False
}, indent=2))

print("\nRESULTS:", OUT)

