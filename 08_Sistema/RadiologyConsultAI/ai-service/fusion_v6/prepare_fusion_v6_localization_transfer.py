import ast
import json
import hashlib
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"

OUT = FUSION / "localization_transfer"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("FUSION V6 - LOCALIZATION ALGORITHM TRANSFER")
print("=" * 90)


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def sha256_file(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()


def entry(path):
    return {
        "path": str(Path(path).resolve()),
        "sha256": sha256_file(path)
    }


def verify(item):
    path = Path(item["path"])
    assert sha256_file(path) == item["sha256"], path
    return path


# ==================================================
# Verify frozen components and previous stages.
# ==================================================

prep = read_json(
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")


bottleneck_path = (
    FUSION / "localization_bottleneck_audit"
    / "localization_bottleneck_report.json"
)

bottleneck = read_json(bottleneck_path)

assert bottleneck["status"] == (
    "FINAL_FUSION_V6_LOCALIZATION_BOTTLENECK_AUDIT_COMPLETE"
)

assert bottleneck["protected_test_images_used"] is False

print("Localization bottleneck audit: PASS")


# ==================================================
# Load previously completed research.
# ==================================================

research_paths = {

    "MATHEMATICAL_NESTED":

        FUSION / "mathematical_nested"
        / "mathematical_nested_report.json",

    "CAM_COMBINATIONS":

        FUSION / "cam_combinations"
        / "cam_combination_report.json",

    "ADAPTIVE_RANKING":

        FUSION / "adaptive_ranking"
        / "adaptive_nested_report.json"
}

research = {}
research_registry = {}

for name, path in research_paths.items():

    assert path.is_file(), path

    report = read_json(path)

    research[name] = report
    research_registry[name] = entry(path)

    print("\nRESEARCH:", name)

    print("Status:", report.get("status"))

    print("Report keys:", list(report.keys()))


# ==================================================
# Mathematical configurations.
# ==================================================

math_dir = FUSION / "mathematical_nested"

registry_path = (
    math_dir / "mathematical_configuration_registry.json"
)

registry = read_json(registry_path)

print("\nMATHEMATICAL CONFIGURATION REGISTRY")

print("Registry keys:", list(registry.keys()))

configs_raw = registry["configurations"]

if isinstance(configs_raw, dict):

    configs = {}

    for key, value in configs_raw.items():

        record = dict(value)

        record.setdefault("config_id", str(key))

        configs[str(key)] = record

elif isinstance(configs_raw, list):

    configs = {
        str(item["config_id"]): item
        for item in configs_raw
    }

else:

    raise TypeError(type(configs_raw))

print("Configurations:", len(configs))

assert len(configs) == 2610


# ==================================================
# Previously selected nested configurations.
# ==================================================

selected_path = (
    math_dir / "selected_configurations.csv"
)

selected = pd.read_csv(
    selected_path,
    keep_default_na=False
)

print("\nNESTED SELECTION COLUMNS")
print(list(selected.columns))

print("\nPREVIOUSLY SELECTED CONFIGURATIONS")

display_cols = [

    col for col in [

        "selection_family",
        "outer_fold",
        "config_id",
        "pool",
        "detector_score",
        "cam_configuration",
        "margin"

    ]

    if col in selected.columns
]

print(
    selected[display_cols].to_string(index=False)
)

assert "config_id" in selected.columns

selected_ids = sorted(
    set(selected.config_id.astype(str))
)

assert set(selected_ids) <= set(configs)

selected_configurations = {

    config_id: configs[config_id]

    for config_id in selected_ids
}

print("\nUNIQUE SELECTED CONFIGURATIONS")

for config_id, config in selected_configurations.items():

    print(
        config_id,
        json.dumps(config, ensure_ascii=False)
    )


# ==================================================
# Previous localization performance.
# ==================================================

math_summary_path = (
    math_dir / "mathematical_nested_summary.csv"
)

math_summary = pd.read_csv(
    math_summary_path
)

print("\nMATHEMATICAL NESTED SUMMARY")

print(
    math_summary.round(5).to_string(index=False)
)


# ==================================================
# Inspect previous source implementations.
#
# AST only: no runtime execution.
# ==================================================

source_paths = [

    EXP / "evaluate_fusion_v6_mathematical_nested.py",

    EXP / "evaluate_fusion_v6_cam_combinations.py",

    EXP / "build_fusion_v6_candidate_features.py",

    EXP / "prepare_fusion_v6_bbox_candidates.py",

    EXP / "fusion_v6_calibration.py"
]

source_registry = {}
function_records = []

for path in source_paths:

    assert path.is_file(), path

    source = path.read_text(
        encoding="utf-8-sig"
    )

    tree = ast.parse(source)

    source_registry[path.name] = entry(path)

    print("\nSOURCE:", path.name)

    for node in tree.body:

        if not isinstance(
            node, ast.FunctionDef
        ):
            continue

        signature = (

            node.name

            + "("

            + ast.unparse(node.args)

            + ")"
        )

        print(signature)

        function_records.append({

            "script": path.name,

            "function": node.name,

            "signature": signature,

            "line_start": node.lineno,

            "line_end": node.end_lineno,

            "source": ast.get_source_segment(
                source, node
            )
        })


# ==================================================
# Inspect earlier candidate feature schema.
# ==================================================

candidate_dir = (
    FUSION / "candidate_features"
)

candidate_path = (
    candidate_dir / "candidate_features.csv"
)

candidate = pd.read_csv(
    candidate_path,
    nrows=5
)

print("\nORIGINAL CANDIDATE FEATURE SCHEMA")

print("Columns:", len(candidate.columns))

important = [

    col for col in candidate.columns

    if (

        col.startswith("source_")

        or col.startswith("detector_")

        or col.startswith("anatomy_")

        or col.startswith("cam_e_")

        or col.startswith("cam_f_")

        or col.startswith("cam_g_")
    )
]

print("\nRELEVANT FEATURES")

print("\n".join(important))


# ==================================================
# Original candidate pool structures.
# ==================================================

pool_dir = FUSION / "bbox_candidate_registry"

membership_path = (
    pool_dir / "pool_membership.csv"
)

membership = pd.read_csv(
    membership_path,
    keep_default_na=False
)

print("\nORIGINAL CANDIDATE POOLS")

print(

    membership.groupby("pool").agg(

        images=("sha256", "nunique"),

        candidates=("candidate_id", "size")

    ).to_string()
)


# ==================================================
# Check final detector and CAM output artifacts.
# ==================================================

inference = FUSION / "final_zone_inference"

for component in [
    "detector", "anatomy", "gradcam", "classifier"
]:

    path = (

        inference / component
        / f"{component}_inference_report.json"
    )

    report = read_json(path)

    assert report["status"] == (
        f"FINAL_ZONE_{component.upper()}_INFERENCE_COMPLETE"
    )

    frame = pd.read_csv(
        verify(report["prediction_manifest"])
    )

    assert frame.sha256.nunique() == 348

    print(component.upper(), "FULL348: PASS")


# ==================================================
# Extract earlier calibration artifact.
# ==================================================

calibration_path = (

    FUSION / "detector_calibration"
    / "fusion_calibrators_full_valid.json"
)

calibration = read_json(calibration_path)

print("\nCALIBRATION REGISTRY")

print("Calibration keys:", list(calibration.keys()))


# ==================================================
# Save transfer artifacts.
# ==================================================

functions_path = OUT / "previous_function_registry.json"

functions_path.write_text(

    json.dumps(

        function_records,

        indent=2,

        ensure_ascii=False
    ),

    encoding="utf-8"
)

configs_path = OUT / "previous_selected_configurations.json"

configs_path.write_text(

    json.dumps(

        selected_configurations,

        indent=2,

        ensure_ascii=False
    ),

    encoding="utf-8"
)

features_path = OUT / "previous_candidate_feature_columns.json"

features_path.write_text(

    json.dumps(

        candidate.columns.tolist(),

        indent=2
    ),

    encoding="utf-8"
)

report = {

    "status":
        "FUSION_V6_LOCALIZATION_TRANSFER_PREPARED",

    "previous_mathematical_configurations":
        len(configs),

    "previous_selected_configurations":
        len(selected_configurations),

    "previous_source_files":
        len(source_registry),

    "previous_functions_extracted":
        len(function_records),

    "previous_candidate_feature_columns":
        len(candidate.columns),

    "previous_candidate_pools":
        int(membership.pool.nunique()),

    "available_inference_images": 348,

    "new_model_inference": False,

    "new_parameters_fitted": False,

    "new_configuration_search": False,

    "model_weights_modified": False,

    "protected_test_images_used": False,

    "research_reports":
        research_registry,

    "source_registry":
        source_registry,

    "configuration_registry":
        entry(registry_path),

    "selected_configurations":
        entry(configs_path),

    "function_registry":
        entry(functions_path),

    "candidate_feature_schema":
        entry(features_path),

    "calibration_registry":
        entry(calibration_path),

    "bottleneck_report":
        entry(bottleneck_path)
}

(OUT / "localization_transfer_report.json").write_text(

    json.dumps(

        report,

        indent=2,

        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in report.items()

    if not isinstance(value, dict)

}, indent=2))

print("\nRESULTS:", OUT)


