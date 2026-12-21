import ast
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parents[1]
TOOLS = APP / "deployment_tools"
DATA = TOOLS / "regression_data/TEST212"

def sha256(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )

manifest = read_json(
    DATA / "regression_data_manifest.json"
)

assert sha256(
    DATA / "reference_predictions.csv"
) == manifest["reference_sha256"]

assert sha256(
    DATA / "selected_images.csv"
) == manifest["manifest_sha256"]

predictions = read_json(
    TOOLS / "full_fusion_standalone_predictions.json"
)

runtime = read_json(
    TOOLS / "full_fusion_standalone_prediction_test.json"
)

assert runtime["status"] == "PASS"
assert predictions["status"] == "PREDICTION_EXECUTION_PASS"
assert predictions["prediction_count"] == 5
assert not predictions["blocked_research_accesses"]

reference = pd.read_csv(
    DATA / "reference_predictions.csv"
).set_index("sha256")

selected = pd.read_csv(
    DATA / "selected_images.csv"
)

assert reference.index.is_unique
assert selected["sha256"].is_unique

assert len(reference) == len(selected) == 5

assert set(reference.index) == set(selected["sha256"])

assert len(predictions["predictions"]) == 5

assert {
    row["sha256"]
    for row in predictions["predictions"]
} == set(reference.index)

# Reuse original normalization functions.

source_path = (
    APP / "ai-service/test_api_regression_212.py"
)

assert sha256(source_path) == (
    manifest["source_script_sha256"]
)

source = source_path.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

required = {"normalize_zone", "to_bool"}

nodes = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in required
]

assert {node.name for node in nodes} == required

namespace = {
    "np": np,
    "pd": pd
}

exec(
    compile(
        ast.Module(
            body=nodes,
            type_ignores=[]
        ),
        str(source_path),
        "exec"
    ),
    namespace
)

normalize_zone = namespace["normalize_zone"]
to_bool = namespace["to_bool"]

# Extract the original reference probability field.

probability_assignments = [
    node for node in ast.walk(tree)
    if isinstance(node, ast.Assign)
    and any(
        isinstance(target, ast.Name)
        and target.id == "old_probability"
        for target in node.targets
    )
]

assert len(probability_assignments) == 1

probability_fields = {
    node.slice.value
    for node in ast.walk(
        probability_assignments[0].value
    )
    if isinstance(node, ast.Subscript)
    and isinstance(node.value, ast.Name)
    and node.value.id == "old"
    and isinstance(node.slice, ast.Constant)
    and isinstance(node.slice.value, str)
}

assert len(probability_fields) == 1

probability_field = next(iter(probability_fields))

assert probability_field in reference.columns

PROBABILITY_TOLERANCE = manifest["probability_tolerance"]
BBOX_TOLERANCE = manifest["bbox_tolerance"]
ZONE_SCORE_TOLERANCE = manifest["zone_score_tolerance"]

rows = []

print("=" * 65)
print("11.93.5.3.4.5 - PREDICTION REPRODUCIBILITY")
print("=" * 65)

print("Reference integrity: PASS")
print("Original normalization functions: REUSED")
print("Reference probability field:", probability_field)
print("Tolerance: 0.001")

for item in predictions["predictions"]:

    old = reference.loc[item["sha256"]]
    new = item["result"]

    old_probability = float(
        old[probability_field]
    )

    new_probability = float(
        new["fracture_probability"]
    )

    probability_diff = abs(
        old_probability - new_probability
    )

    assert isinstance(
        new["fractureDetected"], bool
    )

    classification_match = (
        to_bool(old["pred_fracture"])
        == new["fractureDetected"]
    )

    zone_match = (
        normalize_zone(old["pred_zone"])
        == normalize_zone(new["detected_zone"])
    )

    evidence_match = (
        normalize_zone(old["zone_evidence"])
        == normalize_zone(new["zone_evidence"])
    )

    old_bbox = old[
        ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]
    ].to_numpy(dtype=float)

    new_bbox = new["bbox"]

    if np.isfinite(old_bbox).all() and new_bbox is not None:

        new_bbox = np.asarray(
            new_bbox, dtype=float
        )

        assert new_bbox.shape == (4,)

        bbox_diff = float(
            np.max(
                np.abs(old_bbox - new_bbox)
            )
        )

        bbox_match = bbox_diff <= BBOX_TOLERANCE

    else:

        bbox_diff = None

        bbox_match = (
            np.isnan(old_bbox).all()
            and new_bbox is None
        )

    zone_score_diff = max(
        abs(
            float(old[f"zone_{zone.lower()}_score"])
            - float(new["zone_scores"][zone])
        )
        for zone in [
            "Distal", "Proximal", "Shaft"
        ]
    )

    disagreement_diff = abs(
        float(old["model_disagreement"])
        - float(new["model_disagreement"])
    )

    checks = {
        "classification_match": bool(classification_match),
        "zone_match": bool(zone_match),
        "evidence_match": bool(evidence_match),
        "bbox_match": bool(bbox_match),
        "probability_match": bool(
            probability_diff <= PROBABILITY_TOLERANCE
        ),
        "zone_scores_match": bool(
            zone_score_diff <= ZONE_SCORE_TOLERANCE
        ),
        "disagreement_match": bool(
            disagreement_diff <= PROBABILITY_TOLERANCE
        )
    }

    passed = all(checks.values())

    rows.append({
        "case_id": item["case_id"],
        "sha256": item["sha256"],
        "gt_zone": item["gt_zone"],
        "reference_fracture": bool(
            to_bool(old["pred_fracture"])
        ),
        "standalone_fracture": new["fractureDetected"],
        "reference_zone": normalize_zone(old["pred_zone"]),
        "standalone_zone": normalize_zone(new["detected_zone"]),
        "reference_probability": old_probability,
        "standalone_probability": new_probability,
        "probability_diff": probability_diff,
        "bbox_diff": bbox_diff,
        "zone_score_diff": zone_score_diff,
        "disagreement_diff": disagreement_diff,
        **checks,
        "passed": passed
    })

    print(
        item["case_id"],
        "| p:", f"{probability_diff:.10g}",
        "| bbox:", (
            f"{bbox_diff:.10g}"
            if bbox_diff is not None else "N/A"
        ),
        "| zone:", f"{zone_score_diff:.10g}",
        "|", "PASS" if passed else "FAIL"
    )

    if not passed:

        print(
            "FAILED CHECKS:",
            ", ".join(
                key for key, value in checks.items()
                if not value
            )
        )

report = pd.DataFrame(rows)

output = TOOLS / "full_fusion_regression_results.csv"

report.to_csv(output, index=False)

passed_count = int(report["passed"].sum())

print("\n[2] REPRODUCIBILITY SUMMARY")

check_columns = [
    "classification_match",
    "zone_match",
    "evidence_match",
    "bbox_match",
    "probability_match",
    "zone_scores_match",
    "disagreement_match"
]

for column in check_columns:

    print(
        column,
        "|", int(report[column].sum()), "/ 5"
    )

max_differences = {}

for column in (
    "probability_diff",
    "bbox_diff",
    "zone_score_diff",
    "disagreement_diff"
):

    values = report[column].dropna()

    maximum = (
        float(values.max())
        if len(values) else None
    )

    max_differences[column] = maximum

    print(
        "MAX", column,
        "|", f"{maximum:.12g}"
        if maximum is not None else "N/A"
    )

status = "PASS" if passed_count == 5 else "FAIL"

summary = {
    "status": status,
    "cases": 5,
    "passed": passed_count,
    "checks_per_case": 7,
    "passed_checks": int(
        report[check_columns].sum().sum()
    ),
    "total_checks": 35,
    "max_differences": max_differences,
    "blocked_research_accesses": 0,
    "clinical_validation_completed": False
}

summary_path = (
    TOOLS / "full_fusion_regression_summary.json"
)

summary_path.write_text(
    json.dumps(summary, indent=2, allow_nan=False),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("Cases passed:", passed_count, "/ 5")
print("Checks passed:", summary["passed_checks"], "/ 35")
print("CSV:", output.name)
print("JSON:", summary_path.name)
print("STATUS:", status)
print("=" * 65)

if status != "PASS":
    raise SystemExit(1)
