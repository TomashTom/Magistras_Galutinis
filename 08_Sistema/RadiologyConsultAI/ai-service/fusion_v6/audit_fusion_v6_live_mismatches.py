import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"
FINAL = FUSION / "final_component"

LIVE = FINAL / "live_validation_verification"
OUT = FINAL / "live_mismatch_audit"

OUT.mkdir(parents=True, exist_ok=True)

ZONES = ["Distal", "Proximal", "Shaft"]

print("=" * 75)
print("FUSION V6 - CACHED / LIVE MISMATCH AUDIT")
print("=" * 75)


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
    return {
        "path": str(Path(path).resolve()),
        "sha256": sha256_file(path)
    }


def verify(item):
    path = Path(item["path"])
    assert sha256_file(path) == item["sha256"], path
    return path


def read_predictions(path):
    result = {}

    with Path(path).open(encoding="utf-8-sig") as file:
        for line in file:

            if line.strip():

                item = json.loads(line)

                assert item["sha256"] not in result

                result[item["sha256"]] = item["prediction"]

    return result


def bbox_iou(a, b):

    if a is None and b is None:
        return 1.0

    if a is None or b is None:
        return 0.0

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    inter = np.maximum(
        np.minimum(a[2:], b[2:])
        - np.maximum(a[:2], b[:2]),
        0
    ).prod()

    area_a = np.prod(a[2:] - a[:2])
    area_b = np.prod(b[2:] - b[:2])

    union = area_a + area_b - inter

    return float(inter / union) if union > 0 else 0.0


def optional_difference(a, b):

    if a is None or b is None:
        return None

    return abs(float(a) - float(b))


# ==================================================
# Verify previous reports.
# ==================================================

live_report_path = LIVE / "live_validation_verification_report.json"

live_report = read_json(live_report_path)

assert live_report["all_images_processed"]
assert live_report["completed_unique_images"] == 456
assert live_report["completed_reference_comparisons"] == 502
assert live_report["inference_errors"] == 0

verify(live_report["component"])
verify(live_report["configuration"])

full_report = read_json(
    FINAL / "cached_full348_verification"
    / "cached_full348_verification_report.json"
)

primary_report = read_json(
    FINAL / "cached_primary154_verification"
    / "cached_primary154_verification_report.json"
)

for report in [full_report, primary_report]:

    verify(report["component"])
    verify(report["configuration"])

    assert report["component"]["sha256"] == (
        live_report["component"]["sha256"]
    )

    assert report["configuration"]["sha256"] == (
        live_report["configuration"]["sha256"]
    )

live_predictions = read_predictions(
    verify(live_report["outputs"]["predictions"])
)

references = {

    "FULL348": read_predictions(
        verify(full_report["outputs"]["predictions"])
    ),

    "PRIMARY154": read_predictions(
        verify(primary_report["outputs"]["predictions"])
    )
}

reference_metrics = {

    "FULL348": pd.read_csv(
        verify(full_report["outputs"]["image_results"])
    ).set_index("sha256"),

    "PRIMARY154": pd.read_csv(
        verify(
            primary_report["outputs"]["primary154_image_results"]
        )
    ).set_index("sha256")
}

live_metrics = pd.read_csv(
    verify(live_report["outputs"]["image_results"])
).set_index("sha256")

comparisons = pd.read_csv(
    verify(live_report["outputs"]["comparisons"])
)

failed = comparisons[
    comparisons.passed.eq(False)
].copy()

assert len(failed) == live_report["failed_reference_comparisons"]

assert len(live_predictions) == 456

print("Component integrity: PASS")
print("Prediction registries: PASS")
print("Failed comparisons:", len(failed))


# ==================================================
# Verify protected TEST separation.
# ==================================================

prep = read_json(
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

protected = pd.read_csv(
    verify(prep["protected_test_registry"]),
    dtype=str
)

assert not (
    set(live_predictions)
    & set(protected.sha256)
)

print("Protected TEST separation: PASS")


# ==================================================
# Compare all case-level outcomes.
#
# Equal aggregate metrics alone do not prove
# identical per-image outcomes.
# ==================================================

outcome_changes = []

for ref_name, registry in references.items():

    for digest, cached in registry.items():

        live = live_predictions[digest]

        ref_row = reference_metrics[ref_name].loc[digest]

        live_row = live_metrics.loc[digest]

        fields = {

            "diagnosis": (
                cached["fractureDetected"],
                live["fractureDetected"]
            ),

            "zone": (
                cached["zone_evidence"],
                live["zone_evidence"]
            ),

            "hit50": (
                ref_row["hit50"],
                live_row["hit50"]
            ),

            "joint_hit50": (
                ref_row["joint_hit50"],
                live_row["joint_hit50"]
            ),

            "strict_success": (

                ref_row[
                    "complete_positive_success"
                    if ref_name == "FULL348"
                    else "full_success"
                ],

                live_row["full_success"]
            )
        }

        if ref_name == "FULL348":

            fields["hit75"] = (
                ref_row["hit75"],
                live_row["hit75"]
            )

        for name, (old, new) in fields.items():

            if pd.isna(old) and pd.isna(new):
                continue

            if old != new:

                outcome_changes.append({

                    "sha256": digest,

                    "reference": ref_name,

                    "metric": name,

                    "cached": old,

                    "live": new
                })

print("\nALL CASE-LEVEL OUTCOME CHANGES:", len(outcome_changes))


# ==================================================
# Detailed audit of failed comparisons.
# ==================================================

records = []
details = []

for index, row in enumerate(
    failed.itertuples(index=False), 1
):

    digest = row.sha256

    cached = references[row.reference][digest]
    live = live_predictions[digest]

    old = reference_metrics[row.reference].loc[digest]
    new = live_metrics.loc[digest]

    old_box = cached["bbox"]
    new_box = live["bbox"]

    box_difference = (

        float(
            np.abs(
                np.asarray(old_box)
                - np.asarray(new_box)
            ).max()
        )

        if old_box is not None
        and new_box is not None

        else None
    )

    zone_differences = {

        name: abs(

            cached["zone_scores"][name]
            - live["zone_scores"][name]
        )

        for name in ZONES
    }

    old_points = cached["gradcam_points"]
    new_points = live["gradcam_points"]

    if old_points and new_points:

        top1_distance = float(

            np.hypot(

                old_points[0]["x"]
                - new_points[0]["x"],

                old_points[0]["y"]
                - new_points[0]["y"]
            )
        )

    else:

        top1_distance = None

    record = {

        "sha256": digest,

        "reference": row.reference,

        "source": new.source,

        "cohort": new.cohort,

        "label": int(new.label),

        "gt_class": new.gt_class,

        "failed_checks": str(row.failed_checks),

        "cached_live_bbox_iou":
            bbox_iou(old_box, new_box),

        "maximum_bbox_coordinate_difference":
            box_difference,

        "cached_detection_score":
            cached["detection_confidence"],

        "live_detection_score":
            live["detection_confidence"],

        "detection_score_difference":
            optional_difference(
                cached["detection_confidence"],
                live["detection_confidence"]
            ),

        "cached_gt_iou":
            old["localization_iou"],

        "live_gt_iou":
            new["localization_iou"],

        "cached_hit50": old["hit50"],

        "live_hit50": new["hit50"],

        "cached_zone":
            cached["zone_evidence"],

        "live_zone":
            live["zone_evidence"],

        "cached_zone_margin":
            cached["zone_margin"],

        "live_zone_margin":
            live["zone_margin"],

        "maximum_zone_score_difference":
            max(zone_differences.values()),

        "cam_top1_coordinate_distance":
            top1_distance,

        "cached_candidate_count":
            cached["detector_candidate_count"],

        "live_candidate_count":
            live["detector_candidate_count"],

        "cached_diagnosis":
            cached["fractureDetected"],

        "live_diagnosis":
            live["fractureDetected"]
    }

    records.append(record)

    details.append({

        "sha256": digest,

        "reference": row.reference,

        "cached": cached,

        "live": live,

        "zone_score_differences": zone_differences
    })

    print(f"\nCASE {index}/{len(failed)}")

    print("Source:", new.source)
    print("Cohort:", new.cohort)
    print("GT:", new.gt_class)
    print("Failed:", row.failed_checks)

    print(
        "BBox IoU:",
        round(record["cached_live_bbox_iou"], 6)
    )

    print("Cached BBox:", old_box)
    print("Live BBox:  ", new_box)

    print(
        "GT IoU:",
        old["localization_iou"],
        "->",
        new["localization_iou"]
    )

    print(
        "Detector candidates:",
        cached["detector_candidate_count"],
        "->",
        live["detector_candidate_count"]
    )

    print(
        "Detector score:",
        cached["detection_confidence"],
        "->",
        live["detection_confidence"]
    )

    print(
        "Zone:",
        cached["zone_evidence"],
        "->",
        live["zone_evidence"]
    )

    print(
        "Cached zone scores:",
        {
            k: round(v, 6)
            for k, v in cached["zone_scores"].items()
        }
    )

    print(
        "Live zone scores:",
        {
            k: round(v, 6)
            for k, v in live["zone_scores"].items()
        }
    )

    print("CAM Top1 distance:", top1_distance)


# ==================================================
# Save audit artifacts.
# ==================================================

audit_path = OUT / "mismatch_audit.csv"

pd.DataFrame(records).to_csv(
    audit_path,
    index=False,
    encoding="utf-8-sig"
)

changes_path = OUT / "case_level_outcome_changes.csv"

pd.DataFrame(
    outcome_changes,
    columns=[
        "sha256", "reference",
        "metric", "cached", "live"
    ]
).to_csv(
    changes_path,
    index=False,
    encoding="utf-8-sig"
)

details_path = OUT / "mismatch_details.json"

details_path.write_text(
    json.dumps(details, indent=2, allow_nan=False),
    encoding="utf-8"
)

report = {

    "status":
        "FULL_FUSION_V6_LIVE_MISMATCH_AUDIT_COMPLETE",

    "reference_comparisons":
        len(comparisons),

    "passed_comparisons":
        int(comparisons.passed.eq(True).sum()),

    "failed_comparisons":
        len(failed),

    "unique_mismatched_images":
        int(failed.sha256.nunique()),

    "reproduction_pass_rate":
        float(comparisons.passed.mean()),

    "case_level_outcome_changes":
        len(outcome_changes),

    "outcome_changes_by_metric":
        pd.Series(
            [x["metric"] for x in outcome_changes],
            dtype=str
        ).value_counts().to_dict(),

    "original_tolerances_changed": False,

    "new_model_inference": False,

    "model_weights_modified": False,

    "fusion_algorithm_modified": False,

    "protected_test_images_used": False,

    "root_cause_confirmed": False,

    "fusion_component_frozen": False,

    "outputs": {

        "mismatch_audit": entry(audit_path),

        "case_level_changes": entry(changes_path),

        "details": entry(details_path)
    }
}

(OUT / "live_mismatch_audit_report.json").write_text(

    json.dumps(report, indent=2, allow_nan=False),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in report.items()

    if key != "outputs"

}, indent=2))

print("\nRESULTS:", OUT)

