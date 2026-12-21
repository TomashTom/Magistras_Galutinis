import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fusion_v6_final import FusionV6, json_safe

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"
FINAL = FUSION / "final_component"
BASE = FUSION / "final_zone_inference"

OUT = FINAL / "cached_full348_verification"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

print("=" * 75)
print("FULL FUSION V6 - CACHED FULL348 VERIFICATION")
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


def verify_file(path, digest):
    return verify({
        "path": path,
        "sha256": digest
    })


def save_json(path, data):
    path.write_text(
        json.dumps(
            json_safe(data),
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )


# ==================================================
# Verify component configuration.
# ==================================================

preparation_path = (
    FINAL / "fusion_v6_preparation_report.json"
)

preparation = read_json(preparation_path)

assert preparation["status"] == (
    "FULL_FUSION_V6_CONFIGURATION_PREPARED"
)

config_path = verify(
    preparation["configuration"]
)

component_path = EXP / "fusion_v6_final.py"

component_hash = sha256_file(component_path)

config_hash = sha256_file(config_path)

model = FusionV6(
    config_path=config_path,
    verify_hashes=True,
    load_models=False
)

print("Fusion V6 configuration: PASS")
print("Frozen dependencies: PASS")
print("GPU models loaded: NO")


# ==================================================
# Verify previously calculated reference results.
# ==================================================

feature_report_path = (
    FUSION / "final_zone_features"
    / "final_zone_features_report.json"
)

feature_report = read_json(feature_report_path)

assert feature_report["status"] == (
    "FINAL_ZONE_FUSION_FEATURES_COMPLETE"
)

reference = pd.read_csv(
    verify(
        feature_report["files"]["image_level_features"]
    ),
    keep_default_na=False
)

evaluation_report_path = (
    FUSION / "final_zone_evaluation"
    / "final_zone_evaluation_report.json"
)

evaluation_report = read_json(evaluation_report_path)

assert evaluation_report["status"] == (
    "FINAL_ZONE_METHOD_COMPARISON_COMPLETE"
)

zone_reference = pd.read_csv(
    verify(
        evaluation_report["outputs"][
            "predicted_bbox_zone_predictions"
        ]
    ),
    keep_default_na=False
)

zone_reference = zone_reference[
    zone_reference.method.eq("Z08_FULL_EQUAL")
].copy()

assert len(reference) == 348
assert len(zone_reference) == 348

assert reference.sha256.is_unique
assert zone_reference.sha256.is_unique

assert set(reference.sha256) == set(zone_reference.sha256)

reference = reference.merge(
    zone_reference[[
        "sha256",
        "predicted_zone",
        "zone_confidence",
        "zone_margin",
        "distal_score",
        "proximal_score",
        "shaft_score",
        "correct",
        "joint_hit50"
    ]],
    on="sha256",
    validate="one_to_one"
)

print("Reference predictions: PASS")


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
    set(reference.sha256)
    & set(protected.sha256)
)

print("Protected TEST separation: PASS")


# ==================================================
# Load lesion annotations for evaluation only.
# ==================================================

cohort_report = read_json(
    verify(feature_report["cohort_report"])
)

lesions = pd.read_csv(
    verify(
        cohort_report["datasets"][
            "ALL_FRACTURE_ANNOTATIONS"
        ]
    )
)

assert len(lesions) == 351

gt_lookup = {
    digest: group[
        ["x1", "y1", "x2", "y2"]
    ].to_numpy(dtype=float)
    for digest, group in lesions.groupby("sha256")
}

assert set(gt_lookup) == set(reference.sha256)


def max_iou(box, targets):

    if box is None:
        return 0.0

    a = np.asarray(box, dtype=float)
    b = np.asarray(targets, dtype=float).reshape(-1,4)

    left = np.maximum(a[:2], b[:, :2])
    right = np.minimum(a[2:], b[:, 2:])

    inter = np.maximum(
        right-left, 0
    ).prod(axis=1)

    area_a = np.prod(a[2:]-a[:2])

    area_b = (
        b[:, 2:]-b[:, :2]
    ).prod(axis=1)

    union = area_a+area_b-inter

    values = np.divide(
        inter,
        union,
        out=np.zeros_like(inter),
        where=union > 0
    )

    return float(values.max()) if len(values) else 0.0


# ==================================================
# Load cached component registries.
# ==================================================

registries = {}
inference_reports = {}

for component in [
    "classifier",
    "anatomy",
    "detector",
    "gradcam"
]:

    path = (
        BASE / component
        / f"{component}_inference_report.json"
    )

    report = read_json(path)

    assert report["status"] == (
        f"FINAL_ZONE_{component.upper()}_INFERENCE_COMPLETE"
    )

    assert report["inference_errors"] == 0

    frame = pd.read_csv(
        verify(report["prediction_manifest"]),
        keep_default_na=False
    )

    if component == "classifier":

        frame = frame[
            frame.method.eq("MIX_B")
        ].copy()

    assert len(frame) == 348
    assert frame.sha256.is_unique
    assert set(frame.sha256) == set(reference.sha256)

    registries[component] = frame.set_index("sha256")

    inference_reports[component] = entry(path)

    print(component.upper(), "CACHE: PASS")


# ==================================================
# Replay all FULL348 predictions.
# ==================================================

records = []
mismatches = []

TOLERANCE = 1e-8

predictions_path = OUT / "fusion_predictions.jsonl"

with predictions_path.open("w", encoding="utf-8") as output:

    for index, row in enumerate(
        reference.itertuples(index=False), 1
    ):

        digest = row.sha256

        # Classifier.

        rr = registries["classifier"].loc[digest]

        cls_record = read_json(
            verify_file(
                rr.prediction_path,
                rr.prediction_sha256
            )
        )

        assert cls_record["sha256"] == digest

        classification = cls_record["prediction"]

        # Anatomy.

        ar = registries["anatomy"].loc[digest]

        mask_path = verify_file(
            ar.mask_path,
            ar.mask_sha256
        )

        with np.load(
            mask_path,
            allow_pickle=False
        ) as archive:

            masks = archive["masks"].copy()
            union = archive["union_mask"].copy()

        anatomy = {
            "masks": masks,
            "union_mask": union
        }

        # Detector.

        dr = registries["detector"].loc[digest]

        detection = read_json(
            verify_file(
                dr.prediction_path,
                dr.prediction_sha256
            )
        )

        assert detection["sha256"] == digest

        assert detection["anatomy_mask_sha256"] == (
            ar.mask_sha256
        )

        # Grad-CAM A.

        cr = registries["gradcam"].loc[digest]

        cam_record = read_json(
            verify_file(
                cr.points_path,
                cr.points_sha256
            )
        )

        assert cam_record["sha256"] == digest

        assert cam_record["anatomy_mask_sha256"] == (
            ar.mask_sha256
        )

        with np.load(
            verify_file(
                cr.heatmap_path,
                cr.heatmap_sha256
            ),
            allow_pickle=False
        ) as archive:

            heatmap = archive["CAM_A"].copy()

        gradcam = {
            "methods": {
                "CAM_A": {
                    "points": cam_record[
                        "methods"
                    ]["CAM_A"]["points"],

                    "heatmap": heatmap
                }
            }
        }

        # ==========================================
        # Actual Fusion V6 component.
        # No GT annotations are supplied.
        # ==========================================

        result = model.fuse_cached(
            classifier_result=classification,
            anatomy_result=anatomy,
            detector_result=detection,
            gradcam_result=gradcam,
            return_arrays=False
        )

        # ==========================================
        # Evaluate after Fusion prediction.
        # ==========================================

        overlap = max_iou(
            result["bbox"],
            gt_lookup[digest]
        )

        hit50 = int(overlap >= 0.50)
        hit75 = int(overlap >= 0.75)

        diagnosis = int(
            result["fractureDetected"]
        )

        zone_correct = int(
            result["zone_evidence"] == row.gt_zone
        )

        joint_hit50 = int(
            hit50 and zone_correct
        )

        complete_success = int(
            diagnosis and joint_hit50
        )

        # Individual reproduction checks.

        checks = {

            "classifier_decision":

                diagnosis == int(row.cls_b_decision),

            "classifier_score":

                abs(
                    result["fracture_probability"]
                    - row.cls_b_score
                ) <= TOLERANCE,

            "localization_iou":

                abs(
                    overlap-row.hybrid_top1_iou
                ) <= TOLERANCE,

            "zone_prediction":

                result["zone_evidence"] == row.predicted_zone,

            "zone_confidence":

                abs(
                    result["zone_confidence"]
                    - row.zone_confidence
                ) <= TOLERANCE,

            "zone_margin":

                abs(
                    result["zone_margin"]
                    - row.zone_margin
                ) <= TOLERANCE,

            "distal_score":

                abs(
                    result["zone_scores"]["Distal"]
                    - row.distal_score
                ) <= TOLERANCE,

            "proximal_score":

                abs(
                    result["zone_scores"]["Proximal"]
                    - row.proximal_score
                ) <= TOLERANCE,

            "shaft_score":

                abs(
                    result["zone_scores"]["Shaft"]
                    - row.shaft_score
                ) <= TOLERANCE,

            "zone_correct":

                zone_correct == int(row.correct),

            "joint_hit50":

                joint_hit50 == int(row.joint_hit50),

            "negative_output_policy":

                (
                    result["detected_zone"] is None
                    and result["localization_evidence_status"]
                    == "UNCONFIRMED_LOCALIZATION_EVIDENCE"
                )
                if not diagnosis
                else (
                    result["detected_zone"]
                    == result["zone_evidence"]
                ),

            "no_diagnostic_override":

                result["automatic_diagnostic_override"] is False,

            "no_classifier_hard_gate":

                result["classifier_hard_gate_applied"] is False
        }

        for name, passed in checks.items():

            if not passed:

                mismatches.append({
                    "sha256": digest,
                    "check": name
                })

        records.append({

            "sha256": digest,

            "source": row.source,

            "cohort": row.cohort,

            "evaluation_group": row.evaluation_group,

            "selected_balanced": row.selected_balanced,

            "gt_zone": row.gt_zone,

            "fracture_detected": diagnosis,

            "fracture_probability":

                result["fracture_probability"],

            "localization_iou": overlap,

            "hit50": hit50,

            "hit75": hit75,

            "zone_evidence":

                result["zone_evidence"],

            "zone_correct": zone_correct,

            "zone_uncertain":

                int(
                    result["zone_evidence"] == "Uncertain"
                ),

            "joint_hit50": joint_hit50,

            "complete_positive_success":
                complete_success,

            "localization_available":

                int(result["localization_available"]),

            "anatomy_available":

                int(result["anatomy_available"]),

            "fusion_ms": result["fusion_ms"],

            "all_checks_passed":
                int(all(checks.values()))
        })

        output.write(
            json.dumps(
                json_safe({
                    "sha256": digest,
                    "prediction": result
                }),
                allow_nan=False
            ) + "\n"
        )

        if index % 50 == 0 or index == 348:

            print(
                f"IMAGE {index}/348"
                f" | mismatches={len(mismatches)}",
                flush=True
            )


model.close()

results = pd.DataFrame(records)

assert len(results) == 348
assert results.sha256.is_unique


# ==================================================
# Compare exact aggregate results.
# ==================================================

actual = {

    "classifier_tp":

        int(results.fracture_detected.sum()),

    "classifier_fn":

        int(results.fracture_detected.eq(0).sum()),

    "detector_hit50":

        int(results.hit50.sum()),

    "detector_hit75":

        int(results.hit75.sum()),

    "correct_zones":

        int(results.zone_correct.sum()),

    "uncertain_zones":

        int(results.zone_uncertain.sum()),

    "joint_hit50":

        int(results.joint_hit50.sum()),

    "complete_positive_success":

        int(results.complete_positive_success.sum())
}

expected = {

    "classifier_tp": 312,

    "classifier_fn": 36,

    "detector_hit50": 247,

    "detector_hit75": 147,

    "correct_zones": 299,

    "uncertain_zones": 2,

    "joint_hit50": 238,

    "complete_positive_success": 220
}

print("\nREFERENCE REPRODUCTION")

for name, value in expected.items():

    observed = actual[name]

    status = "PASS" if observed == value else "FAIL"

    print(
        f"{name:32s}"
        f" expected={value:3d}"
        f" actual={observed:3d}"
        f" | {status}"
    )


# ==================================================
# Cohort metrics.
# ==================================================

cohorts = {

    "FULL348": results,

    "BALANCED228": results[
        results.selected_balanced.astype(str)
        .str.lower().isin(["true", "1"])
    ],

    "PRIMARY46": results[
        results.cohort.eq("PRIMARY")
    ],

    "EXTENDED186": results[
        results.cohort.eq("EXTENDED")
    ],

    "NEW_UNUSED116": results[
        results.cohort.eq("NEW_UNUSED")
    ]
}

summaries = []

for name, subset in cohorts.items():

    summaries.append({

        "cohort": name,

        "images": len(subset),

        "sensitivity":

            subset.fracture_detected.mean(),

        "mean_iou":

            subset.localization_iou.mean(),

        "hit50":

            subset.hit50.mean(),

        "zone_accuracy":

            subset.zone_correct.mean(),

        "joint_hit50":

            subset.joint_hit50.mean(),

        "complete_positive_success":

            subset.complete_positive_success.mean(),

        "mean_fusion_ms":

            subset.fusion_ms.mean()
    })

summary = pd.DataFrame(summaries)

print("\nFUSION V6 CACHED RESULTS")

print(
    summary.round(5).to_string(index=False)
)

print("\nPER-IMAGE REPRODUCTION")

print(
    "All checks passed:",
    int(results.all_checks_passed.sum()),
    "/348"
)

print("Mismatches:", len(mismatches))


# ==================================================
# Save all results.
# ==================================================

results_path = OUT / "cached_image_results.csv"

results.to_csv(
    results_path,
    index=False,
    encoding="utf-8-sig"
)

summary_path = OUT / "cached_cohort_summary.csv"

summary.to_csv(
    summary_path,
    index=False,
    encoding="utf-8-sig"
)

mismatch_path = OUT / "reproduction_mismatches.csv"

pd.DataFrame(
    mismatches,
    columns=["sha256", "check"]
).to_csv(
    mismatch_path,
    index=False,
    encoding="utf-8-sig"
)

# Verify runtime source and configuration integrity.

assert sha256_file(component_path) == component_hash
assert sha256_file(config_path) == config_hash

for item in prep["frozen_components"].values():
    verify(item)

passed = (
    actual == expected
    and len(mismatches) == 0
)

report = {

    "status":

        "FULL_FUSION_V6_CACHED_FULL348_VERIFIED"

        if passed

        else "FULL_FUSION_V6_CACHED_FULL348_FAILED",

    "images": len(results),

    "all_per_image_checks_passed":

        int(results.all_checks_passed.sum()),

    "mismatches": len(mismatches),

    "expected_metrics": expected,

    "actual_metrics": actual,

    "aggregate_reproduction_passed":

        actual == expected,

    "numeric_tolerance": TOLERANCE,

    "mean_fusion_ms":

        float(results.fusion_ms.mean()),

    "median_fusion_ms":

        float(results.fusion_ms.median()),

    "classifier_negative_cases":

        int(results.fracture_detected.eq(0).sum()),

    "classifier_negative_cases_with_localization":

        int(
            (
                results.fracture_detected.eq(0)
                & results.localization_available.eq(1)
            ).sum()
        ),

    "gt_supplied_to_fusion": False,

    "new_model_inference": False,

    "classifier_hard_gate_applied": False,

    "model_weights_modified": False,

    "protected_test_images_used": False,

    "live_runtime_verified": False,

    "fusion_component_frozen": False,

    "component": entry(component_path),

    "configuration": entry(config_path),

    "feature_report": entry(feature_report_path),

    "evaluation_report": entry(evaluation_report_path),

    "inference_reports": inference_reports,

    "outputs": {

        "predictions": entry(predictions_path),

        "image_results": entry(results_path),

        "cohort_summary": entry(summary_path),

        "mismatches": entry(mismatch_path)
    },

    "runtime_seconds": time.perf_counter()-START
}

save_json(
    OUT / "cached_full348_verification_report.json",
    report
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in report.items()

    if not isinstance(value, dict)

    or key == "actual_metrics"

}, indent=2))

print("\nRESULTS:", OUT)

if not passed:
    raise SystemExit(1)

