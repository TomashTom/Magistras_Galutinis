import json
import hashlib
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef
)

from fusion_v6_final import FusionV6, json_safe

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"
FINAL = FUSION / "final_component"

OUT = FINAL / "live_validation_verification"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

P_TOL = 0.005
BOX_TOL = 0.95
ZONE_TOL = 0.05

ZONES = ["Distal", "Proximal", "Shaft"]

print("=" * 75)
print("FULL FUSION V6 - COMPLETE LIVE VALIDATION")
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


def save_json(path, data):
    path.write_text(
        json.dumps(
            json_safe(data),
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def read_predictions(path):
    result = {}

    with Path(path).open(encoding="utf-8-sig") as file:
        for line in file:

            if not line.strip():
                continue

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
        0.0
    ).prod()

    area_a = np.prod(a[2:]-a[:2])
    area_b = np.prod(b[2:]-b[:2])

    union = area_a+area_b-inter

    return float(inter/union) if union > 0 else 0.0


def max_iou(box, targets):

    if box is None or not len(targets):
        return 0.0

    return max(
        bbox_iou(box, target)
        for target in targets
    )


# ==================================================
# Verify previous engineering reports.
# ==================================================

full_path = (
    FINAL / "cached_full348_verification"
    / "cached_full348_verification_report.json"
)

primary_path = (
    FINAL / "cached_primary154_verification"
    / "cached_primary154_verification_report.json"
)

smoke_path = (
    FINAL / "live_gpu_verification"
    / "live_gpu_verification_report.json"
)

full = read_json(full_path)
primary = read_json(primary_path)
smoke = read_json(smoke_path)

assert full["status"] == (
    "FULL_FUSION_V6_CACHED_FULL348_VERIFIED"
)

assert primary["status"] == (
    "FULL_FUSION_V6_CACHED_PRIMARY154_VERIFIED"
)

assert smoke["status"] == (
    "FULL_FUSION_V6_LIVE_GPU_SMOKE_VERIFIED"
)

assert smoke["passed_images"] == 12

assert smoke["classifier_probability_tolerance"] == P_TOL
assert smoke["bbox_agreement_iou_tolerance"] == BOX_TOL
assert smoke["zone_score_tolerance"] == ZONE_TOL

config_path = verify(primary["configuration"])
component_path = verify(primary["component"])

for report in [full, smoke]:

    verify(report["configuration"])
    verify(report["component"])

    assert report["configuration"]["sha256"] == (
        primary["configuration"]["sha256"]
    )

    assert report["component"]["sha256"] == (
        primary["component"]["sha256"]
    )

print("Previous verification reports: PASS")
print("Component integrity: PASS")


# ==================================================
# Load validation manifests.
# ==================================================

prep = read_json(
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

primary_manifest = pd.read_csv(
    verify(prep["validation_manifest"]),
    keep_default_na=False
)

cohort_report = read_json(
    FUSION / "final_zone_validation"
    / "final_zone_validation_report.json"
)

full_manifest = pd.read_csv(
    verify(
        cohort_report["datasets"]["FULL_ZONE_VALID_348"]
    ),
    keep_default_na=False
)

lesions = pd.read_csv(
    verify(
        cohort_report["datasets"]["ALL_FRACTURE_ANNOTATIONS"]
    )
)

assert len(primary_manifest) == 154
assert len(full_manifest) == 348
assert len(lesions) == 351

primary_ids = set(primary_manifest.sha256)
full_ids = set(full_manifest.sha256)

assert len(primary_ids & full_ids) == 46

negative = primary_manifest[
    primary_manifest.label.astype(int).eq(0)
].copy()

assert len(negative) == 108

full_manifest["label"] = 1

positive_metadata = full_manifest[[
    "sha256",
    "image_path",
    "source",
    "label",
    "gt_zone",
    "cohort",
    "evaluation_group",
    "selected_balanced"
]].copy()

negative_metadata = negative[[
    "sha256",
    "image_path",
    "source",
    "label",
    "global_patient_group"
]].copy()

negative_metadata = negative_metadata.rename(
    columns={
        "global_patient_group": "evaluation_group"
    }
)

negative_metadata["gt_zone"] = "No Fracture"
negative_metadata["cohort"] = "PRIMARY_NEGATIVE"
negative_metadata["selected_balanced"] = False

manifest = pd.concat(
    [
        positive_metadata,
        negative_metadata
    ],
    ignore_index=True
)

manifest["label"] = manifest.label.astype(int)

assert len(manifest) == 456
assert manifest.sha256.is_unique
assert manifest.label.sum() == 348

protected = pd.read_csv(
    verify(prep["protected_test_registry"]),
    dtype=str
)

assert not (
    set(manifest.sha256)
    & set(protected.sha256)
)

print("Unique validation images:", len(manifest))
print("Positive images:", int(manifest.label.sum()))
print("Negative images:", int(manifest.label.eq(0).sum()))
print("Protected TEST separation: PASS")


# ==================================================
# Cached prediction references.
# ==================================================

full_ref = read_predictions(
    verify(full["outputs"]["predictions"])
)

primary_ref = read_predictions(
    verify(primary["outputs"]["predictions"])
)

assert set(full_ref) == full_ids
assert set(primary_ref) == primary_ids

gt_lookup = {
    digest: group[
        ["x1", "y1", "x2", "y2"]
    ].to_numpy(dtype=float)
    for digest, group in lesions.groupby("sha256")
}

assert set(gt_lookup) == full_ids

print("Cached reference predictions: PASS")


# ==================================================
# GPU initialization.
# ==================================================

assert torch.cuda.is_available()

torch.cuda.init()
torch.cuda.set_device(0)

probe = torch.zeros(1, device="cuda:0")
torch.cuda.synchronize()

del probe

torch.cuda.empty_cache()

torch.cuda.reset_peak_memory_stats(
    torch.device("cuda:0")
)

print("GPU:", torch.cuda.get_device_name(0))
print("CUDA initialization: PASS")


# ==================================================
# Compare live and cached predictions.
# ==================================================

def compare_predictions(live, cached):

    probability_difference = abs(
        live["fracture_probability"]
        - cached["fracture_probability"]
    )

    bbox_agreement = bbox_iou(
        live["bbox"],
        cached["bbox"]
    )

    zone_difference = max(
        abs(
            live["zone_scores"][zone]
            - cached["zone_scores"][zone]
        )
        for zone in ZONES
    )

    checks = {

        "classifier_decision":
            live["fractureDetected"]
            == cached["fractureDetected"],

        "classifier_probability":
            probability_difference <= P_TOL,

        "bbox_agreement":
            bbox_agreement >= BOX_TOL,

        "zone_prediction":
            live["zone_evidence"]
            == cached["zone_evidence"],

        "zone_scores":
            zone_difference <= ZONE_TOL,

        "anatomy_availability":
            live["anatomy_available"]
            == cached["anatomy_available"],

        "no_classifier_hard_gate":
            live["classifier_hard_gate_applied"] is False,

        "no_diagnostic_override":
            live["automatic_diagnostic_override"] is False,

        "negative_output_policy":

            (
                live["detected_zone"] is None
                and live["localization_evidence_status"]
                == "UNCONFIRMED_LOCALIZATION_EVIDENCE"
            )

            if not live["fractureDetected"]

            else (
                live["detected_zone"]
                == live["zone_evidence"]
            )
    }

    return {

        "probability_difference":
            probability_difference,

        "bbox_agreement_iou":
            bbox_agreement,

        "zone_score_difference":
            zone_difference,

        "passed":
            bool(all(checks.values())),

        "failed_checks": [
            name
            for name, passed in checks.items()
            if not passed
        ]
    }


# ==================================================
# Execute full live validation.
# ==================================================

model = None

records = []
comparisons = []
errors = []

predictions_path = OUT / "live_predictions.jsonl"

model_load_seconds = None

try:

    print("\nInitializing Fusion V6...")

    t0 = time.perf_counter()

    model = FusionV6(
        config_path=config_path,
        device="cuda:0",
        verify_hashes=True,
        load_models=True
    )

    torch.cuda.synchronize()

    model_load_seconds = time.perf_counter()-t0

    print(
        "Model initialization:",
        round(model_load_seconds, 3),
        "seconds"
    )

    with predictions_path.open(
        "w", encoding="utf-8"
    ) as output:

        for index, row in enumerate(
            manifest.itertuples(index=False), 1
        ):

            try:

                path = Path(row.image_path)

                assert path.is_file(), path

                assert sha256_file(path) == row.sha256

                torch.cuda.synchronize()

                t0 = time.perf_counter()

                live = model.predict(
                    str(path),
                    return_arrays=False
                )

                torch.cuda.synchronize()

                wall_ms = (
                    time.perf_counter()-t0
                )*1000

                # Compare with both references when
                # the image belongs to both cohorts.

                current_checks = []

                for ref_name, registry in [

                    ("FULL348", full_ref),

                    ("PRIMARY154", primary_ref)

                ]:

                    if row.sha256 not in registry:
                        continue

                    check = compare_predictions(
                        live,
                        registry[row.sha256]
                    )

                    comparisons.append({

                        "sha256": row.sha256,

                        "reference": ref_name,

                        **check
                    })

                    current_checks.append(
                        check["passed"]
                    )

                assert current_checks

                # Evaluation is performed after inference.

                predicted = int(
                    live["fractureDetected"]
                )

                zone = live["zone_evidence"]

                predicted_class = (
                    zone
                    if predicted
                    else "No Fracture"
                )

                if row.label == 1:

                    overlap = max_iou(
                        live["bbox"],
                        gt_lookup[row.sha256]
                    )

                    hit50 = int(overlap >= 0.50)
                    hit75 = int(overlap >= 0.75)

                    zone_correct = int(
                        zone == row.gt_zone
                    )

                    joint = int(
                        hit50 and zone_correct
                    )

                    success = int(
                        predicted and joint
                    )

                else:

                    overlap = None
                    hit50 = None
                    hit75 = None
                    zone_correct = None
                    joint = None

                    success = int(predicted == 0)

                timing = live["timing"]

                records.append({

                    "sha256": row.sha256,

                    "source": row.source,

                    "cohort": row.cohort,

                    "evaluation_group":
                        row.evaluation_group,

                    "selected_balanced":
                        row.selected_balanced,

                    "label": int(row.label),

                    "gt_class": row.gt_zone,

                    "predicted_class":
                        predicted_class,

                    "prediction": predicted,

                    "probability":
                        live["fracture_probability"],

                    "localization_iou": overlap,

                    "hit50": hit50,

                    "hit75": hit75,

                    "zone_evidence": zone,

                    "zone_correct": zone_correct,

                    "joint_hit50": joint,

                    "full_success": success,

                    "localization_available":
                        int(live["localization_available"]),

                    "anatomy_available":
                        int(live["anatomy_available"]),

                    "classifier_ms":
                        timing["classifier_ms"],

                    "anatomy_ms":
                        timing["anatomy_ms"],

                    "detector_ms":
                        timing["detector_ms"],

                    "gradcam_ms":
                        timing["gradcam_ms"],

                    "fusion_ms":
                        timing["fusion_ms"],

                    "wall_ms": wall_ms,

                    "all_reference_checks_passed":
                        int(all(current_checks))
                })

                output.write(

                    json.dumps(
                        json_safe({
                            "sha256": row.sha256,
                            "prediction": live
                        }),
                        allow_nan=False
                    ) + "\n"
                )

                if index % 25 == 0 or index == 456:

                    failed = sum(
                        not item["passed"]
                        for item in comparisons
                    )

                    print(

                        f"IMAGE {index}/456"

                        f" | completed={len(records)}"

                        f" | reference mismatches={failed}"

                        f" | errors={len(errors)}",

                        flush=True
                    )

            except Exception as exc:

                errors.append({

                    "sha256": row.sha256,

                    "error": repr(exc),

                    "traceback":
                        traceback.format_exc()
                })

                print(
                    "INFERENCE ERROR:",
                    repr(exc),
                    flush=True
                )

                if isinstance(
                    exc,
                    torch.cuda.OutOfMemoryError
                ):
                    break

except Exception as exc:

    errors.append({

        "stage": "RUNTIME",

        "error": repr(exc),

        "traceback": traceback.format_exc()
    })

finally:

    peak_allocated = (
        torch.cuda.max_memory_allocated(0)/1024**3
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved(0)/1024**3
    )

    if model is not None:
        model.close()

    torch.cuda.empty_cache()


# ==================================================
# Save complete case-level outputs.
# ==================================================

results = pd.DataFrame(records)

checks = pd.DataFrame(comparisons)

results_path = OUT / "live_image_results.csv"

results.to_csv(
    results_path,
    index=False,
    encoding="utf-8-sig"
)

checks_path = OUT / "cached_live_comparison.csv"

checks.to_csv(
    checks_path,
    index=False,
    encoding="utf-8-sig"
)

errors_path = OUT / "live_errors.json"

save_json(errors_path, errors)

completed = len(results)

failed_checks = (
    int(checks.passed.eq(False).sum())
    if len(checks)
    else 0
)

complete = (
    completed == 456
    and len(checks) == 502
    and not errors
)

passed = (
    complete
    and failed_checks == 0
)


# ==================================================
# Full validation metrics.
# ==================================================

def positive_metrics(frame):

    return {

        "images": len(frame),

        "sensitivity":
            float(frame.prediction.mean()),

        "mean_iou":
            float(frame.localization_iou.mean()),

        "hit50":
            float(frame.hit50.mean()),

        "hit75":
            float(frame.hit75.mean()),

        "zone_accuracy":
            float(frame.zone_correct.mean()),

        "joint_hit50":
            float(frame.joint_hit50.mean()),

        "complete_positive_success":
            float(frame.full_success.mean())
    }


def binary_metrics(frame):

    y = frame.label.to_numpy()

    p = frame.prediction.to_numpy()

    s = frame.probability.to_numpy()

    tn,fp,fn,tp = confusion_matrix(
        y,p,labels=[0,1]
    ).ravel()

    return {

        "images": len(frame),

        "tp": int(tp),

        "tn": int(tn),

        "fp": int(fp),

        "fn": int(fn),

        "accuracy":
            float(accuracy_score(y,p)),

        "sensitivity":
            float(tp/(tp+fn)),

        "specificity":
            float(tn/(tn+fp)),

        "precision":
            float(tp/max(tp+fp,1)),

        "f1":
            float(f1_score(y,p,zero_division=0)),

        "mcc":
            float(matthews_corrcoef(y,p)),

        "roc_auc":
            float(roc_auc_score(y,s)),

        "average_precision":
            float(average_precision_score(y,s)),

        "four_class_accuracy":
            float(
                frame.gt_class.eq(
                    frame.predicted_class
                ).mean()
            ),

        "four_class_macro_f1":
            float(
                f1_score(
                    frame.gt_class,
                    frame.predicted_class,
                    labels=[
                        "No Fracture",
                        "Distal",
                        "Proximal",
                        "Shaft"
                    ],
                    average="macro",
                    zero_division=0
                )
            ),

        "strict_end_to_end_success":
            float(frame.full_success.mean())
    }


metrics = {}

timing_summary = {}

outputs = {

    "image_results": entry(results_path),

    "comparisons": entry(checks_path),

    "errors": entry(errors_path)
}

if predictions_path.exists():

    outputs["predictions"] = entry(predictions_path)

if complete:

    positives = results[
        results.label.eq(1)
    ]

    primary_results = results[
        results.sha256.isin(primary_ids)
    ]

    balanced = positives[
        positives.selected_balanced.astype(str)
        .str.lower().isin(["true","1"])
    ]

    assert len(positives) == 348
    assert len(primary_results) == 154
    assert len(balanced) == 228

    subsets = {

        "FULL348": positives,

        "BALANCED228": balanced,

        "PRIMARY46": positives[
            positives.cohort.eq("PRIMARY")
        ],

        "EXTENDED186": positives[
            positives.cohort.eq("EXTENDED")
        ],

        "NEW_UNUSED116": positives[
            positives.cohort.eq("NEW_UNUSED")
        ]
    }

    for name, subset in subsets.items():

        metrics[name] = positive_metrics(subset)

    metrics["PRIMARY154"] = binary_metrics(
        primary_results
    )

    print("\nLIVE POSITIVE COHORT RESULTS")

    positive_summary = pd.DataFrame({

        name: metrics[name]

        for name in subsets

    }).T

    print(
        positive_summary
        .round(5)
        .to_string()
    )

    print("\nLIVE PRIMARY154")

    print(json.dumps(
        metrics["PRIMARY154"],
        indent=2
    ))

    # First completed image is excluded from
    # warm inference statistics.

    warm = results.iloc[1:]

    for column in [

        "classifier_ms",

        "anatomy_ms",

        "detector_ms",

        "gradcam_ms",

        "fusion_ms",

        "wall_ms"

    ]:

        values = warm[column]

        timing_summary[column] = {

            "mean": float(values.mean()),

            "median": float(values.median()),

            "p95": float(values.quantile(0.95)),

            "max": float(values.max())
        }

    print("\nWARM INFERENCE TIMING")

    print(
        pd.DataFrame(timing_summary)
        .T.round(3)
        .to_string()
    )


# ==================================================
# Report reproduction differences.
# ==================================================

if len(checks):

    print("\nCACHED / LIVE REPRODUCTION")

    print("Reference comparisons:", len(checks))

    print("Failed comparisons:", failed_checks)

    print(
        "Maximum probability difference:",
        checks.probability_difference.max()
    )

    print(
        "Minimum BBox agreement IoU:",
        checks.bbox_agreement_iou.min()
    )

    print(
        "Maximum zone score difference:",
        checks.zone_score_difference.max()
    )

    failed = checks[
        checks.passed.eq(False)
    ]

    mismatch_path = OUT / "reproduction_mismatches.csv"

    failed.to_csv(
        mismatch_path,
        index=False,
        encoding="utf-8-sig"
    )

    outputs["mismatches"] = entry(mismatch_path)

    if len(failed):

        print("\nFIRST 5 MISMATCHES")

        print(

            failed[[
                "sha256",
                "reference",
                "failed_checks"
            ]].head(5).to_string(index=False)
        )

# Verify original component integrity.

verify(primary["component"])
verify(primary["configuration"])

report = {

    "status":

        "FULL_FUSION_V6_LIVE_VALIDATION_VERIFIED"

        if passed

        else "FULL_FUSION_V6_LIVE_VALIDATION_REVIEW_REQUIRED",

    "expected_unique_images": 456,

    "completed_unique_images": completed,

    "expected_reference_comparisons": 502,

    "completed_reference_comparisons": len(checks),

    "failed_reference_comparisons": failed_checks,

    "inference_errors": len(errors),

    "all_images_processed": complete,

    "reproduction_tolerances_passed": passed,

    "maximum_probability_difference":

        float(checks.probability_difference.max())
        if len(checks) else None,

    "minimum_bbox_agreement_iou":

        float(checks.bbox_agreement_iou.min())
        if len(checks) else None,

    "maximum_zone_score_difference":

        float(checks.zone_score_difference.max())
        if len(checks) else None,

    "gpu": torch.cuda.get_device_name(0),

    "peak_allocated_gb": peak_allocated,

    "peak_reserved_gb": peak_reserved,

    "model_initialization_seconds":
        model_load_seconds,

    "metrics": metrics,

    "warm_inference_timing": timing_summary,

    "gt_supplied_to_fusion": False,

    "new_model_training": False,

    "new_parameter_optimization": False,

    "model_weights_modified": False,

    "protected_test_images_used": False,

    "fusion_component_frozen": False,

    "component": entry(component_path),

    "configuration": entry(config_path),

    "previous_smoke_verification": entry(smoke_path),

    "outputs": outputs,

    "runtime_seconds":
        time.perf_counter()-START
}

save_json(
    OUT / "live_validation_verification_report.json",
    report
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key:value

    for key,value in report.items()

    if not isinstance(value,dict)

},indent=2))

if errors:

    print("\nFIRST ERROR")
    print(errors[0]["traceback"])

print("\nRESULTS:",OUT)

