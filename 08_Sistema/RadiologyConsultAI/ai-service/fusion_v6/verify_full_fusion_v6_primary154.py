import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from classifier_mix_final import aggregate_cached
from fusion_v6_final import FusionV6, json_safe

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"
FINAL = FUSION / "final_component"

OUT = FINAL / "cached_primary154_verification"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

ZONES = ["Distal", "Proximal", "Shaft"]

CLASSES = [
    "No Fracture",
    "Distal",
    "Proximal",
    "Shaft"
]

INDIVIDUAL = [
    "YOLO11s_V5_C",
    "YOLO26s_V5_C",
    "YOLOv8s_V5_C",
    "FasterRCNN_V5_A"
]

print("=" * 75)
print("FULL FUSION V6 - CACHED PRIMARY154 VERIFICATION")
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
# Verify Fusion V6 and previous FULL348 verification.
# ==================================================

previous_path = (
    FINAL / "cached_full348_verification"
    / "cached_full348_verification_report.json"
)

previous = read_json(previous_path)

assert previous["status"] == (
    "FULL_FUSION_V6_CACHED_FULL348_VERIFIED"
)

assert previous["mismatches"] == 0

config_path = verify(previous["configuration"])
component_path = verify(previous["component"])

model = FusionV6(
    config_path=config_path,
    verify_hashes=True,
    load_models=False
)

print("FULL348 verification: PASS")
print("Fusion V6 integrity: PASS")


# ==================================================
# Load PRIMARY154 manifest.
# ==================================================

prep_path = (
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

prep = read_json(prep_path)

assert prep["status"] == (
    "FUSION_V6_VALIDATION_PREPARED"
)

manifest = pd.read_csv(
    verify(prep["validation_manifest"]),
    keep_default_na=False
)

assert len(manifest) == 154
assert manifest.sha256.is_unique

manifest["label"] = manifest.label.astype(int)

assert manifest.label.sum() == 46
assert manifest.label.eq(0).sum() == 108

protected = pd.read_csv(
    verify(prep["protected_test_registry"]),
    dtype=str
)

assert not (
    set(manifest.sha256)
    & set(protected.sha256)
)

print("PRIMARY154 manifest: PASS")
print("Protected TEST separation: PASS")


# ==================================================
# Load frozen classifier configuration and cache.
# ==================================================

classifier_config = read_json(
    verify(
        model.config["components"]
        ["configurations"]["CLASSIFIER"]
    )
)

method_config = classifier_config["methods"]["MIX_B"]

classifier_models = method_config["models"]

classifier_cache = pd.read_csv(
    verify(prep["classifier_predictions"])
)

assert len(classifier_cache) == 154 * 8

assert set(classifier_cache.model_id) == set(
    classifier_models
)

assert not classifier_cache.duplicated([
    "sha256", "model_id"
]).any()

classifier_groups = {
    digest: group.set_index("model_id")
    for digest, group in classifier_cache.groupby("sha256")
}

print("Classifier cache: PASS")


# ==================================================
# Load original detector predictions.
# ==================================================

detector_registry = pd.read_csv(
    verify(prep["detector_prediction_registry"]),
    keep_default_na=False
)

detector_cache = {}

required_detectors = set(
    INDIVIDUAL + ["MIX_FULL_HYBRID"]
)

for row in detector_registry.itertuples(index=False):

    if row.model not in required_detectors:
        continue

    path = verify_file(row.path, row.sha256)

    records = {}

    with path.open(encoding="utf-8-sig") as file:

        for line in file:

            if not line.strip():
                continue

            item = json.loads(line)

            digest = item["sha256"]

            assert digest not in records

            records[digest] = item

    assert set(records) == set(manifest.sha256)

    detector_cache[row.model] = records

assert set(detector_cache) == required_detectors

print("Detector cache: PASS")


# ==================================================
# Load manual anatomical zone references.
# ==================================================

zone_feature_report = read_json(
    FUSION / "final_zone_features"
    / "final_zone_features_report.json"
)

cohort_report = read_json(
    verify(zone_feature_report["cohort_report"])
)

primary = pd.read_csv(
    verify(
        cohort_report["datasets"]["PRIMARY_VALID_46"]
    ),
    keep_default_na=False
)

assert len(primary) == 46

gt_zones = primary.set_index("sha256").gt_zone.to_dict()

assert set(gt_zones) == set(
    manifest.loc[
        manifest.label.eq(1),
        "sha256"
    ]
)

print("Manual zone references: PASS")


# ==================================================
# Previous classifier and zone reference values.
# ==================================================

image_feature_report = read_json(
    FUSION / "image_features"
    / "image_features_report.json"
)

reference = pd.read_csv(
    verify(image_feature_report["image_features"]),
    keep_default_na=False
).set_index("sha256")

assert len(reference) == 154

zone_report = read_json(
    FUSION / "final_zone_evaluation"
    / "final_zone_evaluation_report.json"
)

zone_reference = pd.read_csv(
    verify(
        zone_report["outputs"]
        ["predicted_bbox_zone_predictions"]
    ),
    keep_default_na=False
)

zone_reference = zone_reference[
    zone_reference.method.eq("Z08_FULL_EQUAL")
    & zone_reference.cohort.eq("PRIMARY")
].set_index("sha256")

assert len(zone_reference) == 46

print("Historical comparison references: PASS")


# ==================================================
# IoU evaluation helpers.
# ==================================================

def xywh_to_xyxy(box):

    cx, cy, w, h = map(float, box)

    return np.asarray([
        cx-w/2,
        cy-h/2,
        cx+w/2,
        cy+h/2
    ])


def max_iou(box, targets):

    if box is None or not len(targets):
        return 0.0

    a = np.asarray(box, dtype=float)

    b = np.asarray(
        targets,
        dtype=float
    ).reshape(-1,4)

    left = np.maximum(a[:2], b[:, :2])
    right = np.minimum(a[2:], b[:, 2:])

    inter = np.maximum(
        right-left, 0
    ).prod(axis=1)

    area_a = np.prod(a[2:]-a[:2])
    area_b = (b[:, 2:]-b[:, :2]).prod(axis=1)

    union = area_a+area_b-inter

    values = np.divide(
        inter,
        union,
        out=np.zeros_like(inter),
        where=union > 0
    )

    return float(values.max())


# ==================================================
# Reconstruct frozen classifier output.
# ==================================================

def restore_classifier(digest):

    frame = classifier_groups[digest]

    probabilities = {
        name: float(frame.loc[name, "probability"])
        for name in classifier_models
    }

    logits = {
        name: float(frame.loc[name, "logit"])
        for name in classifier_models
    }

    result = aggregate_cached(
        np.asarray(
            [probabilities[name] for name in classifier_models],
            dtype=np.float64
        ),
        np.asarray(
            [logits[name] for name in classifier_models],
            dtype=np.float64
        ),
        method_config,
        stacker=None
    )

    assert isinstance(result, dict), type(result)

    result["method"] = "MIX_B"

    return result


# ==================================================
# Replay PRIMARY154 through the actual Fusion class.
# ==================================================

records = []
mismatches = []

TOLERANCE = 1e-8

predictions_path = OUT / "fusion_predictions.jsonl"

with predictions_path.open("w", encoding="utf-8") as output:

    for index, row in enumerate(
        manifest.itertuples(index=False), 1
    ):

        digest = row.sha256

        # Classifier.

        classification = restore_classifier(digest)

        # Anatomy.

        with np.load(
            verify_file(
                row.anatomy_mask_path,
                row.anatomy_mask_sha256
            ),
            allow_pickle=False
        ) as archive:

            anatomy = {
                "masks": archive["masks"].copy(),
                "union_mask": archive["union_mask"].copy()
            }

        # Individual detectors and Hybrid result.

        detection = {

            "individual": {
                name: detector_cache[name][digest]
                for name in INDIVIDUAL
            },

            "fused": {
                "MIX_FULL_HYBRID":
                    detector_cache["MIX_FULL_HYBRID"][digest]
            }
        }

        # Grad-CAM A.

        cam_record = read_json(
            verify_file(
                row.points_path,
                row.points_sha256
            )
        )

        assert cam_record["sha256"] == digest

        with np.load(
            verify_file(
                row.heatmap_path,
                row.heatmap_sha256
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

        # No GT supplied to Fusion.

        result = model.fuse_cached(
            classifier_result=classification,
            anatomy_result=anatomy,
            detector_result=detection,
            gradcam_result=gradcam,
            return_arrays=False
        )

        # Evaluate after prediction.

        label = int(row.label)

        prediction = int(result["fractureDetected"])

        probability = float(
            result["fracture_probability"]
        )

        zone = result["zone_evidence"]

        expected_zone = (
            gt_zones[digest]
            if label == 1
            else "No Fracture"
        )

        final_class = (
            zone
            if prediction == 1
            else "No Fracture"
        )

        raw_boxes = (
            json.loads(row.evaluation_boxes_json)
            if row.evaluation_boxes_json
            else []
        )

        if label == 1:

            targets = [
                xywh_to_xyxy(box)
                for box in raw_boxes
            ]

            overlap = max_iou(
                result["bbox"],
                targets
            )

            hit50 = int(overlap >= 0.50)

            zone_correct = int(
                zone == expected_zone
            )

            joint_hit50 = int(
                hit50 and zone_correct
            )

            full_success = int(
                prediction == 1
                and joint_hit50 == 1
            )

        else:

            overlap = None
            hit50 = None
            zone_correct = None
            joint_hit50 = None

            full_success = int(prediction == 0)

        ref = reference.loc[digest]

        checks = {

            "classifier_score":
                abs(
                    probability-float(ref.cls_b_score)
                ) <= TOLERANCE,

            "classifier_decision":
                prediction == int(ref.cls_b_decision),

            "no_diagnostic_override":
                result["automatic_diagnostic_override"] is False,

            "no_classifier_hard_gate":
                result["classifier_hard_gate_applied"] is False,

            "negative_output_policy":

                (
                    result["detected_zone"] is None
                    and result["localization_evidence_status"]
                    == "UNCONFIRMED_LOCALIZATION_EVIDENCE"
                )
                if prediction == 0
                else (
                    result["detected_zone"] == zone
                )
        }

        if label == 1:

            checks["positive_zone_reproduction"] = (
                zone
                == zone_reference.loc[
                    digest, "predicted_zone"
                ]
            )

            checks["positive_iou_reproduction"] = (
                abs(
                    overlap
                    - float(
                        zone_reference.loc[
                            digest, "localization_iou"
                        ]
                    )
                ) <= TOLERANCE
            )

        for name, passed in checks.items():

            if not passed:

                mismatches.append({
                    "sha256": digest,
                    "check": name
                })

        records.append({

            "sha256": digest,

            "source": row.source,

            "evaluation_group":
                row.global_patient_group,

            "label": label,

            "prediction": prediction,

            "probability": probability,

            "gt_class": expected_zone,

            "predicted_class": final_class,

            "zone_evidence": zone,

            "localization_iou": overlap,

            "hit50": hit50,

            "zone_correct": zone_correct,

            "joint_hit50": joint_hit50,

            "full_success": full_success,

            "localization_available":
                int(result["localization_available"]),

            "anatomy_available":
                int(result["anatomy_available"]),

            "model_disagreement":
                result["model_disagreement"],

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

        if index % 25 == 0 or index == 154:

            print(
                f"IMAGE {index}/154"
                f" | mismatches={len(mismatches)}",
                flush=True
            )

model.close()

results = pd.DataFrame(records)

assert len(results) == 154

y = results.label.to_numpy()
p = results.prediction.to_numpy()
s = results.probability.to_numpy()

tn, fp, fn, tp = confusion_matrix(
    y,
    p,
    labels=[0,1]
).ravel()

positive = results[results.label.eq(1)]

negative = results[results.label.eq(0)]


# ==================================================
# Calculate binary and end-to-end metrics.
# ==================================================

metrics = {

    "images": len(results),

    "tp": int(tp),
    "tn": int(tn),
    "fp": int(fp),
    "fn": int(fn),

    "accuracy":
        float(accuracy_score(y,p)),

    "sensitivity":
        float(recall_score(y,p)),

    "specificity":
        float(tn/(tn+fp)),

    "precision":
        float(precision_score(y,p,zero_division=0)),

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
            accuracy_score(
                results.gt_class,
                results.predicted_class
            )
        ),

    "four_class_macro_f1":
        float(
            f1_score(
                results.gt_class,
                results.predicted_class,
                labels=CLASSES,
                average="macro",
                zero_division=0
            )
        ),

    "positive_mean_iou":
        float(positive.localization_iou.mean()),

    "positive_hit50":
        float(positive.hit50.mean()),

    "positive_zone_accuracy":
        float(positive.zone_correct.mean()),

    "positive_joint_hit50":
        float(positive.joint_hit50.mean()),

    "positive_complete_success":
        float(positive.full_success.mean()),

    "strict_end_to_end_success":
        float(results.full_success.mean()),

    "negative_candidate_available":
        int(negative.localization_available.sum()),

    "mean_fusion_ms":
        float(results.fusion_ms.mean())
}

print("\nPRIMARY154 BINARY METRICS")

for name in [
    "tp","tn","fp","fn",
    "accuracy","sensitivity","specificity",
    "precision","f1","mcc",
    "roc_auc","average_precision"
]:

    print(f"{name:28s}: {metrics[name]:.6f}")

print("\nEND-TO-END METRICS")

for name in [
    "four_class_accuracy",
    "four_class_macro_f1",
    "positive_mean_iou",
    "positive_hit50",
    "positive_zone_accuracy",
    "positive_joint_hit50",
    "positive_complete_success",
    "strict_end_to_end_success"
]:

    print(f"{name:28s}: {metrics[name]:.6f}")


# ==================================================
# Confusion matrices and source-specific metrics.
# ==================================================

binary_matrix = pd.DataFrame(
    confusion_matrix(y,p,labels=[0,1]),
    index=["No Fracture","Fracture"],
    columns=["No Fracture","Fracture"]
)

four_labels = CLASSES + ["Uncertain"]

four_matrix = pd.DataFrame(
    confusion_matrix(
        results.gt_class,
        results.predicted_class,
        labels=four_labels
    ),
    index=four_labels,
    columns=four_labels
)

print("\nFOUR-CLASS CONFUSION MATRIX")
print(four_matrix.to_string())

source_records = []

for source, group in results.groupby("source"):

    pos = group[group.label.eq(1)]
    neg = group[group.label.eq(0)]

    source_records.append({

        "source": source,

        "images": len(group),

        "positive": len(pos),

        "negative": len(neg),

        "accuracy":
            float(
                group.label.eq(group.prediction).mean()
            ),

        "sensitivity":
            float(pos.prediction.mean())
            if len(pos) else None,

        "specificity":
            float(neg.prediction.eq(0).mean())
            if len(neg) else None,

        "strict_end_to_end_success":
            float(group.full_success.mean())
    })

source_summary = pd.DataFrame(source_records)

print("\nSOURCE-SPECIFIC RESULTS")
print(source_summary.round(5).to_string(index=False))


# ==================================================
# Save artifacts.
# ==================================================

outputs = {}

tables = {

    "primary154_image_results": results,

    "primary154_binary_confusion": binary_matrix,

    "primary154_four_class_confusion": four_matrix,

    "primary154_source_summary": source_summary,

    "reproduction_mismatches": pd.DataFrame(
        mismatches,
        columns=["sha256","check"]
    )
}

for name, frame in tables.items():

    path = OUT / f"{name}.csv"

    frame.to_csv(
        path,
        index=name.endswith("_confusion"),
        encoding="utf-8-sig"
    )

    outputs[name] = entry(path)

outputs["predictions"] = entry(predictions_path)

# Confirm component was not changed during replay.

verify(previous["component"])
verify(previous["configuration"])

passed = len(mismatches) == 0

report = {

    "status":

        "FULL_FUSION_V6_CACHED_PRIMARY154_VERIFIED"

        if passed

        else "FULL_FUSION_V6_CACHED_PRIMARY154_MISMATCH",

    "images": len(results),

    "positive_images": len(positive),

    "negative_images": len(negative),

    "all_per_image_checks_passed":
        int(results.all_checks_passed.sum()),

    "mismatches": len(mismatches),

    "metrics": metrics,

    "gt_supplied_to_fusion": False,

    "new_model_inference": False,

    "model_weights_modified": False,

    "protected_test_images_used": False,

    "classifier_hard_gate_applied": False,

    "live_runtime_verified": False,

    "fusion_component_frozen": False,

    "component": entry(component_path),

    "configuration": entry(config_path),

    "full348_verification": entry(previous_path),

    "outputs": outputs,

    "runtime_seconds": time.perf_counter()-START
}

save_json(
    OUT / "cached_primary154_verification_report.json",
    report
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key,value in report.items()

    if not isinstance(value,dict)

    or key == "metrics"

},indent=2))

print("\nRESULTS:",OUT)

if not passed:
    raise SystemExit(1)


