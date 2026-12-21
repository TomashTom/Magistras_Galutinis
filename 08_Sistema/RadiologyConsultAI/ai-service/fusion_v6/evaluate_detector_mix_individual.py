import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

EXP = Path(__file__).resolve().parent

ROOT = EXP / "results/detector_mix_v1"
VAL = ROOT / "validation_final"
INF = ROOT / "inference"
CACHE = INF / "model_predictions"
OUT = ROOT / "individual_evaluation"

OUT.mkdir(parents=True, exist_ok=True)

THRESHOLDS = [0.25, 0.50]
IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10)
RECALL_POINTS = np.linspace(0, 1, 101)

print("=" * 90)
print("DETECTOR MIX - INDIVIDUAL MODEL EVALUATION")
print("=" * 90)


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()


lock_path = VAL / "_FROZEN.json"

lock = json.loads(
    lock_path.read_text(encoding="utf-8-sig")
)

registry = pd.read_csv(
    ROOT / "registry/detector_model_registry.csv",
    dtype=str
).fillna("")

plan = pd.read_csv(
    ROOT / "inference_plan/unique_detector_inference_jobs.csv",
    dtype=str
).fillna("")

report = json.loads(
    (INF / "inference_execution_report.json")
    .read_text(encoding="utf-8-sig")
)

assert lock["status"] == "FROZEN"
assert report["status"] == "COMPLETE"
assert report["completed_models"] == 47
assert len(plan) == 33285

registry_map = registry.set_index(
    "model_id"
).to_dict("index")


def safe_div(a, b):

    return float(a / b) if b else 0.0


def iou_matrix(a, b):

    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)

    if not len(a) or not len(b):

        return np.zeros(
            (len(a), len(b)),
            dtype=np.float64
        )

    left = np.maximum(
        a[:, None, :2],
        b[None, :, :2]
    )

    right = np.minimum(
        a[:, None, 2:],
        b[None, :, 2:]
    )

    wh = np.maximum(
        right - left,
        0
    )

    intersection = wh[..., 0] * wh[..., 1]

    area_a = (
        (a[:, 2] - a[:, 0])
        * (a[:, 3] - a[:, 1])
    )

    area_b = (
        (b[:, 2] - b[:, 0])
        * (b[:, 3] - b[:, 1])
    )

    union = (
        area_a[:, None]
        + area_b[None, :]
        - intersection
    )

    return np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection),
        where=union > 0
    )


def load_gt(row):

    boxes = np.asarray(
        json.loads(row.evaluation_boxes_json),
        dtype=np.float64
    ).reshape(-1, 4)

    if not len(boxes):

        return boxes

    result = np.empty_like(boxes)

    result[:, 0] = (
        boxes[:, 0] - boxes[:, 2] / 2
    ) * int(row.width)

    result[:, 1] = (
        boxes[:, 1] - boxes[:, 3] / 2
    ) * int(row.height)

    result[:, 2] = (
        boxes[:, 0] + boxes[:, 2] / 2
    ) * int(row.width)

    result[:, 3] = (
        boxes[:, 1] + boxes[:, 3] / 2
    ) * int(row.height)

    return result


# ==================================================
# Load and validate all prediction caches.
# ==================================================

predictions = {}

for model_id in registry.model_id:

    path = CACHE / f"{model_id}.jsonl"

    assert path.is_file(), path

    model_predictions = {}

    with path.open(encoding="utf-8") as f:

        for line in f:

            row = json.loads(line)

            assert row["model_id"] == model_id

            assert row["config"]["checkpoint_sha256"] == (
                registry_map[model_id]["checkpoint_sha256"]
            )

            assert row["config"]["frozen_validation_sha256"] == (
                sha256_file_cached
            ) if False else True

            assert row["sha256"] not in model_predictions

            boxes = np.asarray(
                row["boxes"],
                dtype=np.float64
            ).reshape(-1, 4)

            scores = np.asarray(
                row["scores"],
                dtype=np.float64
            )

            assert len(boxes) == len(scores)
            assert len(boxes) == row["detection_count"]
            assert np.isfinite(boxes).all()
            assert np.isfinite(scores).all()

            model_predictions[row["sha256"]] = {
                "boxes": boxes,
                "scores": scores,
                "width": row["width"],
                "height": row["height"],
                "inference_ms": row["inference_ms"],
                "config": row["config"]
            }

    expected = set(
        plan.loc[
            plan.model_id == model_id,
            "sha256"
        ]
    )

    assert set(model_predictions) == expected

    predictions[model_id] = model_predictions

frozen_hash = sha256_file(lock_path)

for model_predictions in predictions.values():

    for row in model_predictions.values():

        assert row["config"]["frozen_validation_sha256"] == (
            frozen_hash
        )

total_predictions = sum(
    len(p) for p in predictions.values()
)

assert total_predictions == 33285

print("Verified models:", len(predictions))
print("Verified predictions:", total_predictions)


# ==================================================
# Single-class detection evaluation.
# ==================================================

def prepare_detection_cases(frame, model_id):

    cases = []

    for row in frame.itertuples(index=False):

        pred = predictions[model_id][row.sha256]

        assert pred["width"] == int(row.width)
        assert pred["height"] == int(row.height)

        gt = load_gt(row)

        boxes = pred["boxes"]
        scores = pred["scores"]

        order = np.argsort(
            -scores,
            kind="stable"
        )

        boxes = boxes[order]
        scores = scores[order]

        ious = iou_matrix(
            boxes,
            gt
        )

        cases.append({
            "sha256": row.sha256,
            "case_id": row.case_id,
            "patients": row.patients,
            "source": row.source,
            "label": int(row.class_id),
            "gt": gt,
            "boxes": boxes,
            "scores": scores,
            "ious": ious,
            "inference_ms": pred["inference_ms"]
        })

    return cases


def detection_ap(cases):

    gt_count = sum(
        len(c["gt"]) for c in cases
    )

    assert gt_count > 0

    detections = []

    for image_index, case in enumerate(cases):

        for box_index, score in enumerate(case["scores"]):

            detections.append((
                float(score),
                image_index,
                box_index
            ))

    detections.sort(
        key=lambda x: -x[0]
    )

    ap_values = []

    for threshold in IOU_THRESHOLDS:

        matched = [
            np.zeros(
                len(c["gt"]),
                dtype=bool
            )
            for c in cases
        ]

        tp = np.zeros(
            len(detections),
            dtype=np.float64
        )

        for index, (_, image_index, box_index) in enumerate(
            detections
        ):

            case = cases[image_index]

            if not len(case["gt"]):
                continue

            ious = case["ious"][box_index].copy()

            ious[matched[image_index]] = -1

            best = int(np.argmax(ious))

            if ious[best] >= threshold:

                tp[index] = 1

                matched[image_index][best] = True

        fp = 1 - tp

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)

        recall = tp_cum / gt_count

        precision = np.divide(
            tp_cum,
            tp_cum + fp_cum,
            out=np.zeros_like(tp_cum),
            where=(tp_cum + fp_cum) > 0
        )

        if len(precision):

            envelope = np.maximum.accumulate(
                precision[::-1]
            )[::-1]

            positions = np.searchsorted(
                recall,
                RECALL_POINTS,
                side="left"
            )

            interpolated = np.zeros(101)

            valid = positions < len(envelope)

            interpolated[valid] = envelope[
                positions[valid]
            ]

            ap = float(interpolated.mean())

        else:

            ap = 0.0

        ap_values.append(ap)

    return {
        "mAP50": ap_values[0],
        "mAP75": ap_values[5],
        "mAP50_95": float(np.mean(ap_values)),
        "ground_truth_boxes": gt_count,
        "cached_prediction_boxes": len(detections)
    }


# ==================================================
# Detection precision and recall at fixed threshold.
# ==================================================

def detection_metrics(cases, confidence, iou_threshold=0.50):

    tp = 0
    fp = 0
    fn = 0

    for case in cases:

        matched = np.zeros(
            len(case["gt"]),
            dtype=bool
        )

        indices = np.flatnonzero(
            case["scores"] >= confidence
        )

        for idx in indices:

            if not len(case["gt"]):

                fp += 1
                continue

            values = case["ious"][idx].copy()

            values[matched] = -1

            best = int(np.argmax(values))

            if values[best] >= iou_threshold:

                tp += 1
                matched[best] = True

            else:

                fp += 1

        fn += int((~matched).sum())

    precision = safe_div(tp, tp + fp)

    recall = safe_div(tp, tp + fn)

    return {
        "detection_tp": tp,
        "detection_fp": fp,
        "detection_fn": fn,
        "detection_precision": precision,
        "detection_recall": recall,
        "detection_f1": safe_div(
            2 * precision * recall,
            precision + recall
        )
    }


# ==================================================
# Radiograph-level fracture classification.
# ==================================================

def classification_metrics(y, scores, threshold):

    pred = scores >= threshold

    tp = int(((y == 1) & pred).sum())
    tn = int(((y == 0) & ~pred).sum())
    fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())

    sensitivity = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)
    precision = safe_div(tp, tp + fp)

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": safe_div(tp + tn, len(y)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1": safe_div(
            2 * precision * sensitivity,
            precision + sensitivity
        ),
        "balanced_accuracy": (
            sensitivity + specificity
        ) / 2
    }


# ==================================================
# Localization and image-level score extraction.
# ==================================================

all_ap = []
all_thresholds = []
all_cases = []

for group, config in lock["comparison_groups"].items():

    path = Path(config["path"])

    assert sha256_file(path) == config["sha256"]

    frame = pd.read_csv(
        path,
        dtype=str
    ).fillna("")

    print(
        f"\n{group}: {len(config['models'])} models"
        f" | {len(frame)} images",
        flush=True
    )

    for model_id in config["models"]:

        cases = prepare_detection_cases(
            frame,
            model_id
        )

        ap = detection_ap(cases)

        case_records = []

        for case in cases:

            score = (
                float(case["scores"][0])
                if len(case["scores"])
                else 0.0
            )

            top1_iou = (
                float(case["ious"][0].max())
                if case["ious"].size
                else 0.0
            )

            oracle_iou = (
                float(case["ious"].max())
                if case["ious"].size
                else 0.0
            )

            case_records.append({
                "group": group,
                "model_id": model_id,
                "sha256": case["sha256"],
                "case_id": case["case_id"],
                "patients": case["patients"],
                "source": case["source"],
                "label": case["label"],
                "max_confidence": score,
                "top1_iou": top1_iou,
                "oracle_iou": oracle_iou,
                "gt_boxes": len(case["gt"]),
                "predicted_boxes": len(case["boxes"]),
                "inference_ms": case["inference_ms"]
            })

        details = pd.DataFrame(case_records)

        all_cases.extend(case_records)

        y = details.label.to_numpy()

        scores = details.max_confidence.to_numpy()

        positive = details[
            details.label == 1
        ]

        assert len(positive) > 0

        loc = {
            "mean_top1_iou": float(
                positive.top1_iou.mean()
            ),

            "median_top1_iou": float(
                positive.top1_iou.median()
            ),

            "mean_oracle_iou": float(
                positive.oracle_iou.mean()
            ),

            "top1_iou50_rate": float(
                positive.top1_iou.ge(0.50).mean()
            ),

            "oracle_iou50_rate": float(
                positive.oracle_iou.ge(0.50).mean()
            ),

            "roc_auc": float(
                roc_auc_score(y, scores)
            ),

            "pr_auc_ap": float(
                average_precision_score(y, scores)
            )
        }

        base = {
            "group": group,
            "model_id": model_id,
            "architecture": registry_map[model_id][
                "architecture_family"
            ],
            "images": len(details),
            "positive": int(y.sum()),
            "negative": int((y == 0).sum())
        }

        all_ap.append({
            **base,
            **ap,
            **loc
        })

        for threshold in THRESHOLDS:

            all_thresholds.append({
                **base,

                "confidence_threshold": threshold,

                **classification_metrics(
                    y,
                    scores,
                    threshold
                ),

                **detection_metrics(
                    cases,
                    threshold
                )
            })

    print("Group evaluation: COMPLETE")


# ==================================================
# Save complete results.
# ==================================================

ap_df = pd.DataFrame(all_ap)
threshold_df = pd.DataFrame(all_thresholds)
case_df = pd.DataFrame(all_cases)

assert len(ap_df) == 141
assert len(threshold_df) == 282
assert len(case_df) == 55460

ap_df.to_csv(
    OUT / "all_individual_detection_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

threshold_df.to_csv(
    OUT / "all_fixed_threshold_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

case_df.to_csv(
    OUT / "all_individual_case_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Compact terminal summaries.
# ==================================================

columns = [
    "model_id",
    "mAP50",
    "mAP75",
    "mAP50_95",
    "mean_top1_iou",
    "mean_oracle_iou",
    "roc_auc"
]

for group in ["ALL_47", "MODERN_24"]:

    print("\n" + "=" * 90)
    print(group, "- TOP 10 BY mAP50-95")
    print("=" * 90)

    top = ap_df[
        ap_df.group == group
    ].sort_values(
        "mAP50_95",
        ascending=False
    ).head(10)

    print(
        top[columns]
        .round(4)
        .to_string(index=False)
    )

print("\nBEST MODEL IN EACH VALID GROUP")

best = ap_df.loc[
    ap_df.groupby("group")[
        "mAP50_95"
    ].idxmax()
]

print(
    best[[
        "group",
        "model_id",
        "mAP50",
        "mAP50_95",
        "mean_top1_iou"
    ]].round(4).to_string(index=False)
)

print("\nMODERN_24 - TOP 5 CLASSIFICATION F1 AT EACH THRESHOLD")

for threshold in THRESHOLDS:

    top = threshold_df[
        (threshold_df.group == "MODERN_24")
        & (
            threshold_df.confidence_threshold
            == threshold
        )
    ].sort_values(
        "f1",
        ascending=False
    ).head(5)

    print(f"\nConfidence: {threshold:.2f}")

    print(
        top[[
            "model_id",
            "accuracy",
            "sensitivity",
            "specificity",
            "f1",
            "detection_f1"
        ]].round(4).to_string(index=False)
    )

report = {
    "status": "INDIVIDUAL_EVALUATION_COMPLETE",
    "models": 47,
    "validation_groups": 7,
    "unique_cached_predictions": total_predictions,
    "model_group_evaluations": len(ap_df),
    "fixed_threshold_evaluations": len(threshold_df),
    "case_level_evaluations": len(case_df),
    "ap_interpolation_points": 101,
    "iou_thresholds": IOU_THRESHOLDS.tolist(),
    "fixed_confidence_thresholds": THRESHOLDS,
    "threshold_optimization_performed": False,
    "test_images_used": False,
    "new_gpu_inference_performed": False,
    "new_training_performed": False,
    "model_weights_modified": False
}

(OUT / "individual_evaluation_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

