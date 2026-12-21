import json
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/detector_mix_v1"
OUT = ROOT / "main_detector_diagnostics"
OUT.mkdir(parents=True, exist_ok=True)

cases = pd.read_csv(
    ROOT / "individual_evaluation/all_individual_case_metrics.csv"
).fillna("")

metrics = pd.read_csv(
    ROOT / "individual_evaluation/all_individual_detection_metrics.csv"
)

thresholds = pd.read_csv(
    ROOT / "individual_threshold_optimization/all_oof_threshold_metrics.csv"
)

main = cases[cases.group == "MAIN_8"].copy()

valid = pd.read_csv(
    ROOT / "validation_final/MAIN_8_validation.csv",
    dtype=str
).fillna("")

assert len(main) == 8 * 1293
assert len(valid) == 1293

main = main.merge(
    valid[["sha256", "own_group_valid"]],
    on="sha256",
    validate="many_to_one"
)

main["own_group_valid"] = (
    main.own_group_valid.str.lower().eq("true")
)

main["validation_origin"] = np.where(
    main.own_group_valid,
    "OWN_VALID",
    "EXTERNAL_VALID"
)

print("=" * 90)
print("MAIN DETECTORS - TARGETED DIAGNOSTICS")
print("=" * 90)

print("\nVALIDATION COMPOSITION")

print(
    valid.groupby(
        ["source", "class_id"]
    ).size().rename("images").to_string()
)

print("\nMAIN GROUP METRICS")

print(
    metrics[metrics.group == "MAIN_8"][[
        "model_id",
        "mAP50",
        "mAP50_95",
        "mean_top1_iou",
        "mean_oracle_iou",
        "roc_auc"
    ]].sort_values(
        "mAP50_95",
        ascending=False
    ).round(4).to_string(index=False)
)

records = []

for (model, origin, source), frame in main.groupby([
    "model_id",
    "validation_origin",
    "source"
]):

    positive = frame[frame.label == 1]
    negative = frame[frame.label == 0]

    records.append({
        "model_id": model,
        "validation_origin": origin,
        "source": source,

        "images": len(frame),
        "positive": len(positive),
        "negative": len(negative),

        "mean_top1_iou": (
            positive.top1_iou.mean()
            if len(positive) else None
        ),

        "mean_oracle_iou": (
            positive.oracle_iou.mean()
            if len(positive) else None
        ),

        "oracle_recall50": (
            positive.oracle_iou.ge(0.50).mean()
            if len(positive) else None
        ),

        "positive_mean_confidence": (
            positive.max_confidence.mean()
            if len(positive) else None
        ),

        "negative_mean_confidence": (
            negative.max_confidence.mean()
            if len(negative) else None
        ),

        "mean_boxes_per_image":
            frame.predicted_boxes.mean(),

        "negative_mean_boxes": (
            negative.predicted_boxes.mean()
            if len(negative) else None
        ),

        "no_prediction_images":
            int(frame.predicted_boxes.eq(0).sum())
    })

source_details = pd.DataFrame(records)

source_details.to_csv(
    OUT / "main_metrics_by_source.csv",
    index=False,
    encoding="utf-8-sig"
)

origin_records = []

for (model, origin), frame in main.groupby([
    "model_id", "validation_origin"
]):

    positive = frame[frame.label == 1]
    negative = frame[frame.label == 0]

    origin_records.append({
        "model_id": model,
        "validation_origin": origin,
        "images": len(frame),
        "positive": len(positive),
        "negative": len(negative),

        "mean_top1_iou":
            positive.top1_iou.mean(),

        "mean_oracle_iou":
            positive.oracle_iou.mean(),

        "oracle_recall50":
            positive.oracle_iou.ge(0.50).mean(),

        "positive_confidence":
            positive.max_confidence.mean(),

        "negative_confidence":
            negative.max_confidence.mean(),

        "negative_boxes":
            negative.predicted_boxes.mean()
    })

origin = pd.DataFrame(origin_records)

origin.to_csv(
    OUT / "main_own_vs_external_valid.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nOWN VALID VS EXTERNAL VALID")

print(
    origin[[
        "model_id",
        "validation_origin",
        "images",
        "mean_top1_iou",
        "mean_oracle_iou",
        "positive_confidence",
        "negative_confidence",
        "negative_boxes"
    ]].round(4).to_string(index=False)
)

print("\nOPTIMIZED MAIN DETECTOR THRESHOLDS")

print(
    thresholds[
        (thresholds.group == "MAIN_8")
        & (thresholds.objective == "MAX_F1")
    ][[
        "model_id",
        "full_valid_refit_threshold",
        "sensitivity",
        "specificity",
        "f1",
        "detection_f1"
    ]].round(4).to_string(index=False)
)

report = {
    "status": "MAIN_DIAGNOSTICS_COMPLETE",
    "models": 8,
    "images": len(valid),
    "case_records": len(main),
    "own_valid_images": int(
        valid.own_group_valid.str.lower().eq("true").sum()
    ),
    "external_valid_images": int(
        valid.own_group_valid.str.lower().eq("false").sum()
    ),
    "source_metric_records": len(source_details),
    "new_gpu_inference": False,
    "new_training": False,
    "test_images_used": False
}

(OUT / "diagnostic_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))

