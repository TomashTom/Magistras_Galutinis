import json
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/detector_mix_v1"
OUT = ROOT / "geometry_error_analysis"

OUT.mkdir(parents=True, exist_ok=True)

GROUP = "MODERN_24"

EPS = 1e-8

print("=" * 90)
print("DETECTOR MIX - GEOMETRIC ERROR ANALYSIS")
print("=" * 90)

valid = pd.read_csv(
    ROOT / "validation_final/MODERN_24_validation.csv",
    dtype=str
).fillna("")

data = pd.read_csv(
    ROOT / "confidence_calibration/box_calibration_dataset.csv",
    dtype={"sha256": str}
)

config = json.loads(
    (ROOT / "robust_geometry_fusion/best_configuration.json")
    .read_text(encoding="utf-8-sig")
)

assert len(valid) == 168
assert len(data) == 61702

positive = valid[
    valid.class_id.astype(int) == 1
].copy()

assert len(positive) == 57

models = sorted(data.model_id.unique())

gt_map = {}

for row in positive.itertuples(index=False):

    gt = np.asarray(
        json.loads(row.evaluation_boxes_json),
        dtype=float
    ).reshape(-1, 4)

    assert len(gt) > 0

    xyxy = np.empty_like(gt)

    xyxy[:, :2] = (
        gt[:, :2] - gt[:, 2:] / 2
    )

    xyxy[:, 2:] = (
        gt[:, :2] + gt[:, 2:] / 2
    )

    gt_map[row.sha256] = xyxy


def iou_matrix(a, b):

    a = np.asarray(a).reshape(-1, 4)
    b = np.asarray(b).reshape(-1, 4)

    left = np.maximum(
        a[:, None, :2],
        b[None, :, :2]
    )

    right = np.minimum(
        a[:, None, 2:],
        b[None, :, 2:]
    )

    wh = np.maximum(right - left, 0)

    inter = wh[..., 0] * wh[..., 1]

    area_a = np.prod(
        a[:, 2:] - a[:, :2],
        axis=1
    )

    area_b = np.prod(
        b[:, 2:] - b[:, :2],
        axis=1
    )

    union = (
        area_a[:, None]
        + area_b[None, :]
        - inter
    )

    return np.divide(
        inter,
        union,
        out=np.zeros_like(inter),
        where=union > 0
    )


def iou(a, b):

    return float(
        iou_matrix(
            np.asarray(a).reshape(1, 4),
            np.asarray(b).reshape(1, 4)
        )[0, 0]
    )


def center_size(box):

    center = (
        box[:2] + box[2:]
    ) / 2

    size = np.maximum(
        box[2:] - box[:2],
        EPS
    )

    return center, size


def make_box(center, size):

    return np.concatenate([
        center - size / 2,
        center + size / 2
    ])


def analyze_box(
    model,
    digest,
    box,
    score,
    selection
):

    gt = gt_map[digest]

    overlaps = iou_matrix(
        box.reshape(1, 4),
        gt
    )[0]

    best = int(np.argmax(overlaps))

    target = gt[best]

    pc, ps = center_size(box)
    gc, gs = center_size(target)

    original_iou = float(overlaps[best])

    center_corrected = np.clip(
        make_box(gc, ps), 0, 1
    )

    size_corrected = np.clip(
        make_box(pc, gs), 0, 1
    )

    width_corrected = np.clip(
        make_box(
            pc,
            np.array([gs[0], ps[1]])
        ),
        0,
        1
    )

    height_corrected = np.clip(
        make_box(
            pc,
            np.array([ps[0], gs[1]])
        ),
        0,
        1
    )

    return {
        "model_id": model,
        "sha256": digest,
        "selection": selection,
        "confidence": float(score),

        "missing_prediction": False,

        "iou": original_iou,

        "width_ratio": float(
            ps[0] / gs[0]
        ),

        "height_ratio": float(
            ps[1] / gs[1]
        ),

        "area_ratio": float(
            np.prod(ps) / np.prod(gs)
        ),

        "log_width_ratio": float(
            np.log(ps[0] / gs[0])
        ),

        "log_height_ratio": float(
            np.log(ps[1] / gs[1])
        ),

        "center_x_error": float(
            (pc[0] - gc[0]) / gs[0]
        ),

        "center_y_error": float(
            (pc[1] - gc[1]) / gs[1]
        ),

        "center_distance": float(
            np.linalg.norm(
                (pc - gc) / gs
            )
        ),

        "oracle_center_corrected_iou":
            iou(center_corrected, target),

        "oracle_size_corrected_iou":
            iou(size_corrected, target),

        "oracle_width_corrected_iou":
            iou(width_corrected, target),

        "oracle_height_corrected_iou":
            iou(height_corrected, target),

        "oracle_full_corrected_iou": 1.0,

        "pred_x1": float(box[0]),
        "pred_y1": float(box[1]),
        "pred_x2": float(box[2]),
        "pred_y2": float(box[3]),

        "gt_x1": float(target[0]),
        "gt_y1": float(target[1]),
        "gt_x2": float(target[2]),
        "gt_y2": float(target[3])
    }


records = []


def missing_record(model, digest, selection):

    records.append({
        "model_id": model,
        "sha256": digest,
        "selection": selection,
        "confidence": 0.0,
        "missing_prediction": True,
        "iou": 0.0,
        "oracle_center_corrected_iou": 0.0,
        "oracle_size_corrected_iou": 0.0,
        "oracle_width_corrected_iou": 0.0,
        "oracle_height_corrected_iou": 0.0,
        "oracle_full_corrected_iou": 0.0
    })


# ==================================================
# Individual detector analysis
# ==================================================

for model in models:

    subset = data[
        (data.model_id == model)
        & data.sha256.isin(gt_map)
    ]

    grouped = {
        d: g.sort_values("rank")
        for d, g in subset.groupby("sha256")
    }

    for digest in gt_map:

        g = grouped.get(digest)

        if g is None or g.empty:

            missing_record(model, digest, "TOP1")
            missing_record(model, digest, "ORACLE")

            continue

        boxes = g[[
            "x1", "y1", "x2", "y2"
        ]].to_numpy(dtype=float)

        scores = g.raw_confidence.to_numpy()

        overlap = iou_matrix(
            boxes,
            gt_map[digest]
        ).max(axis=1)

        indices = {
            "TOP1": 0,
            "ORACLE": int(np.argmax(overlap))
        }

        for selection, idx in indices.items():

            records.append(
                analyze_box(
                    model,
                    digest,
                    boxes[idx],
                    scores[idx],
                    selection
                )
            )


# ==================================================
# Best current Detector MIX
# ==================================================

mix_id = "DETECTOR_MIX_D"

mix_path = (
    ROOT / "robust_geometry_fusion"
    / "best_oof_predictions.jsonl"
)

seen = set()

with mix_path.open(encoding="utf-8") as f:

    for line in f:

        row = json.loads(line)

        digest = row["sha256"]

        if digest not in gt_map:
            continue

        assert digest not in seen

        seen.add(digest)

        boxes = np.asarray(
            row["boxes"],
            dtype=float
        ).reshape(-1, 4)

        scores = np.asarray(
            row["scores"],
            dtype=float
        )

        if not len(boxes):

            missing_record(
                mix_id, digest, "TOP1"
            )

            missing_record(
                mix_id, digest, "ORACLE"
            )

            continue

        order = np.argsort(
            -scores, kind="stable"
        )

        boxes = boxes[order]
        scores = scores[order]

        overlap = iou_matrix(
            boxes,
            gt_map[digest]
        ).max(axis=1)

        indices = {
            "TOP1": 0,
            "ORACLE": int(np.argmax(overlap))
        }

        for selection, idx in indices.items():

            records.append(
                analyze_box(
                    mix_id,
                    digest,
                    boxes[idx],
                    scores[idx],
                    selection
                )
            )

assert seen == set(gt_map)

errors = pd.DataFrame(records)

assert len(errors) == 25 * 57 * 2

errors.to_csv(
    OUT / "all_geometry_errors.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Aggregate geometry metrics
# ==================================================

summary_records = []

for (model, selection), g in errors.groupby([
    "model_id", "selection"
]):

    available = g[
        ~g.missing_prediction
    ]

    matched = available[
        available.iou >= 0.50
    ]

    summary_records.append({
        "model_id": model,
        "selection": selection,

        "positive_images": len(g),

        "missing_predictions": int(
            g.missing_prediction.sum()
        ),

        "matched_iou50": len(matched),

        "mean_iou":
            float(g.iou.mean()),

        "median_width_ratio":
            float(matched.width_ratio.median()),

        "median_height_ratio":
            float(matched.height_ratio.median()),

        "median_area_ratio":
            float(matched.area_ratio.median()),

        "median_center_x_error":
            float(matched.center_x_error.median()),

        "median_center_y_error":
            float(matched.center_y_error.median()),

        "mean_center_distance":
            float(matched.center_distance.mean()),

        "oracle_center_corrected_iou":
            float(
                g.oracle_center_corrected_iou.mean()
            ),

        "oracle_size_corrected_iou":
            float(
                g.oracle_size_corrected_iou.mean()
            ),

        "oracle_width_corrected_iou":
            float(
                g.oracle_width_corrected_iou.mean()
            ),

        "oracle_height_corrected_iou":
            float(
                g.oracle_height_corrected_iou.mean()
            ),

        "oracle_full_corrected_iou":
            float(
                g.oracle_full_corrected_iou.mean()
            )
    })

summary = pd.DataFrame(summary_records)

summary["center_correction_gain"] = (
    summary.oracle_center_corrected_iou
    - summary.mean_iou
)

summary["size_correction_gain"] = (
    summary.oracle_size_corrected_iou
    - summary.mean_iou
)

summary.to_csv(
    OUT / "geometry_error_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

mix_top = summary[
    (summary.model_id == mix_id)
    & (summary.selection == "TOP1")
].iloc[0]

assert abs(
    mix_top.mean_iou
    - config["mean_top1_iou"]
) < 1e-6

selected_models = (
    config["models"].split(";")
    + [mix_id]
)

selected = summary[
    summary.model_id.isin(selected_models)
]

print("\nGEOMETRY BIAS - TOP1")

print(
    selected[
        selected.selection == "TOP1"
    ][[
        "model_id",
        "matched_iou50",
        "median_width_ratio",
        "median_height_ratio",
        "median_area_ratio",
        "median_center_x_error",
        "median_center_y_error"
    ]].round(4).to_string(index=False)
)

print("\nORACLE CORRECTION POTENTIAL - TOP1")

print(
    selected[
        selected.selection == "TOP1"
    ][[
        "model_id",
        "mean_iou",
        "oracle_center_corrected_iou",
        "oracle_size_corrected_iou",
        "center_correction_gain",
        "size_correction_gain"
    ]].round(4).to_string(index=False)
)

print("\nDETECTOR MIX D - DETAILED GEOMETRY")

print(
    summary[
        summary.model_id == mix_id
    ][[
        "selection",
        "mean_iou",
        "median_width_ratio",
        "median_height_ratio",
        "oracle_center_corrected_iou",
        "oracle_size_corrected_iou",
        "oracle_width_corrected_iou",
        "oracle_height_corrected_iou"
    ]].round(4).to_string(index=False)
)


# ==================================================
# Geometry bias by source and fracture box size
# ==================================================

metadata = positive[[
    "sha256", "source", "patients"
]]

source_errors = errors.merge(
    metadata,
    on="sha256",
    validate="many_to_one"
)

source_errors = source_errors[
    (source_errors.model_id == mix_id)
    & (source_errors.selection == "TOP1")
    & (~source_errors.missing_prediction)
].copy()

source_errors["gt_area"] = (
    (source_errors.gt_x2 - source_errors.gt_x1)
    * (source_errors.gt_y2 - source_errors.gt_y1)
)

source_errors["gt_size_group"] = pd.cut(
    source_errors.gt_area,
    bins=[0, 0.02, 0.05, 0.10, 1.00001],
    labels=[
        "VERY_SMALL",
        "SMALL",
        "MEDIUM",
        "LARGE"
    ],
    include_lowest=True
)

by_size = source_errors.groupby(
    "gt_size_group",
    observed=True
).agg(
    images=("sha256", "size"),
    mean_iou=("iou", "mean"),
    median_width_ratio=("width_ratio", "median"),
    median_height_ratio=("height_ratio", "median"),
    mean_center_corrected_iou=(
        "oracle_center_corrected_iou", "mean"
    ),
    mean_size_corrected_iou=(
        "oracle_size_corrected_iou", "mean"
    )
).reset_index()

by_size.to_csv(
    OUT / "mix_geometry_by_box_size.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nDETECTOR MIX D - BY GT BOX SIZE")

print(
    by_size.round(4).to_string(index=False)
)

report = {
    "status": "GEOMETRY_ERROR_ANALYSIS_COMPLETE",

    "individual_models": 24,

    "fusion_models": 1,

    "positive_images": 57,

    "geometry_records": len(errors),

    "top1_control_reproduction": True,

    "mix_top1_iou":
        float(mix_top.mean_iou),

    "mix_oracle_center_corrected_iou":
        float(mix_top.oracle_center_corrected_iou),

    "mix_oracle_size_corrected_iou":
        float(mix_top.oracle_size_corrected_iou),

    "mix_center_correction_gain":
        float(mix_top.center_correction_gain),

    "mix_size_correction_gain":
        float(mix_top.size_correction_gain),

    "oracle_correction_uses_ground_truth": True,

    "deployable_geometry_correction_trained": False,

    "test_images_used": False,

    "new_gpu_inference": False,

    "new_neural_network_training": False
}

(OUT / "geometry_error_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

