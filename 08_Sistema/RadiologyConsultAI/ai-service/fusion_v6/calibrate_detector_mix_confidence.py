import json
import hashlib
import time

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
    average_precision_score,
    mean_absolute_error,
    mean_squared_error
)

EXP = Path(__file__).resolve().parent

ROOT = EXP / "results/detector_mix_v1"
VAL = ROOT / "validation_final"
CACHE = ROOT / "inference/model_predictions"
OPT = ROOT / "individual_threshold_optimization"

OUT = ROOT / "confidence_calibration"

OUT.mkdir(parents=True, exist_ok=True)

GROUP = "MODERN_24"

METHODS = [
    "RAW",
    "PLATT",
    "ISOTONIC",
    "BETA"
]

TARGETS = [
    "iou50",
    "iou75"
]

FLOORS = [
    0.001,
    0.01,
    0.05
]

EPS = 1e-6

started = time.perf_counter()

print("=" * 90)
print("DETECTOR MIX - CONFIDENCE CALIBRATION")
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

assert lock["status"] == "FROZEN"

frozen_hash = sha256_file(lock_path)

config = lock["comparison_groups"][GROUP]

valid_path = Path(config["path"])

assert sha256_file(valid_path) == config["sha256"]

valid = pd.read_csv(
    valid_path,
    dtype=str
).fillna("")

assert len(valid) == 168

models = sorted(config["models"])

assert len(models) == 24

registry = pd.read_csv(
    ROOT / "registry/detector_model_registry.csv",
    dtype=str
).fillna("")

registry_map = registry.set_index(
    "model_id"
).to_dict("index")

folds = pd.read_csv(
    OPT / "validation_fold_assignments.csv",
    dtype={"sha256": str}
)

folds = folds[
    folds.group == GROUP
].copy()

assert len(folds) == len(valid)
assert folds.sha256.is_unique

valid = valid.merge(
    folds[[
        "sha256",
        "patient_group",
        "fold",
        "label"
    ]],
    on="sha256",
    validate="one_to_one"
)

assert np.array_equal(
    valid.class_id.astype(int),
    valid.label.astype(int)
)

assert (
    valid.groupby("patient_group")
    .fold.nunique().max() == 1
)

valid_map = valid.set_index(
    "sha256"
).to_dict("index")

print("Models:", len(models))
print("Images:", len(valid))
print("Positive:", valid.label.sum())
print("CV folds:", valid.fold.nunique())
print("Frozen validation integrity: PASS")


# ==================================================
# Ground truth
# ==================================================

def ground_truth(row):

    b = np.asarray(
        json.loads(
            row["evaluation_boxes_json"]
        ),
        dtype=float
    ).reshape(-1, 4)

    result = np.empty_like(b)

    if len(b):

        result[:, :2] = (
            b[:, :2] - b[:, 2:] / 2
        )

        result[:, 2:] = (
            b[:, :2] + b[:, 2:] / 2
        )

    return result


gt_map = {
    digest: ground_truth(row)
    for digest, row in valid_map.items()
}


def iou_matrix(a, b):

    a = np.asarray(a).reshape(-1, 4)
    b = np.asarray(b).reshape(-1, 4)

    if not len(a) or not len(b):

        return np.zeros(
            (len(a), len(b))
        )

    left = np.maximum(
        a[:, None, :2],
        b[None, :, :2]
    )

    right = np.minimum(
        a[:, None, 2:],
        b[None, :, 2:]
    )

    wh = np.maximum(right - left, 0)

    intersection = wh[..., 0] * wh[..., 1]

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
        - intersection
    )

    return np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection),
        where=union > 0
    )


# ==================================================
# Build box-level calibration dataset.
# ==================================================

records = []

image_counts = []

for model_id in models:

    seen = set()

    with (CACHE / f"{model_id}.jsonl").open(
        encoding="utf-8"
    ) as f:

        for line in f:

            row = json.loads(line)

            digest = row["sha256"]

            if digest not in valid_map:
                continue

            assert digest not in seen

            seen.add(digest)

            assert row["model_id"] == model_id

            assert (
                row["config"]["frozen_validation_sha256"]
                == frozen_hash
            )

            assert (
                row["config"]["checkpoint_sha256"]
                == registry_map[model_id]["checkpoint_sha256"]
            )

            boxes = np.asarray(
                row["boxes"],
                dtype=float
            ).reshape(-1, 4)

            scores = np.asarray(
                row["scores"],
                dtype=float
            )

            assert len(boxes) == len(scores)

            assert np.isfinite(boxes).all()
            assert np.isfinite(scores).all()

            assert (
                (scores >= 0)
                & (scores <= 1)
            ).all()

            scale = np.array([
                row["width"],
                row["height"],
                row["width"],
                row["height"]
            ])

            boxes = boxes / scale

            order = np.argsort(
                -scores, kind="stable"
            )

            boxes = boxes[order]
            scores = scores[order]

            gt = gt_map[digest]

            overlaps = iou_matrix(
                boxes,
                gt
            )

            max_ious = (
                overlaps.max(axis=1)
                if len(gt) and len(boxes)
                else np.zeros(len(boxes))
            )

            image_counts.append({
                "model_id": model_id,
                "sha256": digest,
                "boxes": len(boxes),
                "fold": int(
                    valid_map[digest]["fold"]
                )
            })

            for rank, (box, score, iou) in enumerate(
                zip(boxes, scores, max_ious), 1
            ):

                records.append({
                    "model_id": model_id,

                    "architecture": registry_map[
                        model_id
                    ]["architecture_family"],

                    "sha256": digest,

                    "patient_group":
                        valid_map[digest]["patient_group"],

                    "fold": int(
                        valid_map[digest]["fold"]
                    ),

                    "image_label": int(
                        valid_map[digest]["label"]
                    ),

                    "rank": rank,

                    "raw_confidence": float(score),

                    "x1": float(box[0]),
                    "y1": float(box[1]),
                    "x2": float(box[2]),
                    "y2": float(box[3]),

                    "actual_iou": float(iou),

                    "iou50": int(iou >= 0.50),
                    "iou75": int(iou >= 0.75)
                })

    assert seen == set(valid.sha256)

data = pd.DataFrame(records)

assert len(image_counts) == 24 * 168

assert not data.duplicated([
    "model_id",
    "sha256",
    "rank"
]).any()

data.to_csv(
    OUT / "box_calibration_dataset.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(image_counts).to_csv(
    OUT / "image_prediction_counts.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nBOX CALIBRATION DATASET")

print(
    data.groupby("architecture").agg(
        boxes=("rank", "size"),
        positive_iou50=("iou50", "sum"),
        positive_iou75=("iou75", "sum")
    ).to_string()
)


# ==================================================
# Calibration helpers.
# ==================================================

def clip_scores(scores):

    return np.clip(
        np.asarray(scores, dtype=float),
        EPS,
        1 - EPS
    )


def logit(scores):

    s = clip_scores(scores)

    return np.log(
        s / (1 - s)
    )


def beta_features(scores):

    s = clip_scores(scores)

    return np.column_stack([
        np.log(s),
        -np.log(1 - s)
    ])


def fit_calibrator(
    scores,
    target,
    method,
    weights
):

    scores = clip_scores(scores)

    target = np.asarray(target)

    if method == "RAW":

        return {
            "method": "RAW"
        }

    if len(np.unique(target)) < 2:

        return {
            "method": "CONSTANT",

            "value": float(
                np.average(
                    target,
                    weights=weights
                )
            )
        }

    if method == "PLATT":

        model = LogisticRegression(
            C=1.0,
            max_iter=1000
        )

        model.fit(
            logit(scores).reshape(-1, 1),
            target,
            sample_weight=weights
        )

    elif method == "BETA":

        model = LogisticRegression(
            C=1.0,
            max_iter=1000
        )

        model.fit(
            beta_features(scores),
            target,
            sample_weight=weights
        )

    else:

        model = IsotonicRegression(
            y_min=0.0,
            y_max=1.0,
            out_of_bounds="clip"
        )

        model.fit(
            scores,
            target,
            sample_weight=weights
        )

    return {
        "method": method,
        "model": model
    }


def predict_calibrator(calibrator, scores):

    s = clip_scores(scores)

    method = calibrator["method"]

    if method == "RAW":

        result = s

    elif method == "CONSTANT":

        result = np.full(
            len(s),
            calibrator["value"]
        )

    elif method == "PLATT":

        result = calibrator[
            "model"
        ].predict_proba(
            logit(s).reshape(-1, 1)
        )[:, 1]

    elif method == "BETA":

        result = calibrator[
            "model"
        ].predict_proba(
            beta_features(s)
        )[:, 1]

    else:

        result = calibrator[
            "model"
        ].predict(s)

    return clip_scores(result)


def serialize_calibrator(calibrator):

    method = calibrator["method"]

    if method == "RAW":

        return {
            "method": "RAW"
        }

    if method == "CONSTANT":

        return calibrator

    model = calibrator["model"]

    if method in {"PLATT", "BETA"}:

        return {
            "method": method,
            "coef": model.coef_[0].tolist(),
            "intercept": float(
                model.intercept_[0]
            )
        }

    return {
        "method": method,

        "x_thresholds":
            model.X_thresholds_.tolist(),

        "y_thresholds":
            model.y_thresholds_.tolist()
    }


def image_balanced_weights(frame):

    counts = frame.groupby(
        "sha256"
    ).sha256.transform("size")

    weights = 1.0 / counts.to_numpy()

    return weights / weights.mean()


def expected_calibration_error(y, p, weights):

    bins = np.minimum(
        (p * 10).astype(int),
        9
    )

    total = weights.sum()

    ece = 0.0

    for b in range(10):

        mask = bins == b

        if not mask.any():
            continue

        w = weights[mask]

        actual = np.average(
            y[mask], weights=w
        )

        confidence = np.average(
            p[mask], weights=w
        )

        ece += (
            w.sum() / total
            * abs(actual - confidence)
        )

    return float(ece)


def binary_metrics(y, p, weights):

    return {
        "brier": float(
            brier_score_loss(
                y, p,
                sample_weight=weights
            )
        ),

        "log_loss": float(
            log_loss(
                y, p,
                labels=[0, 1],
                sample_weight=weights
            )
        ),

        "ece": expected_calibration_error(
            y, p, weights
        ),

        "roc_auc": (
            float(
                roc_auc_score(
                    y, p,
                    sample_weight=weights
                )
            )
            if len(np.unique(y)) == 2
            else None
        ),

        "average_precision": (
            float(
                average_precision_score(
                    y, p,
                    sample_weight=weights
                )
            )
            if y.sum() > 0
            else None
        )
    }


# ==================================================
# Patient-grouped OOF calibration.
# ==================================================

metric_records = []
oof_frames = []
full_calibrators = {}

reliability_records = []

for model_id in models:

    model_data = data[
        data.model_id == model_id
    ].copy().reset_index(drop=True)

    scores = model_data.raw_confidence.to_numpy()

    fold_ids = model_data.fold.to_numpy()

    weights = image_balanced_weights(
        model_data
    )

    result = model_data.copy()

    full_calibrators[model_id] = {}

    for target in TARGETS:

        y = model_data[target].to_numpy()

        for method in METHODS:

            p = np.full(
                len(model_data),
                np.nan
            )

            for fold in sorted(
                np.unique(fold_ids)
            ):

                train_mask = fold_ids != fold
                test_mask = fold_ids == fold

                train_frame = model_data[
                    train_mask
                ]

                train_weights = (
                    image_balanced_weights(
                        train_frame
                    )
                )

                calibrator = fit_calibrator(
                    scores[train_mask],
                    y[train_mask],
                    method,
                    train_weights
                )

                p[test_mask] = (
                    predict_calibrator(
                        calibrator,
                        scores[test_mask]
                    )
                )

            assert np.isfinite(p).all()

            result[
                f"{target}_{method.lower()}_oof"
            ] = p

            for floor in FLOORS:

                keep = scores >= floor

                assert keep.any()

                subset_weights = (
                    image_balanced_weights(
                        model_data[keep]
                    )
                )

                metric_records.append({
                    "model_id": model_id,

                    "architecture": model_data[
                        "architecture"
                    ].iloc[0],

                    "target": target,
                    "method": method,
                    "confidence_floor": floor,

                    "boxes": int(keep.sum()),

                    "positive_boxes": int(
                        y[keep].sum()
                    ),

                    **binary_metrics(
                        y[keep],
                        p[keep],
                        subset_weights
                    )
                })

            fitted = fit_calibrator(
                scores,
                y,
                method,
                weights
            )

            full_calibrators[
                model_id
            ][f"{target}_{method.lower()}"] = (
                serialize_calibrator(fitted)
            )

    # ==============================================
    # Expected IoU calibration.
    # ==============================================

    actual_iou = model_data.actual_iou.to_numpy()

    expected_iou = np.full(
        len(model_data),
        np.nan
    )

    for fold in sorted(
        np.unique(fold_ids)
    ):

        tr = fold_ids != fold
        va = fold_ids == fold

        ir = IsotonicRegression(
            y_min=0,
            y_max=1,
            out_of_bounds="clip"
        )

        ir.fit(
            scores[tr],
            actual_iou[tr],

            sample_weight=(
                image_balanced_weights(
                    model_data[tr]
                )
            )
        )

        expected_iou[va] = ir.predict(
            scores[va]
        )

    assert np.isfinite(expected_iou).all()

    result["expected_iou_oof"] = (
        expected_iou
    )

    full_ir = IsotonicRegression(
        y_min=0,
        y_max=1,
        out_of_bounds="clip"
    )

    full_ir.fit(
        scores,
        actual_iou,
        sample_weight=weights
    )

    full_calibrators[
        model_id
    ]["expected_iou"] = (
        serialize_calibrator({
            "method": "ISOTONIC",
            "model": full_ir
        })
    )

    reliability_records.append({
        "model_id": model_id,

        "architecture": model_data[
            "architecture"
        ].iloc[0],

        "raw_iou_mae": float(
            mean_absolute_error(
                actual_iou,
                scores,
                sample_weight=weights
            )
        ),

        "calibrated_iou_mae": float(
            mean_absolute_error(
                actual_iou,
                expected_iou,
                sample_weight=weights
            )
        ),

        "raw_iou_rmse": float(
            np.sqrt(
                mean_squared_error(
                    actual_iou,
                    scores,
                    sample_weight=weights
                )
            )
        ),

        "calibrated_iou_rmse": float(
            np.sqrt(
                mean_squared_error(
                    actual_iou,
                    expected_iou,
                    sample_weight=weights
                )
            )
        )
    })

    oof_frames.append(result)

    print(
        f"{model_id}: "
        f"{len(model_data)} boxes | COMPLETE",
        flush=True
    )


# ==================================================
# Save OOF predictions and calibration metrics.
# ==================================================

metrics = pd.DataFrame(metric_records)

oof = pd.concat(
    oof_frames,
    ignore_index=True
)

reliability = pd.DataFrame(
    reliability_records
)

metrics.to_csv(
    OUT / "all_calibration_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

oof.to_csv(
    OUT / "oof_calibrated_boxes.csv",
    index=False,
    encoding="utf-8-sig"
)

reliability.to_csv(
    OUT / "expected_iou_calibration_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

(OUT / "full_valid_calibrators.json").write_text(
    json.dumps(
        full_calibrators,
        indent=2
    ),
    encoding="utf-8"
)


# ==================================================
# Compare calibration methods.
# ==================================================

primary = metrics[
    metrics.confidence_floor == 0.01
].copy()

summary = primary.groupby([
    "target",
    "method"
]).agg(
    mean_brier=("brier", "mean"),
    mean_log_loss=("log_loss", "mean"),
    mean_ece=("ece", "mean"),
    mean_roc_auc=("roc_auc", "mean"),
    mean_ap=("average_precision", "mean")
).reset_index()

summary.to_csv(
    OUT / "calibration_method_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nCALIBRATION METHODS - OOF SUMMARY")

print(
    summary.sort_values([
        "target",
        "mean_brier"
    ]).round(5).to_string(index=False)
)

print("\nEXPECTED IOU - MEAN RESULTS")

print(
    reliability[[
        "raw_iou_mae",
        "calibrated_iou_mae",
        "raw_iou_rmse",
        "calibrated_iou_rmse"
    ]].mean().round(5).to_string()
)

print("\nEXPECTED IOU - BY ARCHITECTURE")

print(
    reliability.groupby("architecture")[[
        "raw_iou_mae",
        "calibrated_iou_mae",
        "raw_iou_rmse",
        "calibrated_iou_rmse"
    ]].mean().round(5).to_string()
)

raw = primary[
    primary.method == "RAW"
][[
    "model_id",
    "target",
    "brier"
]].rename(
    columns={"brier": "raw_brier"}
)

comparison = primary.merge(
    raw,
    on=["model_id", "target"],
    validate="many_to_one"
)

comparison["brier_improvement"] = (
    comparison.raw_brier
    - comparison.brier
)

best = comparison.loc[
    comparison.groupby([
        "model_id",
        "target"
    ]).brier.idxmin()
]

best.to_csv(
    OUT / "best_calibration_by_model.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nBEST CALIBRATION METHOD COUNTS")

print(
    best.groupby([
        "target",
        "method"
    ]).size().rename("models").to_string()
)

report = {
    "status": "DETECTOR_CONFIDENCE_CALIBRATION_COMPLETE",

    "group": GROUP,
    "models": len(models),
    "validation_images": len(valid),

    "calibration_boxes": len(data),

    "calibration_methods": METHODS,
    "calibration_targets": TARGETS,

    "metric_records": len(metrics),
    "oof_calibrated_boxes": len(oof),

    "cv_folds": 5,

    "patient_group_overlap_between_folds": 0,

    "image_balanced_box_weights": True,

    "expected_iou_calibration": True,

    "calibrators_refitted_on_full_valid": True,

    "calibrators_frozen": False,

    "fusion_algorithm_optimized": False,

    "test_images_used": False,

    "new_gpu_inference": False,

    "new_neural_network_training": False,

    "runtime_seconds":
        time.perf_counter() - started
}

(OUT / "calibration_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

