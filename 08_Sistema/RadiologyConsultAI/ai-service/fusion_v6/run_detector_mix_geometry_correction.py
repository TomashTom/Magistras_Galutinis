import json
import time
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler

EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/detector_mix_v1"
OUT = ROOT / "geometry_correction"

OUT.mkdir(parents=True, exist_ok=True)

started = time.perf_counter()

# ==================================================
# Reuse the verified reliability implementation.
# ==================================================

source_path = EXP / "run_detector_mix_reliability.py"

source = source_path.read_text(
    encoding="utf-8-sig"
)

marker = "# Exploratory OOF configuration search"

assert marker in source

namespace = {
    "__file__": str(source_path),
    "__name__": "geometry_correction_base"
}

exec(
    compile(
        source.split(marker, 1)[0],
        str(source_path),
        "exec"
    ),
    namespace
)

valid = namespace["valid"]
data = namespace["data"]
ground_truth = namespace["ground_truth"]
labels = namespace["labels"]
architecture = namespace["architecture"]

fold_data = namespace["fold_data"]

fit_binary = namespace["fit_binary"]
predict_binary = namespace["predict_binary"]
image_weights = namespace["image_weights"]

evaluate = namespace["evaluate"]
iou_matrix = namespace["iou_matrix"]
fuse_image = namespace["fuse_image"]

EPS = 1e-8

config = json.loads(
    (ROOT / "robust_geometry_fusion"
     / "best_configuration.json")
    .read_text(encoding="utf-8-sig")
)

assert config["geometry_method"] == "WEIGHTED_MEAN"

MEMBERS = config["models"].split(";")

assert len(MEMBERS) == 4
assert len(valid) == 168

FLOOR = float(config["input_threshold"])
TOPK = int(config["topk_per_model"])
FUSION_IOU = float(config["fusion_iou"])
CONSENSUS = float(config["consensus_power"])

SCORE_MODE = config["score_mode"]

METHODS = [
    "G0_BASELINE",
    "G1_GLOBAL_SIZE",
    "G2_GLOBAL_CENTER",
    "G3_GLOBAL_FULL",
    "G4_RIDGE_SIZE",
    "G5_RIDGE_CENTER",
    "G6_RIDGE_FULL",
    "G7_HUBER_FULL",
    "G8_RIDGE_CONFIDENCE",
    "G9_HUBER_CONFIDENCE"
]

STRENGTHS = [0.25, 0.50, 0.75, 1.0]
RIDGE_ALPHAS = [1.0, 10.0, 100.0]
MATCH_IOUS = [0.30, 0.50]

MAX_CENTER_SHIFT = 0.25
MAX_SIZE_CHANGE = np.log(1.40)

print("\n" + "=" * 90)
print("DETECTOR MIX - ADAPTIVE GEOMETRY CORRECTION")
print("=" * 90)

print("Models:", MEMBERS)
print("Images:", len(valid))
print("Positive images:", sum(labels.values()))
print("Baseline mAP50-95:", config["mAP50_95"])

# ==================================================
# Geometry helpers
# ==================================================

def center_size(box):

    box = np.asarray(box, dtype=float)

    center = (box[:2] + box[2:]) / 2

    size = np.maximum(
        box[2:] - box[:2],
        EPS
    )

    return center, size


def features(box, score, include_confidence):

    center, size = center_size(box)

    width, height = size

    area = max(
        width * height, EPS
    )

    result = [
        center[0],
        center[1],
        np.log(width),
        np.log(height),
        np.log(area),
        np.log(width / height)
    ]

    if include_confidence:

        result.append(float(score))

    return np.asarray(
        result, dtype=float
    )


def regression_target(box, gt):

    pc, ps = center_size(box)
    gc, gs = center_size(gt)

    return np.concatenate([
        (gc - pc) / ps,
        np.log(gs / ps)
    ])


def apply_delta(box, delta, strength):

    center, size = center_size(box)

    delta = np.asarray(
        delta, dtype=float
    ) * strength

    shift = np.clip(
        delta[:2],
        -MAX_CENTER_SHIFT,
        MAX_CENTER_SHIFT
    )

    scale = np.clip(
        delta[2:],
        -MAX_SIZE_CHANGE,
        MAX_SIZE_CHANGE
    )

    corrected_center = (
        center + shift * size
    )

    corrected_size = (
        size * np.exp(scale)
    )

    result = np.concatenate([
        corrected_center - corrected_size / 2,
        corrected_center + corrected_size / 2
    ])

    result = np.clip(result, 0, 1)

    if (
        result[2] <= result[0]
        or result[3] <= result[1]
    ):

        return box.copy()

    return result


# ==================================================
# Build calibrated predictions for explicitly
# permitted fitting and prediction subsets.
# ==================================================

def build_inner_data(fit_digests, predict_digests):

    assert not (
        set(fit_digests)
        & set(predict_digests)
    )

    result = {
        "heldout": sorted(predict_digests),
        "predictions": {},
        "reliability": {}
    }

    for model in MEMBERS:

        subset = data[
            data.model_id == model
        ]

        tr = subset[
            subset.sha256.isin(fit_digests)
        ]

        va = subset[
            subset.sha256.isin(predict_digests)
        ]

        assert len(tr) > 0

        beta = fit_binary(
            tr, "iou50", "BETA"
        )

        platt = fit_binary(
            tr, "iou75", "PLATT"
        )

        ir = IsotonicRegression(
            y_min=0,
            y_max=1,
            out_of_bounds="clip"
        )

        ir.fit(
            tr.raw_confidence.to_numpy(),
            tr.actual_iou.to_numpy(),
            sample_weight=image_weights(tr)
        )

        top1 = []

        grouped = {
            d: g.sort_values("rank")
            for d, g in tr.groupby("sha256")
        }

        for digest in fit_digests:

            if labels[digest] != 1:
                continue

            g = grouped.get(digest)

            top1.append(
                float(g.actual_iou.iloc[0])
                if g is not None
                else 0.0
            )

        result["reliability"][model] = {
            "TOP1": max(
                0.05,
                float(np.mean(top1))
            ),
            "UNIFORM": 1.0
        }

        pred = {}

        for digest, g in va.groupby("sha256"):

            g = g.sort_values("rank")

            raw = g.raw_confidence.to_numpy()

            p50 = predict_binary(
                beta, raw
            )

            p75 = predict_binary(
                platt, raw
            )

            expected = ir.predict(raw)

            pred[digest] = {
                "boxes": g[[
                    "x1", "y1", "x2", "y2"
                ]].to_numpy(dtype=float),

                "RAW": raw,
                "BETA50": p50,
                "PLATT75": p75,
                "EXPECTED": expected,

                "RAW_BETA_50":
                    0.50 * raw + 0.50 * p50,

                "HYBRID":
                    0.50 * raw
                    + 0.25 * p50
                    + 0.25 * p75
            }

        result["predictions"][model] = pred

    return result


def generate_fusion(info):

    # Temporary namespace entry allows reuse of the
    # already verified WBF implementation.

    temporary_id = -1

    fold_data[temporary_id] = info

    try:

        predictions = {}

        for digest in info["heldout"]:

            predictions[digest] = fuse_image(
                temporary_id,
                digest,
                MEMBERS,
                SCORE_MODE,
                "EXPECTED",
                "TOP1",
                True,
                CONSENSUS,
                FLOOR,
                FUSION_IOU,
                TOPK
            )

        return predictions

    finally:

        del fold_data[temporary_id]


# ==================================================
# Generate nested cross-fitted training predictions.
#
# For each outer fold:
# - Outer heldout is never used for fitting.
# - Each inner heldout prediction is generated
#   using only the other three original folds.
# ==================================================

outer_data = {}

fold_ids = sorted(
    valid.fold.unique()
)

baseline_predictions = {}

for outer_fold in fold_ids:

    outer_train = set(
        valid.loc[
            valid.fold != outer_fold,
            "sha256"
        ]
    )

    outer_test = set(
        valid.loc[
            valid.fold == outer_fold,
            "sha256"
        ]
    )

    train_patients = set(
        valid.loc[
            valid.fold != outer_fold,
            "patient_group"
        ]
    )

    test_patients = set(
        valid.loc[
            valid.fold == outer_fold,
            "patient_group"
        ]
    )

    assert not train_patients & test_patients

    inner_predictions = {}

    for inner_fold in fold_ids:

        if inner_fold == outer_fold:
            continue

        inner_test = set(
            valid.loc[
                valid.fold == inner_fold,
                "sha256"
            ]
        )

        inner_fit = outer_train - inner_test

        assert not inner_fit & outer_test
        assert not inner_test & outer_test

        info = build_inner_data(
            inner_fit,
            inner_test
        )

        predicted = generate_fusion(info)

        assert not (
            set(inner_predictions)
            & set(predicted)
        )

        inner_predictions.update(
            predicted
        )

    assert set(inner_predictions) == outer_train

    heldout_predictions = generate_fusion(
        fold_data[int(outer_fold)]
    )

    assert set(heldout_predictions) == outer_test

    baseline_predictions.update(
        heldout_predictions
    )

    outer_data[int(outer_fold)] = {
        "train": inner_predictions,
        "heldout": heldout_predictions
    }

    print(
        f"Outer fold {outer_fold}"
        f" | Cross-fitted train: {len(inner_predictions)}"
        f" | Heldout: {len(heldout_predictions)}",
        flush=True
    )

assert len(baseline_predictions) == len(valid)

baseline = evaluate(
    baseline_predictions
)

control_difference = abs(
    baseline["mAP50_95"]
    - config["mAP50_95"]
)

print("\nCONTROL REPRODUCTION")
print("Expected:", config["mAP50_95"])
print("Actual:", baseline["mAP50_95"])
print("Difference:", control_difference)

assert control_difference <= 1e-6

print("Control: PASS")


# ==================================================
# Build correction training data.
#
# At most one matched training BBox per ground truth.
# This prevents images containing many proposals
# from dominating the regression.
# ==================================================

def make_training_data(predictions, minimum_iou):

    records = []

    for digest, (boxes, scores) in predictions.items():

        gt = ground_truth[digest]

        if not len(gt) or not len(boxes):
            continue

        overlap = iou_matrix(
            boxes, gt
        )

        candidates = []

        for i in range(len(boxes)):

            for j in range(len(gt)):

                if overlap[i, j] >= minimum_iou:

                    candidates.append((
                        float(overlap[i, j]),
                        i,
                        j
                    ))

        candidates.sort(reverse=True)

        matched_boxes = set()
        matched_gt = set()

        image_records = []

        for match_iou, i, j in candidates:

            if i in matched_boxes:
                continue

            if j in matched_gt:
                continue

            matched_boxes.add(i)
            matched_gt.add(j)

            image_records.append({
                "sha256": digest,
                "box": boxes[i],
                "score": float(scores[i]),
                "target": regression_target(
                    boxes[i], gt[j]
                ),
                "match_iou": match_iou
            })

        for row in image_records:

            row["weight"] = (
                1.0 / len(image_records)
            )

            records.append(row)

    return records


# ==================================================
# Fit correction models.
# ==================================================

def fit_corrector(records, method, alpha):

    if method == "G0_BASELINE":

        return {"method": method}

    assert len(records) >= 10

    include_confidence = (
        "CONFIDENCE" in method
    )

    X = np.asarray([
        features(
            r["box"],
            r["score"],
            include_confidence
        )
        for r in records
    ])

    Y = np.asarray([
        r["target"]
        for r in records
    ])

    weights = np.asarray([
        r["weight"]
        for r in records
    ])

    if method.startswith((
        "G1_", "G2_", "G3_"
    )):

        correction = np.median(
            Y, axis=0
        )

        if method == "G1_GLOBAL_SIZE":
            correction[:2] = 0

        if method == "G2_GLOBAL_CENTER":
            correction[2:] = 0

        return {
            "method": method,
            "constant": correction
        }

    scaler = StandardScaler()

    X = scaler.fit_transform(
        X,
        sample_weight=weights
    )

    regressors = []

    active = [0, 1, 2, 3]

    if method == "G4_RIDGE_SIZE":
        active = [2, 3]

    if method == "G5_RIDGE_CENTER":
        active = [0, 1]

    for target_index in range(4):

        if target_index not in active:

            regressors.append(None)

            continue

        if "HUBER" in method:

            model = HuberRegressor(
                epsilon=1.35,
                alpha=alpha,
                max_iter=1000
            )

        else:

            model = Ridge(
                alpha=alpha
            )

        model.fit(
            X,
            Y[:, target_index],
            sample_weight=weights
        )

        regressors.append(model)

    return {
        "method": method,
        "scaler": scaler,
        "regressors": regressors,
        "include_confidence": include_confidence
    }


def predict_delta(model, box, score):

    if model["method"] == "G0_BASELINE":

        return np.zeros(4)

    if "constant" in model:

        return model["constant"].copy()

    x = features(
        box,
        score,
        model["include_confidence"]
    ).reshape(1, -1)

    x = model["scaler"].transform(x)

    result = np.zeros(4)

    for i, reg in enumerate(
        model["regressors"]
    ):

        if reg is not None:

            result[i] = float(
                reg.predict(x)[0]
            )

    return result


# ==================================================
# Correction search.
# ==================================================

results = [{
    "method": "G0_BASELINE",
    "alpha": 0.0,
    "strength": 0.0,
    "training_match_iou": 0.0,
    **baseline
}]

best_score = baseline["mAP50_95"]

best_config = results[0].copy()

best_predictions = baseline_predictions

training_summary = []

for match_iou in MATCH_IOUS:

    training_data = {}

    for fold, info in outer_data.items():

        rows = make_training_data(
            info["train"],
            match_iou
        )

        training_data[fold] = rows

        training_summary.append({
            "fold": fold,
            "training_match_iou": match_iou,
            "matched_boxes": len(rows),
            "positive_training_images": len({
                r["sha256"]
                for r in rows
            })
        })

    print(
        f"\nTraining match IoU: {match_iou}",
        flush=True
    )

    for method in METHODS[1:]:

        global_method = method.startswith((
            "G1_", "G2_", "G3_"
        ))

        alphas = (
            [1.0]
            if global_method
            else RIDGE_ALPHAS
        )

        current = []

        for alpha in alphas:

            fitted = {}

            for fold in outer_data:

                fitted[fold] = fit_corrector(
                    training_data[fold],
                    method,
                    alpha
                )

            # Cache predicted corrections.
            deltas = {}

            for fold, info in outer_data.items():

                for digest, (boxes, scores) in (
                    info["heldout"].items()
                ):

                    delta = np.asarray([
                        predict_delta(
                            fitted[fold],
                            box,
                            score
                        )
                        for box, score
                        in zip(boxes, scores)
                    ]).reshape(-1, 4)

                    deltas[digest] = delta

            for strength in STRENGTHS:

                predictions = {}

                for digest, (boxes, scores) in (
                    baseline_predictions.items()
                ):

                    corrected = np.asarray([
                        apply_delta(
                            box,
                            delta,
                            strength
                        )
                        for box, delta
                        in zip(
                            boxes,
                            deltas[digest]
                        )
                    ]).reshape(-1, 4)

                    predictions[digest] = (
                        corrected,
                        scores.copy()
                    )

                metrics = evaluate(
                    predictions
                )

                row = {
                    "method": method,
                    "alpha": alpha,
                    "strength": strength,
                    "training_match_iou": match_iou,
                    **metrics
                }

                results.append(row)
                current.append(row)

                if metrics["mAP50_95"] > best_score:

                    best_score = metrics["mAP50_95"]

                    best_config = row.copy()

                    best_predictions = predictions

        frame = pd.DataFrame(current)

        best = frame.loc[
            frame.mAP50_95.idxmax()
        ]

        print(
            f"{method}"
            f" | mAP50-95: {best.mAP50_95:.4f}"
            f" | Top1 IoU: {best.mean_top1_iou:.4f}",
            flush=True
        )


# ==================================================
# Results
# ==================================================

df = pd.DataFrame(results).sort_values(
    "mAP50_95",
    ascending=False
)

df.to_csv(
    OUT / "geometry_correction_results.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(training_summary).to_csv(
    OUT / "nested_training_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

best_by_method = df.groupby(
    "method",
    sort=False
).head(1)

best_by_method.to_csv(
    OUT / "best_by_correction_method.csv",
    index=False,
    encoding="utf-8-sig"
)

(OUT / "best_configuration.json").write_text(
    json.dumps(best_config, indent=2),
    encoding="utf-8"
)

with (OUT / "best_oof_predictions.jsonl").open(
    "w", encoding="utf-8"
) as f:

    for digest, (boxes, scores) in (
        best_predictions.items()
    ):

        f.write(
            json.dumps({
                "sha256": digest,
                "boxes": boxes.tolist(),
                "scores": scores.tolist(),
                "coordinate_frame": "NORMALIZED_XYXY"
            }) + "\n"
        )

print("\nBEST BY CORRECTION METHOD")

print(
    best_by_method[[
        "method",
        "alpha",
        "strength",
        "training_match_iou",
        "mAP50",
        "mAP75",
        "mAP50_95",
        "mean_top1_iou"
    ]].round(4).to_string(index=False)
)

print("\nNESTED CORRECTION TRAINING")

print(
    pd.DataFrame(training_summary)
    .to_string(index=False)
)

report = {
    "status": "GEOMETRY_CORRECTION_COMPLETE",

    "images": len(valid),
    "positive_images": sum(labels.values()),

    "outer_cv_folds": len(outer_data),
    "inner_cross_fitting": True,

    "evaluated_configurations": len(df),

    "baseline_mAP50_95":
        baseline["mAP50_95"],

    "baseline_mean_top1_iou":
        baseline["mean_top1_iou"],

    "best_configuration": best_config,

    "gain_over_baseline_percentage_points":
        100 * (
            best_score
            - baseline["mAP50_95"]
        ),

    "control_pass": True,

    "outer_heldout_used_for_correction_fitting":
        False,

    "outer_heldout_used_for_calibrator_fitting":
        False,

    "configuration_selection_on_oof_results":
        True,

    "independent_nested_configuration_selection":
        False,

    "max_center_shift_fraction":
        MAX_CENTER_SHIFT,

    "max_size_scale":
        float(np.exp(MAX_SIZE_CHANGE)),

    "anatomy_used": False,
    "gradcam_used": False,

    "final_component_frozen": False,

    "test_images_used": False,

    "new_gpu_inference": False,

    "new_neural_network_training": False,

    "runtime_seconds":
        time.perf_counter() - started
}

(OUT / "geometry_correction_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

