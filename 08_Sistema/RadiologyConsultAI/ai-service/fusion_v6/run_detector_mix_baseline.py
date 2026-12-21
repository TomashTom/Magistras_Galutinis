import json
import hashlib
import time

from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent

ROOT = EXP / "results/detector_mix_v1"
VAL = ROOT / "validation_final"
CACHE = ROOT / "inference/model_predictions"
EVAL = ROOT / "individual_evaluation"

OUT = ROOT / "baseline_fusion"
OUT.mkdir(parents=True, exist_ok=True)

GROUP = "MODERN_24"

INPUT_THRESHOLDS = [
    0.01,
    0.05,
    0.10,
    0.20
]

FUSION_IOUS = [
    0.30,
    0.50,
    0.70
]

METHODS = [
    "NMS",
    "SOFT_NMS",
    "WBF"
]

TOPK = [
    3,
    10
]

AP_IOUS = np.linspace(0.50, 0.95, 10)
RECALL_POINTS = np.linspace(0, 1, 101)

print("=" * 90)
print("DETECTOR MIX - BASELINE FUSION")
print("=" * 90)

started = time.perf_counter()


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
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

frame = pd.read_csv(
    valid_path,
    dtype=str
).fillna("")

assert len(frame) == 168

registry = pd.read_csv(
    ROOT / "registry/detector_model_registry.csv",
    dtype=str
).fillna("")

registry = registry[
    registry.model_id.isin(config["models"])
]

registry_map = registry.set_index(
    "model_id"
).to_dict("index")

assert len(registry) == 24

metrics = pd.read_csv(
    EVAL / "all_individual_detection_metrics.csv"
)

metrics = metrics[
    metrics.group == GROUP
].sort_values(
    "mAP50_95",
    ascending=False
)

all_models = sorted(config["models"])

v4 = [
    m for m in all_models if "_V4_" in m
]

v5 = [
    m for m in all_models if "_V5_" in m
]

assert len(v4) == 12
assert len(v5) == 12

# ==================================================
# Model combinations
# ==================================================

combinations = {
    "MIX_A_ORACLE_2": [
        "YOLO11s_V5_C",
        "YOLO26s_V4_B"
    ],

    "MIX_B_ORACLE_3": [
        "YOLO11s_V5_C",
        "YOLO26s_V4_B",
        "YOLOv8s_V4_B"
    ],

    "MIX_C_ORACLE_4": [
        "FasterRCNN_V5_A",
        "YOLO26s_V5_A",
        "YOLOv8s_V4_B",
        "YOLOv8s_V5_C"
    ],

    "MIX_D_V5_BEST_ARCH": (
        metrics[
            metrics.model_id.isin(v5)
        ].groupby(
            "architecture",
            sort=False
        ).head(1).model_id.tolist()
    ),

    "MIX_E_V5_C": [
        m for m in v5
        if m.endswith("_C")
    ],

    "MIX_F_TOP8_MAP": (
        metrics.head(8).model_id.tolist()
    ),

    "MIX_G_V4_V5_C": [
        m for m in all_models
        if m.endswith("_C")
    ],

    "MIX_H_ALL_V5": v5,

    "MIX_I_ALL_V4": v4,

    "MIX_J_ALL24": all_models
}

for family in sorted(
    registry.architecture_family.unique()
):

    family_models = registry.loc[
        registry.architecture_family == family,
        "model_id"
    ].tolist()

    combinations[
        f"HOMOGENEOUS_{family}"
    ] = sorted(family_models)

for name, models in combinations.items():

    assert set(models) <= set(all_models)
    assert len(models) == len(set(models))

(OUT / "model_combinations.json").write_text(
    json.dumps(combinations, indent=2),
    encoding="utf-8"
)

print("Model combinations:", len(combinations))

# ==================================================
# Ground truth normalized to [0, 1].
# ==================================================

ground_truth = {}

labels = {}

for row in frame.itertuples(index=False):

    boxes = np.asarray(
        json.loads(row.evaluation_boxes_json),
        dtype=float
    ).reshape(-1, 4)

    xyxy = np.empty_like(boxes)

    if len(boxes):

        xyxy[:, :2] = (
            boxes[:, :2] - boxes[:, 2:] / 2
        )

        xyxy[:, 2:] = (
            boxes[:, :2] + boxes[:, 2:] / 2
        )

    ground_truth[row.sha256] = xyxy

    labels[row.sha256] = int(row.class_id)

digests = frame.sha256.tolist()

# ==================================================
# Read cached predictions
# ==================================================

predictions = {}

for model_id in all_models:

    model_data = {}

    with (CACHE / f"{model_id}.jsonl").open(
        encoding="utf-8"
    ) as f:

        for line in f:

            row = json.loads(line)

            if row["sha256"] not in ground_truth:
                continue

            assert (
                row["config"]["frozen_validation_sha256"]
                == frozen_hash
            )

            assert (
                row["config"]["checkpoint_sha256"]
                == registry_map[model_id]["checkpoint_sha256"]
            )

            assert row["sha256"] not in model_data

            boxes = np.asarray(
                row["boxes"],
                dtype=float
            ).reshape(-1, 4)

            scores = np.asarray(
                row["scores"],
                dtype=float
            )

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

            model_data[row["sha256"]] = (
                boxes[order],
                scores[order]
            )

    assert set(model_data) == set(digests)

    predictions[model_id] = model_data

print("Verified cached models:", len(predictions))


def iou_matrix(a, b):

    a = np.asarray(a).reshape(-1, 4)
    b = np.asarray(b).reshape(-1, 4)

    if not len(a) or not len(b):

        return np.zeros((len(a), len(b)))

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
        a[:, 2:] - a[:, :2], axis=1
    )

    area_b = np.prod(
        b[:, 2:] - b[:, :2], axis=1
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


def collect_boxes(models, digest, floor, topk):

    boxes = []
    scores = []
    ids = []

    for idx, model in enumerate(models):

        b, s = predictions[model][digest]

        keep = np.flatnonzero(
            s >= floor
        )[:topk]

        boxes.extend(b[keep])
        scores.extend(s[keep])
        ids.extend([idx] * len(keep))

    return (
        np.asarray(boxes).reshape(-1, 4),
        np.asarray(scores, dtype=float),
        np.asarray(ids, dtype=int)
    )


# ==================================================
# Standard NMS
# ==================================================

def nms(boxes, scores, threshold):

    if not len(boxes):

        return boxes, scores

    order = np.argsort(
        -scores, kind="stable"
    )

    keep = []

    while len(order):

        i = order[0]

        keep.append(i)

        if len(order) == 1:
            break

        remaining = order[1:]

        overlap = iou_matrix(
            boxes[i:i + 1],
            boxes[remaining]
        )[0]

        order = remaining[
            overlap < threshold
        ]

    return boxes[keep], scores[keep]


# ==================================================
# Linear Soft-NMS
# ==================================================

def soft_nms(boxes, scores, threshold):

    boxes = boxes.copy()
    scores = scores.copy()

    kept_boxes = []
    kept_scores = []

    while len(scores):

        idx = int(np.argmax(scores))

        score = scores[idx]

        if score < 0.001:
            break

        box = boxes[idx].copy()

        kept_boxes.append(box)
        kept_scores.append(score)

        boxes = np.delete(boxes, idx, axis=0)
        scores = np.delete(scores, idx)

        if not len(scores):
            break

        overlap = iou_matrix(
            box.reshape(1, 4),
            boxes
        )[0]

        decay = np.where(
            overlap >= threshold,
            1.0 - overlap,
            1.0
        )

        scores *= decay

    return (
        np.asarray(kept_boxes).reshape(-1, 4),
        np.asarray(kept_scores)
    )


# ==================================================
# Model-aware WBF.
#
# Each cluster retains at most one box from
# each model, avoiding duplicate model votes.
# Confidence is averaged over all ensemble models.
# ==================================================

def wbf(
    boxes,
    scores,
    model_ids,
    model_count,
    threshold
):

    if not len(boxes):

        return boxes, scores

    order = np.argsort(
        -scores, kind="stable"
    )

    clusters = []

    for idx in order:

        box = boxes[idx]
        score = float(scores[idx])
        model_id = int(model_ids[idx])

        eligible = [
            i for i, cluster in enumerate(clusters)
            if model_id not in cluster["members"]
        ]

        best = None

        if eligible:

            fused_boxes = np.asarray([
                clusters[i]["box"]
                for i in eligible
            ])

            overlap = iou_matrix(
                box.reshape(1, 4),
                fused_boxes
            )[0]

            j = int(np.argmax(overlap))

            if overlap[j] >= threshold:

                best = eligible[j]

        if best is None:

            clusters.append({
                "boxes": [box],
                "scores": [score],
                "members": {model_id},
                "box": box.copy()
            })

        else:

            c = clusters[best]

            c["boxes"].append(box)
            c["scores"].append(score)
            c["members"].add(model_id)

            c["box"] = np.average(
                np.asarray(c["boxes"]),
                axis=0,
                weights=np.asarray(c["scores"])
            )

    result_boxes = np.asarray([
        c["box"] for c in clusters
    ]).reshape(-1, 4)

    result_scores = np.asarray([
        sum(c["scores"]) / model_count
        for c in clusters
    ])

    order = np.argsort(
        -result_scores, kind="stable"
    )

    return (
        result_boxes[order],
        result_scores[order]
    )


# ==================================================
# Detection AP
# ==================================================

def evaluate(fused):

    gt_count = sum(
        len(x) for x in ground_truth.values()
    )

    detections = []
    overlaps = {}

    top1 = []
    oracle = []

    for digest, (boxes, scores) in fused.items():

        gt = ground_truth[digest]

        ious = iou_matrix(boxes, gt)

        overlaps[digest] = ious

        if labels[digest] == 1:

            top1.append(
                float(ious[0].max())
                if ious.size else 0.0
            )

            oracle.append(
                float(ious.max())
                if ious.size else 0.0
            )

        for idx, score in enumerate(scores):

            detections.append((
                float(score),
                digest,
                idx
            ))

    detections.sort(
        key=lambda x: -x[0]
    )

    aps = []

    for threshold in AP_IOUS:

        matched = {
            k: np.zeros(len(v), dtype=bool)
            for k, v in ground_truth.items()
        }

        tp = np.zeros(len(detections))

        for i, (_, digest, idx) in enumerate(
            detections
        ):

            if not len(ground_truth[digest]):
                continue

            ious = overlaps[digest][idx].copy()

            ious[matched[digest]] = -1

            best = int(np.argmax(ious))

            if ious[best] >= threshold:

                tp[i] = 1

                matched[digest][best] = True

        if not len(tp):

            aps.append(0.0)
            continue

        cumulative_tp = np.cumsum(tp)

        recall = cumulative_tp / gt_count

        precision = (
            cumulative_tp
            / np.arange(1, len(tp) + 1)
        )

        envelope = np.maximum.accumulate(
            precision[::-1]
        )[::-1]

        positions = np.searchsorted(
            recall,
            RECALL_POINTS,
            side="left"
        )

        interpolated = np.zeros(101)

        keep = positions < len(envelope)

        interpolated[keep] = envelope[
            positions[keep]
        ]

        aps.append(
            float(interpolated.mean())
        )

    top1 = np.asarray(top1)
    oracle = np.asarray(oracle)

    return {
        "mAP50": aps[0],
        "mAP75": aps[5],
        "mAP50_95": float(np.mean(aps)),

        "mean_top1_iou":
            float(top1.mean()),

        "mean_oracle_iou":
            float(oracle.mean()),

        "top1_iou50_rate":
            float((top1 >= 0.50).mean()),

        "top1_iou75_rate":
            float((top1 >= 0.75).mean()),

        "output_boxes": len(detections)
    }


# ==================================================
# Experimental grid.
# ==================================================

results = []

best_score = -1.0

best_predictions = None
best_configuration = None

configs_per_combo = (
    len(METHODS)
    * len(INPUT_THRESHOLDS)
    * len(FUSION_IOUS)
    * len(TOPK)
)

total_configs = (
    len(combinations) * configs_per_combo
)

print("\nTotal configurations:", total_configs)
print("Group:", GROUP)
print("Images:", len(frame))
print("Positive:", sum(labels.values()))

for name, models in combinations.items():

    print(
        f"\n{name}: {len(models)} models",
        flush=True
    )

    current_results = []

    for floor, topk in product(
        INPUT_THRESHOLDS, TOPK
    ):

        inputs = {
            digest: collect_boxes(
                models,
                digest,
                floor,
                topk
            )
            for digest in digests
        }

        for method, fusion_iou in product(
            METHODS, FUSION_IOUS
        ):

            fused = {}

            for digest in digests:

                b, s, ids = inputs[digest]

                if method == "NMS":

                    fb, fs = nms(
                        b, s, fusion_iou
                    )

                elif method == "SOFT_NMS":

                    fb, fs = soft_nms(
                        b, s, fusion_iou
                    )

                else:

                    fb, fs = wbf(
                        b,
                        s,
                        ids,
                        len(models),
                        fusion_iou
                    )

                order = np.argsort(
                    -fs, kind="stable"
                )

                fused[digest] = (
                    fb[order],
                    fs[order]
                )

            result = {
                "combination": name,
                "models": ";".join(models),
                "model_count": len(models),
                "method": method,
                "input_threshold": floor,
                "fusion_iou": fusion_iou,
                "topk_per_model": topk,
                **evaluate(fused)
            }

            results.append(result)
            current_results.append(result)

            if result["mAP50_95"] > best_score:

                best_score = result["mAP50_95"]

                best_configuration = result.copy()

                best_predictions = {
                    digest: (
                        b.copy(),
                        s.copy()
                    )
                    for digest, (b, s)
                    in fused.items()
                }

    current = pd.DataFrame(current_results)

    best = current.loc[
        current.mAP50_95.idxmax()
    ]

    print(
        f"Best: {best.method}"
        f" | mAP50: {best.mAP50:.4f}"
        f" | mAP50-95: {best.mAP50_95:.4f}"
        f" | Top1 IoU: {best.mean_top1_iou:.4f}"
        f" | Completed: {len(results)}/{total_configs}",
        flush=True
    )

    pd.DataFrame(results).to_csv(
        OUT / "baseline_fusion_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

# ==================================================
# Final results.
# ==================================================

df = pd.DataFrame(results)

assert len(df) == total_configs

df = df.sort_values(
    "mAP50_95", ascending=False
)

df.to_csv(
    OUT / "baseline_fusion_results.csv",
    index=False,
    encoding="utf-8-sig"
)

best_by_method = df.groupby(
    "method", sort=False
).head(1)

best_by_combo = df.groupby(
    "combination", sort=False
).head(1)

best_by_method.to_csv(
    OUT / "best_by_method.csv",
    index=False,
    encoding="utf-8-sig"
)

best_by_combo.to_csv(
    OUT / "best_by_combination.csv",
    index=False,
    encoding="utf-8-sig"
)

(OUT / "best_configuration.json").write_text(
    json.dumps(best_configuration, indent=2),
    encoding="utf-8"
)

with (OUT / "best_fused_predictions.jsonl").open(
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

single = metrics.iloc[0]

columns = [
    "combination",
    "model_count",
    "method",
    "input_threshold",
    "fusion_iou",
    "topk_per_model",
    "mAP50",
    "mAP75",
    "mAP50_95",
    "mean_top1_iou"
]

print("\nTOP 10 BASELINE CONFIGURATIONS")

print(
    df[columns].head(10)
    .round(4).to_string(index=False)
)

print("\nBEST BY FUSION METHOD")

print(
    best_by_method[columns]
    .round(4).to_string(index=False)
)

print("\nBEST BY MODEL COMBINATION")

print(
    best_by_combo[[
        "combination",
        "model_count",
        "method",
        "mAP50",
        "mAP50_95",
        "mean_top1_iou"
    ]].round(4).to_string(index=False)
)

report = {
    "status": "BASELINE_FUSION_COMPLETE",
    "group": GROUP,
    "images": len(frame),
    "model_combinations": len(combinations),
    "evaluated_configurations": len(df),

    "best_single_model": single.model_id,

    "best_single_mAP50_95":
        float(single.mAP50_95),

    "best_mix": best_configuration,

    "mAP50_95_gain_percentage_points":
        float(
            100 * (
                best_configuration["mAP50_95"]
                - single.mAP50_95
            )
        ),

    "runtime_seconds":
        time.perf_counter() - started,

    "confidence_calibration_used": False,
    "reliability_weights_used": False,
    "anatomy_used": False,
    "gradcam_used": False,
    "cross_validation_used": False,
    "exploratory_full_valid_search": True,
    "final_configuration_frozen": False,
    "test_images_used": False,
    "new_gpu_inference": False,
    "new_training": False
}

(OUT / "baseline_fusion_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

