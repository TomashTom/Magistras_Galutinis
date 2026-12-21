import json
import time
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/detector_mix_v1"
OUT = ROOT / "robust_geometry_fusion"
OUT.mkdir(parents=True, exist_ok=True)

# Load previously verified functions and fold-specific
# calibrators without repeating the configuration search.

source_path = EXP / "run_detector_mix_reliability.py"

source = source_path.read_text(
    encoding="utf-8-sig"
)

marker = "# Exploratory OOF configuration search"

assert marker in source

prefix = source.split(marker, 1)[0]

namespace = {
    "__file__": str(source_path),
    "__name__": "detector_reliability_base"
}

exec(
    compile(prefix, str(source_path), "exec"),
    namespace
)

fold_data = namespace["fold_data"]
combinations = namespace["combinations"]
evaluate = namespace["evaluate"]
iou_matrix = namespace["iou_matrix"]
architecture = namespace["architecture"]
digests = namespace["digests"]

EPS = 1e-8

started = time.perf_counter()

print("\n" + "=" * 90)
print("DETECTOR MIX - ROBUST GEOMETRY FUSION")
print("=" * 90)

METHODS = [
    "WEIGHTED_MEAN",
    "MEDIAN",
    "WEIGHTED_MEDIAN",
    "MEDOID",
    "ROBUST_MEAN",
    "CENTER_SIZE",
    "GEOMETRIC_SIZE",
    "ADAPTIVE"
]


def weighted_median(values, weights):

    order = np.argsort(values)

    v = values[order]
    w = weights[order]

    cumulative = np.cumsum(w)

    idx = np.searchsorted(
        cumulative,
        0.5 * w.sum(),
        side="left"
    )

    return float(
        v[min(idx, len(v) - 1)]
    )


def to_center_size(boxes):

    center = (
        boxes[:, :2] + boxes[:, 2:]
    ) / 2

    size = np.maximum(
        boxes[:, 2:] - boxes[:, :2],
        EPS
    )

    return center, size


def from_center_size(center, size):

    return np.concatenate([
        center - size / 2,
        center + size / 2
    ])


def refine_box(boxes, weights, method):

    boxes = np.asarray(
        boxes, dtype=float
    ).reshape(-1, 4)

    weights = np.maximum(
        np.asarray(weights, dtype=float),
        EPS
    )

    weights /= weights.sum()

    if len(boxes) == 1:

        return boxes[0].copy()

    mean_box = np.average(
        boxes,
        weights=weights,
        axis=0
    )

    if method == "WEIGHTED_MEAN":

        result = mean_box

    elif method == "MEDIAN":

        result = np.median(
            boxes, axis=0
        )

    elif method == "WEIGHTED_MEDIAN":

        result = np.array([
            weighted_median(
                boxes[:, i],
                weights
            )
            for i in range(4)
        ])

    elif method == "MEDOID":

        pairwise = iou_matrix(
            boxes, boxes
        )

        agreement = pairwise @ weights

        result = boxes[
            int(np.argmax(agreement))
        ].copy()

    elif method == "ROBUST_MEAN":

        reference = mean_box.copy()

        for _ in range(3):

            overlap = iou_matrix(
                boxes,
                reference.reshape(1, 4)
            )[:, 0]

            robust_weights = (
                weights
                * np.maximum(overlap, 0.05)**2
            )

            reference = np.average(
                boxes,
                weights=robust_weights,
                axis=0
            )

        result = reference

    elif method == "CENTER_SIZE":

        center, size = to_center_size(
            boxes
        )

        c = np.average(
            center,
            weights=weights,
            axis=0
        )

        s = np.array([
            weighted_median(
                size[:, i],
                weights
            )
            for i in range(2)
        ])

        result = from_center_size(c, s)

    elif method == "GEOMETRIC_SIZE":

        center, size = to_center_size(
            boxes
        )

        c = np.average(
            center,
            weights=weights,
            axis=0
        )

        s = np.exp(
            np.average(
                np.log(size),
                weights=weights,
                axis=0
            )
        )

        result = from_center_size(c, s)

    elif method == "ADAPTIVE":

        overlaps = iou_matrix(
            boxes, boxes
        )

        indices = np.triu_indices(
            len(boxes), k=1
        )

        agreement = float(
            overlaps[indices].mean()
        )

        if agreement >= 0.65:

            result = mean_box

        elif agreement >= 0.40:

            result = refine_box(
                boxes,
                weights,
                "GEOMETRIC_SIZE"
            )

        else:

            result = refine_box(
                boxes,
                weights,
                "ROBUST_MEAN"
            )

    else:

        raise ValueError(method)

    result = np.clip(
        result, 0, 1
    )

    if (
        result[2] <= result[0]
        or result[3] <= result[1]
    ):

        return mean_box

    return result


# ==================================================
# Model-aware clustering.
# ==================================================

def build_clusters(
    fold,
    digest,
    members,
    score_mode,
    floor,
    fusion_iou,
    topk
):

    info = fold_data[fold]

    # Equal architecture weights, as in the
    # best previous MIX D configuration.

    families = [
        architecture[m] for m in members
    ]

    weights = np.array([
        info["reliability"][m]["TOP1"]
        for m in members
    ], dtype=float)

    for family in set(families):

        idx = np.array([
            i for i, f in enumerate(families)
            if f == family
        ])

        weights[idx] /= weights[idx].sum()

    weights /= weights.sum()

    boxes = []
    scores = []
    coords = []
    ids = []

    for idx, model in enumerate(members):

        item = info["predictions"][model].get(
            digest
        )

        if item is None:
            continue

        keep = np.flatnonzero(
            item["RAW"] >= floor
        )[:topk]

        boxes.extend(
            item["boxes"][keep]
        )

        scores.extend(
            item[score_mode][keep]
        )

        coords.extend(
            item["EXPECTED"][keep]
        )

        ids.extend(
            [idx] * len(keep)
        )

    boxes = np.asarray(
        boxes, dtype=float
    ).reshape(-1, 4)

    scores = np.asarray(
        scores, dtype=float
    )

    coords = np.asarray(
        coords, dtype=float
    )

    ids = np.asarray(
        ids, dtype=int
    )

    if not len(boxes):

        return []

    order = np.argsort(
        -scores, kind="stable"
    )

    clusters = []

    for idx in order:

        b = boxes[idx]
        s = float(scores[idx])
        m = int(ids[idx])

        cw = max(
            1e-6,
            coords[idx] * weights[m]
        )

        eligible = [
            i for i, c in enumerate(clusters)
            if m not in c["members"]
        ]

        selected = None

        if eligible:

            candidate_boxes = np.asarray([
                clusters[i]["box"]
                for i in eligible
            ])

            overlap = iou_matrix(
                b.reshape(1, 4),
                candidate_boxes
            )[0]

            best = int(
                np.argmax(overlap)
            )

            if overlap[best] >= fusion_iou:

                selected = eligible[best]

        if selected is None:

            clusters.append({
                "box": b.copy(),
                "boxes": [b.copy()],
                "coordinate_weights": [cw],
                "members": {m},
                "weighted_score": s * weights[m],
                "support": weights[m]
            })

        else:

            c = clusters[selected]

            c["boxes"].append(
                b.copy()
            )

            c["coordinate_weights"].append(
                cw
            )

            c["members"].add(m)

            c["weighted_score"] += (
                s * weights[m]
            )

            c["support"] += weights[m]

            c["box"] = np.average(
                np.asarray(c["boxes"]),
                axis=0,
                weights=np.asarray(
                    c["coordinate_weights"]
                )
            )

    return clusters


# ==================================================
# Final geometry and consensus scoring.
# ==================================================

def finalize_clusters(
    clusters,
    method,
    consensus_power
):

    boxes = []
    scores = []

    for c in clusters:

        box = refine_box(
            c["boxes"],
            c["coordinate_weights"],
            method
        )

        support = c["support"]

        active_mean = (
            c["weighted_score"] / support
        )

        score = (
            active_mean
            * support**consensus_power
        )

        boxes.append(box)
        scores.append(score)

    boxes = np.asarray(
        boxes, dtype=float
    ).reshape(-1, 4)

    scores = np.asarray(
        scores, dtype=float
    )

    order = np.argsort(
        -scores, kind="stable"
    )

    return boxes[order], scores[order]


# ==================================================
# Experimental configurations.
# ==================================================

SELECTED = [
    "MIX_C_ORACLE_4",
    "MIX_D_V5_BEST_ARCH",
    "MIX_E_V5_C",
    "MIX_F_TOP8_MAP",
    "MIX_H_ALL_V5"
]

SCORE_MODES = [
    "RAW_BETA_50",
    "HYBRID",
    "EXPECTED"
]

IOU_THRESHOLDS = [
    0.20,
    0.30,
    0.40,
    0.50,
    0.60
]

CONSENSUS = [
    0.5,
    1.0,
    1.5
]

FLOOR = 0.01
TOPK = 10

total = (
    len(SELECTED)
    * len(SCORE_MODES)
    * len(IOU_THRESHOLDS)
    * len(METHODS)
    * len(CONSENSUS)
)

print("Model combinations:", len(SELECTED))
print("Geometry methods:", len(METHODS))
print("Score modes:", len(SCORE_MODES))
print("Total configurations:", total)

records = []

best_score = -1
best_config = None
best_predictions = None

control_map = None

for name in SELECTED:

    members = combinations[name]

    current = []

    print(
        f"\n{name}: {len(members)} models",
        flush=True
    )

    for score_mode, fusion_iou in product(
        SCORE_MODES,
        IOU_THRESHOLDS
    ):

        clustered = {}

        for fold, info in fold_data.items():

            for digest in info["heldout"]:

                clustered[digest] = (
                    build_clusters(
                        fold,
                        digest,
                        members,
                        score_mode,
                        FLOOR,
                        fusion_iou,
                        TOPK
                    )
                )

        assert set(clustered) == set(digests)

        # Geometry does not depend on consensus.
        # Cache it instead of recomputing it.

        for method in METHODS:

            base = {
                digest: finalize_clusters(
                    clusters,
                    method,
                    0.0
                )
                for digest, clusters
                in clustered.items()
            }

            # Reconstruct the original cluster
            # ordering to apply support correctly.

            for consensus in CONSENSUS:

                predictions = {}

                for digest, clusters in (
                    clustered.items()
                ):

                    if not clusters:

                        predictions[digest] = (
                            np.empty((0, 4)),
                            np.empty(0)
                        )

                        continue

                    active = np.array([
                        c["weighted_score"]
                        / c["support"]
                        for c in clusters
                    ])

                    original_order = np.argsort(
                        -active, kind="stable"
                    )

                    support = np.array([
                        c["support"]
                        for c in clusters
                    ])[original_order]

                    boxes, scores = base[digest]

                    adjusted = (
                        scores
                        * support**consensus
                    )

                    order = np.argsort(
                        -adjusted, kind="stable"
                    )

                    predictions[digest] = (
                        boxes[order],
                        adjusted[order]
                    )

                metrics = evaluate(
                    predictions
                )

                row = {
                    "combination": name,
                    "models": ";".join(members),
                    "model_count": len(members),
                    "geometry_method": method,
                    "score_mode": score_mode,
                    "fusion_iou": fusion_iou,
                    "consensus_power": consensus,
                    "input_threshold": FLOOR,
                    "topk_per_model": TOPK,
                    **metrics
                }

                records.append(row)
                current.append(row)

                if (
                    name == "MIX_D_V5_BEST_ARCH"
                    and method == "WEIGHTED_MEAN"
                    and score_mode == "RAW_BETA_50"
                    and fusion_iou == 0.30
                    and consensus == 1.0
                ):

                    control_map = row["mAP50_95"]

                if row["mAP50_95"] > best_score:

                    best_score = row["mAP50_95"]

                    best_config = row.copy()

                    best_predictions = predictions

    current_df = pd.DataFrame(current)

    best = current_df.loc[
        current_df.mAP50_95.idxmax()
    ]

    print(
        f"Best: {best.geometry_method}"
        f" | mAP50: {best.mAP50:.4f}"
        f" | mAP50-95: {best.mAP50_95:.4f}"
        f" | Top1 IoU: {best.mean_top1_iou:.4f}"
        f" | Completed: {len(records)}/{total}",
        flush=True
    )

    pd.DataFrame(records).to_csv(
        OUT / "robust_geometry_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

df = pd.DataFrame(records).sort_values(
    "mAP50_95",
    ascending=False
)

assert len(df) == total
assert control_map is not None

previous_report = json.loads(
    (ROOT / "reliability_fusion"
     / "reliability_fusion_report.json")
    .read_text(encoding="utf-8-sig")
)

previous_map = float(
    previous_report["best_configuration"]
    ["mAP50_95"]
)

control_difference = abs(
    control_map - previous_map
)

control_pass = (
    control_difference <= 1e-6
)

df.to_csv(
    OUT / "robust_geometry_results.csv",
    index=False,
    encoding="utf-8-sig"
)

best_methods = df.groupby(
    "geometry_method",
    sort=False
).head(1)

best_methods.to_csv(
    OUT / "best_by_geometry_method.csv",
    index=False,
    encoding="utf-8-sig"
)

best_combinations = df.groupby(
    "combination",
    sort=False
).head(1)

best_combinations.to_csv(
    OUT / "best_by_combination.csv",
    index=False,
    encoding="utf-8-sig"
)

(OUT / "best_configuration.json").write_text(
    json.dumps(best_config, indent=2),
    encoding="utf-8"
)

with (OUT / "best_oof_predictions.jsonl").open(
    "w",
    encoding="utf-8"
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

print("\nCONTROL REPRODUCTION")
print("Previous mAP50-95:", previous_map)
print("Reproduced mAP50-95:", control_map)
print("Absolute difference:", control_difference)
print("Control:", "PASS" if control_pass else "CHECK")

print("\nBEST BY GEOMETRY METHOD")

print(
    best_methods[[
        "geometry_method",
        "combination",
        "mAP50",
        "mAP75",
        "mAP50_95",
        "mean_top1_iou"
    ]].round(4).to_string(index=False)
)

print("\nBEST BY COMBINATION")

print(
    best_combinations[[
        "combination",
        "geometry_method",
        "mAP50_95",
        "mean_top1_iou"
    ]].round(4).to_string(index=False)
)

report = {
    "status": (
        "ROBUST_GEOMETRY_COMPLETE"
        if control_pass
        else "CONTROL_REPRODUCTION_CHECK_REQUIRED"
    ),

    "evaluated_configurations": len(df),

    "geometry_methods": METHODS,

    "best_configuration": best_config,

    "previous_best_mAP50_95": previous_map,

    "control_reproduced_mAP50_95": control_map,

    "control_absolute_difference": control_difference,

    "control_pass": control_pass,

    "gain_over_previous_percentage_points":
        100 * (best_score - previous_map),

    "fold_specific_calibrators": True,

    "geometry_parameters_learned_from_ground_truth":
        False,

    "configuration_search_on_oof_results": True,

    "independent_nested_selection_evaluation": False,

    "anatomy_used": False,

    "gradcam_used": False,

    "final_component_frozen": False,

    "test_images_used": False,

    "new_gpu_inference": False,

    "new_neural_network_training": False,

    "runtime_seconds":
        time.perf_counter() - started
}

(OUT / "robust_geometry_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

