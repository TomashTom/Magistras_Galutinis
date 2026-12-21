import json
import hashlib
import time

from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/detector_mix_v1"

VAL = ROOT / "validation_final"
CAL = ROOT / "confidence_calibration"
BASE = ROOT / "baseline_fusion"
OPT = ROOT / "individual_threshold_optimization"

OUT = ROOT / "reliability_fusion"
OUT.mkdir(parents=True, exist_ok=True)

GROUP = "MODERN_24"

EPS = 1e-6

AP_IOUS = np.linspace(0.50, 0.95, 10)
RECALL_POINTS = np.linspace(0, 1, 101)

started = time.perf_counter()

print("=" * 90)
print("DETECTOR MIX - RELIABILITY AND CALIBRATED WBF")
print("=" * 90)


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(block)

    return h.hexdigest()


lock = json.loads(
    (VAL / "_FROZEN.json").read_text(
        encoding="utf-8-sig"
    )
)

assert lock["status"] == "FROZEN"

cfg = lock["comparison_groups"][GROUP]

valid_path = Path(cfg["path"])

assert sha256_file(valid_path) == cfg["sha256"]

valid = pd.read_csv(
    valid_path, dtype=str
).fillna("")

folds = pd.read_csv(
    OPT / "validation_fold_assignments.csv",
    dtype={"sha256": str}
)

folds = folds[folds.group == GROUP]

valid = valid.merge(
    folds[[
        "sha256", "fold", "patient_group", "label"
    ]],
    on="sha256",
    validate="one_to_one"
)

assert len(valid) == 168

assert np.array_equal(
    valid.class_id.astype(int),
    valid.label.astype(int)
)

assert (
    valid.groupby("patient_group")
    .fold.nunique().max() == 1
)

data = pd.read_csv(
    CAL / "box_calibration_dataset.csv",
    dtype={"sha256": str}
)

assert len(data) == 61702
assert set(data.sha256) <= set(valid.sha256)
assert set(data.model_id) == set(cfg["models"])

assert not data.duplicated([
    "model_id", "sha256", "rank"
]).any()

fold_map = valid.set_index("sha256").fold.to_dict()

assert all(
    int(r.fold) == int(fold_map[r.sha256])
    for r in data.itertuples(index=False)
)

models = sorted(cfg["models"])

registry = pd.read_csv(
    ROOT / "registry/detector_model_registry.csv"
)

architecture = registry.set_index(
    "model_id"
).architecture_family.to_dict()

combinations = json.loads(
    (BASE / "model_combinations.json").read_text(
        encoding="utf-8-sig"
    )
)

digests = valid.sha256.tolist()

labels = valid.set_index(
    "sha256"
).label.astype(int).to_dict()

ground_truth = {}

for row in valid.itertuples(index=False):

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

print("Images:", len(valid))
print("Models:", len(models))
print("Calibration boxes:", len(data))
print("CV folds:", valid.fold.nunique())
print("Patient group integrity: PASS")


# ==================================================
# Geometry
# ==================================================

def iou_matrix(a, b):

    a = np.asarray(a).reshape(-1, 4)
    b = np.asarray(b).reshape(-1, 4)

    if not len(a) or not len(b):

        return np.zeros((len(a), len(b)))

    left = np.maximum(
        a[:, None, :2], b[None, :, :2]
    )

    right = np.minimum(
        a[:, None, 2:], b[None, :, 2:]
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


# ==================================================
# Calibration fitted only on allowed images
# ==================================================

def clip(s):

    return np.clip(
        np.asarray(s, dtype=float),
        EPS,
        1 - EPS
    )


def features(s, method):

    s = clip(s)

    if method == "PLATT":

        return np.log(
            s / (1 - s)
        ).reshape(-1, 1)

    return np.column_stack([
        np.log(s),
        -np.log(1 - s)
    ])


def image_weights(frame):

    n = frame.groupby(
        "sha256"
    ).sha256.transform("size").to_numpy()

    w = 1.0 / n

    return w / w.mean()


def fit_binary(frame, target, method):

    s = frame.raw_confidence.to_numpy()
    y = frame[target].to_numpy()
    w = image_weights(frame)

    if len(np.unique(y)) < 2:

        return (
            "CONSTANT",
            float(np.average(y, weights=w))
        )

    model = LogisticRegression(
        C=1.0,
        max_iter=1000
    )

    model.fit(
        features(s, method),
        y,
        sample_weight=w
    )

    return method, model


def predict_binary(cal, scores):

    method, model = cal

    if not len(scores):

        return np.empty(0)

    if method == "CONSTANT":

        return np.full(len(scores), model)

    return clip(
        model.predict_proba(
            features(scores, method)
        )[:, 1]
    )


# ==================================================
# Evaluation helper
# ==================================================

def evaluate(predictions):

    gt_count = sum(
        len(ground_truth[d])
        for d in predictions
    )

    assert gt_count > 0

    detections = []
    overlaps = {}

    top1 = []
    oracle = []

    for digest, (boxes, scores) in predictions.items():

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
                float(score), digest, idx
            ))

    detections.sort(key=lambda x: -x[0])

    aps = []

    for threshold in AP_IOUS:

        matched = {
            d: np.zeros(
                len(ground_truth[d]),
                dtype=bool
            )
            for d in predictions
        }

        tp = np.zeros(len(detections))

        for i, (_, digest, idx) in enumerate(
            detections
        ):

            if not len(ground_truth[digest]):
                continue

            v = overlaps[digest][idx].copy()

            v[matched[digest]] = -1

            best = int(np.argmax(v))

            if v[best] >= threshold:

                tp[i] = 1

                matched[digest][best] = True

        if not len(tp):

            aps.append(0.0)
            continue

        cumulative_tp = np.cumsum(tp)

        recall = cumulative_tp / gt_count

        precision = cumulative_tp / np.arange(
            1, len(tp) + 1
        )

        envelope = np.maximum.accumulate(
            precision[::-1]
        )[::-1]

        positions = np.searchsorted(
            recall,
            RECALL_POINTS,
            side="left"
        )

        p = np.zeros(101)

        keep = positions < len(envelope)

        p[keep] = envelope[positions[keep]]

        aps.append(float(p.mean()))

    top1 = np.asarray(top1)
    oracle = np.asarray(oracle)

    return {
        "mAP50": aps[0],
        "mAP75": aps[5],
        "mAP50_95": float(np.mean(aps)),
        "mean_top1_iou": float(top1.mean()),
        "mean_oracle_iou": float(oracle.mean()),
        "top1_iou50_rate": float(
            (top1 >= 0.50).mean()
        ),
        "top1_iou75_rate": float(
            (top1 >= 0.75).mean()
        ),
        "output_boxes": len(detections)
    }


# ==================================================
# Fold-specific calibrators and reliability weights
# ==================================================

fold_data = {}
reliability_records = []

for fold in sorted(valid.fold.unique()):

    train_digests = set(
        valid.loc[valid.fold != fold, "sha256"]
    )

    heldout_digests = set(
        valid.loc[valid.fold == fold, "sha256"]
    )

    assert not train_digests & heldout_digests

    current = {
        "heldout": sorted(heldout_digests),
        "predictions": {},
        "reliability": {}
    }

    for model_id in models:

        subset = data[data.model_id == model_id]

        tr = subset[
            subset.sha256.isin(train_digests)
        ]

        va = subset[
            subset.sha256.isin(heldout_digests)
        ]

        assert len(tr) > 0

        beta50 = fit_binary(
            tr, "iou50", "BETA"
        )

        platt75 = fit_binary(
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

        # Model reliability is measured only on
        # the training portion of this CV fold.

        train_predictions = {}

        train_grouped = {
            d: g.sort_values("rank")
            for d, g in tr.groupby("sha256")
        }

        top1_ious = []
        oracle_ious = []

        for digest in sorted(train_digests):

            g = train_grouped.get(digest)

            if g is None:

                boxes = np.empty((0, 4))
                scores = np.empty(0)

                top1 = 0.0
                oracle = 0.0

            else:

                boxes = g[[
                    "x1", "y1", "x2", "y2"
                ]].to_numpy()

                scores = g.raw_confidence.to_numpy()

                top1 = float(g.actual_iou.iloc[0])

                oracle = float(g.actual_iou.max())

            train_predictions[digest] = (
                boxes, scores
            )

            if labels[digest] == 1:

                top1_ious.append(top1)
                oracle_ious.append(oracle)

        train_metrics = evaluate(
            train_predictions
        )

        rel = {
            "MAP": max(
                0.05,
                train_metrics["mAP50_95"]
            ),

            "TOP1": max(
                0.05,
                float(np.mean(top1_ious))
            ),

            "ORACLE": max(
                0.05,
                float(np.mean(oracle_ious))
            ),

            "UNIFORM": 1.0
        }

        current["reliability"][model_id] = rel

        reliability_records.append({
            "fold": int(fold),
            "model_id": model_id,
            **rel
        })

        per_image = {}

        for digest, g in va.groupby("sha256"):

            g = g.sort_values("rank")

            raw = g.raw_confidence.to_numpy()

            p50 = predict_binary(beta50, raw)

            p75 = predict_binary(platt75, raw)

            exp_iou = ir.predict(raw)

            per_image[digest] = {
                "boxes": g[[
                    "x1", "y1", "x2", "y2"
                ]].to_numpy(),

                "RAW": raw,
                "BETA50": p50,
                "PLATT75": p75,
                "EXPECTED": exp_iou,

                "RAW_BETA_25":
                    0.75 * raw + 0.25 * p50,

                "RAW_BETA_50":
                    0.50 * raw + 0.50 * p50,

                "RAW_BETA_75":
                    0.25 * raw + 0.75 * p50,

                "HYBRID":
                    0.50 * raw
                    + 0.25 * p50
                    + 0.25 * p75,

                "BETA_PLATT":
                    0.50 * p50
                    + 0.50 * p75
            }

        current["predictions"][model_id] = per_image

    fold_data[int(fold)] = current

    print(
        f"Fold {fold}: calibrators and weights fitted"
        f" | Held-out images: {len(heldout_digests)}",
        flush=True
    )

pd.DataFrame(reliability_records).to_csv(
    OUT / "fold_model_reliability.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Reliability-aware WBF
# ==================================================

def fuse_image(
    fold,
    digest,
    members,
    score_mode,
    coordinate_mode,
    reliability_mode,
    architecture_balance,
    consensus_power,
    floor,
    fusion_iou,
    topk
):

    info = fold_data[fold]

    weights = np.asarray([
        info["reliability"][m][reliability_mode]
        for m in members
    ], dtype=float)

    if architecture_balance:

        families = [
            architecture[m] for m in members
        ]

        for family in set(families):

            idx = np.array([
                i for i, value in enumerate(families)
                if value == family
            ])

            weights[idx] /= weights[idx].sum()

    weights /= weights.sum()

    boxes = []
    rank_scores = []
    coordinate_scores = []
    model_ids = []

    for i, model_id in enumerate(members):

        item = info["predictions"][model_id].get(
            digest
        )

        if item is None:
            continue

        # Candidate admission always uses raw scores,
        # making input floors comparable.

        keep = np.flatnonzero(
            item["RAW"] >= floor
        )[:topk]

        boxes.extend(item["boxes"][keep])

        rank_scores.extend(
            item[score_mode][keep]
        )

        if coordinate_mode == "UNIFORM":

            coordinate_scores.extend(
                np.ones(len(keep))
            )

        else:

            coordinate_scores.extend(
                item[coordinate_mode][keep]
            )

        model_ids.extend([i] * len(keep))

    boxes = np.asarray(
        boxes, dtype=float
    ).reshape(-1, 4)

    scores = np.asarray(rank_scores, dtype=float)

    coords = np.asarray(
        coordinate_scores, dtype=float
    )

    ids = np.asarray(model_ids, dtype=int)

    if not len(boxes):

        return boxes, scores

    order = np.argsort(
        -scores, kind="stable"
    )

    clusters = []

    for idx in order:

        b = boxes[idx]
        s = float(scores[idx])
        m = int(ids[idx])

        cw = max(
            EPS,
            float(coords[idx]) * weights[m]
        )

        eligible = [
            j for j, c in enumerate(clusters)
            if m not in c["members"]
        ]

        chosen = None

        if eligible:

            fused_boxes = np.asarray([
                clusters[j]["box"]
                for j in eligible
            ])

            overlap = iou_matrix(
                b.reshape(1, 4),
                fused_boxes
            )[0]

            j = int(np.argmax(overlap))

            if overlap[j] >= fusion_iou:

                chosen = eligible[j]

        if chosen is None:

            clusters.append({
                "box": b.copy(),
                "coordinate_sum": b * cw,
                "coordinate_weight": cw,
                "weighted_score": s * weights[m],
                "support": weights[m],
                "members": {m}
            })

        else:

            c = clusters[chosen]

            c["coordinate_sum"] += b * cw

            c["coordinate_weight"] += cw

            c["box"] = (
                c["coordinate_sum"]
                / c["coordinate_weight"]
            )

            c["weighted_score"] += s * weights[m]

            c["support"] += weights[m]

            c["members"].add(m)

    output_boxes = np.asarray([
        c["box"] for c in clusters
    ]).reshape(-1, 4)

    output_scores = []

    for c in clusters:

        active_mean = (
            c["weighted_score"] / c["support"]
        )

        score = (
            active_mean
            * c["support"] ** consensus_power
        )

        output_scores.append(score)

    output_scores = np.asarray(output_scores)

    order = np.argsort(
        -output_scores, kind="stable"
    )

    return (
        output_boxes[order],
        output_scores[order]
    )


# ==================================================
# Exploratory OOF configuration search
# ==================================================

SELECTED_COMBINATIONS = [
    "MIX_C_ORACLE_4",
    "MIX_D_V5_BEST_ARCH",
    "MIX_E_V5_C",
    "MIX_F_TOP8_MAP",
    "MIX_G_V4_V5_C",
    "MIX_H_ALL_V5",
    "MIX_J_ALL24"
]

SCORE_MODES = [
    "RAW",
    "BETA50",
    "PLATT75",
    "EXPECTED",
    "RAW_BETA_25",
    "RAW_BETA_50",
    "RAW_BETA_75",
    "HYBRID",
    "BETA_PLATT"
]

# Controlled initial grid, not a fully exhaustive
# Cartesian product of every possible parameter.

profiles = []

for score_mode in SCORE_MODES:

    profiles.append((
        score_mode, "RAW", "UNIFORM", False, 1.0
    ))

    profiles.append((
        score_mode, score_mode, "UNIFORM", False, 1.0
    ))

    profiles.append((
        score_mode, "RAW", "MAP", False, 1.0
    ))

    profiles.append((
        score_mode, "EXPECTED", "TOP1", True, 1.0
    ))

for reliability_mode in [
    "UNIFORM", "MAP", "TOP1", "ORACLE"
]:

    for balanced in [False, True]:

        for consensus in [0.0, 0.5, 1.0, 1.5]:

            profiles.append((
                "HYBRID",
                "HYBRID",
                reliability_mode,
                balanced,
                consensus
            ))

profiles = list(dict.fromkeys(profiles))

GEOMETRY = [
    (0.01, 0.30, 10),
    (0.01, 0.50, 10),
    (0.05, 0.50, 10),
    (0.01, 0.50, 3)
]

total_configs = (
    len(SELECTED_COMBINATIONS)
    * len(profiles)
    * len(GEOMETRY)
)

print("\nModel combinations:", len(SELECTED_COMBINATIONS))
print("Reliability profiles:", len(profiles))
print("Geometry profiles:", len(GEOMETRY))
print("Total configurations:", total_configs)

results = []

best_score = -1.0
best_config = None
best_predictions = None

for name in SELECTED_COMBINATIONS:

    members = combinations[name]

    current_results = []

    print(
        f"\n{name}: {len(members)} models",
        flush=True
    )

    for profile, geometry in product(
        profiles, GEOMETRY
    ):

        score_mode, coordinate_mode, rel_mode, balanced, consensus = (
            profile
        )

        floor, fusion_iou, topk = geometry

        predictions = {}

        for fold, info in fold_data.items():

            for digest in info["heldout"]:

                predictions[digest] = fuse_image(
                    fold,
                    digest,
                    members,
                    score_mode,
                    coordinate_mode,
                    rel_mode,
                    balanced,
                    consensus,
                    floor,
                    fusion_iou,
                    topk
                )

        assert set(predictions) == set(digests)

        result = {
            "combination": name,
            "models": ";".join(members),
            "model_count": len(members),

            "score_mode": score_mode,
            "coordinate_mode": coordinate_mode,
            "reliability_mode": rel_mode,

            "architecture_balance": balanced,
            "consensus_power": consensus,

            "input_threshold": floor,
            "fusion_iou": fusion_iou,
            "topk_per_model": topk,

            **evaluate(predictions)
        }

        results.append(result)
        current_results.append(result)

        if result["mAP50_95"] > best_score:

            best_score = result["mAP50_95"]

            best_config = result.copy()

            best_predictions = predictions

    current = pd.DataFrame(current_results)

    best = current.loc[
        current.mAP50_95.idxmax()
    ]

    print(
        f"Best mAP50: {best.mAP50:.4f}"
        f" | mAP50-95: {best.mAP50_95:.4f}"
        f" | Top1 IoU: {best.mean_top1_iou:.4f}"
        f" | Completed: {len(results)}/{total_configs}",
        flush=True
    )

    pd.DataFrame(results).to_csv(
        OUT / "reliability_fusion_results.csv",
        index=False,
        encoding="utf-8-sig"
    )


# ==================================================
# Final reports
# ==================================================

df = pd.DataFrame(results).sort_values(
    "mAP50_95",
    ascending=False
)

assert len(df) == total_configs

df.to_csv(
    OUT / "reliability_fusion_results.csv",
    index=False,
    encoding="utf-8-sig"
)

best_by_combo = df.groupby(
    "combination", sort=False
).head(1)

best_by_score = df.groupby(
    "score_mode", sort=False
).head(1)

best_by_combo.to_csv(
    OUT / "best_by_combination.csv",
    index=False,
    encoding="utf-8-sig"
)

best_by_score.to_csv(
    OUT / "best_by_score_mode.csv",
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

    for digest, (boxes, scores) in best_predictions.items():

        f.write(
            json.dumps({
                "sha256": digest,
                "fold": int(fold_map[digest]),
                "boxes": boxes.tolist(),
                "scores": scores.tolist(),
                "coordinate_frame": "NORMALIZED_XYXY"
            }) + "\n"
        )

columns = [
    "combination",
    "score_mode",
    "coordinate_mode",
    "reliability_mode",
    "architecture_balance",
    "consensus_power",
    "mAP50",
    "mAP75",
    "mAP50_95",
    "mean_top1_iou"
]

print("\nTOP 10 RELIABILITY CONFIGURATIONS")

print(
    df[columns].head(10)
    .round(4).to_string(index=False)
)

print("\nBEST BY MODEL COMBINATION")

print(
    best_by_combo[[
        "combination",
        "model_count",
        "mAP50",
        "mAP50_95",
        "mean_top1_iou"
    ]].round(4).to_string(index=False)
)

print("\nBEST BY SCORE MODE")

print(
    best_by_score[[
        "score_mode",
        "combination",
        "mAP50",
        "mAP75",
        "mAP50_95",
        "mean_top1_iou"
    ]].round(4).to_string(index=False)
)

baseline_map = 0.4089611957587792

single_map = 0.3938620826592952

report = {
    "status": "RELIABILITY_FUSION_COMPLETE",
    "group": GROUP,
    "images": len(valid),
    "cv_folds": len(fold_data),

    "evaluated_configurations": len(df),

    "best_configuration": best_config,

    "single_model_mAP50_95": single_map,

    "baseline_wbf_mAP50_95": baseline_map,

    "gain_over_single_percentage_points":
        100 * (best_score - single_map),

    "gain_over_baseline_percentage_points":
        100 * (best_score - baseline_map),

    "fold_specific_calibrators": True,

    "fold_specific_reliability_weights": True,

    "configuration_search_on_oof_results": True,

    "independent_nested_selection_evaluation": False,

    "final_component_frozen": False,

    "anatomy_used": False,
    "gradcam_used": False,

    "test_images_used": False,

    "new_gpu_inference": False,

    "new_neural_network_training": False,

    "runtime_seconds":
        time.perf_counter() - started
}

(OUT / "reliability_fusion_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

