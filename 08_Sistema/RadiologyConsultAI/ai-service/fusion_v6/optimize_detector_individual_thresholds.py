import json
import hashlib
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold

EXP = Path(__file__).resolve().parent

ROOT = EXP / "results/detector_mix_v1"
VAL = ROOT / "validation_final"
EVAL = ROOT / "individual_evaluation"
CACHE = ROOT / "inference/model_predictions"
OUT = ROOT / "individual_threshold_optimization"

OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261216
FOLDS = 5

THRESHOLDS = np.unique(
    np.concatenate([
        np.arange(0.001, 0.051, 0.005),
        np.arange(0.05, 0.951, 0.01),
        np.array([0.25, 0.50, 0.95, 0.99])
    ]).round(6)
)

OBJECTIVES = [
    "MAX_F1",
    "MAX_BALANCED_ACCURACY",
    "MAX_DETECTION_F1",
    "SENSITIVITY_90"
]

print("=" * 90)
print("DETECTOR MIX - INDIVIDUAL THRESHOLD OPTIMIZATION")
print("=" * 90)

print("Threshold candidates:", len(THRESHOLDS))
print("CV folds:", FOLDS)
print("Random seed:", SEED)

def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


lock = json.loads(
    (VAL / "_FROZEN.json")
    .read_text(encoding="utf-8-sig")
)

assert lock["status"] == "FROZEN"

frozen_hash = sha256_file(
    VAL / "_FROZEN.json"
)

registry = pd.read_csv(
    ROOT / "registry/detector_model_registry.csv",
    dtype=str
).fillna("")

registry_map = registry.set_index(
    "model_id"
).to_dict("index")

details = pd.read_csv(
    EVAL / "all_individual_case_metrics.csv"
)

assert len(details) == 55460

def div(a, b):

    return float(a / b) if b else 0.0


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

    wh = np.maximum(
        right - left, 0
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


def gt_boxes(row):

    a = np.asarray(
        json.loads(row.evaluation_boxes_json),
        dtype=float
    ).reshape(-1, 4)

    if not len(a):
        return a

    result = np.empty_like(a)

    result[:, 0] = (
        a[:, 0] - a[:, 2] / 2
    ) * int(row.width)

    result[:, 1] = (
        a[:, 1] - a[:, 3] / 2
    ) * int(row.height)

    result[:, 2] = (
        a[:, 0] + a[:, 2] / 2
    ) * int(row.width)

    result[:, 3] = (
        a[:, 1] + a[:, 3] / 2
    ) * int(row.height)

    return result


# ==================================================
# Prediction cache.
# ==================================================

cache = {}

for model_id in registry.model_id:

    path = CACHE / f"{model_id}.jsonl"

    values = {}

    with path.open(encoding="utf-8") as f:

        for line in f:

            row = json.loads(line)

            assert row["model_id"] == model_id

            assert (
                row["config"]["frozen_validation_sha256"]
                == frozen_hash
            )

            assert (
                row["config"]["checkpoint_sha256"]
                == registry_map[model_id]["checkpoint_sha256"]
            )

            assert row["sha256"] not in values

            values[row["sha256"]] = (
                np.asarray(
                    row["boxes"],
                    dtype=float
                ).reshape(-1, 4),

                np.asarray(
                    row["scores"],
                    dtype=float
                )
            )

    cache[model_id] = values

assert sum(map(len, cache.values())) == 33285


# ==================================================
# Patient grouping.
# Unknown patients remain separate image groups.
# ==================================================

def patient_groups(frame):

    parent = {}

    def find(x):

        parent.setdefault(x, x)

        if parent[x] != x:
            parent[x] = find(parent[x])

        return parent[x]

    def union(a, b):

        a = find(a)
        b = find(b)

        if a != b:
            parent[max(a, b)] = min(a, b)

    for row in frame.itertuples(index=False):

        identity = "IMG:" + row.image_identity

        find(identity)

        patients = [
            p for p in row.patients.split(";")
            if p
        ]

        for patient in patients:

            union(
                identity,
                "PAT:" + patient
            )

    return np.array([
        find("IMG:" + x)
        for x in frame.image_identity
    ])


# ==================================================
# Precompute detection TP/FP at all thresholds.
# ==================================================

def build_detection_arrays(frame, model_id):

    n = len(frame)
    k = len(THRESHOLDS)

    tp = np.zeros((n, k), dtype=np.int32)
    fp = np.zeros((n, k), dtype=np.int32)
    fn = np.zeros((n, k), dtype=np.int32)

    max_scores = np.zeros(n)

    for i, row in enumerate(
        frame.itertuples(index=False)
    ):

        gt = gt_boxes(row)

        boxes, scores = cache[model_id][
            row.sha256
        ]

        order = np.argsort(
            -scores, kind="stable"
        )

        boxes = boxes[order]
        scores = scores[order]

        if len(scores):
            max_scores[i] = scores[0]

        ious = iou_matrix(boxes, gt)

        matched = np.zeros(
            len(gt), dtype=bool
        )

        flags = np.zeros(
            len(scores),
            dtype=np.int32
        )

        for j in range(len(scores)):

            if not len(gt):
                continue

            v = ious[j].copy()
            v[matched] = -1

            best = int(np.argmax(v))

            if v[best] >= 0.50:

                flags[j] = 1
                matched[best] = True

        cumulative_tp = np.concatenate([
            [0],
            np.cumsum(flags)
        ])

        counts = np.searchsorted(
            -scores,
            -THRESHOLDS,
            side="right"
        )

        tp[i] = cumulative_tp[counts]
        fp[i] = counts - tp[i]
        fn[i] = len(gt) - tp[i]

    return max_scores, tp, fp, fn


def metric_arrays(y, scores, dtp, dfp, dfn, indices):

    yy = y[indices, None]

    pred = (
        scores[indices, None]
        >= THRESHOLDS[None, :]
    )

    tp = ((yy == 1) & pred).sum(axis=0)
    tn = ((yy == 0) & ~pred).sum(axis=0)
    fp = ((yy == 0) & pred).sum(axis=0)
    fn = ((yy == 1) & ~pred).sum(axis=0)

    def ratio(a, b):

        return np.divide(
            a, b,
            out=np.zeros_like(a, dtype=float),
            where=b > 0
        )

    sens = ratio(tp, tp + fn)
    spec = ratio(tn, tn + fp)
    prec = ratio(tp, tp + fp)

    f1 = ratio(
        2 * tp,
        2 * tp + fp + fn
    )

    detection_tp = dtp[indices].sum(axis=0)
    detection_fp = dfp[indices].sum(axis=0)
    detection_fn = dfn[indices].sum(axis=0)

    detection_f1 = ratio(
        2 * detection_tp,
        2 * detection_tp
        + detection_fp
        + detection_fn
    )

    return {
        "f1": f1,
        "sensitivity": sens,
        "specificity": spec,
        "balanced_accuracy": (sens + spec) / 2,
        "detection_f1": detection_f1,
        "precision": prec
    }


def select_threshold(metrics, objective):

    if objective == "MAX_F1":

        primary = metrics["f1"]

    elif objective == "MAX_BALANCED_ACCURACY":

        primary = metrics[
            "balanced_accuracy"
        ]

    elif objective == "MAX_DETECTION_F1":

        primary = metrics["detection_f1"]

    else:

        eligible = (
            metrics["sensitivity"] >= 0.90
        )

        if eligible.any():

            primary = np.where(
                eligible,
                metrics["specificity"],
                -1
            )

        else:

            primary = metrics["sensitivity"]

    # Deterministic tie-breaking:
    # primary objective, F1, specificity,
    # then threshold closest to 0.25.

    order = np.lexsort((
        -np.abs(THRESHOLDS - 0.25),
        metrics["specificity"],
        metrics["f1"],
        primary
    ))

    return int(order[-1])


def summarize(y, predicted, tp, fp, fn):

    ctp = int(
        ((y == 1) & predicted).sum()
    )

    ctn = int(
        ((y == 0) & ~predicted).sum()
    )

    cfp = int(
        ((y == 0) & predicted).sum()
    )

    cfn = int(
        ((y == 1) & ~predicted).sum()
    )

    sens = div(ctp, ctp + cfn)
    spec = div(ctn, ctn + cfp)

    tp = int(tp.sum())
    fp = int(fp.sum())
    fn = int(fn.sum())

    return {
        "accuracy": div(
            ctp + ctn, len(y)
        ),

        "sensitivity": sens,
        "specificity": spec,

        "precision": div(
            ctp, ctp + cfp
        ),

        "f1": div(
            2 * ctp,
            2 * ctp + cfp + cfn
        ),

        "balanced_accuracy":
            (sens + spec) / 2,

        "tp": ctp,
        "tn": ctn,
        "fp": cfp,
        "fn": cfn,

        "detection_tp": tp,
        "detection_fp": fp,
        "detection_fn": fn,

        "detection_precision":
            div(tp, tp + fp),

        "detection_recall":
            div(tp, tp + fn),

        "detection_f1": div(
            2 * tp,
            2 * tp + fp + fn
        )
    }


results = []
fold_results = []
oof_results = []
fold_assignments = []
full_curves = []

# ==================================================
# Grouped cross-validation.
# ==================================================

for group, config in lock[
    "comparison_groups"
].items():

    path = Path(config["path"])

    assert sha256_file(path) == config["sha256"]

    frame = pd.read_csv(
        path, dtype=str
    ).fillna("")

    y = frame.class_id.astype(int).to_numpy()

    pg = patient_groups(frame)

    splitter = StratifiedGroupKFold(
        n_splits=FOLDS,
        shuffle=True,
        random_state=SEED
    )

    splits = list(
        splitter.split(frame, y, pg)
    )

    fold_index = np.full(
        len(frame), -1, dtype=int
    )

    for fold, (tr, va) in enumerate(
        splits, 1
    ):

        assert not (
            set(pg[tr]) & set(pg[va])
        )

        assert len(np.unique(y[tr])) == 2
        assert len(np.unique(y[va])) == 2

        assert np.all(
            fold_index[va] == -1
        )

        fold_index[va] = fold

    assert np.all(fold_index > 0)

    for i, row in enumerate(
        frame.itertuples(index=False)
    ):

        fold_assignments.append({
            "group": group,
            "sha256": row.sha256,
            "patient_group": pg[i],
            "fold": int(fold_index[i]),
            "label": int(y[i])
        })

    print(
        f"\n{group}: "
        f"{len(frame)} images | "
        f"{len(config['models'])} models",
        flush=True
    )

    all_indices = np.arange(
        len(frame)
    )

    for model_id in config["models"]:

        scores, dtp, dfp, dfn = (
            build_detection_arrays(
                frame, model_id
            )
        )

        full_metrics = metric_arrays(
            y, scores,
            dtp, dfp, dfn,
            all_indices
        )

        for k, threshold in enumerate(
            THRESHOLDS
        ):

            full_curves.append({
                "group": group,
                "model_id": model_id,
                "threshold": float(threshold),

                **{
                    name: float(values[k])
                    for name, values
                    in full_metrics.items()
                }
            })

        train_fold_metrics = [
            metric_arrays(
                y, scores,
                dtp, dfp, dfn,
                tr
            )
            for tr, va in splits
        ]

        for objective in OBJECTIVES:

            predicted = np.zeros(
                len(frame), dtype=bool
            )

            oof_tp = np.zeros(
                len(frame), dtype=int
            )

            oof_fp = np.zeros(
                len(frame), dtype=int
            )

            oof_fn = np.zeros(
                len(frame), dtype=int
            )

            used_thresholds = np.zeros(
                len(frame)
            )

            selected = []
            feasible_folds = 0

            for fold, (tr, va) in enumerate(
                splits, 1
            ):

                m = train_fold_metrics[fold - 1]

                k = select_threshold(
                    m, objective
                )

                threshold = float(
                    THRESHOLDS[k]
                )

                selected.append(threshold)

                if m["sensitivity"][k] >= 0.90:
                    feasible_folds += 1

                predicted[va] = (
                    scores[va] >= threshold
                )

                used_thresholds[va] = threshold

                oof_tp[va] = dtp[va, k]
                oof_fp[va] = dfp[va, k]
                oof_fn[va] = dfn[va, k]

                fm = summarize(
                    y[va],
                    predicted[va],
                    oof_tp[va],
                    oof_fp[va],
                    oof_fn[va]
                )

                fold_results.append({
                    "group": group,
                    "model_id": model_id,
                    "objective": objective,
                    "fold": fold,
                    "train_images": len(tr),
                    "validation_images": len(va),
                    "threshold": threshold,
                    "train_sensitivity": float(
                        m["sensitivity"][k]
                    ),
                    **fm
                })

            final_k = select_threshold(
                full_metrics,
                objective
            )

            final_threshold = float(
                THRESHOLDS[final_k]
            )

            m = summarize(
                y, predicted,
                oof_tp, oof_fp, oof_fn
            )

            results.append({
                "group": group,
                "model_id": model_id,
                "objective": objective,
                "images": len(frame),

                "mean_fold_threshold":
                    float(np.mean(selected)),

                "std_fold_threshold":
                    float(np.std(selected)),

                "full_valid_refit_threshold":
                    final_threshold,

                "train_folds_sensitivity90_met":
                    feasible_folds,

                "full_valid_refit_sensitivity":
                    float(
                        full_metrics[
                            "sensitivity"
                        ][final_k]
                    ),

                **m
            })

            for i, row in enumerate(
                frame.itertuples(index=False)
            ):

                oof_results.append({
                    "group": group,
                    "model_id": model_id,
                    "objective": objective,
                    "sha256": row.sha256,
                    "fold": int(fold_index[i]),
                    "label": int(y[i]),
                    "score": float(scores[i]),
                    "threshold": float(
                        used_thresholds[i]
                    ),
                    "prediction": int(
                        predicted[i]
                    ),
                    "detection_tp": int(oof_tp[i]),
                    "detection_fp": int(oof_fp[i]),
                    "detection_fn": int(oof_fn[i])
                })

    print("Group optimization: COMPLETE")

# ==================================================
# Save complete local results.
# ==================================================

df = pd.DataFrame(results)

assert len(df) == 141 * len(OBJECTIVES)

df.to_csv(
    OUT / "all_oof_threshold_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(fold_results).to_csv(
    OUT / "all_fold_threshold_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(oof_results).to_csv(
    OUT / "all_oof_case_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(fold_assignments).to_csv(
    OUT / "validation_fold_assignments.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(full_curves).to_csv(
    OUT / "full_valid_threshold_curves.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Compact terminal summary.
# ==================================================

modern = df[
    df.group == "MODERN_24"
]

for objective in OBJECTIVES:

    current = modern[
        modern.objective == objective
    ]

    sort_col = {
        "MAX_F1": "f1",
        "MAX_BALANCED_ACCURACY":
            "balanced_accuracy",
        "MAX_DETECTION_F1":
            "detection_f1",
        "SENSITIVITY_90":
            "sensitivity"
    }[objective]

    top = current.sort_values(
        [sort_col, "f1"],
        ascending=False
    ).head(5)

    print("\nMODERN_24 -", objective)

    print(
        top[[
            "model_id",
            "full_valid_refit_threshold",
            "std_fold_threshold",
            "sensitivity",
            "specificity",
            "f1",
            "detection_f1"
        ]].round(4).to_string(index=False)
    )

print("\nBEST OOF F1 IN EACH GROUP")

f1_df = df[
    df.objective == "MAX_F1"
]

best = f1_df.loc[
    f1_df.groupby("group").f1.idxmax()
]

print(
    best[[
        "group",
        "model_id",
        "full_valid_refit_threshold",
        "accuracy",
        "sensitivity",
        "specificity",
        "f1"
    ]].round(4).to_string(index=False)
)

report = {
    "status": "INDIVIDUAL_THRESHOLD_OPTIMIZATION_COMPLETE",
    "models": 47,
    "validation_groups": 7,
    "cv_folds": FOLDS,
    "threshold_candidates": len(THRESHOLDS),
    "objectives": OBJECTIVES,
    "model_group_evaluations": 141,
    "oof_metric_records": len(df),
    "fold_metric_records": len(fold_results),
    "oof_case_records": len(oof_results),
    "patient_group_overlap_between_folds": 0,
    "unknown_patients_grouped_by_image_identity": True,
    "patient_independence_fully_verified": False,
    "full_valid_refit_thresholds_saved": True,
    "thresholds_frozen": False,
    "test_images_used": False,
    "new_gpu_inference_performed": False,
    "new_training_performed": False
}

(OUT / "threshold_optimization_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

