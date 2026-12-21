import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    brier_score_loss,
    log_loss
)

EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/classifier_mix_v1"

VALID = ROOT / "optimization_validation"
INF = ROOT / "inference_corrected"
STAGE1 = ROOT / "optimization_stage1"
OUT = ROOT / "optimization_stage2"

OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261215
EPS = 1e-6

TARGET_GROUPS = {
    "MODERN20",
    "MODERN_HETEROGENEOUS",
    "V4",
    "V5",
    "V4_HETEROGENEOUS",
    "V5_HETEROGENEOUS"
}

THRESHOLDS = np.unique(
    np.r_[np.arange(0.10, 0.901, 0.02), 0.5]
)


def sha(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def clip(p):
    return np.clip(p, EPS, 1 - EPS)


def normalize(w):

    w = np.maximum(
        np.asarray(w, dtype=float), 0
    )

    if w.sum() <= EPS:
        return np.ones(len(w)) / len(w)

    return w / w.sum()


lock_path = VALID / "_FROZEN.json"

lock = json.loads(
    lock_path.read_text(encoding="utf-8-sig")
)

assert lock["status"] == "FROZEN"

pred_path = INF / "all_classifier_predictions.csv"

assert sha(pred_path) == (
    lock["prediction_registry_sha256"]
)

predictions = pd.read_csv(pred_path)

assert len(predictions) == 34833

assert not predictions.duplicated(
    ["model_id", "sha256"]
).any()

inventory = pd.read_csv(
    ROOT / "inventory/classifier_model_inventory.csv"
).set_index("model_id")

previous_oof = pd.read_csv(
    STAGE1 / "stage1_oof_predictions.csv"
)

previous_metrics = pd.read_csv(
    STAGE1 / "stage1_oof_metrics.csv"
)


# ==================================================
# Metrics
# ==================================================

def ece(y, p, bins=10):

    edges = np.linspace(0, 1, bins + 1)

    index = np.minimum(
        np.searchsorted(edges, p, side="right") - 1,
        bins - 1
    )

    value = 0.0

    for b in range(bins):

        mask = index == b

        if mask.any():

            value += mask.mean() * abs(
                y[mask].mean() - p[mask].mean()
            )

    return float(value)


def metrics(y, p, h):

    p = clip(p)

    tn, fp, fn, tp = confusion_matrix(
        y, h, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(y, h),
        "balanced_accuracy":
            balanced_accuracy_score(y, h),
        "sensitivity": tp / max(1, tp + fn),
        "specificity": tn / max(1, tn + fp),
        "precision":
            precision_score(y, h, zero_division=0),
        "f1": f1_score(y, h, zero_division=0),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc_ap": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "ece": ece(y, p),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


def best_threshold(y, p):

    h = p[None, :] >= THRESHOLDS[:, None]

    positive = y[None, :] == 1
    negative = ~positive

    tp = (h & positive).sum(axis=1)
    fp = (h & negative).sum(axis=1)
    fn = ((~h) & positive).sum(axis=1)
    tn = ((~h) & negative).sum(axis=1)

    f1 = (
        2 * tp /
        np.maximum(1, 2 * tp + fp + fn)
    )

    sens = tp / max(1, int(y.sum()))
    spec = tn / max(1, int((y == 0).sum()))

    ranking = np.lexsort((
        -np.abs(THRESHOLDS - 0.5),
        (sens + spec) / 2,
        sens,
        f1
    ))

    return float(THRESHOLDS[ranking[-1]])


# ==================================================
# Connected patient groups
# ==================================================

def patient_groups(frame):

    parent = list(range(len(frame)))

    def find(i):

        while parent[i] != i:

            parent[i] = parent[parent[i]]
            i = parent[i]

        return i

    def union(a, b):

        a, b = find(a), find(b)

        if a != b:
            parent[b] = a

    seen = {}

    for i, row in enumerate(
        frame.itertuples(index=False)
    ):

        patient = (
            "" if pd.isna(row.patients)
            else str(row.patients)
        )

        tokens = [
            "PATIENT:" + p.strip().lower()
            for p in patient.split(";")
            if p.strip()
        ]

        tokens.append(
            "IDENTITY:" + str(row.image_identity)
        )

        for token in tokens:

            if token in seen:
                union(i, seen[token])
            else:
                seen[token] = i

    return np.array([
        find(i) for i in range(len(frame))
    ])


# ==================================================
# Calibration
# ==================================================

def fit_calibrator(y, z, method):

    z = np.asarray(z, dtype=float)

    if method == "RAW":
        return lambda x: expit(x)

    if method == "TEMPERATURE":

        result = minimize_scalar(
            lambda t: log_loss(
                y,
                clip(expit(z / np.exp(t))),
                labels=[0, 1]
            ),
            bounds=(-3, 3),
            method="bounded"
        )

        temperature = float(np.exp(result.x))

        return lambda x: expit(x / temperature)

    if method == "PLATT":

        model = LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=SEED
        )

        model.fit(
            z.reshape(-1, 1), y
        )

        return lambda x: model.predict_proba(
            np.asarray(x).reshape(-1, 1)
        )[:, 1]

    if method == "ISOTONIC":

        model = IsotonicRegression(
            y_min=EPS,
            y_max=1 - EPS,
            out_of_bounds="clip"
        )

        model.fit(z, y)

        return lambda x: model.predict(x)

    raise ValueError(method)


def apply_calibrators(y, z, target, method):

    calibrated = []

    for i in range(z.shape[1]):

        transform = fit_calibrator(
            y, z[:, i], method
        )

        calibrated.append(
            clip(transform(target[:, i]))
        )

    return np.column_stack(calibrated)


def inner_calibration(y, z, groups, method):

    if method == "RAW":
        return clip(expit(z))

    result = np.full(
        z.shape, np.nan, dtype=float
    )

    splitter = StratifiedGroupKFold(
        n_splits=3,
        shuffle=True,
        random_state=SEED
    )

    for fit, evaluate in splitter.split(
        z, y, groups
    ):

        assert not (
            set(groups[fit])
            & set(groups[evaluate])
        )

        assert len(np.unique(y[fit])) == 2

        result[evaluate] = apply_calibrators(
            y[fit],
            z[fit],
            z[evaluate],
            method
        )

    assert np.isfinite(result).all()

    return result


# ==================================================
# Voting weights
# ==================================================

def optimize_weights(y, p, mode):

    n = p.shape[1]

    initial = np.ones(n) / n

    def combine(w):

        if mode == "LOGIT":
            return expit(logit(clip(p)) @ w)

        return clip(p @ w)

    def objective(w):

        q = clip(combine(w))

        loss = log_loss(
            y, q, labels=[0, 1]
        )

        regularization = (
            0.02 * np.sum(
                (w - initial) ** 2
            )
        )

        return loss + regularization

    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(0, 1)] * n,
        constraints=[{
            "type": "eq",
            "fun": lambda w: w.sum() - 1
        }],
        options={
            "maxiter": 300,
            "ftol": 1e-9
        }
    )

    if not result.success:
        return initial, False

    return normalize(result.x), True


def architecture_weights(members):

    architectures = [
        inventory.loc[m, "architecture"]
        for m in members
    ]

    counts = {
        a: architectures.count(a)
        for a in set(architectures)
    }

    return normalize([
        1 / counts[a]
        for a in architectures
    ])


def architecture_matrix(p, members):

    architectures = sorted({
        inventory.loc[m, "architecture"]
        for m in members
    })

    values = []

    for a in architectures:

        indices = [
            i for i, m in enumerate(members)
            if inventory.loc[
                m, "architecture"
            ] == a
        ]

        values.append(
            p[:, indices].mean(axis=1)
        )

    return np.column_stack(values), architectures


def build_methods(y, p, members):

    n = p.shape[1]

    auc = np.array([
        roc_auc_score(y, p[:, i])
        for i in range(n)
    ])

    f1 = np.array([
        f1_score(
            y,
            p[:, i] >= best_threshold(y, p[:, i]),
            zero_division=0
        )
        for i in range(n)
    ])

    brier = np.array([
        brier_score_loss(y, p[:, i])
        for i in range(n)
    ])

    soft_w, soft_success = optimize_weights(
        y, p, "SOFT"
    )

    logit_w, logit_success = optimize_weights(
        y, p, "LOGIT"
    )

    a_matrix, architecture_names = (
        architecture_matrix(p, members)
    )

    aw, arch_success = optimize_weights(
        y, a_matrix, "SOFT"
    )

    arch_optimized = np.zeros(n)

    for i, a in enumerate(architecture_names):

        indices = [
            j for j, m in enumerate(members)
            if inventory.loc[
                m, "architecture"
            ] == a
        ]

        arch_optimized[indices] = (
            aw[i] / len(indices)
        )

    return [
        ("EQUAL_SOFT", "SOFT",
         np.ones(n) / n, True),

        ("EQUAL_LOGIT", "LOGIT",
         np.ones(n) / n, True),

        ("AUC_WEIGHTED", "SOFT",
         normalize(np.maximum(auc - 0.5, 0) ** 2),
         True),

        ("F1_WEIGHTED", "SOFT",
         normalize(f1 ** 2), True),

        ("BRIER_WEIGHTED", "SOFT",
         normalize(1 / np.maximum(brier, EPS)),
         True),

        ("ARCH_BALANCED", "SOFT",
         architecture_weights(members), True),

        ("OPTIMIZED_SOFT", "SOFT",
         soft_w, soft_success),

        ("OPTIMIZED_LOGIT", "LOGIT",
         logit_w, logit_success),

        ("ARCH_OPTIMIZED", "SOFT",
         normalize(arch_optimized), arch_success)
    ]


def vote(p, mode, weights):

    if mode == "LOGIT":

        return clip(
            expit(logit(clip(p)) @ weights)
        )

    return clip(p @ weights)


# ==================================================
# Main experiment
# ==================================================

print("=" * 80)
print("CLASSIFIER MIX - OPTIMIZATION STAGE 2")
print("=" * 80)

fold_records = []
oof_records = []
weight_records = []
summary_records = []
fold_changes = []
optimization_failures = 0

for entry in lock["optimization_manifests"]:

    group = entry["group"]

    if group not in TARGET_GROUPS:
        continue

    members = entry["models"]

    path = Path(entry["path"])

    assert sha(path) == entry["sha256"]

    truth = pd.read_csv(path)

    ids = truth.sha256.tolist()
    y = truth.label.to_numpy(dtype=int)

    patient_ids = patient_groups(truth)

    subset = predictions[
        predictions.model_id.isin(members)
        & predictions.sha256.isin(ids)
    ]

    assert len(subset) == len(ids) * len(members)

    check = subset.merge(
        truth[["sha256", "label"]],
        on="sha256",
        suffixes=("_pred", "_truth")
    )

    assert (
        check.label_pred == check.label_truth
    ).all()

    P = subset.pivot(
        index="sha256",
        columns="model_id",
        values="probability"
    ).reindex(
        index=ids,
        columns=members
    ).to_numpy()

    Z = subset.pivot(
        index="sha256",
        columns="model_id",
        values="logit"
    ).reindex(
        index=ids,
        columns=members
    ).to_numpy()

    assert np.isfinite(Z).all()

    # Reuse Stage 1 folds when patient grouping permits.
    old = previous_oof[
        (previous_oof.group == group)
        & (
            previous_oof.family
            == "FIXED_ALL_SOFT_050"
        )
    ].set_index("sha256")

    assert old.index.is_unique

    fold_ids = old.loc[ids, "fold"].to_numpy()

    splits = []

    for fold in sorted(np.unique(fold_ids)):

        fit = np.flatnonzero(fold_ids != fold)
        evaluate = np.flatnonzero(fold_ids == fold)

        splits.append((fit, evaluate))

    valid_old_folds = all(
        not (
            set(patient_ids[fit])
            & set(patient_ids[evaluate])
        )
        and len(np.unique(y[fit])) == 2
        and len(np.unique(y[evaluate])) == 2
        for fit, evaluate in splits
    )

    if not valid_old_folds:

        splitter = StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=SEED
        )

        splits = list(
            splitter.split(P, y, patient_ids)
        )

    fold_changes.append({
        "group": group,
        "stage1_folds_reused": valid_old_folds
    })

    print(
        f"\n{group}: {len(members)} models | "
        f"{len(y)} images | {len(splits)} folds",
        flush=True
    )

    group_oof = []

    for fold, (fit, evaluate) in enumerate(
        splits, 1
    ):

        assert not (
            set(patient_ids[fit])
            & set(patient_ids[evaluate])
        )

        assert len(np.unique(y[fit])) == 2
        assert len(np.unique(y[evaluate])) == 2

        for calibration in [
            "RAW",
            "TEMPERATURE",
            "PLATT",
            "ISOTONIC"
        ]:

            if calibration == "RAW":

                p_fit = clip(P[fit])
                p_eval = clip(P[evaluate])

            else:

                # Inner OOF calibration for fitting
                # voting weights without using
                # in-sample calibrated probabilities.
                p_fit = inner_calibration(
                    y[fit],
                    Z[fit],
                    patient_ids[fit],
                    calibration
                )

                # Final calibrators fitted only
                # on outer fitting data.
                p_eval = apply_calibrators(
                    y[fit],
                    Z[fit],
                    Z[evaluate],
                    calibration
                )

            methods = build_methods(
                y[fit], p_fit, members
            )

            for name, mode, weights, success in methods:

                optimization_failures += int(
                    not success
                )

                family = calibration + "_" + name

                q_fit = vote(
                    p_fit, mode, weights
                )

                q_eval = vote(
                    p_eval, mode, weights
                )

                threshold = best_threshold(
                    y[fit], q_fit
                )

                h = (
                    q_eval >= threshold
                ).astype(int)

                fold_records.append({
                    "group": group,
                    "fold": fold,
                    "family": family,
                    "calibration": calibration,
                    "voting": name,
                    "threshold": threshold,
                    "optimizer_success": success,
                    "fit_images": len(fit),
                    "evaluation_images": len(evaluate),
                    **metrics(y[evaluate], q_eval, h)
                })

                for model_id, weight in zip(
                    members, weights
                ):

                    weight_records.append({
                        "group": group,
                        "fold": fold,
                        "family": family,
                        "model_id": model_id,
                        "weight": float(weight)
                    })

                for j, k in enumerate(evaluate):

                    group_oof.append({
                        "group": group,
                        "fold": fold,
                        "family": family,
                        "sha256": ids[k],
                        "label": int(y[k]),
                        "probability": float(q_eval[j]),
                        "prediction": int(h[j]),
                        "threshold": threshold
                    })

        print(
            f"  Fold {fold}/{len(splits)} | "
            "36 configurations",
            flush=True
        )

    group_frame = pd.DataFrame(group_oof)

    for family, frame in group_frame.groupby("family"):

        assert len(frame) == len(truth)
        assert frame.sha256.is_unique

        summary_records.append({
            "group": group,
            "family": family,
            "images": len(frame),
            "models": len(members),
            **metrics(
                frame.label.to_numpy(),
                frame.probability.to_numpy(),
                frame.prediction.to_numpy()
            )
        })

    oof_records.extend(group_oof)


# ==================================================
# Save results
# ==================================================

summary = pd.DataFrame(summary_records)
folds = pd.DataFrame(fold_records)
oof = pd.DataFrame(oof_records)
weights = pd.DataFrame(weight_records)

summary.to_csv(
    OUT / "stage2_oof_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

folds.to_csv(
    OUT / "stage2_fold_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

oof.to_csv(
    OUT / "stage2_oof_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

weights.to_csv(
    OUT / "stage2_model_weights.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(fold_changes).to_csv(
    OUT / "stage2_fold_provenance.csv",
    index=False,
    encoding="utf-8-sig"
)

best = summary.sort_values(
    ["f1", "roc_auc", "brier"],
    ascending=[False, False, True]
).groupby("group").head(1)

best.to_csv(
    OUT / "stage2_best_methods.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nBEST STAGE 2 METHODS")

print(best[[
    "group",
    "family",
    "images",
    "f1",
    "sensitivity",
    "specificity",
    "roc_auc",
    "brier",
    "ece"
]].round(4).to_string(index=False))


# ==================================================
# Compare Stage 1 and Stage 2
# ==================================================

print("\nSTAGE 1 VS STAGE 2")

for group in sorted(TARGET_GROUPS):

    a = previous_metrics[
        previous_metrics.group == group
    ].sort_values(
        "f1", ascending=False
    ).iloc[0]

    b = best[best.group == group].iloc[0]

    reused = next(
        x["stage1_folds_reused"]
        for x in fold_changes
        if x["group"] == group
    )

    print(
        f"{group:<24} "
        f"Stage1={a.f1:.4f} | "
        f"Stage2={b.f1:.4f} | "
        f"delta={b.f1-a.f1:+.4f} | "
        f"same_folds={reused}"
    )


print("\nBEST CALIBRATION PER GROUP")

calibrated = summary.sort_values(
    ["brier", "log_loss"]
).groupby("group").head(1)

print(calibrated[[
    "group",
    "family",
    "f1",
    "brier",
    "log_loss",
    "ece"
]].round(4).to_string(index=False))


report = {
    "status": "COMPLETED",
    "groups": len(TARGET_GROUPS),
    "calibration_methods": 4,
    "voting_methods": 9,
    "configurations_per_fold": 36,
    "configuration_evaluations": len(folds),
    "oof_metric_rows": len(summary),
    "oof_predictions": len(oof),
    "weight_records": len(weights),
    "optimizer_failures": optimization_failures,
    "groups_reusing_stage1_folds": sum(
        x["stage1_folds_reused"]
        for x in fold_changes
    ),
    "connected_patient_grouping": True,
    "inner_oof_calibration": True,
    "test_datasets_accessed": False,
    "new_neural_network_inference": False,
    "retraining_performed": False,
    "final_classifier_frozen": False
}

(OUT / "stage2_summary.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

