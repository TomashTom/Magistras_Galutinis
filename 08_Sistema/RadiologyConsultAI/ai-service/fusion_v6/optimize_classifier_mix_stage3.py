import ast
import json
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.special import expit, logit

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/classifier_mix_v1"

VALID = ROOT / "optimization_validation"
INF = ROOT / "inference_corrected"
STAGE1 = ROOT / "optimization_stage1"
STAGE2 = ROOT / "optimization_stage2"
OUT = ROOT / "optimization_stage3"

OUT.mkdir(parents=True, exist_ok=True)

# Reuse Stage 2 definitions without executing its experiments.

source_path = EXP / "optimize_classifier_mix_stage2.py"

tree = ast.parse(
    source_path.read_text(encoding="utf-8-sig")
)

required_functions = {
    "clip",
    "normalize",
    "ece",
    "metrics",
    "best_threshold",
    "patient_groups",
    "fit_calibrator",
    "apply_calibrators",
    "inner_calibration",
    "architecture_weights",
    "architecture_matrix"
}

nodes = []

for node in tree.body:

    if isinstance(node, (ast.Import, ast.ImportFrom)):
        nodes.append(node)

    elif (
        isinstance(node, ast.FunctionDef)
        and node.name in required_functions
    ):
        nodes.append(node)

module = ast.Module(
    body=nodes,
    type_ignores=[]
)

exec(
    compile(module, str(source_path), "exec"),
    globals()
)

SEED = 20261215
EPS = 1e-6

THRESHOLDS = np.unique(
    np.r_[np.arange(0.10, 0.901, 0.02), 0.5]
)

TARGET_GROUPS = {
    "MODERN20",
    "MODERN_HETEROGENEOUS",
    "V4",
    "V5",
    "V4_HETEROGENEOUS",
    "V5_HETEROGENEOUS"
}


def sha(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


lock = json.loads(
    (VALID / "_FROZEN.json")
    .read_text(encoding="utf-8-sig")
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

stage1_metrics = pd.read_csv(
    STAGE1 / "stage1_oof_metrics.csv"
)

stage2_metrics = pd.read_csv(
    STAGE2 / "stage2_oof_metrics.csv"
)

stage2_oof = pd.read_csv(
    STAGE2 / "stage2_oof_predictions.csv"
)


# ==================================================
# Adaptive voting
# ==================================================

def adaptive_vote(
    p,
    reliability,
    arch_weights,
    mode,
    strength
):

    p = clip(p)

    confidence = (
        np.abs(p - 0.5) * 2
    )

    entropy = -(
        p * np.log(p)
        + (1 - p) * np.log(1 - p)
    ) / np.log(2)

    certainty = 1 - entropy

    consensus = p @ arch_weights

    agreement = (
        1 - np.abs(
            p - consensus[:, None]
        )
    )

    # Keep a nonzero contribution from uncertain models.

    confidence = 0.15 + 0.85 * confidence
    certainty = 0.15 + 0.85 * certainty
    agreement = 0.15 + 0.85 * agreement

    base = np.broadcast_to(
        arch_weights,
        p.shape
    ).copy()

    if mode == "CONFIDENCE":

        w = base * confidence ** strength

    elif mode == "ENTROPY":

        w = base * certainty ** strength

    elif mode == "AGREEMENT":

        w = base * agreement ** strength

    elif mode == "RELIABILITY":

        w = (
            base
            * reliability[None, :]
            * confidence ** strength
        )

    elif mode == "HYBRID":

        w = (
            base
            * reliability[None, :]
            * certainty ** strength
            * agreement
        )

    else:

        raise ValueError(mode)

    w /= np.maximum(
        w.sum(axis=1, keepdims=True),
        EPS
    )

    return clip(
        (p * w).sum(axis=1)
    )


def fit_reliability(y, p):

    auc = np.array([
        roc_auc_score(y, p[:, i])
        for i in range(p.shape[1])
    ])

    brier = np.array([
        brier_score_loss(y, p[:, i])
        for i in range(p.shape[1])
    ])

    reliability = (
        np.maximum(auc - 0.5, 0.01)
        / np.sqrt(np.maximum(brier, EPS))
    )

    return normalize(reliability)


# ==================================================
# Stacking features
# ==================================================

def make_features(p, members, mode):

    p = clip(p)

    if mode == "PROBABILITIES":
        return p

    if mode == "LOGITS":
        return logit(p)

    if mode == "ARCHITECTURES":

        values, _ = architecture_matrix(
            p, members
        )

        return logit(clip(values))

    if mode == "HYBRID":

        values, _ = architecture_matrix(
            p, members
        )

        summary = np.column_stack([
            p.mean(axis=1),
            p.std(axis=1),
            p.min(axis=1),
            p.max(axis=1),
            (p >= 0.5).mean(axis=1)
        ])

        return np.column_stack([
            logit(p),
            values,
            summary
        ])

    raise ValueError(mode)


def build_stacker(name, parameter):

    if name == "LOGISTIC":

        return LogisticRegression(
            C=parameter,
            max_iter=2000,
            random_state=SEED
        )

    if name == "RIDGE":

        return RidgeClassifier(
            alpha=parameter
        )

    if name == "RF":

        return RandomForestClassifier(
            n_estimators=150,
            max_depth=int(parameter),
            min_samples_leaf=8,
            random_state=SEED,
            n_jobs=-1
        )

    if name == "GB":

        return GradientBoostingClassifier(
            n_estimators=60,
            learning_rate=0.05,
            max_depth=int(parameter),
            min_samples_leaf=8,
            random_state=SEED
        )

    raise ValueError(name)


def stack_predict(model, x):

    if hasattr(model, "predict_proba"):

        return clip(
            model.predict_proba(x)[:, 1]
        )

    return clip(
        expit(model.decision_function(x))
    )


def get_inner_splits(y, groups):

    for n in [3, 2]:

        for attempt in range(20):

            cv = StratifiedGroupKFold(
                n_splits=n,
                shuffle=True,
                random_state=SEED + attempt
            )

            splits = list(
                cv.split(
                    np.zeros(len(y)),
                    y,
                    groups
                )
            )

            if all(
                len(np.unique(y[a])) == 2
                and len(np.unique(y[b])) == 2
                and not (
                    set(groups[a])
                    & set(groups[b])
                )
                for a, b in splits
            ):

                return splits

    raise RuntimeError(
        "Could not create valid inner folds"
    )


def calibration_transform(
    y,
    z_fit,
    z_eval,
    method
):

    if method == "RAW":
        return clip(expit(z_eval))

    return apply_calibrators(
        y,
        z_fit,
        z_eval,
        method
    )


def prepare_inner_data(
    y,
    z,
    groups,
    splits,
    calibration
):

    result = []

    for fit, evaluate in splits:

        # Calibration is fitted inside each inner split.
        # Inner evaluation labels are not used.

        if calibration == "RAW":

            p_fit = clip(expit(z[fit]))

        else:

            # Cross-fitted calibrated training features.

            p_fit = inner_calibration(
                y[fit],
                z[fit],
                groups[fit],
                calibration
            )

        p_eval = calibration_transform(
            y[fit],
            z[fit],
            z[evaluate],
            calibration
        )

        result.append({
            "fit": fit,
            "evaluate": evaluate,
            "p_fit": p_fit,
            "p_eval": p_eval
        })

    return result


# ==================================================
# Experiment configurations
# ==================================================

adaptive_configs = [
    (mode, strength)
    for mode in [
        "CONFIDENCE",
        "ENTROPY",
        "AGREEMENT",
        "RELIABILITY",
        "HYBRID"
    ]
    for strength in [0.5, 1.0, 2.0]
]

stack_configs = []

for feature in [
    "PROBABILITIES",
    "LOGITS",
    "ARCHITECTURES",
    "HYBRID"
]:

    for c in [0.01, 0.1, 1.0]:

        stack_configs.append((
            "LOGISTIC", feature, c
        ))

    for alpha in [1.0, 10.0, 100.0]:

        stack_configs.append((
            "RIDGE", feature, alpha
        ))

for feature in [
    "PROBABILITIES",
    "ARCHITECTURES"
]:

    for depth in [2, 4]:

        stack_configs.append((
            "RF", feature, depth
        ))

    for depth in [1, 2]:

        stack_configs.append((
            "GB", feature, depth
        ))


# ==================================================
# Main experiment
# ==================================================

print("=" * 80)
print("CLASSIFIER MIX - OPTIMIZATION STAGE 3")
print("=" * 80)

fold_records = []
oof_records = []
group_reports = []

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

    Z = subset.pivot(
        index="sha256",
        columns="model_id",
        values="logit"
    ).reindex(
        index=ids,
        columns=members
    ).to_numpy()

    assert np.isfinite(Z).all()

    old = stage2_oof[
        (stage2_oof.group == group)
        & (
            stage2_oof.family
            == "RAW_EQUAL_SOFT"
        )
    ].set_index("sha256")

    assert old.index.is_unique

    fold_ids = old.loc[ids, "fold"].to_numpy()

    outer_splits = []

    for fold in sorted(np.unique(fold_ids)):

        fit = np.flatnonzero(fold_ids != fold)
        evaluate = np.flatnonzero(fold_ids == fold)

        assert not (
            set(patient_ids[fit])
            & set(patient_ids[evaluate])
        )

        outer_splits.append((fit, evaluate))

    arch_w = architecture_weights(members)

    print(
        f"\n{group}: {len(members)} models | "
        f"{len(y)} images | "
        f"{len(outer_splits)} folds",
        flush=True
    )

    group_configurations = 0

    for fold, (fit, evaluate) in enumerate(
        outer_splits, 1
    ):

        yf = y[fit]
        zf = Z[fit]
        ze = Z[evaluate]

        gf = patient_ids[fit]

        inner_splits = get_inner_splits(
            yf, gf
        )

        fold_count = 0

        for calibration in [
            "RAW",
            "TEMPERATURE",
            "PLATT"
        ]:

            inner = prepare_inner_data(
                yf,
                zf,
                gf,
                inner_splits,
                calibration
            )

            if calibration == "RAW":

                p_fit = clip(expit(zf))

            else:

                p_fit = inner_calibration(
                    yf,
                    zf,
                    gf,
                    calibration
                )

            p_eval = calibration_transform(
                yf,
                zf,
                ze,
                calibration
            )

            reliability = fit_reliability(
                yf, p_fit
            )

            # --------------------------------------
            # Adaptive voting
            # --------------------------------------

            for mode, strength in adaptive_configs:

                q_inner = np.full(
                    len(fit), np.nan
                )

                for data in inner:

                    a = data["fit"]
                    b = data["evaluate"]

                    r = fit_reliability(
                        yf[a],
                        data["p_fit"]
                    )

                    q_inner[b] = adaptive_vote(
                        data["p_eval"],
                        r,
                        arch_w,
                        mode,
                        strength
                    )

                assert np.isfinite(q_inner).all()

                threshold = best_threshold(
                    yf, q_inner
                )

                q = adaptive_vote(
                    p_eval,
                    reliability,
                    arch_w,
                    mode,
                    strength
                )

                family = (
                    f"{calibration}_ADAPTIVE_"
                    f"{mode}_{strength:g}"
                )

                h = (q >= threshold).astype(int)

                fold_records.append({
                    "group": group,
                    "fold": fold,
                    "family": family,
                    "type": "ADAPTIVE",
                    "calibration": calibration,
                    "threshold": threshold,
                    **metrics(y[evaluate], q, h)
                })

                for j, k in enumerate(evaluate):

                    oof_records.append({
                        "group": group,
                        "fold": fold,
                        "family": family,
                        "sha256": ids[k],
                        "label": int(y[k]),
                        "probability": float(q[j]),
                        "prediction": int(h[j]),
                        "threshold": threshold
                    })

                fold_count += 1

            # --------------------------------------
            # Stacking
            # --------------------------------------

            for name, feature, parameter in stack_configs:

                q_inner = np.full(
                    len(fit), np.nan
                )

                for data in inner:

                    a = data["fit"]
                    b = data["evaluate"]

                    xa = make_features(
                        data["p_fit"],
                        members,
                        feature
                    )

                    xb = make_features(
                        data["p_eval"],
                        members,
                        feature
                    )

                    model = build_stacker(
                        name, parameter
                    )

                    model.fit(xa, yf[a])

                    q_inner[b] = stack_predict(
                        model, xb
                    )

                assert np.isfinite(q_inner).all()

                threshold = best_threshold(
                    yf, q_inner
                )

                model = build_stacker(
                    name, parameter
                )

                model.fit(
                    make_features(
                        p_fit, members, feature
                    ),
                    yf
                )

                q = stack_predict(
                    model,
                    make_features(
                        p_eval, members, feature
                    )
                )

                h = (q >= threshold).astype(int)

                family = (
                    f"{calibration}_STACK_"
                    f"{name}_{feature}_{parameter:g}"
                )

                fold_records.append({
                    "group": group,
                    "fold": fold,
                    "family": family,
                    "type": "STACKING",
                    "calibration": calibration,
                    "threshold": threshold,
                    **metrics(y[evaluate], q, h)
                })

                for j, k in enumerate(evaluate):

                    oof_records.append({
                        "group": group,
                        "fold": fold,
                        "family": family,
                        "sha256": ids[k],
                        "label": int(y[k]),
                        "probability": float(q[j]),
                        "prediction": int(h[j]),
                        "threshold": threshold
                    })

                fold_count += 1

        group_configurations += fold_count

        print(
            f"  Fold {fold}/{len(outer_splits)} | "
            f"{fold_count} configurations",
            flush=True
        )

    group_reports.append({
        "group": group,
        "images": len(y),
        "models": len(members),
        "configuration_evaluations":
            group_configurations
    })


# ==================================================
# Aggregate OOF results
# ==================================================

oof = pd.DataFrame(oof_records)
folds = pd.DataFrame(fold_records)

summary_records = []

for (group, family), frame in oof.groupby(
    ["group", "family"]
):

    assert frame.sha256.is_unique

    expected = next(
        r["images"]
        for r in group_reports
        if r["group"] == group
    )

    assert len(frame) == expected

    summary_records.append({
        "group": group,
        "family": family,
        "images": len(frame),
        "type": (
            "ADAPTIVE"
            if "_ADAPTIVE_" in family
            else "STACKING"
        ),
        **metrics(
            frame.label.to_numpy(),
            frame.probability.to_numpy(),
            frame.prediction.to_numpy()
        )
    })

summary = pd.DataFrame(summary_records)

summary.to_csv(
    OUT / "stage3_oof_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

folds.to_csv(
    OUT / "stage3_fold_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

oof.to_csv(
    OUT / "stage3_oof_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(group_reports).to_csv(
    OUT / "stage3_group_report.csv",
    index=False,
    encoding="utf-8-sig"
)

best = summary.sort_values(
    ["f1", "roc_auc", "brier"],
    ascending=[False, False, True]
).groupby("group").head(1)

best.to_csv(
    OUT / "stage3_best_methods.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nBEST STAGE 3 METHODS")

print(best[[
    "group",
    "family",
    "f1",
    "sensitivity",
    "specificity",
    "roc_auc",
    "brier",
    "ece"
]].round(4).to_string(index=False))


# ==================================================
# Stage 1 / 2 / 3 comparison
# ==================================================

print("\nSTAGE 1 VS STAGE 2 VS STAGE 3")

comparisons = []

for group in sorted(TARGET_GROUPS):

    a = stage1_metrics[
        stage1_metrics.group == group
    ].sort_values(
        "f1", ascending=False
    ).iloc[0]

    b = stage2_metrics[
        stage2_metrics.group == group
    ].sort_values(
        "f1", ascending=False
    ).iloc[0]

    c = best[
        best.group == group
    ].iloc[0]

    comparisons.append({
        "group": group,
        "stage1_f1": a.f1,
        "stage2_f1": b.f1,
        "stage3_f1": c.f1,
        "stage3_gain_vs_stage1": c.f1 - a.f1,
        "stage3_gain_vs_stage2": c.f1 - b.f1
    })

    print(
        f"{group:<24} "
        f"S1={a.f1:.4f} | "
        f"S2={b.f1:.4f} | "
        f"S3={c.f1:.4f}"
    )

pd.DataFrame(comparisons).to_csv(
    OUT / "stage_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)


print("\nBEST STAGE 3 CALIBRATION")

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
    "groups": len(group_reports),
    "calibration_methods": 3,
    "adaptive_configurations": len(adaptive_configs),
    "stacking_configurations": len(stack_configs),
    "configurations_per_fold": (
        3 * (
            len(adaptive_configs)
            + len(stack_configs)
        )
    ),
    "configuration_evaluations": len(folds),
    "oof_metric_rows": len(summary),
    "oof_predictions": len(oof),
    "stage2_folds_reused": True,
    "inner_grouped_cv": True,
    "inner_threshold_optimization": True,
    "stage2_source_sha256": sha(source_path),
    "optimization_validation_sha256":
        sha(VALID / "_FROZEN.json"),
    "test_datasets_accessed": False,
    "new_neural_network_inference": False,
    "neural_network_retraining": False,
    "final_classifier_frozen": False
}

(OUT / "stage3_summary.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

