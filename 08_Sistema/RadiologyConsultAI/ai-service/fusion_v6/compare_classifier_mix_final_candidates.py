import ast
import json
import hashlib
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.special import expit, logit
from sklearn.metrics import (
    roc_curve,
    precision_recall_curve
)

EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/classifier_mix_v1"

VALID = ROOT / "optimization_validation"
INF = ROOT / "inference_corrected"
S2 = ROOT / "optimization_stage2"
S3 = ROOT / "optimization_stage3"

OUT = ROOT / "optimization_stage4"
FIG = OUT / "figures"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SEED = 20261215
EPS = 1e-6

THRESHOLDS = np.unique(
    np.r_[np.arange(0.10, 0.901, 0.02), 0.5]
)


def sha(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def load_functions(path, names):

    tree = ast.parse(
        path.read_text(encoding="utf-8-sig")
    )

    nodes = []

    for node in tree.body:

        if isinstance(node, (ast.Import, ast.ImportFrom)):
            nodes.append(node)

        elif (
            isinstance(node, ast.FunctionDef)
            and node.name in names
        ):
            nodes.append(node)

    module = ast.Module(
        body=nodes,
        type_ignores=[]
    )

    exec(
        compile(module, str(path), "exec"),
        globals()
    )


# Reuse tested Stage 2 / Stage 3 implementations.

load_functions(
    EXP / "optimize_classifier_mix_stage2.py",
    {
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
        "architecture_matrix",
        "vote"
    }
)

load_functions(
    EXP / "optimize_classifier_mix_stage3.py",
    {
        "adaptive_vote",
        "fit_reliability",
        "make_features",
        "build_stacker",
        "stack_predict",
        "get_inner_splits",
        "calibration_transform",
        "prepare_inner_data"
    }
)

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

entries = {
    x["group"]: x
    for x in lock["optimization_manifests"]
}

entry = entries["MODERN20"]

members = entry["models"]

assert len(members) == 20

manifest = Path(entry["path"])

assert sha(manifest) == entry["sha256"]

truth = pd.read_csv(manifest)

ids = truth.sha256.tolist()
y = truth.label.to_numpy(dtype=int)

assert len(y) == 187
assert y.sum() == 59

groups = patient_groups(truth)

selected = predictions[
    predictions.model_id.isin(members)
    & predictions.sha256.isin(ids)
].copy()

assert len(selected) == len(ids) * len(members)

check = selected.merge(
    truth[["sha256", "label"]],
    on="sha256",
    suffixes=("_pred", "_truth"),
    validate="many_to_one"
)

assert (
    check.label_pred == check.label_truth
).all()

P = selected.pivot(
    index="sha256",
    columns="model_id",
    values="probability"
).reindex(
    index=ids,
    columns=members
).to_numpy()

Z = selected.pivot(
    index="sha256",
    columns="model_id",
    values="logit"
).reindex(
    index=ids,
    columns=members
).to_numpy()

assert np.isfinite(P).all()
assert np.isfinite(Z).all()

stage2_oof = pd.read_csv(
    S2 / "stage2_oof_predictions.csv"
)

old = stage2_oof[
    (stage2_oof.group == "MODERN20")
    & (
        stage2_oof.family
        == "RAW_EQUAL_SOFT"
    )
].set_index("sha256")

assert old.index.is_unique

fold_ids = old.loc[ids, "fold"].to_numpy()

splits = []

for fold in sorted(np.unique(fold_ids)):

    fit = np.flatnonzero(fold_ids != fold)
    evaluate = np.flatnonzero(fold_ids == fold)

    assert not (
        set(groups[fit])
        & set(groups[evaluate])
    )

    assert len(np.unique(y[fit])) == 2
    assert len(np.unique(y[evaluate])) == 2

    splits.append((fit, evaluate))

assert len(splits) == 5


def indices_for(group):

    return [
        members.index(m)
        for m in entries[group]["models"]
    ]


modern_hetero = indices_for(
    "MODERN_HETEROGENEOUS"
)

v4_hetero = indices_for(
    "V4_HETEROGENEOUS"
)

v5_hetero = indices_for(
    "V5_HETEROGENEOUS"
)

v5_all = indices_for("V5")

all_modern = list(range(len(members)))

assert len(modern_hetero) == 8
assert len(v4_hetero) == 4
assert len(v5_hetero) == 4
assert len(v5_all) == 10


# ==================================================
# Candidate definitions
# ==================================================

CANDIDATES = [

    {
        "id": "MIX_A",
        "indices": modern_hetero,
        "type": "ARCH_BALANCED",
        "calibration": "RAW"
    },

    {
        "id": "MIX_B",
        "indices": modern_hetero,
        "type": "F1_WEIGHTED",
        "calibration": "RAW"
    },

    {
        "id": "MIX_C",
        "indices": modern_hetero,
        "type": "GB_STACK",
        "calibration": "PLATT"
    },

    {
        "id": "MIX_D",
        "indices": all_modern,
        "type": "GB_STACK",
        "calibration": "TEMPERATURE"
    },

    {
        "id": "MIX_E",
        "indices": v4_hetero,
        "type": "ADAPTIVE",
        "calibration": "RAW"
    },

    {
        "id": "MIX_F",
        "indices": v5_all,
        "type": "ADAPTIVE",
        "calibration": "TEMPERATURE"
    },

    {
        "id": "MIX_G",
        "indices": v5_hetero,
        "type": "PAIR",
        "calibration": "RAW"
    },

    {
        "id": "MIX_H",
        "indices": modern_hetero,
        "type": "EQUAL_LOGIT",
        "calibration": "PLATT"
    }
]


# ==================================================
# Candidate fitting and prediction
# ==================================================

def fit_f1_weights(y, p):

    values = []

    for i in range(p.shape[1]):

        t = best_threshold(y, p[:, i])

        values.append(
            f1_score(
                y,
                p[:, i] >= t,
                zero_division=0
            )
        )

    return normalize(
        np.asarray(values) ** 2
    )


def fit_greedy_pair(y, p):

    ranked = sorted(
        range(p.shape[1]),
        key=lambda j: (
            roc_auc_score(y, p[:, j]),
            f1_score(
                y,
                p[:, j] >= 0.5,
                zero_division=0
            )
        ),
        reverse=True
    )

    first = ranked[0]

    records = []

    for second in range(p.shape[1]):

        if second == first:
            continue

        q = p[:, [first, second]].mean(axis=1)

        t = best_threshold(y, q)

        score = (
            f1_score(y, q >= t, zero_division=0),
            roc_auc_score(y, q),
            second
        )

        records.append(score)

    second = max(records)[2]

    return [first, second]


def fit_core(kind, y, p, names):

    n = len(names)

    if kind == "ARCH_BALANCED":

        return {
            "weights": architecture_weights(names)
        }

    if kind == "F1_WEIGHTED":

        return {
            "weights": fit_f1_weights(y, p)
        }

    if kind == "EQUAL_LOGIT":

        return {
            "weights": np.ones(n) / n
        }

    if kind == "ADAPTIVE":

        return {
            "reliability": fit_reliability(y, p),
            "arch_weights": architecture_weights(names)
        }

    if kind == "PAIR":

        return {
            "pair": fit_greedy_pair(y, p)
        }

    if kind == "GB_STACK":

        model = build_stacker("GB", 2)

        model.fit(
            make_features(
                p, names, "ARCHITECTURES"
            ),
            y
        )

        return {"model": model}

    raise ValueError(kind)


def predict_core(kind, fitted, p, names):

    if kind in {
        "ARCH_BALANCED",
        "F1_WEIGHTED"
    }:

        return clip(
            p @ fitted["weights"]
        )

    if kind == "EQUAL_LOGIT":

        return vote(
            p,
            "LOGIT",
            fitted["weights"]
        )

    if kind == "ADAPTIVE":

        return adaptive_vote(
            p,
            fitted["reliability"],
            fitted["arch_weights"],
            "HYBRID",
            1.0
        )

    if kind == "PAIR":

        return clip(
            p[:, fitted["pair"]].mean(axis=1)
        )

    if kind == "GB_STACK":

        return stack_predict(
            fitted["model"],
            make_features(
                p, names, "ARCHITECTURES"
            )
        )

    raise ValueError(kind)


def fit_candidate(config, fit, evaluate):

    cols = config["indices"]

    names = [members[i] for i in cols]

    kind = config["type"]
    calibration = config["calibration"]

    yf = y[fit]

    zf = Z[np.ix_(fit, cols)]
    ze = Z[np.ix_(evaluate, cols)]

    pf = P[np.ix_(fit, cols)]
    pe = P[np.ix_(evaluate, cols)]

    gf = groups[fit]

    # Reproduce the Stage 1/2 protocols for the
    # corresponding fixed candidate definitions.

    if kind in {
        "ARCH_BALANCED",
        "F1_WEIGHTED",
        "EQUAL_LOGIT",
        "PAIR"
    }:

        if calibration == "RAW":

            p_fit = clip(pf)
            p_eval = clip(pe)

        else:

            p_fit = inner_calibration(
                yf, zf, gf, calibration
            )

            p_eval = apply_calibrators(
                yf, zf, ze, calibration
            )

        fitted = fit_core(
            kind, yf, p_fit, names
        )

        q_fit = predict_core(
            kind, fitted, p_fit, names
        )

        threshold = best_threshold(
            yf, q_fit
        )

    else:

        # Stage 3 protocol:
        # threshold fitted using inner OOF scores.

        inner_splits = get_inner_splits(
            yf, gf
        )

        inner = prepare_inner_data(
            yf, zf, gf,
            inner_splits,
            calibration
        )

        q_inner = np.full(
            len(fit), np.nan
        )

        for data in inner:

            a = data["fit"]
            b = data["evaluate"]

            inner_model = fit_core(
                kind,
                yf[a],
                data["p_fit"],
                names
            )

            q_inner[b] = predict_core(
                kind,
                inner_model,
                data["p_eval"],
                names
            )

        assert np.isfinite(q_inner).all()

        threshold = best_threshold(
            yf, q_inner
        )

        if calibration == "RAW":

            p_fit = clip(expit(zf))
            p_eval = clip(expit(ze))

        else:

            p_fit = inner_calibration(
                yf, zf, gf, calibration
            )

            p_eval = apply_calibrators(
                yf, zf, ze, calibration
            )

        fitted = fit_core(
            kind, yf, p_fit, names
        )

    q = predict_core(
        kind, fitted, p_eval, names
    )

    if kind == "PAIR":

        used = [
            names[i]
            for i in fitted["pair"]
        ]

    else:

        used = names

    return q, threshold, used


# ==================================================
# Main OOF experiment
# ==================================================

print("=" * 80)
print("CLASSIFIER MIX - COMMON CANDIDATE COMPARISON")
print("=" * 80)

print("Common VALID images:", len(y))
print("Fracture:", int(y.sum()))
print("No fracture:", int((y == 0).sum()))
print("Individual models:", len(members))
print("MIX candidates:", len(CANDIDATES))

oof_records = []
fold_records = []


def record(
    candidate,
    kind,
    fold,
    evaluate,
    p,
    threshold,
    used
):

    p = clip(p)

    h = (p >= threshold).astype(int)

    fold_records.append({
        "candidate": candidate,
        "kind": kind,
        "fold": fold,
        "model_count": len(used),
        "selected_models": ";".join(used),
        "threshold": threshold,
        **metrics(y[evaluate], p, h)
    })

    for j, i in enumerate(evaluate):

        oof_records.append({
            "candidate": candidate,
            "kind": kind,
            "fold": fold,
            "sha256": ids[i],
            "patient_group": int(groups[i]),
            "label": int(y[i]),
            "probability": float(p[j]),
            "prediction": int(h[j]),
            "threshold": float(threshold),
            "model_count": len(used),
            "selected_models": ";".join(used)
        })


for fold, (fit, evaluate) in enumerate(
    splits, 1
):

    # Fixed and threshold-optimized individual baselines.

    for j, model_id in enumerate(members):

        record(
            model_id + "_FIXED050",
            "INDIVIDUAL_FIXED",
            fold,
            evaluate,
            P[evaluate, j],
            0.5,
            [model_id]
        )

        threshold = best_threshold(
            y[fit],
            P[fit, j]
        )

        record(
            model_id + "_OPTIMIZED",
            "INDIVIDUAL_OPTIMIZED",
            fold,
            evaluate,
            P[evaluate, j],
            threshold,
            [model_id]
        )

    for config in CANDIDATES:

        q, threshold, used = fit_candidate(
            config, fit, evaluate
        )

        record(
            config["id"],
            "MIX",
            fold,
            evaluate,
            q,
            threshold,
            used
        )

    print(
        f"Fold {fold}/5 completed | "
        "48 configurations",
        flush=True
    )


# ==================================================
# Aggregate results
# ==================================================

oof = pd.DataFrame(oof_records)
folds = pd.DataFrame(fold_records)

summary = []

for candidate, frame in oof.groupby("candidate"):

    assert len(frame) == len(y)
    assert frame.sha256.is_unique

    assert set(frame.sha256) == set(ids)

    summary.append({
        "candidate": candidate,
        "kind": frame.kind.iloc[0],
        "images": len(frame),
        "model_count": int(frame.model_count.max()),
        "mean_threshold":
            float(frame.threshold.mean()),
        **metrics(
            frame.label.to_numpy(),
            frame.probability.to_numpy(),
            frame.prediction.to_numpy()
        )
    })

summary = pd.DataFrame(summary)

summary = summary.sort_values(
    ["f1", "sensitivity", "roc_auc", "brier"],
    ascending=[False, False, False, True]
)

summary.to_csv(
    OUT / "common_candidate_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

oof.to_csv(
    OUT / "common_candidate_oof_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

folds.to_csv(
    OUT / "common_candidate_fold_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

mix = summary[
    summary.kind == "MIX"
].copy()

individual = summary[
    summary.kind == "INDIVIDUAL_OPTIMIZED"
].copy()

best_individual = individual.iloc[0]

best_mix = mix.iloc[0]

mix.to_csv(
    OUT / "final_mix_candidate_ranking.csv",
    index=False,
    encoding="utf-8-sig"
)

individual.to_csv(
    OUT / "individual_model_ranking.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Error complementarity between final candidates
# ==================================================

hard = oof.pivot(
    index="sha256",
    columns="candidate",
    values="prediction"
).reindex(ids)

errors = []

for a, b in combinations(mix.candidate, 2):

    ea = hard[a].to_numpy() != y
    eb = hard[b].to_numpy() != y

    errors.append({
        "candidate_a": a,
        "candidate_b": b,
        "common_fn": int(
            (ea & eb & (y == 1)).sum()
        ),
        "common_fp": int(
            (ea & eb & (y == 0)).sum()
        ),
        "a_correct_b_wrong": int(
            ((~ea) & eb).sum()
        ),
        "b_correct_a_wrong": int(
            (ea & (~eb)).sum()
        ),
        "disagreement": float(
            (hard[a] != hard[b]).mean()
        )
    })

pd.DataFrame(errors).to_csv(
    OUT / "candidate_error_complementarity.csv",
    index=False,
    encoding="utf-8-sig"
)

oof[
    oof.label != oof.prediction
].to_csv(
    OUT / "candidate_error_cases.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Publication figures
# ==================================================

plot = mix.sort_values("f1")

fig, ax = plt.subplots(figsize=(10, 6))

ax.barh(
    plot.candidate,
    plot.f1 * 100
)

ax.axvline(
    best_individual.f1 * 100,
    linestyle="--",
    label="Best individual classifier"
)

ax.set_xlim(0, 100)
ax.set_xlabel("F1 (%)")
ax.set_title("Classifier MIX: common validation")
ax.legend(loc="lower right")

for i, value in enumerate(plot.f1 * 100):

    ax.text(
        value - 0.5, i,
        f"{value:.2f}%",
        ha="right",
        va="center",
        color="white"
    )

fig.tight_layout()

fig.savefig(
    FIG / "candidate_f1_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# Sensitivity and specificity comparison.

fig, ax = plt.subplots(figsize=(11, 6))

x = np.arange(len(mix))

ax.bar(
    x - 0.18,
    mix.sensitivity * 100,
    0.36,
    label="Sensitivity"
)

ax.bar(
    x + 0.18,
    mix.specificity * 100,
    0.36,
    label="Specificity"
)

ax.set_xticks(x, mix.candidate)
ax.set_ylim(0, 105)
ax.set_ylabel("Percentage (%)")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIG / "candidate_sensitivity_specificity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ROC curves.

plot_names = mix.candidate.tolist() + [
    best_individual.candidate
]

fig, ax = plt.subplots(figsize=(8, 7))

for name in plot_names:

    frame = oof[oof.candidate == name]

    fpr, tpr, _ = roc_curve(
        frame.label,
        frame.probability
    )

    auc = roc_auc_score(
        frame.label,
        frame.probability
    )

    ax.plot(
        fpr, tpr,
        label=f"{name}: {auc:.4f}"
    )

ax.plot(
    [0, 1], [0, 1],
    linestyle="--"
)

ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("Common validation ROC curves")
ax.legend(fontsize=8, loc="lower right")

fig.tight_layout()

fig.savefig(
    FIG / "candidate_roc_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# Precision-recall curves.

fig, ax = plt.subplots(figsize=(8, 7))

for name in plot_names:

    frame = oof[oof.candidate == name]

    precision, recall, _ = precision_recall_curve(
        frame.label,
        frame.probability
    )

    ax.plot(
        recall, precision,
        label=name
    )

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Common validation PR curves")
ax.legend(fontsize=8)

fig.tight_layout()

fig.savefig(
    FIG / "candidate_pr_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# Compact terminal output
# ==================================================

print("\nFINAL MIX CANDIDATE RANKING")

print(mix[[
    "candidate",
    "model_count",
    "accuracy",
    "f1",
    "sensitivity",
    "specificity",
    "roc_auc",
    "brier",
    "fn",
    "fp"
]].round(4).to_string(index=False))

print("\nTOP 5 INDIVIDUAL CLASSIFIERS")

print(individual[[
    "candidate",
    "f1",
    "sensitivity",
    "specificity",
    "roc_auc",
    "fn",
    "fp"
]].head(5).round(4).to_string(index=False))

print("\nBEST MIX VS BEST INDIVIDUAL")

print(
    f"Best MIX: {best_mix.candidate} | "
    f"F1={best_mix.f1:.4f}"
)

print(
    f"Best individual: {best_individual.candidate} | "
    f"F1={best_individual.f1:.4f}"
)

print(
    f"F1 difference: "
    f"{best_mix.f1-best_individual.f1:+.4f}"
)

print("\nBEST CALIBRATED MIX")

print(
    mix.sort_values(
        ["brier", "log_loss"]
    )[[
        "candidate",
        "f1",
        "brier",
        "log_loss",
        "ece"
    ]].head(3).round(4).to_string(index=False)
)

print("\nMIX_G PAIR SELECTION BY FOLD")

print(
    folds[
        folds.candidate == "MIX_G"
    ][[
        "fold",
        "selected_models",
        "threshold"
    ]].to_string(index=False)
)

report = {
    "status": "COMPLETED",
    "common_validation_group": "MODERN20",
    "validation_images": len(y),
    "positive": int(y.sum()),
    "negative": int((y == 0).sum()),
    "individual_models": len(members),
    "mix_candidates": len(CANDIDATES),
    "total_methods": len(summary),
    "outer_folds": len(splits),
    "configuration_evaluations": len(folds),
    "oof_predictions": len(oof),
    "figures": len(list(FIG.glob("*.png"))),
    "best_mix": str(best_mix.candidate),
    "best_individual": str(best_individual.candidate),
    "best_mix_f1": float(best_mix.f1),
    "best_individual_f1": float(best_individual.f1),
    "same_validation_cases": True,
    "same_outer_folds": True,
    "parameters_fitted_inside_folds": True,
    "optimization_validation_sha256": sha(lock_path),
    "prediction_registry_sha256": sha(pred_path),
    "test_datasets_accessed": False,
    "new_neural_network_inference": False,
    "final_classifier_frozen": False
}

(OUT / "stage4_summary.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

