import json
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/classifier_mix_v1"

STABILITY = ROOT / "stability_final"
OUT = ROOT / "densenet_contribution_final"
FIG = OUT / "figures"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SEED = 20261215
BOOTSTRAP_ITERATIONS = 10000

# ==================================================
# Reuse verified Stage 4 functions and input data.
# ==================================================

source_path = (
    EXP / "compare_classifier_mix_final_candidates.py"
)

source = source_path.read_text(
    encoding="utf-8-sig"
)

marker = "# Main OOF experiment"

assert marker in source

namespace = {
    "__file__": str(source_path),
    "__name__": "stage4_reuse"
}

exec(
    compile(
        source.split(marker, 1)[0],
        str(source_path),
        "exec"
    ),
    namespace
)

members = namespace["members"]
ids = namespace["ids"]
y = namespace["y"]
P = namespace["P"]
groups = namespace["groups"]
inventory = namespace["inventory"]

metrics = namespace["metrics"]
normalize = namespace["normalize"]
clip = namespace["clip"]
best_threshold = namespace["best_threshold"]
fit_f1_weights = namespace["fit_f1_weights"]

roc_auc_score = namespace["roc_auc_score"]
f1_score = namespace["f1_score"]

assert len(y) == 187
assert y.sum() == 59
assert len(members) == 20

base_config = next(
    c for c in namespace["CANDIDATES"]
    if c["id"] == "MIX_B"
)

base_indices = list(base_config["indices"])

dense_indices = [
    i for i, model_id in enumerate(members)
    if inventory.loc[
        model_id, "architecture"
    ] == "DenseNet161"
]

assert len(base_indices) == 8
assert len(dense_indices) == 12

assert not (
    set(base_indices) & set(dense_indices)
)

dense_b = members.index("V5_DenseNet_B")
dense_c = members.index("V5_DenseNet_C")

# ==================================================
# Reuse exact stability CV assignments.
# ==================================================

assignments = pd.read_csv(
    STABILITY / "fold_assignments.csv"
)

old_oof = pd.read_csv(
    STABILITY / "repeated_oof_predictions.csv"
)

old_summary = json.loads(
    (STABILITY / "stability_report.json")
    .read_text(encoding="utf-8-sig")
)

assert old_summary["status"] == "COMPLETED"

assert len(assignments) == 187 * 5

assert not assignments.duplicated(
    ["repeat", "sha256"]
).any()

# ==================================================
# Candidate definitions
# ==================================================

configs = [
    "MIX_B",
    "MIX_B1",
    "MIX_B2",
    "MIX_B3",
    "MIX_B4",
    "MIX_B5",
    "MIX_B6",
    "MIX_B7",
    "MIX_B8"
]

descriptions = {
    "MIX_B":
        "Original 8-model F1-weighted ensemble",

    "MIX_B1":
        "Original + V5 DenseNet B",

    "MIX_B2":
        "Original + V5 DenseNet C",

    "MIX_B3":
        "Original + V5 DenseNet B and C",

    "MIX_B4":
        "Original + best fold-selected DenseNet",

    "MIX_B5":
        "Original + two fold-selected DenseNets",

    "MIX_B6":
        "All 20 models, architecture-balanced F1 weights",

    "MIX_B7":
        "Original + best DenseNet, architecture-balanced",

    "MIX_B8":
        "Original + two DenseNets, architecture-balanced"
}

# ==================================================
# Select DenseNet models inside fitting folds only.
# ==================================================

def rank_dense_models(fit):

    scores = []

    for i in dense_indices:

        p = clip(P[fit, i])

        t = best_threshold(y[fit], p)

        f1 = f1_score(
            y[fit],
            p >= t,
            zero_division=0
        )

        auc = roc_auc_score(
            y[fit], p
        )

        scores.append({
            "index": i,
            "model_id": members[i],
            "f1": float(f1),
            "roc_auc": float(auc)
        })

    scores.sort(
        key=lambda r: (
            r["f1"],
            r["roc_auc"],
            r["model_id"]
        ),
        reverse=True
    )

    return scores


def candidate_indices(name, ranked):

    best = ranked[0]["index"]
    second = ranked[1]["index"]

    if name == "MIX_B":
        return base_indices.copy()

    if name == "MIX_B1":
        return base_indices + [dense_b]

    if name == "MIX_B2":
        return base_indices + [dense_c]

    if name == "MIX_B3":
        return base_indices + [dense_b, dense_c]

    if name in {"MIX_B4", "MIX_B7"}:
        return base_indices + [best]

    if name in {"MIX_B5", "MIX_B8"}:
        return base_indices + [best, second]

    if name == "MIX_B6":
        return list(range(len(members)))

    raise ValueError(name)


# ==================================================
# Architecture-balanced F1 weighting.
# ==================================================

def balanced_f1_weights(y_fit, p_fit, names):

    initial = fit_f1_weights(
        y_fit, p_fit
    )

    architecture_names = [
        inventory.loc[m, "architecture"]
        for m in names
    ]

    architectures = sorted(
        set(architecture_names)
    )

    weights = np.zeros(len(names))

    # Each architecture receives equal total weight.
    # Individual models inside an architecture are
    # weighted according to their squared F1.

    for architecture in architectures:

        indices = [
            i for i, a in enumerate(
                architecture_names
            )
            if a == architecture
        ]

        local = normalize(initial[indices])

        weights[indices] = (
            local / len(architectures)
        )

    assert np.isclose(weights.sum(), 1)

    return weights


def fit_and_predict(name, fit, evaluate, ranked):

    cols = candidate_indices(name, ranked)

    assert len(cols) == len(set(cols))

    names = [members[i] for i in cols]

    p_fit = clip(P[np.ix_(fit, cols)])
    p_eval = clip(P[np.ix_(evaluate, cols)])

    if name in {
        "MIX_B6",
        "MIX_B7",
        "MIX_B8"
    }:

        weights = balanced_f1_weights(
            y[fit],
            p_fit,
            names
        )

    else:

        weights = fit_f1_weights(
            y[fit],
            p_fit
        )

    q_fit = clip(p_fit @ weights)
    q_eval = clip(p_eval @ weights)

    threshold = best_threshold(
        y[fit], q_fit
    )

    return (
        q_eval,
        threshold,
        names,
        weights
    )


print("=" * 80)
print("CLASSIFIER MIX - DENSENET161 CONTRIBUTION")
print("=" * 80)

print("Validation images:", len(y))
print("Positive images:", int(y.sum()))
print("Patient clusters:", len(np.unique(groups)))
print("DenseNet candidates:", len(dense_indices))
print("MIX variants:", len(configs))

# ==================================================
# Repeated grouped cross-validation.
# ==================================================

oof_records = []
fold_records = []
repeat_records = []
weight_records = []
selection_records = []

for repeat in sorted(assignments.repeat.unique()):

    split_data = assignments[
        assignments.repeat == repeat
    ].set_index("sha256")

    assert split_data.index.is_unique

    fold_ids = split_data.loc[
        ids, "fold"
    ].to_numpy()

    print(
        f"\nRepeat {repeat}/5",
        flush=True
    )

    current = []

    for fold in sorted(np.unique(fold_ids)):

        fit = np.flatnonzero(
            fold_ids != fold
        )

        evaluate = np.flatnonzero(
            fold_ids == fold
        )

        assert not (
            set(groups[fit])
            & set(groups[evaluate])
        )

        assert len(np.unique(y[fit])) == 2

        ranked = rank_dense_models(fit)

        for rank, record in enumerate(
            ranked, 1
        ):

            selection_records.append({
                "repeat": int(repeat),
                "fold": int(fold),
                "rank": rank,
                "model_id": record["model_id"],
                "fit_f1": record["f1"],
                "fit_roc_auc": record["roc_auc"]
            })

        for name in configs:

            q, threshold, used, weights = (
                fit_and_predict(
                    name,
                    fit,
                    evaluate,
                    ranked
                )
            )

            h = (q >= threshold).astype(int)

            fold_records.append({
                "repeat": int(repeat),
                "fold": int(fold),
                "candidate": name,
                "model_count": len(used),
                "threshold": threshold,
                "selected_models": ";".join(used),
                **metrics(y[evaluate], q, h)
            })

            for model_id, weight in zip(
                used, weights
            ):

                weight_records.append({
                    "repeat": int(repeat),
                    "fold": int(fold),
                    "candidate": name,
                    "model_id": model_id,
                    "architecture": inventory.loc[
                        model_id, "architecture"
                    ],
                    "weight": float(weight)
                })

            for j, k in enumerate(evaluate):

                current.append({
                    "repeat": int(repeat),
                    "fold": int(fold),
                    "candidate": name,
                    "sha256": ids[k],
                    "patient_group": int(groups[k]),
                    "label": int(y[k]),
                    "probability": float(q[j]),
                    "prediction": int(h[j]),
                    "threshold": threshold,
                    "model_count": len(used),
                    "selected_models": ";".join(used)
                })

        print(
            f"  Fold {fold}/5 | "
            f"{len(configs)} configurations | "
            f"Best DenseNet: {ranked[0]['model_id']}",
            flush=True
        )

    current = pd.DataFrame(current)

    for name, frame in current.groupby(
        "candidate"
    ):

        assert len(frame) == len(y)
        assert frame.sha256.is_unique

        repeat_records.append({
            "repeat": int(repeat),
            "candidate": name,
            "models": int(
                frame.model_count.max()
            ),
            "mean_threshold":
                float(frame.threshold.mean()),
            **metrics(
                frame.label.to_numpy(),
                frame.probability.to_numpy(),
                frame.prediction.to_numpy()
            )
        })

    oof_records.extend(
        current.to_dict("records")
    )

oof = pd.DataFrame(oof_records)
folds = pd.DataFrame(fold_records)
repeats = pd.DataFrame(repeat_records)
weights = pd.DataFrame(weight_records)

# ==================================================
# Verify original MIX B reproduction.
# ==================================================

key = ["repeat", "sha256"]

old_b = old_oof[
    old_oof.candidate == "MIX_B"
].sort_values(key).reset_index(drop=True)

new_b = oof[
    oof.candidate == "MIX_B"
].sort_values(key).reset_index(drop=True)

assert len(old_b) == len(new_b) == 935

assert old_b[key].equals(new_b[key])

assert np.array_equal(
    old_b.label.to_numpy(),
    new_b.label.to_numpy()
)

assert np.array_equal(
    old_b.prediction.to_numpy(),
    new_b.prediction.to_numpy()
)

reproduction_difference = float(
    np.max(
        np.abs(
            old_b.probability.to_numpy()
            - new_b.probability.to_numpy()
        )
    )
)

assert reproduction_difference < 1e-8

print("\nOriginal MIX B reproduction: PASS")

# ==================================================
# Repeated CV summary.
# ==================================================

summary_records = []

for name, frame in repeats.groupby(
    "candidate"
):

    summary_records.append({
        "candidate": name,
        "models": int(frame.models.max()),
        "repeats": len(frame),
        "mean_f1": frame.f1.mean(),
        "std_f1": frame.f1.std(ddof=1),
        "min_f1": frame.f1.min(),
        "max_f1": frame.f1.max(),
        "mean_accuracy":
            frame.accuracy.mean(),
        "mean_sensitivity":
            frame.sensitivity.mean(),
        "min_sensitivity":
            frame.sensitivity.min(),
        "mean_specificity":
            frame.specificity.mean(),
        "mean_roc_auc":
            frame.roc_auc.mean(),
        "mean_brier":
            frame.brier.mean(),
        "mean_log_loss":
            frame.log_loss.mean(),
        "mean_ece":
            frame.ece.mean(),
        "mean_fn": frame.fn.mean(),
        "max_fn": int(frame.fn.max()),
        "mean_fp": frame.fp.mean(),
        "zero_fn_repeats": int(
            (frame.fn == 0).sum()
        )
    })

summary = pd.DataFrame(summary_records)

reference = summary[
    summary.candidate == "MIX_B"
].iloc[0]

summary["delta_mean_f1"] = (
    summary.mean_f1 - reference.mean_f1
)

summary["delta_mean_sensitivity"] = (
    summary.mean_sensitivity
    - reference.mean_sensitivity
)

summary["delta_mean_brier"] = (
    summary.mean_brier - reference.mean_brier
)

summary = summary.sort_values(
    [
        "mean_f1",
        "mean_sensitivity",
        "std_f1"
    ],
    ascending=[False, False, True]
)

# ==================================================
# DenseNet model selection frequency.
# ==================================================

selection = pd.DataFrame(selection_records)

frequency = (
    selection[selection["rank"] == 1]
    .groupby("model_id")
    .size()
    .rename("selected_as_best")
    .reset_index()
    .sort_values(
        "selected_as_best",
        ascending=False
    )
)

weights["is_densenet"] = (
    weights.architecture == "DenseNet161"
)

dense_weights = (
    weights.assign(
        dense_weight=np.where(
            weights.is_densenet,
            weights.weight,
            0.0
        )
    )
    .groupby([
        "candidate", "repeat", "fold"
    ])
    .dense_weight.sum()
    .reset_index()
    .groupby("candidate")
    .dense_weight.agg(
        ["mean", "min", "max"]
    )
    .reset_index()
)

dense_weights.columns = [
    "candidate",
    "mean_dense_weight",
    "min_dense_weight",
    "max_dense_weight"
]

# ==================================================
# Repeated false-negative consistency.
# ==================================================

fn_cases = oof[
    (oof.label == 1)
    & (oof.prediction == 0)
].copy()

fn_frequency = (
    fn_cases.groupby(
        ["candidate", "sha256"]
    )
    .size()
    .rename("missed_repeats")
    .reset_index()
    .sort_values(
        ["candidate", "missed_repeats"],
        ascending=[True, False]
    )
)

base_fn = fn_frequency[
    fn_frequency.candidate == "MIX_B"
]

# ==================================================
# Patient-cluster bootstrap for original split.
# ==================================================

original = oof[oof.repeat == 1]

hard = original.pivot(
    index="sha256",
    columns="candidate",
    values="prediction"
).reindex(ids)

assert not hard.isna().any().any()

names = hard.columns.tolist()

H = hard.to_numpy(dtype=int)

ref_index = names.index("MIX_B")

clusters = [
    np.flatnonzero(groups == g)
    for g in np.unique(groups)
]

rng = np.random.default_rng(SEED)

boot = []

for iteration in range(BOOTSTRAP_ITERATIONS):

    drawn = rng.integers(
        0,
        len(clusters),
        size=len(clusters)
    )

    idx = np.concatenate([
        clusters[j] for j in drawn
    ])

    yt = y[idx, None]
    ht = H[idx]

    if len(np.unique(yt)) < 2:
        continue

    tp = (
        (yt == 1) & (ht == 1)
    ).sum(axis=0)

    fp = (
        (yt == 0) & (ht == 1)
    ).sum(axis=0)

    fn = (
        (yt == 1) & (ht == 0)
    ).sum(axis=0)

    f1 = (
        2 * tp
        / np.maximum(1, 2 * tp + fp + fn)
    )

    boot.append(
        f1 - f1[ref_index]
    )

boot = np.asarray(boot)

statistics = []

for j, name in enumerate(names):

    lo, hi = np.percentile(
        boot[:, j],
        [2.5, 97.5]
    )

    statistics.append({
        "candidate": name,
        "reference": "MIX_B",
        "original_cv_only": True,
        "paired_delta_ci95_lower": float(lo),
        "paired_delta_ci95_upper": float(hi)
    })

statistics = pd.DataFrame(statistics)

# ==================================================
# Save all results.
# ==================================================

summary.to_csv(
    OUT / "densenet_contribution_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

repeats.to_csv(
    OUT / "repeated_cv_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

folds.to_csv(
    OUT / "fold_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

oof.to_csv(
    OUT / "oof_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

weights.to_csv(
    OUT / "model_weights.csv",
    index=False,
    encoding="utf-8-sig"
)

selection.to_csv(
    OUT / "densenet_fold_rankings.csv",
    index=False,
    encoding="utf-8-sig"
)

frequency.to_csv(
    OUT / "densenet_selection_frequency.csv",
    index=False,
    encoding="utf-8-sig"
)

dense_weights.to_csv(
    OUT / "densenet_weight_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

fn_frequency.to_csv(
    OUT / "false_negative_frequency.csv",
    index=False,
    encoding="utf-8-sig"
)

statistics.to_csv(
    OUT / "paired_bootstrap_vs_mix_b.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Figures.
# ==================================================

plot = summary.sort_values("mean_f1")

fig, ax = plt.subplots(figsize=(11, 6))

ax.barh(
    plot.candidate,
    plot.mean_f1 * 100,
    xerr=plot.std_f1 * 100,
    capsize=4
)

ax.axvline(
    reference.mean_f1 * 100,
    linestyle="--",
    label="Original MIX B"
)

ax.set_xlabel("Mean repeated-CV F1 (%)")
ax.set_title("DenseNet161 contribution to Classifier MIX")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIG / "densenet_contribution_f1.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ==================================================
# Terminal output.
# ==================================================

print("\nDENSENET CONTRIBUTION RANKING")

print(summary[[
    "candidate",
    "models",
    "mean_f1",
    "std_f1",
    "mean_sensitivity",
    "mean_specificity",
    "mean_roc_auc",
    "mean_brier",
    "mean_fn",
    "delta_mean_f1"
]].round(4).to_string(index=False))

print("\nF1 PER REPEAT")

print(
    repeats.pivot(
        index="repeat",
        columns="candidate",
        values="f1"
    ).round(4).to_string()
)

print("\nMISSED FRACTURES PER REPEAT")

print(
    repeats.pivot(
        index="repeat",
        columns="candidate",
        values="fn"
    ).to_string()
)

print("\nDENSENET SELECTION FREQUENCY")

print(
    frequency.to_string(index=False)
)

print("\nDENSENET TOTAL WEIGHT")

print(
    dense_weights.round(4)
    .to_string(index=False)
)

print("\nORIGINAL MIX B FALSE NEGATIVE CONSISTENCY")

print(
    base_fn.to_string(index=False)
)

print("\nPAIRED BOOTSTRAP VS MIX B")

print(
    statistics.round(4)
    .to_string(index=False)
)

report = {
    "status": "COMPLETED",
    "validation_images": len(y),
    "positive": int(y.sum()),
    "negative": int((y == 0).sum()),
    "patient_clusters": len(clusters),
    "densenet_candidates": len(dense_indices),
    "mix_variants": len(configs),
    "cv_repeats": 5,
    "folds_per_repeat": 5,
    "configuration_evaluations": len(folds),
    "oof_predictions": len(oof),
    "original_mix_b_reproduced": True,
    "max_reproduction_difference":
        reproduction_difference,
    "best_mean_f1_candidate":
        str(summary.iloc[0].candidate),
    "original_mix_b_mean_f1":
        float(reference.mean_f1),
    "best_mean_f1":
        float(summary.iloc[0].mean_f1),
    "original_mix_b_unique_missed_images":
        len(base_fn),
    "bootstrap_iterations": len(boot),
    "same_stability_folds": True,
    "densenet_selected_inside_folds": True,
    "test_datasets_accessed": False,
    "new_neural_network_inference": False,
    "neural_network_retraining": False,
    "final_classifier_frozen": False
}

(OUT / "contribution_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

