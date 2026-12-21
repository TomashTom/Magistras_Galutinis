import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import binomtest
from sklearn.model_selection import StratifiedGroupKFold

EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/classifier_mix_v1"

S4 = ROOT / "optimization_stage4"
S5 = ROOT / "optimization_stage5"

OUT = ROOT / "stability_final"
FIG = OUT / "figures"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SEEDS = [
    20261215,
    42,
    123,
    2026,
    3407
]

BOOTSTRAP_ITERATIONS = 10000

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
original_splits = namespace["splits"]

metrics = namespace["metrics"]
fit_candidate = namespace["fit_candidate"]

assert len(y) == 187
assert y.sum() == 59

configs_by_id = {
    c["id"]: c.copy()
    for c in namespace["CANDIDATES"]
}

mix_i = configs_by_id["MIX_C"].copy()

mix_i["id"] = "MIX_I"

mix_i["indices"] = [
    i for i in mix_i["indices"]
    if members[i] != "V5_SwinTiny"
]

assert len(mix_i["indices"]) == 7

configs = [
    mix_i,
    configs_by_id["MIX_C"],
    configs_by_id["MIX_D"],
    configs_by_id["MIX_B"],
    configs_by_id["MIX_G"]
]

print("=" * 80)
print("CLASSIFIER MIX - FINAL STABILITY VERIFICATION")
print("=" * 80)

print("Validation images:", len(y))
print("Patient clusters:", len(np.unique(groups)))
print("Candidate methods:", len(configs))
print("Repeated CV seeds:", len(SEEDS))

for config in configs:

    print(
        config["id"],
        "|",
        len(config["indices"]),
        "candidate models"
    )


# ==================================================
# Valid patient-grouped splits
# ==================================================

def make_splits(seed):

    for attempt in range(30):

        splitter = StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=seed + attempt
        )

        splits = list(
            splitter.split(P, y, groups)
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

            return splits, seed + attempt

    raise RuntimeError(
        f"No valid folds for seed {seed}"
    )


# ==================================================
# Repeated grouped cross-validation
# ==================================================

oof_records = []
fold_records = []
seed_records = []
split_records = []

for repeat, seed in enumerate(SEEDS, 1):

    if repeat == 1:

        splits = original_splits
        actual_seed = None
        split_origin = "ORIGINAL_STAGE4"

    else:

        splits, actual_seed = make_splits(seed)
        split_origin = "NEW_GROUPED_SPLIT"

    # Keep candidate fitting protocol deterministic.

    namespace["SEED"] = 20261215

    print(
        f"\nRepeat {repeat}/{len(SEEDS)} | "
        f"Seed={seed} | {split_origin}",
        flush=True
    )

    current = []

    for fold, (fit, evaluate) in enumerate(
        splits, 1
    ):

        assert not (
            set(groups[fit])
            & set(groups[evaluate])
        )

        for k in evaluate:

            split_records.append({
                "repeat": repeat,
                "requested_seed": seed,
                "actual_seed": actual_seed,
                "split_origin": split_origin,
                "fold": fold,
                "sha256": ids[k],
                "patient_group": int(groups[k])
            })

        for config in configs:

            q, threshold, used = fit_candidate(
                config,
                fit,
                evaluate
            )

            h = (
                q >= threshold
            ).astype(int)

            fold_records.append({
                "repeat": repeat,
                "seed": seed,
                "fold": fold,
                "candidate": config["id"],
                "model_count": len(used),
                "selected_models": ";".join(used),
                "threshold": threshold,
                **metrics(
                    y[evaluate], q, h
                )
            })

            for j, k in enumerate(evaluate):

                current.append({
                    "repeat": repeat,
                    "seed": seed,
                    "fold": fold,
                    "candidate": config["id"],
                    "sha256": ids[k],
                    "patient_group": int(groups[k]),
                    "label": int(y[k]),
                    "probability": float(q[j]),
                    "prediction": int(h[j]),
                    "threshold": float(threshold),
                    "model_count": len(used),
                    "selected_models": ";".join(used)
                })

        print(
            f"  Fold {fold}/5 completed",
            flush=True
        )

    current = pd.DataFrame(current)

    for candidate, frame in current.groupby(
        "candidate"
    ):

        assert len(frame) == len(y)
        assert frame.sha256.is_unique

        seed_records.append({
            "repeat": repeat,
            "seed": seed,
            "candidate": candidate,
            "model_count": int(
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
repeats = pd.DataFrame(seed_records)

# ==================================================
# Verify original MIX I reproduction
# ==================================================

old = pd.read_csv(
    S5 / "ablation_oof_predictions.csv"
)

old_i = old[
    old.candidate == "WITHOUT_V5_SwinTiny"
].sort_values("sha256")

new_i = oof[
    (oof.candidate == "MIX_I")
    & (oof.repeat == 1)
].sort_values("sha256")

assert old_i.sha256.tolist() == (
    new_i.sha256.tolist()
)

assert old_i.fold.tolist() == (
    new_i.fold.tolist()
)

assert old_i.label.tolist() == (
    new_i.label.tolist()
)

difference = float(
    np.max(
        np.abs(
            old_i.probability.to_numpy()
            - new_i.probability.to_numpy()
        )
    )
)

assert difference < 1e-8

assert np.array_equal(
    old_i.prediction.to_numpy(),
    new_i.prediction.to_numpy()
)

print("\nMIX I reproduction: PASS")


# ==================================================
# Summarize repeated CV results
# ==================================================

summary_records = []

for candidate, frame in repeats.groupby(
    "candidate"
):

    summary_records.append({
        "candidate": candidate,
        "models": int(
            frame.model_count.max()
        ),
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

summary = pd.DataFrame(
    summary_records
).sort_values(
    ["mean_f1", "mean_sensitivity"],
    ascending=False
)


# ==================================================
# MIX I vs MIX C
# Original CV only: paired statistical comparison.
# ==================================================

original = oof[oof.repeat == 1]

hard = original.pivot(
    index="sha256",
    columns="candidate",
    values="prediction"
).reindex(ids)

assert not hard.isna().any().any()

h_i = hard["MIX_I"].to_numpy()
h_c = hard["MIX_C"].to_numpy()

i_correct = h_i == y
c_correct = h_c == y

i_wins = int(
    (i_correct & ~c_correct).sum()
)

c_wins = int(
    (c_correct & ~i_correct).sum()
)

discordant = i_wins + c_wins

p_value = (
    float(
        binomtest(
            i_wins,
            discordant,
            p=0.5
        ).pvalue
    )
    if discordant
    else 1.0
)


# ==================================================
# Paired patient-cluster bootstrap
# ==================================================

clusters = [
    np.flatnonzero(groups == g)
    for g in np.unique(groups)
]

rng = np.random.default_rng(20261215)

deltas = []

def f1_fast(yt, ht):

    tp = int(
        ((yt == 1) & (ht == 1)).sum()
    )

    fp = int(
        ((yt == 0) & (ht == 1)).sum()
    )

    fn = int(
        ((yt == 1) & (ht == 0)).sum()
    )

    return 2 * tp / max(
        1, 2 * tp + fp + fn
    )


for iteration in range(
    BOOTSTRAP_ITERATIONS
):

    sample = rng.integers(
        0,
        len(clusters),
        size=len(clusters)
    )

    index = np.concatenate([
        clusters[j] for j in sample
    ])

    yt = y[index]

    if len(np.unique(yt)) < 2:
        continue

    delta = (
        f1_fast(yt, h_i[index])
        - f1_fast(yt, h_c[index])
    )

    deltas.append(delta)

deltas = np.asarray(deltas)

lo, hi = np.percentile(
    deltas, [2.5, 97.5]
)

paired = {
    "comparison": "MIX_I_MINUS_MIX_C",
    "original_cv_only": True,
    "mix_i_correct_mix_c_wrong": i_wins,
    "mix_c_correct_mix_i_wrong": c_wins,
    "discordant_cases": discordant,
    "mcnemar_exact_p": p_value,
    "bootstrap_iterations": len(deltas),
    "f1_difference": float(
        f1_fast(y, h_i)
        - f1_fast(y, h_c)
    ),
    "paired_f1_delta_ci95_lower": float(lo),
    "paired_f1_delta_ci95_upper": float(hi)
}


# ==================================================
# Stability comparison across repeats
# ==================================================

paired_repeats = repeats.pivot(
    index="repeat",
    columns="candidate",
    values="f1"
)

paired_repeats["I_MINUS_C"] = (
    paired_repeats["MIX_I"]
    - paired_repeats["MIX_C"]
)

paired_repeats["I_MINUS_D"] = (
    paired_repeats["MIX_I"]
    - paired_repeats["MIX_D"]
)


# ==================================================
# Save results
# ==================================================

summary.to_csv(
    OUT / "stability_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

repeats.to_csv(
    OUT / "repeated_cv_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

folds.to_csv(
    OUT / "repeated_fold_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

oof.to_csv(
    OUT / "repeated_oof_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(split_records).to_csv(
    OUT / "fold_assignments.csv",
    index=False,
    encoding="utf-8-sig"
)

paired_repeats.to_csv(
    OUT / "paired_repeat_comparison.csv"
)

(OUT / "mix_i_vs_mix_c_statistics.json").write_text(
    json.dumps(paired, indent=2),
    encoding="utf-8"
)


# ==================================================
# Scientific figures
# ==================================================

order = summary.candidate.tolist()

data = [
    repeats[
        repeats.candidate == name
    ].f1.to_numpy() * 100
    for name in order
]

fig, ax = plt.subplots(figsize=(10, 6))

ax.boxplot(data)

ax.set_xticks(
    np.arange(1, len(order) + 1),
    order
)

for j, values in enumerate(data, 1):

    ax.scatter(
        np.full(len(values), j),
        values,
        alpha=0.8,
        s=24
    )

ax.set_ylabel("F1 (%)")

ax.set_title(
    "Classifier MIX stability across repeated grouped CV"
)

ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIG / "repeated_cv_f1_stability.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# Sensitivity and specificity stability.

fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(order))

plot = summary.set_index(
    "candidate"
).loc[order]

ax.bar(
    x - 0.18,
    plot.mean_sensitivity * 100,
    0.36,
    label="Mean sensitivity"
)

ax.bar(
    x + 0.18,
    plot.mean_specificity * 100,
    0.36,
    label="Mean specificity"
)

ax.set_xticks(x, order)
ax.set_ylim(0, 105)

ax.set_ylabel("Percentage (%)")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIG / "repeated_cv_sensitivity_specificity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# Compact terminal output
# ==================================================

print("\nFINAL STABILITY RANKING")

print(summary[[
    "candidate",
    "models",
    "mean_f1",
    "std_f1",
    "min_f1",
    "mean_sensitivity",
    "mean_specificity",
    "mean_roc_auc",
    "mean_brier",
    "mean_fn",
    "zero_fn_repeats"
]].round(4).to_string(index=False))


print("\nF1 PER REPEAT")

print(
    paired_repeats.round(4).to_string()
)


print("\nMIX I VS MIX C - PAIRED STATISTICS")

print(
    json.dumps(paired, indent=2)
)


print("\nMISSED FRACTURES PER REPEAT")

print(
    repeats.pivot(
        index="repeat",
        columns="candidate",
        values="fn"
    ).to_string()
)

report = {
    "status": "COMPLETED",
    "validation_images": len(y),
    "positive": int(y.sum()),
    "negative": int((y == 0).sum()),
    "patient_clusters": len(clusters),
    "candidates": len(configs),
    "repeated_cv": len(SEEDS),
    "folds_per_repeat": 5,
    "configuration_evaluations": len(folds),
    "oof_predictions": len(oof),
    "mix_i_original_reproduced": True,
    "max_reproduction_difference": difference,
    "bootstrap_iterations": len(deltas),
    "best_mean_f1_candidate":
        str(summary.iloc[0].candidate),
    "repeated_cv_not_independent_test": True,
    "test_datasets_accessed": False,
    "new_neural_network_inference": False,
    "final_classifier_frozen": False
}

(OUT / "stability_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

