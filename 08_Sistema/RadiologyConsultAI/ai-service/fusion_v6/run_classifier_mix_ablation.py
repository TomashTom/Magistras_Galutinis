import ast
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import binomtest

EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/classifier_mix_v1"

S4 = ROOT / "optimization_stage4"
OUT = ROOT / "optimization_stage5"
FIG = OUT / "figures"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SEED = 20261215
BOOTSTRAP_ITERATIONS = 10000

source_path = (
    EXP / "compare_classifier_mix_final_candidates.py"
)

source = source_path.read_text(
    encoding="utf-8-sig"
)

# Load Stage 4 definitions and verified input data.
# Do not execute the previous OOF experiment.

marker = "# Main OOF experiment"

assert marker in source

prefix = source.split(marker, 1)[0]

namespace = {
    "__file__": str(source_path),
    "__name__": "stage4_reuse"
}

exec(
    compile(prefix, str(source_path), "exec"),
    namespace
)

# Restore Stage 5 output paths after loading Stage 4.

members = namespace["members"]
ids = namespace["ids"]
y = namespace["y"]
P = namespace["P"]
Z = namespace["Z"]
groups = namespace["groups"]
splits = namespace["splits"]
inventory = namespace["inventory"]
metrics = namespace["metrics"]
fit_candidate = namespace["fit_candidate"]

assert len(y) == 187
assert y.sum() == 59
assert len(splits) == 5

old_oof = pd.read_csv(
    S4 / "common_candidate_oof_predictions.csv"
)

old_metrics = pd.read_csv(
    S4 / "common_candidate_metrics.csv"
)

base_config = next(
    x for x in namespace["CANDIDATES"]
    if x["id"] == "MIX_C"
)

base_indices = list(
    base_config["indices"]
)

assert len(base_indices) == 8

base_names = [
    members[i] for i in base_indices
]


# ==================================================
# Ablation configurations
# ==================================================

configs = []


def add(
    name,
    indices,
    calibration="PLATT",
    kind="GB_STACK",
    fixed_threshold=None
):

    configs.append({
        "id": name,
        "indices": list(indices),
        "type": kind,
        "calibration": calibration,
        "fixed_threshold": fixed_threshold
    })


add("MIX_C_ORIGINAL", base_indices)

architectures = sorted({
    inventory.loc[m, "architecture"]
    for m in base_names
})

for architecture in architectures:

    selected = [
        i for i in base_indices
        if inventory.loc[
            members[i], "architecture"
        ] != architecture
    ]

    add(
        "WITHOUT_ARCH_" + architecture,
        selected
    )

for version in ["V4", "V5"]:

    selected = [
        i for i in base_indices
        if members[i].startswith(version + "_")
    ]

    add("ONLY_" + version, selected)

for model_id in base_names:

    selected = [
        i for i in base_indices
        if members[i] != model_id
    ]

    add(
        "WITHOUT_" + model_id,
        selected
    )

add(
    "WITHOUT_CALIBRATION",
    base_indices,
    calibration="RAW"
)

add(
    "TEMPERATURE_INSTEAD_PLATT",
    base_indices,
    calibration="TEMPERATURE"
)

add(
    "WITHOUT_STACKING_SOFT",
    base_indices,
    calibration="PLATT",
    kind="ARCH_BALANCED"
)

add(
    "WITHOUT_STACKING_LOGIT",
    base_indices,
    calibration="PLATT",
    kind="EQUAL_LOGIT"
)

add(
    "FIXED_THRESHOLD_050",
    base_indices,
    fixed_threshold=0.5
)

add(
    "MIX_D_WITHOUT_DENSENET",
    base_indices,
    calibration="TEMPERATURE"
)

# The last configuration is methodologically identical
# to TEMPERATURE_INSTEAD_PLATT. It is retained as a
# named MIX D ablation, not an independent experiment.

print("=" * 80)
print("CLASSIFIER MIX - ABLATION AND STATISTICAL ANALYSIS")
print("=" * 80)

print("Validation images:", len(y))
print("Known positive images:", int(y.sum()))
print("Ablation configurations:", len(configs))

oof_records = []
fold_records = []

# Cache identical probability calculations.

for fold, (fit, evaluate) in enumerate(
    splits, 1
):

    cache = {}

    for config in configs:

        key = (
            tuple(config["indices"]),
            config["type"],
            config["calibration"]
        )

        if key not in cache:

            cache[key] = fit_candidate(
                config,
                fit,
                evaluate
            )

        q, threshold, used = cache[key]

        if config["fixed_threshold"] is not None:

            threshold = config["fixed_threshold"]

        h = (q >= threshold).astype(int)

        fold_records.append({
            "candidate": config["id"],
            "fold": fold,
            "model_count": len(used),
            "selected_models": ";".join(used),
            "threshold": threshold,
            **metrics(y[evaluate], q, h)
        })

        for j, k in enumerate(evaluate):

            oof_records.append({
                "candidate": config["id"],
                "fold": fold,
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
        f"Fold {fold}/5 completed | "
        f"{len(configs)} configurations | "
        f"{len(cache)} unique fits",
        flush=True
    )


oof = pd.DataFrame(oof_records)
folds = pd.DataFrame(fold_records)

# ==================================================
# Reproduction verification
# ==================================================

a = oof[
    oof.candidate == "MIX_C_ORIGINAL"
].sort_values("sha256")

b = old_oof[
    old_oof.candidate == "MIX_C"
].sort_values("sha256")

assert a.sha256.tolist() == b.sha256.tolist()
assert a.fold.tolist() == b.fold.tolist()
assert a.label.tolist() == b.label.tolist()

reproduction_difference = float(
    np.max(
        np.abs(
            a.probability.to_numpy()
            - b.probability.to_numpy()
        )
    )
)

assert np.array_equal(
    a.prediction.to_numpy(),
    b.prediction.to_numpy()
)

assert reproduction_difference < 1e-8


# ==================================================
# Aggregate metrics
# ==================================================

records = []

for candidate, frame in oof.groupby("candidate"):

    assert len(frame) == len(y)
    assert frame.sha256.is_unique

    records.append({
        "candidate": candidate,
        "images": len(frame),
        "model_count": int(
            frame.model_count.max()
        ),
        "mean_threshold": float(
            frame.threshold.mean()
        ),
        **metrics(
            frame.label.to_numpy(),
            frame.probability.to_numpy(),
            frame.prediction.to_numpy()
        )
    })

summary = pd.DataFrame(records)

base = summary[
    summary.candidate == "MIX_C_ORIGINAL"
].iloc[0]

summary["delta_f1"] = (
    summary.f1 - base.f1
)

summary["delta_sensitivity"] = (
    summary.sensitivity - base.sensitivity
)

summary["delta_specificity"] = (
    summary.specificity - base.specificity
)

summary["delta_brier"] = (
    summary.brier - base.brier
)

summary["models_removed"] = (
    8 - summary.model_count
)

summary = summary.sort_values(
    ["f1", "sensitivity", "model_count", "brier"],
    ascending=[False, False, True, True]
)

summary.to_csv(
    OUT / "ablation_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

folds.to_csv(
    OUT / "ablation_fold_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

oof.to_csv(
    OUT / "ablation_oof_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

oof[oof.label != oof.prediction].to_csv(
    OUT / "ablation_error_cases.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Combine Stage 4 and Stage 5 predictions
# ==================================================

comparison = pd.concat(
    [
        old_oof[old_oof.candidate.isin([
            "MIX_A",
            "MIX_B",
            "MIX_C",
            "MIX_D",
            "MIX_G",
            "MIX_H",
            "V5_DenseNet_B_OPTIMIZED"
        ])],
        oof
    ],
    ignore_index=True
)

hard = comparison.pivot(
    index="sha256",
    columns="candidate",
    values="prediction"
).reindex(ids)

prob = comparison.pivot(
    index="sha256",
    columns="candidate",
    values="probability"
).reindex(ids)

assert not hard.isna().any().any()
assert not prob.isna().any().any()

reference = hard["MIX_C"].to_numpy()


# ==================================================
# Exact McNemar tests
# ==================================================

statistical = []

for name in hard.columns:

    if name == "MIX_C":
        continue

    h = hard[name].to_numpy()

    ref_correct = reference == y
    alt_correct = h == y

    ref_wins = int(
        (ref_correct & ~alt_correct).sum()
    )

    alt_wins = int(
        (~ref_correct & alt_correct).sum()
    )

    discordant = ref_wins + alt_wins

    p_value = (
        float(
            binomtest(
                ref_wins,
                discordant,
                p=0.5
            ).pvalue
        )
        if discordant
        else 1.0
    )

    statistical.append({
        "reference": "MIX_C",
        "candidate": name,
        "reference_correct_candidate_wrong":
            ref_wins,
        "candidate_correct_reference_wrong":
            alt_wins,
        "discordant_cases": discordant,
        "mcnemar_exact_p": p_value
    })

statistical = pd.DataFrame(statistical)


# Holm adjustment across exploratory comparisons.

order = np.argsort(
    statistical.mcnemar_exact_p.to_numpy()
)

p_sorted = statistical.mcnemar_exact_p.to_numpy()[order]

n = len(p_sorted)

adjusted_sorted = np.minimum(
    1.0,
    np.maximum.accumulate(
        p_sorted * np.arange(n, 0, -1)
    )
)

adjusted = np.empty(n)
adjusted[order] = adjusted_sorted

statistical["holm_adjusted_p"] = adjusted

statistical.to_csv(
    OUT / "mcnemar_pairwise_tests.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Patient-cluster bootstrap
# ==================================================

unique_groups = np.unique(groups)

clusters = [
    np.flatnonzero(groups == g)
    for g in unique_groups
]

rng = np.random.default_rng(SEED)

candidate_names = hard.columns.tolist()

H = hard.to_numpy(dtype=int)

Q = prob.to_numpy(dtype=float)

reference_index = candidate_names.index("MIX_C")

bootstrap_f1 = []
bootstrap_acc = []
bootstrap_sens = []
bootstrap_spec = []
bootstrap_brier = []

accepted = 0

for iteration in range(BOOTSTRAP_ITERATIONS):

    drawn = rng.integers(
        0,
        len(clusters),
        size=len(clusters)
    )

    index = np.concatenate([
        clusters[j] for j in drawn
    ])

    yt = y[index, None]
    ht = H[index]
    qt = Q[index]

    positives = int(yt.sum())
    negatives = len(index) - positives

    if positives == 0 or negatives == 0:
        continue

    tp = (
        (yt == 1) & (ht == 1)
    ).sum(axis=0)

    tn = (
        (yt == 0) & (ht == 0)
    ).sum(axis=0)

    fp = (
        (yt == 0) & (ht == 1)
    ).sum(axis=0)

    fn = (
        (yt == 1) & (ht == 0)
    ).sum(axis=0)

    bootstrap_f1.append(
        2 * tp /
        np.maximum(1, 2 * tp + fp + fn)
    )

    bootstrap_acc.append(
        (tp + tn) / len(index)
    )

    bootstrap_sens.append(
        tp / positives
    )

    bootstrap_spec.append(
        tn / negatives
    )

    bootstrap_brier.append(
        ((qt - yt) ** 2).mean(axis=0)
    )

    accepted += 1


bootstrap_arrays = {
    "f1": np.asarray(bootstrap_f1),
    "accuracy": np.asarray(bootstrap_acc),
    "sensitivity": np.asarray(bootstrap_sens),
    "specificity": np.asarray(bootstrap_spec),
    "brier": np.asarray(bootstrap_brier)
}

bootstrap_records = []

for j, name in enumerate(candidate_names):

    for metric_name, array in bootstrap_arrays.items():

        values = array[:, j]

        difference = (
            values - array[:, reference_index]
        )

        lo, hi = np.percentile(
            values,
            [2.5, 97.5]
        )

        dlo, dhi = np.percentile(
            difference,
            [2.5, 97.5]
        )

        bootstrap_records.append({
            "candidate": name,
            "reference": "MIX_C",
            "metric": metric_name,
            "bootstrap_mean": float(
                values.mean()
            ),
            "ci95_lower": float(lo),
            "ci95_upper": float(hi),
            "paired_delta_mean": float(
                difference.mean()
            ),
            "paired_delta_ci95_lower": float(dlo),
            "paired_delta_ci95_upper": float(dhi)
        })

bootstrap = pd.DataFrame(bootstrap_records)

bootstrap.to_csv(
    OUT / "patient_bootstrap_ci95.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Estimated inference cost
# ==================================================

runtime = pd.read_csv(
    ROOT / "inference/inference_runtime.csv"
)

timing = runtime.set_index(
    "model_id"
)["mean_batch_ms_per_image"].to_dict()

cost_records = []

for name, frame in comparison.groupby("candidate"):

    used = frame[
        ["fold", "selected_models"]
    ].drop_duplicates()

    times = []

    for row in used.itertuples(index=False):

        selected_models = str(
            row.selected_models
        ).split(";")

        values = [
            timing.get(m, np.nan)
            for m in selected_models
        ]

        if np.isfinite(values).all():

            times.append(
                float(sum(values))
            )

    model_count = int(
        frame.model_count.max()
    )

    cost_records.append({
        "candidate": name,
        "model_count": model_count,
        "estimated_batch_ms_per_image":
            float(np.mean(times))
            if times else np.nan,
        "timing_available": bool(times),
        "live_single_image_measured": False
    })

cost = pd.DataFrame(cost_records)

cost.to_csv(
    OUT / "estimated_inference_cost.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Publication figures
# ==================================================

plot = summary.sort_values("delta_f1")

fig, ax = plt.subplots(figsize=(12, 10))

x = plot.delta_f1 * 100

colors = [
    "#287D58" if v >= 0 else "#B44C43"
    for v in x
]

ax.barh(
    plot.candidate,
    x,
    color=colors
)

ax.axvline(
    0,
    color="black",
    linewidth=1
)

ax.set_xlabel(
    "F1 difference relative to MIX C (percentage points)"
)

ax.set_title(
    "Classifier MIX component ablation"
)

fig.tight_layout()

fig.savefig(
    FIG / "ablation_f1_difference.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# Paired bootstrap confidence intervals.

plot = bootstrap[
    bootstrap.metric == "f1"
].copy()

selected_names = [
    "MIX_A",
    "MIX_B",
    "MIX_C",
    "MIX_D",
    "MIX_G",
    "MIX_H",
    "V5_DenseNet_B_OPTIMIZED"
]

plot = plot[
    plot.candidate.isin(selected_names)
].sort_values("paired_delta_mean")

center = (
    plot.paired_delta_mean.to_numpy() * 100
)

lower = (
    plot.paired_delta_ci95_lower.to_numpy()
    * 100
)

upper = (
    plot.paired_delta_ci95_upper.to_numpy()
    * 100
)

fig, ax = plt.subplots(figsize=(10, 6))

ax.errorbar(
    center,
    np.arange(len(plot)),
    xerr=[
        np.maximum(0, center - lower),
        np.maximum(0, upper - center)
    ],
    fmt="o",
    capsize=4
)

ax.set_yticks(
    np.arange(len(plot)),
    plot.candidate
)

ax.axvline(
    0,
    linestyle="--",
    color="black"
)

ax.set_xlabel(
    "Paired F1 difference vs MIX C (percentage points)"
)

ax.set_title(
    "Patient-cluster bootstrap: 95% confidence intervals"
)

fig.tight_layout()

fig.savefig(
    FIG / "paired_bootstrap_f1.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# Compact terminal output
# ==================================================

print("\nABLATION RESULTS")

print(summary[[
    "candidate",
    "model_count",
    "f1",
    "sensitivity",
    "specificity",
    "roc_auc",
    "brier",
    "fn",
    "fp",
    "delta_f1"
]].round(4).to_string(index=False))


print("\nPAIRED BOOTSTRAP - F1 DIFFERENCE VS MIX C")

show = bootstrap[
    (bootstrap.metric == "f1")
    & bootstrap.candidate.isin(selected_names)
]

print(show[[
    "candidate",
    "ci95_lower",
    "ci95_upper",
    "paired_delta_ci95_lower",
    "paired_delta_ci95_upper"
]].round(4).to_string(index=False))


print("\nMCNEMAR TESTS VS MIX C")

print(
    statistical[
        statistical.candidate.isin(
            selected_names
        )
    ][[
        "candidate",
        "discordant_cases",
        "mcnemar_exact_p",
        "holm_adjusted_p"
    ]].round(4).to_string(index=False)
)


print("\nINFERENCE COST ESTIMATES")

print(
    cost[
        cost.candidate.isin(selected_names)
    ][[
        "candidate",
        "model_count",
        "estimated_batch_ms_per_image"
    ]].round(3).to_string(index=False)
)


report = {
    "status": "COMPLETED",
    "validation_images": len(y),
    "positive": int(y.sum()),
    "negative": int((y == 0).sum()),
    "patient_clusters": len(unique_groups),
    "ablation_configurations": len(configs),
    "unique_configuration_definitions": len({
        (
            tuple(c["indices"]),
            c["type"],
            c["calibration"],
            c["fixed_threshold"]
        )
        for c in configs
    }),
    "fold_evaluations": len(folds),
    "oof_predictions": len(oof),
    "bootstrap_iterations_requested":
        BOOTSTRAP_ITERATIONS,
    "bootstrap_iterations_accepted": accepted,
    "mcnemar_comparisons": len(statistical),
    "mix_c_reproduced": True,
    "mix_c_max_probability_difference":
        reproduction_difference,
    "same_outer_folds": True,
    "patient_cluster_bootstrap": True,
    "live_latency_measured": False,
    "test_datasets_accessed": False,
    "new_neural_network_inference": False,
    "final_classifier_frozen": False
}

(OUT / "stage5_summary.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

