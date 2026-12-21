import json
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent

ROOT = EXP / "results/detector_mix_v1"
VAL = ROOT / "validation_final"
EVAL = ROOT / "individual_evaluation"
OPT = ROOT / "individual_threshold_optimization"

OUT = ROOT / "complementarity_analysis"
OUT.mkdir(parents=True, exist_ok=True)

cases = pd.read_csv(
    EVAL / "all_individual_case_metrics.csv",
    dtype={"sha256": str}
).fillna("")

oof = pd.read_csv(
    OPT / "all_oof_case_predictions.csv",
    dtype={"sha256": str}
)

registry = pd.read_csv(
    ROOT / "registry/detector_model_registry.csv"
)

metrics = pd.read_csv(
    EVAL / "all_individual_detection_metrics.csv"
)

lock = json.loads(
    (VAL / "_FROZEN.json").read_text(
        encoding="utf-8-sig"
    )
)

assert len(cases) == 55460
assert len(oof) == 221840
assert len(registry) == 47

arch = registry.set_index(
    "model_id"
).architecture_family.to_dict()

print("=" * 90)
print("DETECTOR MIX - COMPLEMENTARITY ANALYSIS")
print("=" * 90)

OBJECTIVES = [
    "MAX_F1",
    "MAX_DETECTION_F1",
    "SENSITIVITY_90"
]

IOU_LEVELS = [0.50, 0.75, 0.90]

pair_records = []
group_records = []
error_records = []
architecture_records = []
subset_records = []
hard_case_records = []

def rate(x):

    return float(np.mean(x)) if len(x) else 0.0


def div(a, b):

    return float(a / b) if b else 0.0


def oracle_summary(top1, oracle):

    result = {
        "mean_top1_oracle_iou":
            float(top1.mean()),

        "mean_allbox_oracle_iou":
            float(oracle.mean())
    }

    for threshold in IOU_LEVELS:

        suffix = str(int(round(threshold * 100)))

        result[f"top1_oracle_recall_{suffix}"] = rate(
            top1 >= threshold
        )

        result[f"allbox_oracle_recall_{suffix}"] = rate(
            oracle >= threshold
        )

    return result


for group, config in lock[
    "comparison_groups"
].items():

    models = sorted(config["models"])

    subset = cases[
        cases.group == group
    ].copy()

    assert subset.model_id.nunique() == len(models)

    assert len(subset) == (
        len(models) * config["images"]
    )

    assert not subset.duplicated([
        "model_id", "sha256"
    ]).any()

    labels = subset.groupby(
        "sha256"
    ).label.first().astype(int)

    assert subset.groupby(
        "sha256"
    ).label.nunique().max() == 1

    top1 = subset.pivot(
        index="sha256",
        columns="model_id",
        values="top1_iou"
    ).reindex(
        index=labels.index,
        columns=models
    )

    oracle = subset.pivot(
        index="sha256",
        columns="model_id",
        values="oracle_iou"
    ).reindex(
        index=labels.index,
        columns=models
    )

    assert not top1.isna().any().any()
    assert not oracle.isna().any().any()

    y = labels.to_numpy()

    pos = y == 1
    neg = y == 0

    t = top1.to_numpy(dtype=float)
    a = oracle.to_numpy(dtype=float)

    assert np.all(a >= t - 1e-8)

    tp = t[pos]
    ap = a[pos]

    best_top1 = tp.max(axis=1)
    best_allbox = ap.max(axis=1)

    group_records.append({
        "group": group,
        "models": len(models),
        "images": len(y),
        "positive": int(pos.sum()),
        "negative": int(neg.sum()),

        **oracle_summary(
            best_top1,
            best_allbox
        )
    })

    print(
        f"\n{group}: {len(models)} models"
        f" | {len(y)} images"
        f" | Oracle IoU: {best_allbox.mean():.4f}",
        flush=True
    )

    # ==============================================
    # Architecture-family localization potential.
    # ==============================================

    for family in sorted({
        arch[m] for m in models
    }):

        indices = [
            i for i, m in enumerate(models)
            if arch[m] == family
        ]

        architecture_records.append({
            "group": group,
            "architecture": family,
            "models": len(indices),

            **oracle_summary(
                tp[:, indices].max(axis=1),
                ap[:, indices].max(axis=1)
            )
        })

    # ==============================================
    # Pairwise error complementarity.
    # ==============================================

    for objective in OBJECTIVES:

        current = oof[
            (oof.group == group)
            & (oof.objective == objective)
        ]

        pred = current.pivot(
            index="sha256",
            columns="model_id",
            values="prediction"
        ).reindex(
            index=labels.index,
            columns=models
        )

        assert not pred.isna().any().any()

        p = pred.to_numpy(dtype=bool)

        missed = ~p[pos]
        false_positive = p[neg]

        for i, model_id in enumerate(models):

            others = [
                j for j in range(len(models))
                if j != i
            ]

            rescued_fn = (
                missed[:, i]
                & p[pos][:, others].any(axis=1)
            )

            rejected_fp = (
                false_positive[:, i]
                & (~p[neg][:, others]).any(axis=1)
            )

            error_records.append({
                "group": group,
                "objective": objective,
                "model_id": model_id,
                "architecture": arch[model_id],

                "fn": int(
                    missed[:, i].sum()
                ),

                "fp": int(
                    false_positive[:, i].sum()
                ),

                "fn_rescuable_by_other_model": int(
                    rescued_fn.sum()
                ),

                "fp_rejectable_by_other_model": int(
                    rejected_fp.sum()
                ),

                "unique_correct_positive": int(
                    (
                        p[pos][:, i]
                        & missed[:, others].all(axis=1)
                    ).sum()
                ),

                "unique_correct_negative": int(
                    (
                        ~p[neg][:, i]
                        & false_positive[:, others].all(axis=1)
                    ).sum()
                )
            })

        for i, j in combinations(
            range(len(models)), 2
        ):

            pi = p[:, i]
            pj = p[:, j]

            fn_i = missed[:, i]
            fn_j = missed[:, j]

            fp_i = false_positive[:, i]
            fp_j = false_positive[:, j]

            pair_top1 = np.maximum(
                tp[:, i],
                tp[:, j]
            )

            pair_oracle = np.maximum(
                ap[:, i],
                ap[:, j]
            )

            pair_records.append({
                "group": group,
                "objective": objective,

                "model_a": models[i],
                "model_b": models[j],

                "architecture_a": arch[models[i]],
                "architecture_b": arch[models[j]],

                "heterogeneous":
                    arch[models[i]] != arch[models[j]],

                "common_fn": int(
                    (fn_i & fn_j).sum()
                ),

                "common_fp": int(
                    (fp_i & fp_j).sum()
                ),

                "a_fn_rescued_by_b": int(
                    (fn_i & ~fn_j).sum()
                ),

                "b_fn_rescued_by_a": int(
                    (fn_j & ~fn_i).sum()
                ),

                "a_fp_rejected_by_b": int(
                    (fp_i & ~fp_j).sum()
                ),

                "b_fp_rejected_by_a": int(
                    (fp_j & ~fp_i).sum()
                ),

                "prediction_disagreement":
                    rate(pi != pj),

                "or_sensitivity":
                    rate(pi[pos] | pj[pos]),

                "or_specificity":
                    rate(~pi[neg] & ~pj[neg]),

                "and_sensitivity":
                    rate(pi[pos] & pj[pos]),

                "and_specificity":
                    rate(~pi[neg] | ~pj[neg]),

                "oracle_classification_accuracy":
                    rate(
                        (pi == y)
                        | (pj == y)
                    ),

                "oracle_iou_gain_over_best_single":
                    float(
                        pair_oracle.mean()
                        - max(
                            ap[:, i].mean(),
                            ap[:, j].mean()
                        )
                    ),

                **oracle_summary(
                    pair_top1,
                    pair_oracle
                )
            })

        # Cases missed by every model.

        for i, digest in enumerate(labels.index):

            if y[i] == 1:

                error_count = int(
                    (~p[i]).sum()
                )

            else:

                error_count = int(
                    p[i].sum()
                )

            if error_count == len(models):

                hard_case_records.append({
                    "group": group,
                    "objective": objective,
                    "sha256": digest,
                    "label": int(y[i]),
                    "incorrect_models": error_count,

                    "error_type":
                        "COMMON_FN"
                        if y[i] == 1
                        else "COMMON_FP",

                    "best_top1_iou":
                        float(t[i].max()),

                    "best_allbox_iou":
                        float(a[i].max())
                })

    # ==============================================
    # Search all small model combinations in MODERN_24.
    # Oracle analysis only, not a deployable method.
    # ==============================================

    if group == "MODERN_24":

        for k in [1, 2, 3, 4]:

            for indices in combinations(
                range(len(models)), k
            ):

                chosen = [
                    models[i] for i in indices
                ]

                families = {
                    arch[m] for m in chosen
                }

                t_best = tp[
                    :, indices
                ].max(axis=1)

                a_best = ap[
                    :, indices
                ].max(axis=1)

                subset_records.append({
                    "group": group,
                    "model_count": k,
                    "architecture_count": len(families),

                    "models": ";".join(chosen),

                    "architectures":
                        ";".join(sorted(families)),

                    **oracle_summary(
                        t_best,
                        a_best
                    )
                })

# ==================================================
# Save complete local results.
# ==================================================

pairs = pd.DataFrame(pair_records)
groups = pd.DataFrame(group_records)
errors = pd.DataFrame(error_records)
architectures = pd.DataFrame(architecture_records)
subsets = pd.DataFrame(subset_records)

hard_cases = pd.DataFrame(
    hard_case_records,
    columns=[
        "group",
        "objective",
        "sha256",
        "label",
        "incorrect_models",
        "error_type",
        "best_top1_iou",
        "best_allbox_iou"
    ]
)

files = {
    "pairwise_complementarity.csv": pairs,
    "group_oracle_summary.csv": groups,
    "individual_error_complementarity.csv": errors,
    "architecture_oracle_summary.csv": architectures,
    "modern_model_subset_oracle.csv": subsets,
    "common_hard_cases.csv": hard_cases
}

for filename, frame in files.items():

    frame.to_csv(
        OUT / filename,
        index=False,
        encoding="utf-8-sig"
    )

# ==================================================
# Compact terminal output.
# ==================================================

print("\nALL GROUPS - ORACLE POTENTIAL")

print(
    groups[[
        "group",
        "models",
        "positive",
        "mean_top1_oracle_iou",
        "mean_allbox_oracle_iou",
        "allbox_oracle_recall_50",
        "allbox_oracle_recall_75"
    ]].round(4).to_string(index=False)
)

print("\nMODERN_24 - ARCHITECTURE POTENTIAL")

print(
    architectures[
        architectures.group == "MODERN_24"
    ][[
        "architecture",
        "models",
        "mean_top1_oracle_iou",
        "mean_allbox_oracle_iou",
        "allbox_oracle_recall_75"
    ]].round(4).to_string(index=False)
)

modern_pairs = pairs[
    (pairs.group == "MODERN_24")
    & (pairs.objective == "MAX_F1")
]

print("\nMODERN_24 - TOP 5 HETEROGENEOUS PAIRS")

print(
    modern_pairs[
        modern_pairs.heterogeneous
    ].sort_values(
        "mean_allbox_oracle_iou",
        ascending=False
    ).head(5)[[
        "model_a",
        "model_b",
        "common_fn",
        "common_fp",
        "or_sensitivity",
        "and_specificity",
        "mean_allbox_oracle_iou"
    ]].round(4).to_string(index=False)
)

print("\nMODERN_24 - BEST SUBSET BY MODEL COUNT")

best = subsets.loc[
    subsets.groupby("model_count")[
        "mean_allbox_oracle_iou"
    ].idxmax()
]

print(
    best[[
        "model_count",
        "models",
        "mean_top1_oracle_iou",
        "mean_allbox_oracle_iou",
        "allbox_oracle_recall_50",
        "allbox_oracle_recall_75"
    ]].round(4).to_string(index=False)
)

print("\nMODERN_24 - COMMON HARD CASES")

modern_hard = hard_cases[
    hard_cases.group == "MODERN_24"
]

if modern_hard.empty:

    print("No common classification errors")

else:

    print(
        modern_hard.groupby([
            "objective",
            "error_type"
        ]).size().rename("images").to_string()
    )

report = {
    "status": "COMPLEMENTARITY_ANALYSIS_COMPLETE",

    "models": 47,
    "validation_groups": 7,

    "pairwise_metric_records":
        len(pairs),

    "individual_error_records":
        len(errors),

    "architecture_oracle_records":
        len(architectures),

    "modern_model_combinations":
        len(subsets),

    "maximum_models_per_exhaustive_subset": 4,

    "common_hard_case_records":
        len(hard_cases),

    "oracle_uses_ground_truth": True,

    "deployable_fusion_optimized": False,

    "model_selection_frozen": False,

    "test_images_used": False,

    "new_gpu_inference_performed": False,

    "new_training_performed": False
}

(OUT / "complementarity_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

