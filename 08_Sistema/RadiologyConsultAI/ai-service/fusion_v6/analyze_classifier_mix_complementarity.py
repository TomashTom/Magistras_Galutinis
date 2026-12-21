import json
import hashlib
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    accuracy_score
)

EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/classifier_mix_v1"

INF = ROOT / "inference_corrected"
VALID = ROOT / "validation_final"
OUT = ROOT / "complementarity"
FIG = OUT / "figures"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

def sha(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

prediction_path = (
    INF / "all_classifier_predictions.csv"
)

report = json.loads(
    (INF / "inference_summary.json")
    .read_text(encoding="utf-8-sig")
)

assert report["status"] == "COMPLETED"

assert sha(prediction_path) == (
    report["prediction_registry_sha256"]
)

predictions = pd.read_csv(prediction_path)

assert len(predictions) == 34833
assert predictions.model_id.nunique() == 37

assert not predictions.duplicated(
    ["model_id", "sha256"]
).any()

assert np.isfinite(
    predictions.probability
).all()

assert predictions.probability.between(
    0, 1
).all()

inventory = pd.read_csv(
    ROOT / "inventory/classifier_model_inventory.csv"
).set_index("model_id")

groups = json.loads(
    (ROOT / "valid_candidates/model_groups.json")
    .read_text(encoding="utf-8-sig")
)

lock_path = VALID / "_FROZEN.json"

assert sha(lock_path) == (
    report["validation_lock_sha256"]
)

lock = json.loads(
    lock_path.read_text(encoding="utf-8-sig")
)

assert lock["status"] == "FROZEN"

assert sha(
    ROOT / "valid_candidates/model_groups.json"
) == lock["model_groups_sha256"]


def safe_div(a, b):
    return float(a / b) if b else 0.0


def calculate_metrics(y, p):

    pred = (p >= 0.5).astype(int)

    return {
        "accuracy": float(
            accuracy_score(y, pred)
        ),
        "f1": float(
            f1_score(y, pred, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y, p)
        ),
        "fn": int(
            ((y == 1) & (pred == 0)).sum()
        ),
        "fp": int(
            ((y == 0) & (pred == 1)).sum()
        )
    }


def save_matrix(matrix, labels, title, path,
                vmin=None, vmax=None, cmap="viridis"):

    size = max(
        8,
        min(19, len(labels) * 0.42)
    )

    fig, ax = plt.subplots(
        figsize=(size, size)
    )

    image = ax.imshow(
        matrix,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax
    )

    fontsize = 7 if len(labels) > 20 else 9

    ax.set_xticks(
        range(len(labels)),
        labels,
        rotation=90,
        fontsize=fontsize
    )

    ax.set_yticks(
        range(len(labels)),
        labels,
        fontsize=fontsize
    )

    ax.set_title(title, fontsize=14)

    fig.colorbar(
        image, ax=ax, shrink=0.8
    )

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


print("=" * 80)
print("CLASSIFIER MIX - ERROR COMPLEMENTARITY")
print("=" * 80)

all_pairs = []
all_individual = []
all_cases = []
summary = []

for entry in lock["manifests"]:

    group = entry["group"]
    members = groups[group]

    manifest = Path(entry["path"])

    assert sha(manifest) == entry["sha256"]

    truth = pd.read_csv(manifest)

    assert len(truth) == entry["images"]
    assert truth.sha256.is_unique

    image_ids = truth.sha256.tolist()

    y = truth.label.to_numpy(dtype=int)

    selected = predictions[
        predictions.model_id.isin(members)
        & predictions.sha256.isin(image_ids)
    ].copy()

    assert len(selected) == (
        len(truth) * len(members)
    )

    label_check = selected.merge(
        truth[["sha256", "label"]],
        on="sha256",
        suffixes=("_prediction", "_truth"),
        validate="many_to_one"
    )

    assert (
        label_check.label_prediction
        == label_check.label_truth
    ).all()

    matrix = selected.pivot(
        index="sha256",
        columns="model_id",
        values="probability"
    ).reindex(
        index=image_ids,
        columns=members
    )

    assert not matrix.isna().any().any()

    P = matrix.to_numpy()

    H = (P >= 0.5).astype(int)

    correct = H == y[:, None]

    errors = ~correct

    # Individual models

    individual = []

    for i, model_id in enumerate(members):

        metric = calculate_metrics(
            y, P[:, i]
        )

        unique_correct = int(
            (
                correct[:, i]
                & (correct.sum(axis=1) == 1)
            ).sum()
        )

        unique_error = int(
            (
                errors[:, i]
                & (errors.sum(axis=1) == 1)
            ).sum()
        )

        individual.append({
            "group": group,
            "model_id": model_id,
            "architecture": (
                inventory.loc[
                    model_id, "architecture"
                ]
            ),
            "images": len(y),
            **metric,
            "unique_correct_cases": unique_correct,
            "unique_error_cases": unique_error
        })

    individual = pd.DataFrame(individual)

    all_individual.append(individual)

    # Model-to-model error complementarity

    pair_records = []

    double_fault = np.zeros(
        (len(members), len(members))
    )

    for i, j in combinations(
        range(len(members)), 2
    ):

        a = members[i]
        b = members[j]

        pa = H[:, i]
        pb = H[:, j]

        ea = errors[:, i]
        eb = errors[:, j]

        fn_a = (y == 1) & (pa == 0)
        fn_b = (y == 1) & (pb == 0)

        fp_a = (y == 0) & (pa == 1)
        fp_b = (y == 0) & (pb == 1)

        common_fn = int(
            (fn_a & fn_b).sum()
        )

        common_fp = int(
            (fp_a & fp_b).sum()
        )

        common_errors = int(
            (ea & eb).sum()
        )

        double_fault[i, j] = (
            common_errors / len(y)
        )

        double_fault[j, i] = (
            double_fault[i, j]
        )

        soft = (
            P[:, i] + P[:, j]
        ) / 2

        soft_metrics = calculate_metrics(
            y, soft
        )

        oracle_correct = (
            correct[:, i]
            | correct[:, j]
        )

        oracle_acc = float(
            oracle_correct.mean()
        )

        acc_a = float(
            correct[:, i].mean()
        )

        acc_b = float(
            correct[:, j].mean()
        )

        pearson = pd.Series(
            P[:, i]
        ).corr(
            pd.Series(P[:, j]),
            method="pearson"
        )

        spearman = pd.Series(
            P[:, i]
        ).corr(
            pd.Series(P[:, j]),
            method="spearman"
        )

        pair_records.append({
            "group": group,
            "model_a": a,
            "model_b": b,
            "same_architecture": (
                inventory.loc[a, "architecture"]
                == inventory.loc[b, "architecture"]
            ),
            "images": len(y),
            "common_fn": common_fn,
            "common_fp": common_fp,
            "common_errors": common_errors,
            "a_rescues_b_fn": int(
                (fn_b & (pa == 1)).sum()
            ),
            "b_rescues_a_fn": int(
                (fn_a & (pb == 1)).sum()
            ),
            "a_rescues_b_fp": int(
                (fp_b & (pa == 0)).sum()
            ),
            "b_rescues_a_fp": int(
                (fp_a & (pb == 0)).sum()
            ),
            "disagreement_rate": float(
                (pa != pb).mean()
            ),
            "double_fault_rate": (
                common_errors / len(y)
            ),
            "pearson": pearson,
            "spearman": spearman,
            "oracle_accuracy": oracle_acc,
            "oracle_gain_vs_best": (
                oracle_acc - max(acc_a, acc_b)
            ),
            "soft_accuracy": (
                soft_metrics["accuracy"]
            ),
            "soft_f1": soft_metrics["f1"],
            "soft_roc_auc": (
                soft_metrics["roc_auc"]
            ),
            "soft_fn": soft_metrics["fn"],
            "soft_fp": soft_metrics["fp"]
        })

    for i in range(len(members)):
        double_fault[i, i] = errors[:, i].mean()

    pairs = pd.DataFrame(pair_records)

    all_pairs.append(pairs)

    pairs.to_csv(
        OUT / f"{group}_model_pairs.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Probability correlation matrices

    pearson_matrix = matrix.corr(
        method="pearson"
    )

    spearman_matrix = matrix.corr(
        method="spearman"
    )

    pearson_matrix.to_csv(
        OUT / f"{group}_pearson.csv"
    )

    spearman_matrix.to_csv(
        OUT / f"{group}_spearman.csv"
    )

    pd.DataFrame(
        double_fault,
        index=members,
        columns=members
    ).to_csv(
        OUT / f"{group}_double_fault.csv"
    )

    # All model oracle

    all_oracle_correct = correct.any(axis=1)

    all_wrong = ~all_oracle_correct

    oracle_accuracy = float(
        all_oracle_correct.mean()
    )

    all_soft = P.mean(axis=1)

    all_soft_metrics = calculate_metrics(
        y, all_soft
    )

    # Architecture-balanced soft voting

    architectures = sorted({
        inventory.loc[m, "architecture"]
        for m in members
    })

    architecture_probs = []

    for architecture in architectures:

        indices = [
            i for i, m in enumerate(members)
            if inventory.loc[
                m, "architecture"
            ] == architecture
        ]

        architecture_probs.append(
            P[:, indices].mean(axis=1)
        )

    balanced_probs = np.column_stack(
        architecture_probs
    ).mean(axis=1)

    balanced_metrics = calculate_metrics(
        y, balanced_probs
    )

    # Save difficult individual cases

    for k, digest in enumerate(image_ids):

        all_cases.append({
            "group": group,
            "sha256": digest,
            "label": int(y[k]),
            "models": len(members),
            "correct_models": int(
                correct[k].sum()
            ),
            "wrong_models": int(
                errors[k].sum()
            ),
            "all_models_wrong": bool(
                all_wrong[k]
            ),
            "probability_mean": float(
                P[k].mean()
            ),
            "probability_std": float(
                P[k].std()
            ),
            "wrong_model_ids": ";".join([
                members[i]
                for i in np.flatnonzero(errors[k])
            ]),
            "correct_model_ids": ";".join([
                members[i]
                for i in np.flatnonzero(correct[k])
            ])
        })

    best_accuracy = individual.sort_values(
        "accuracy", ascending=False
    ).iloc[0]

    best_f1 = individual.sort_values(
        "f1", ascending=False
    ).iloc[0]

    best_pair = pairs.sort_values(
        "soft_f1", ascending=False
    ).iloc[0]

    summary.append({
        "group": group,
        "models": len(members),
        "images": len(y),
        "pairs": len(pairs),
        "best_individual_model_accuracy":
            best_accuracy.model_id,
        "best_individual_accuracy":
            float(best_accuracy.accuracy),
        "best_individual_model_f1":
            best_f1.model_id,
        "best_individual_f1":
            float(best_f1.f1),
        "all_model_oracle_accuracy":
            oracle_accuracy,
        "oracle_gain":
            oracle_accuracy
            - float(best_accuracy.accuracy),
        "all_models_wrong":
            int(all_wrong.sum()),
        "all_models_missed_fractures":
            int((all_wrong & (y == 1)).sum()),
        "all_models_false_positives":
            int((all_wrong & (y == 0)).sum()),
        "all_soft_f1":
            all_soft_metrics["f1"],
        "architecture_balanced_f1":
            balanced_metrics["f1"],
        "architecture_balanced_auc":
            balanced_metrics["roc_auc"],
        "best_pair_a":
            best_pair.model_a,
        "best_pair_b":
            best_pair.model_b,
        "best_pair_f1":
            float(best_pair.soft_f1)
    })

    if group in {
        "ALL37",
        "MODERN20",
        "V2_V3_HETEROGENEOUS",
        "V4",
        "V5"
    }:

        save_matrix(
            spearman_matrix.to_numpy(),
            members,
            f"{group}: prediction correlation",
            FIG / f"{group}_spearman.png",
            vmin=-1,
            vmax=1,
            cmap="coolwarm"
        )

        save_matrix(
            double_fault,
            members,
            f"{group}: double fault rate",
            FIG / f"{group}_double_fault.png",
            vmin=0,
            cmap="magma"
        )

    print(
        f"{group:<24} "
        f"{len(members):>2} models | "
        f"{len(y):>4} images | "
        f"{len(pairs):>3} pairs",
        flush=True
    )


# Save combined results.

pairs = pd.concat(
    all_pairs, ignore_index=True
)

individual = pd.concat(
    all_individual, ignore_index=True
)

cases = pd.DataFrame(all_cases)

summary = pd.DataFrame(summary)

pairs.to_csv(
    OUT / "all_pair_complementarity.csv",
    index=False,
    encoding="utf-8-sig"
)

individual.to_csv(
    OUT / "individual_error_contribution.csv",
    index=False,
    encoding="utf-8-sig"
)

cases.to_csv(
    OUT / "case_level_error_analysis.csv",
    index=False,
    encoding="utf-8-sig"
)

cases[cases.all_models_wrong].to_csv(
    OUT / "all_models_failed_cases.csv",
    index=False,
    encoding="utf-8-sig"
)

summary.to_csv(
    OUT / "group_complementarity_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

# Oracle visualization

plot_groups = [
    "ALL37",
    "MODERN20",
    "V2_V3_HETEROGENEOUS",
    "V4",
    "V5"
]

plot = summary.set_index(
    "group"
).loc[plot_groups]

x = np.arange(len(plot))
width = 0.36

fig, ax = plt.subplots(figsize=(11, 6))

ax.bar(
    x - width / 2,
    plot.best_individual_accuracy * 100,
    width,
    label="Best individual model"
)

ax.bar(
    x + width / 2,
    plot.all_model_oracle_accuracy * 100,
    width,
    label="Theoretical oracle"
)

ax.set_xticks(
    x,
    ["ALL37", "MODERN20", "V2/V3", "V4", "V5"]
)

ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 105)

ax.set_title(
    "Theoretical classifier complementarity"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    FIG / "oracle_complementarity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Compact terminal output.

print("\nGROUP COMPLEMENTARITY SUMMARY")

print(summary[[
    "group",
    "best_individual_accuracy",
    "all_model_oracle_accuracy",
    "all_models_wrong",
    "best_individual_f1",
    "all_soft_f1",
    "architecture_balanced_f1",
    "best_pair_f1"
]].round(4).to_string(index=False))

print("\nTOP 5 SOFT VOTING PAIRS - ALL37")

top = pairs[
    pairs.group == "ALL37"
].sort_values(
    ["soft_f1", "soft_roc_auc"],
    ascending=False
).head(5)

print(top[[
    "model_a",
    "model_b",
    "soft_f1",
    "soft_roc_auc",
    "common_fn",
    "common_fp"
]].round(4).to_string(index=False))

final = {
    "status": "COMPLETED",
    "groups": len(summary),
    "pair_comparisons": len(pairs),
    "individual_model_evaluations":
        len(individual),
    "case_level_records": len(cases),
    "figures": len(list(FIG.glob("*.png"))),
    "threshold": 0.5,
    "new_neural_network_inference": False,
    "calibration_performed": False,
    "test_datasets_accessed": False
}

(OUT / "complementarity_summary.json").write_text(
    json.dumps(final, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(final, indent=2))

print("\nRESULTS:", OUT)

