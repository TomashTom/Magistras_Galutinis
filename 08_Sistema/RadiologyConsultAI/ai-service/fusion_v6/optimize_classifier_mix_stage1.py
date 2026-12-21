import json
import hashlib

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    brier_score_loss
)

EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/classifier_mix_v1"

VALID = ROOT / "optimization_validation"
INF = ROOT / "inference_corrected"
OUT = ROOT / "optimization_stage1"

OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261215
N_FOLDS = 5

THRESHOLDS = np.unique(
    np.r_[
        np.arange(0.10, 0.901, 0.02),
        0.5
    ]
)

def sha(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

lock_path = VALID / "_FROZEN.json"

lock = json.loads(
    lock_path.read_text(encoding="utf-8-sig")
)

assert lock["status"] == "FROZEN"
assert lock["missing_predictions"] == 0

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

assert np.isfinite(predictions.probability).all()
assert np.isfinite(predictions.logit).all()


def sigmoid(x):

    x = np.clip(x, -80, 80)

    return 1 / (1 + np.exp(-x))


def metrics(y, p, threshold=0.5):

    h = (p >= threshold).astype(int)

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
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


def best_threshold(y, p):

    thresholds = THRESHOLDS[:, None]

    h = p[None, :] >= thresholds

    positives = y[None, :] == 1
    negatives = ~positives

    tp = (h & positives).sum(axis=1)
    fp = (h & negatives).sum(axis=1)
    fn = ((~h) & positives).sum(axis=1)
    tn = ((~h) & negatives).sum(axis=1)

    f1 = (
        2 * tp /
        np.maximum(1, 2 * tp + fp + fn)
    )

    sensitivity = tp / max(1, int(y.sum()))

    specificity = tn / max(
        1, int((y == 0).sum())
    )

    balanced = (
        sensitivity + specificity
    ) / 2

    ranking = np.lexsort((
        -np.abs(THRESHOLDS - 0.5),
        balanced,
        sensitivity,
        f1
    ))

    return float(THRESHOLDS[ranking[-1]])


def combine(P, Z, members, indices, method):

    indices = list(indices)

    p = P[:, indices]
    z = Z[:, indices]

    if method == "SOFT":
        return p.mean(axis=1)

    if method == "HARD":
        return (p >= 0.5).mean(axis=1)

    if method == "LOGIT":
        return sigmoid(z.mean(axis=1))

    if method == "MEDIAN":
        return np.median(p, axis=1)

    if method == "ARCH_BALANCED":

        architectures = sorted({
            inventory.loc[
                members[i], "architecture"
            ]
            for i in indices
        })

        values = []

        for architecture in architectures:

            selected = [
                i for i in indices
                if inventory.loc[
                    members[i], "architecture"
                ] == architecture
            ]

            values.append(
                P[:, selected].mean(axis=1)
            )

        return np.column_stack(
            values
        ).mean(axis=1)

    raise ValueError(method)


def patient_groups(frame):

    values = []

    for row in frame.itertuples(index=False):

        patient = (
            "" if pd.isna(row.patients)
            else str(row.patients).strip()
        )

        if patient:

            values.append(
                "PATIENT:" + patient
            )

        else:

            values.append(
                "UNKNOWN:" +
                str(row.image_identity)
            )

    return np.asarray(values)


def select_ranked_models(y, P):

    scores = []

    for i in range(P.shape[1]):

        scores.append((
            i,
            roc_auc_score(y, P[:, i]),
            f1_score(
                y,
                P[:, i] >= 0.5,
                zero_division=0
            )
        ))

    scores.sort(
        key=lambda x: (x[1], x[2]),
        reverse=True
    )

    return [x[0] for x in scores]


def build_candidates(y, P, Z, members):

    n = len(members)

    ranked = select_ranked_models(y, P)

    candidates = []

    # Individual models
    for i in range(n):

        candidates.append((
            "INDIVIDUAL",
            "SOFT",
            (i,)
        ))

    # All model voting
    for method in [
        "SOFT",
        "HARD",
        "LOGIT",
        "MEDIAN",
        "ARCH_BALANCED"
    ]:

        candidates.append((
            "ALL_" + method,
            method,
            tuple(range(n))
        ))

    # Top-K selected only on fitting folds
    for k in [2, 3, 4, 5, 6, 8, 10]:

        if k >= n:
            continue

        selected = tuple(ranked[:k])

        for method in [
            "SOFT",
            "LOGIT",
            "ARCH_BALANCED"
        ]:

            candidates.append((
                f"TOP{k}_{method}",
                method,
                selected
            ))

    # Pair combinations
    for selected in combinations(range(n), 2):

        for method in [
            "SOFT",
            "LOGIT"
        ]:

            candidates.append((
                "PAIR_" + method,
                method,
                selected
            ))

    # Triplets: restricted to strongest 8 models
    pool = ranked[:min(8, n)]

    for selected in combinations(pool, 3):

        for method in [
            "SOFT",
            "LOGIT",
            "ARCH_BALANCED"
        ]:

            candidates.append((
                "TRIPLE_" + method,
                method,
                selected
            ))

    # Greedy complementary additions
    selected = [ranked[0]]

    for step in range(2, min(n, 6) + 1):

        options = []

        for j in range(n):

            if j in selected:
                continue

            trial = selected + [j]

            p = combine(
                P, Z, members,
                trial, "SOFT"
            )

            t = best_threshold(y, p)

            score = f1_score(
                y,
                p >= t,
                zero_division=0
            )

            options.append((
                score,
                roc_auc_score(y, p),
                j
            ))

        chosen = max(options)[2]

        selected.append(chosen)

        candidates.append((
            f"GREEDY_COMPLEMENTARY_{step}",
            "SOFT",
            tuple(selected)
        ))

    return candidates


def choose_candidates(y, P, Z, members):

    candidates = build_candidates(
        y, P, Z, members
    )

    selected = {}

    for family, method, indices in candidates:

        p = combine(
            P, Z, members,
            indices, method
        )

        threshold = best_threshold(y, p)

        h = p >= threshold

        score = (
            f1_score(
                y, h,
                zero_division=0
            ),
            balanced_accuracy_score(y, h),
            roc_auc_score(y, p),
            -len(indices)
        )

        record = {
            "family": family,
            "method": method,
            "indices": indices,
            "threshold": threshold,
            "score": score
        }

        if (
            family not in selected
            or score > selected[family]["score"]
        ):

            selected[family] = record

    selected["BEST_STAGE1"] = max(
        selected.values(),
        key=lambda r: r["score"]
    ).copy()

    selected["BEST_STAGE1"]["family"] = (
        "BEST_STAGE1"
    )

    return selected, len(candidates)


print("=" * 80)
print("CLASSIFIER MIX - OPTIMIZATION STAGE 1")
print("=" * 80)

fold_records = []
oof_records = []
summary_records = []
group_reports = []

for entry in lock["optimization_manifests"]:

    group = entry["group"]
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
    ].copy()

    assert len(subset) == len(ids) * len(members)

    label_check = subset.merge(
        truth[["sha256", "label"]],
        on="sha256",
        suffixes=("_prediction", "_truth")
    )

    assert (
        label_check.label_prediction ==
        label_check.label_truth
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

    assert np.isfinite(P).all()
    assert np.isfinite(Z).all()

    # Find a valid grouped split with both classes.
    splits = None

    for n_folds in [5, 4, 3]:

        for attempt in range(20):

            splitter = StratifiedGroupKFold(
                n_splits=n_folds,
                shuffle=True,
                random_state=SEED + attempt
            )

            candidate_splits = list(
                splitter.split(
                    P, y, patient_ids
                )
            )

            if all(
                len(np.unique(y[a])) == 2
                and len(np.unique(y[b])) == 2
                for a, b in candidate_splits
            ):

                splits = candidate_splits
                break

        if splits is not None:
            break

    if splits is None:

        raise RuntimeError(
            f"No valid patient folds: {group}"
        )

    print(
        f"\n{group}: {len(members)} models | "
        f"{len(y)} images | {len(splits)} folds",
        flush=True
    )

    group_oof = []

    candidate_counts = []

    for fold, (fit, evaluate) in enumerate(
        splits, 1
    ):

        assert not (
            set(patient_ids[fit]) &
            set(patient_ids[evaluate])
        )

        chosen, n_candidates = choose_candidates(
            y[fit],
            P[fit],
            Z[fit],
            members
        )

        candidate_counts.append(n_candidates)

        # Fixed, non-optimized baseline.
        chosen["FIXED_ALL_SOFT_050"] = {
            "family": "FIXED_ALL_SOFT_050",
            "method": "SOFT",
            "indices": tuple(range(len(members))),
            "threshold": 0.5
        }

        chosen["FIXED_ARCH_BALANCED_050"] = {
            "family": "FIXED_ARCH_BALANCED_050",
            "method": "ARCH_BALANCED",
            "indices": tuple(range(len(members))),
            "threshold": 0.5
        }

        for family, record in chosen.items():

            indices = record["indices"]
            method = record["method"]
            threshold = record["threshold"]

            p = combine(
                P[evaluate],
                Z[evaluate],
                members,
                indices,
                method
            )

            h = (p >= threshold).astype(int)

            selected_ids = [
                members[i] for i in indices
            ]

            result = metrics(
                y[evaluate], p, threshold
            )

            fold_records.append({
                "group": group,
                "fold": fold,
                "family": family,
                "method": method,
                "selected_models":
                    ";".join(selected_ids),
                "model_count": len(indices),
                "threshold": threshold,
                "fit_images": len(fit),
                "evaluation_images": len(evaluate),
                **result
            })

            for k, case in enumerate(evaluate):

                group_oof.append({
                    "group": group,
                    "family": family,
                    "fold": fold,
                    "sha256": ids[case],
                    "patient_group":
                        patient_ids[case],
                    "label": int(y[case]),
                    "probability": float(p[k]),
                    "prediction": int(h[k]),
                    "threshold": threshold,
                    "selected_models":
                        ";".join(selected_ids)
                })

        print(
            f"  Fold {fold}/{len(splits)} | "
            f"{n_candidates} configurations",
            flush=True
        )

    oof = pd.DataFrame(group_oof)

    for family, part in oof.groupby("family"):

        assert len(part) == len(truth)
        assert part.sha256.is_unique

        yt = part.label.to_numpy()
        pt = part.probability.to_numpy()
        ht = part.prediction.to_numpy()

        tn, fp, fn, tp = confusion_matrix(
            yt, ht, labels=[0, 1]
        ).ravel()

        summary_records.append({
            "group": group,
            "family": family,
            "images": len(part),
            "folds": len(splits),
            "accuracy":
                accuracy_score(yt, ht),
            "balanced_accuracy":
                balanced_accuracy_score(yt, ht),
            "sensitivity":
                tp / max(1, tp + fn),
            "specificity":
                tn / max(1, tn + fp),
            "precision":
                precision_score(
                    yt, ht, zero_division=0
                ),
            "f1":
                f1_score(
                    yt, ht, zero_division=0
                ),
            "roc_auc":
                roc_auc_score(yt, pt),
            "pr_auc_ap":
                average_precision_score(yt, pt),
            "brier":
                brier_score_loss(yt, pt),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        })

    oof_records.extend(group_oof)

    group_reports.append({
        "group": group,
        "images": len(y),
        "folds": len(splits),
        "patient_groups":
            len(np.unique(patient_ids)),
        "unknown_patient_images": int(
            sum(
                x.startswith("UNKNOWN:")
                for x in patient_ids
            )
        ),
        "configuration_evaluations":
            sum(candidate_counts)
    })


summary = pd.DataFrame(summary_records)

folds = pd.DataFrame(fold_records)

oof = pd.DataFrame(oof_records)

summary.to_csv(
    OUT / "stage1_oof_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

folds.to_csv(
    OUT / "stage1_fold_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

oof.to_csv(
    OUT / "stage1_oof_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(group_reports).to_csv(
    OUT / "stage1_group_report.csv",
    index=False,
    encoding="utf-8-sig"
)

best = (
    summary.sort_values(
        ["f1", "roc_auc"],
        ascending=False
    )
    .groupby("group")
    .head(1)
)

best.to_csv(
    OUT / "stage1_best_families.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 80)
print("BEST OOF MIX PER GROUP")
print("=" * 80)

print(best[[
    "group",
    "family",
    "images",
    "f1",
    "sensitivity",
    "specificity",
    "roc_auc"
]].round(4).to_string(index=False))

print("\nBEST INDIVIDUAL VS BEST MIX")

for group in [
    "ALL37",
    "MODERN20",
    "V2_V3_HETEROGENEOUS",
    "V4",
    "V5"
]:

    table = summary[summary.group == group]

    individual = table[
        table.family == "INDIVIDUAL"
    ].iloc[0]

    mixed = table[
        table.family != "INDIVIDUAL"
    ].sort_values(
        "f1", ascending=False
    ).iloc[0]

    print(
        f"{group:<24} "
        f"individual F1={individual.f1:.4f} | "
        f"MIX F1={mixed.f1:.4f} | "
        f"delta={mixed.f1-individual.f1:+.4f}"
    )

report = {
    "status": "COMPLETED",
    "groups": len(group_reports),
    "configuration_evaluations": int(
        sum(
            r["configuration_evaluations"]
            for r in group_reports
        )
    ),
    "oof_metric_rows": len(summary),
    "fold_metric_rows": len(folds),
    "oof_predictions": len(oof),
    "patient_grouped_cv": True,
    "model_selection_inside_folds": True,
    "threshold_selection_inside_folds": True,
    "calibration_performed": False,
    "stacking_performed": False,
    "final_classifier_frozen": False,
    "test_datasets_accessed": False,
    "new_neural_network_inference": False
}

(OUT / "stage1_summary.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

