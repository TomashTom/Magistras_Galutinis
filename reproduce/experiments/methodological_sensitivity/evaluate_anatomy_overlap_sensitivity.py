from pathlib import Path
import pandas as pd
import numpy as np
import hashlib
import json

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)

root = Path.cwd()

print("11.101.2.1 - ANATOMY OVERLAP SENSITIVITY")

validation_path = root / (
    "03_Eksperimentiniai_tyrimai/08_Anatomy_MIX/NEW/"
    "results/anatomy_mix_v1/validation_final/V5_validation.csv"
)

expected_hash = (
    "e6f8ef5c5d7e3c180c44ac2f32834bf"
    "557195fc0cab77e07ecf146d1b0ca346a"
)

actual_hash = hashlib.sha256(
    validation_path.read_bytes()
).hexdigest()

if actual_hash != expected_hash:
    raise RuntimeError("Validation manifest SHA256 mismatch")

validation = pd.read_csv(validation_path)

hash_col = "image_sha256"

if hash_col not in validation.columns:
    raise RuntimeError("image_sha256 column not found")

hash_values = (
    validation[hash_col]
    .astype(str)
    .str.strip()
    .str.lower()
)

if not hash_values.str.fullmatch(r"[a-f0-9]{64}").all():
    raise RuntimeError("Invalid image SHA256 values")

validation_hashes = set(hash_values)

assert len(validation_hashes) == 85

print("Validation manifest SHA256: PASS")
print("Selected hash column:", hash_col)
print("Unique validation images:", len(validation_hashes))

base = root / "05_End_to_End_vertinimas"

paths = {
    "TEST212": base / (
        "01_TEST212/NEW/results/fusion_v6/"
        "final_test_evaluation/TEST212/paired_comparison/"
        "fusion_v2_v6_all_paired_predictions.csv"
    ),
    "TEST289": base / (
        "02_TEST289/NEW/results/fusion_v6/"
        "final_test_evaluation/TEST_EXTENSION/"
        "TEST_EXTENSION289/live_evaluation/case_predictions.csv"
    ),
    "TEST515": base / (
        "04_TEST515/NEW/results/fusion_v6/"
        "final_test_evaluation/TEST515/live_evaluation/"
        "case_predictions.csv"
    )
}

expected = {
    "TEST212": (212, 5, 73, 100, 6, 33),
    "TEST289": (289, 0, 50, 117, 109, 13),
    "TEST515": (515, 6, 235, 258, 2, 20),
    "TEST1016": (1016, 11, 358, 475, 117, 66)
}


def binary(series):

    mapping = {
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0,
        "1.0": 1,
        "0.0": 0
    }

    result = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map(mapping)
    )

    if result.isna().any():
        raise RuntimeError(
            f"Unknown binary values: "
            f"{series[result.isna()].unique()}"
        )

    return result.astype(int)


def zone(series):

    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"[\s_-]+", "", regex=True)
    )


datasets = {}

for name, path in paths.items():

    if not path.is_file():
        raise RuntimeError(f"Missing prediction file: {path}")

    df = pd.read_csv(path)

    required = {
        "sha256",
        "gt_fracture",
        "pred_fracture",
        "fracture_probability",
        "gt_zone",
        "pred_zone"
    }

    missing = required - set(df.columns)

    if missing:
        raise RuntimeError(
            f"{name}: missing columns {sorted(missing)}"
        )

    df["sha256"] = (
        df["sha256"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    assert df["sha256"].str.fullmatch(r"[a-f0-9]{64}").all()
    assert df["sha256"].is_unique

    df["gt_fracture"] = binary(df["gt_fracture"])
    df["pred_fracture"] = binary(df["pred_fracture"])

    df["fracture_probability"] = pd.to_numeric(
        df["fracture_probability"],
        errors="raise"
    )

    assert df["fracture_probability"].between(0, 1).all()

    assert (
        df["pred_fracture"]
        == (df["fracture_probability"] >= 0.56).astype(int)
    ).all()

    df["dataset"] = name

    df["anatomy_validation_overlap"] = (
        df["sha256"].isin(validation_hashes)
    )

    datasets[name] = df


datasets["TEST1016"] = pd.concat(
    list(datasets.values()),
    ignore_index=True
)

assert datasets["TEST1016"]["sha256"].is_unique

print("\nINPUT VERIFICATION")

for name, df in datasets.items():

    n, overlap, tp0, tn0, fp0, fn0 = expected[name]

    tn, fp, fn, tp = confusion_matrix(
        df["gt_fracture"],
        df["pred_fracture"],
        labels=[0, 1]
    ).ravel()

    assert len(df) == n, f"{name}: incorrect dataset size"

    assert (
        df["anatomy_validation_overlap"].sum() == overlap
    ), f"{name}: incorrect overlap count"

    assert (
        tp, tn, fp, fn
    ) == (
        tp0, tn0, fp0, fn0
    ), f"{name}: baseline confusion matrix mismatch"

    print(
        f"{name}: N={n}, overlap={overlap}, baseline=PASS"
    )


def diagnostic_metrics(df):

    y = df["gt_fracture"]
    pred = df["pred_fracture"]
    p = df["fracture_probability"]

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1]
    ).ravel()

    return {
        "n": int(len(df)),
        "positive": int(y.sum()),
        "negative": int((y == 0).sum()),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        ),
        "sensitivity": float(
            recall_score(y, pred, zero_division=0)
        ),
        "specificity": float(tn / (tn + fp)),
        "precision": float(
            precision_score(y, pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y, pred, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc_ap": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p))
    }


def ratio(a, b):

    return float(a / b) if b else None


def zone_metrics(df):

    valid_zones = {"proximal", "shaft", "distal"}

    gt = zone(df["gt_zone"])
    pred = zone(df["pred_zone"])

    eligible = (
        (df["gt_fracture"] == 1)
        & df["dataset"].isin(["TEST212", "TEST289"])
        & gt.isin(valid_zones)
    )

    if not eligible.any():
        return None

    tp = eligible & (df["pred_fracture"] == 1)

    determined = eligible & pred.isin(valid_zones)

    correct = eligible & (gt == pred)

    end_to_end_correct = correct & tp

    return {
        "eligible_positive": int(eligible.sum()),
        "true_positive": int(tp.sum()),
        "zone_determined": int(determined.sum()),
        "zone_correct": int(correct.sum()),
        "end_to_end_correct": int(end_to_end_correct.sum()),

        "zone_coverage": ratio(
            determined.sum(),
            eligible.sum()
        ),

        "zone_accuracy_when_determined": ratio(
            correct.sum(),
            determined.sum()
        ),

        "zone_accuracy_given_tp": ratio(
            end_to_end_correct.sum(),
            tp.sum()
        ),

        "positive_end_to_end_accuracy": ratio(
            end_to_end_correct.sum(),
            eligible.sum()
        )
    }


def localization_metrics(df):

    if "gt_bbox_count" not in df or "top1_iou" not in df:
        return None

    bbox_count = pd.to_numeric(
        df["gt_bbox_count"],
        errors="coerce"
    )

    eligible = (
        (df["gt_fracture"] == 1)
        & df["dataset"].isin(["TEST289", "TEST515"])
        & (bbox_count > 0)
    )

    iou = pd.to_numeric(
        df.loc[eligible, "top1_iou"],
        errors="coerce"
    )

    observed = iou.dropna()

    assert observed.between(0, 1).all()

    n = int(eligible.sum())

    if not n:
        return None

    return {
        "eligible_positive": n,
        "iou_available": int(observed.size),
        "iou_missing": int(iou.isna().sum()),

        "mean_iou_observed": (
            float(observed.mean())
            if len(observed)
            else None
        ),

        "iou50_observed": ratio(
            (observed >= 0.5).sum(),
            len(observed)
        ),

        "iou50_all_eligible_missing_as_failure": ratio(
            (observed >= 0.5).sum(),
            n
        )
    }


def compare(name, df):

    filtered = df.loc[
        ~df["anatomy_validation_overlap"]
    ].copy()

    result = {
        "dataset": name,
        "excluded": int(len(df) - len(filtered))
    }

    for category, function in [
        ("diagnostic", diagnostic_metrics),
        ("zone", zone_metrics),
        ("localization", localization_metrics)
    ]:

        result[category] = {
            "before": function(df),
            "after": function(filtered)
        }

    return result


reports = []
table = []

count_fields = {
    "n",
    "positive",
    "negative",
    "tp",
    "tn",
    "fp",
    "fn",
    "eligible_positive",
    "true_positive",
    "zone_determined",
    "zone_correct",
    "end_to_end_correct",
    "iou_available",
    "iou_missing"
}

for name, df in datasets.items():

    report = compare(name, df)

    reports.append(report)

    for category in (
        "diagnostic",
        "zone",
        "localization"
    ):

        before = report[category]["before"]
        after = report[category]["after"]

        if before is None or after is None:
            continue

        for metric, old in before.items():

            new = after[metric]

            delta = (
                float(new - old)
                if old is not None and new is not None
                else None
            )

            table.append({
                "dataset": name,
                "category": category,
                "metric": metric,
                "before": old,
                "after": new,
                "difference": delta,

                "difference_pp": (
                    delta * 100
                    if delta is not None
                    and metric not in count_fields
                    and metric not in {
                        "brier",
                        "mean_iou_observed"
                    }
                    else None
                )
            })


output = root / (
    "results/methodological_sensitivity/"
    "anatomy_validation_overlap"
)

output.mkdir(parents=True, exist_ok=True)

pd.DataFrame(table).to_csv(
    output / "sensitivity_metrics.csv",
    index=False
)

excluded = datasets["TEST1016"].loc[
    datasets["TEST1016"]["anatomy_validation_overlap"],
    [
        "dataset",
        "sha256",
        "gt_fracture",
        "pred_fracture",
        "fracture_probability",
        "gt_zone",
        "pred_zone"
    ]
]

assert len(excluded) == 11

excluded.to_csv(
    output / "excluded_images.csv",
    index=False
)

summary = {
    "status": "COMPUTED",
    "validation_manifest_sha256": expected_hash,
    "validation_hash_column": hash_col,
    "validation_unique_images": len(validation_hashes),
    "excluded_unique_images": len(excluded),
    "threshold": 0.56,
    "original_results_modified": False,
    "models_retrained": False,
    "inference_repeated": False,
    "test289_expert_validation_completed": False,
    "test515_candidate_zones_used_as_ground_truth": False,
    "statistical_significance_tested": False,

    "source_files": {
        name: {
            "path": str(path.relative_to(root)),
            "sha256": hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        }
        for name, path in paths.items()
    },

    "results": reports
}

(output / "sensitivity_report.json").write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False,
        allow_nan=False
    ),
    encoding="utf-8"
)

print("\nDIAGNOSTIC SENSITIVITY")

for report in reports:

    name = report["dataset"]

    b = report["diagnostic"]["before"]
    a = report["diagnostic"]["after"]

    print(f"\n{name}: {b['n']} -> {a['n']}")

    for key in (
        "accuracy",
        "sensitivity",
        "specificity",
        "f1"
    ):

        print(
            f"  {key}: {b[key]*100:.2f}% -> "
            f"{a[key]*100:.2f}% "
            f"({(a[key]-b[key])*100:+.2f} pp)"
        )


print("\nZONE AND LOCALIZATION SENSITIVITY")

for report in reports:

    print(report["dataset"])

    for category, key in [
        (
            "zone",
            "positive_end_to_end_accuracy"
        ),
        (
            "localization",
            "iou50_all_eligible_missing_as_failure"
        )
    ]:

        b = report[category]["before"]
        a = report[category]["after"]

        if (
            b and a
            and b[key] is not None
            and a[key] is not None
        ):

            print(
                f"  {key}: {b[key]*100:.2f}% -> "
                f"{a[key]*100:.2f}% "
                f"({(a[key]-b[key])*100:+.2f} pp)"
            )

print("\nEXCLUDED IMAGE SUMMARY")

for name, group in excluded.groupby("dataset"):

    positives = int(group["gt_fracture"].sum())

    correct = int(
        (group["gt_fracture"] == group["pred_fracture"]).sum()
    )

    print(
        f"{name}: excluded={len(group)}, "
        f"positive={positives}, correct={correct}"
    )

print("\nExcluded images:", len(excluded))
print("Reports saved: 3")
print("Original results modified: NO")
print("Models retrained: NO")
print("Inference repeated: NO")
print("STATUS: SENSITIVITY_COMPUTED")