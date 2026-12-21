import json
from pathlib import Path

import pandas as pd
import numpy as np

EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/classifier_mix_v1"

INV = ROOT / "inventory"
INF = ROOT / "inference"
OUT = ROOT / "metric_reproduction"

OUT.mkdir(parents=True, exist_ok=True)

inventory = pd.read_csv(
    INV / "classifier_model_inventory.csv"
)

metadata = json.loads(
    (INV / "model_configs_and_metadata.json")
    .read_text(encoding="utf-8-sig")
)

metrics = pd.read_csv(
    INF / "original_valid_metrics.csv"
)

assert len(metrics) == 37

print("=" * 80)
print("CLASSIFIER MIX - ORIGINAL VALID METRIC REPRODUCTION")
print("=" * 80)

aliases = {
    "roc_auc": [
        "best_val_roc_auc",
        "best_roc_auc",
        "val_roc_auc",
        "roc_auc"
    ],
    "f1": [
        "best_val_f1",
        "val_f1",
        "f1",
        "f1_score"
    ],
    "accuracy": [
        "best_val_accuracy",
        "val_accuracy",
        "accuracy",
        "acc"
    ],
    "sensitivity": [
        "val_sensitivity",
        "sensitivity",
        "val_recall",
        "recall"
    ],
    "specificity": [
        "val_specificity",
        "specificity"
    ]
}

def flatten(obj, prefix=""):

    result = []

    if isinstance(obj, dict):

        for key, value in obj.items():

            path = (
                f"{prefix}.{key}"
                if prefix else str(key)
            )

            result.extend(
                flatten(value, path)
            )

    elif isinstance(obj, (float, int)):

        if not isinstance(obj, bool):

            result.append(
                (prefix, float(obj))
            )

    return result


records = []
available = []

for row in metrics.itertuples(index=False):

    info = metadata[row.model_id]

    ckpt = flatten(
        info.get(
            "checkpoint_metadata", {}
        )
    )

    cfg = flatten(
        info.get("config", {})
    )

    sources = [
        ("CHECKPOINT", ckpt),
        ("CONFIG", cfg)
    ]

    for source, values in sources:

        for key, value in values:

            available.append({
                "model_id": row.model_id,
                "source": source,
                "key": key,
                "value": value
            })

    for metric, names in aliases.items():

        candidates = []

        for source, values in sources:

            for key, value in values:

                leaf = key.split(".")[-1].lower()

                if leaf in names and 0 <= value <= 1:

                    candidates.append({
                        "source": source,
                        "key": key,
                        "value": value
                    })

        current = float(
            getattr(row, metric)
        )

        unique = {
            round(c["value"], 10)
            for c in candidates
        }

        reference = np.nan
        difference = np.nan
        status = "REFERENCE_NOT_FOUND"

        if len(unique) == 1:

            reference = candidates[0]["value"]

            difference = current - reference

            if abs(difference) <= 0.0001:
                status = "MATCH"

            elif abs(difference) <= 0.001:
                status = "SMALL_DIFFERENCE"

            else:
                status = "REVIEW"

        elif len(unique) > 1:

            status = "AMBIGUOUS_REFERENCE"

        records.append({
            "model_id": row.model_id,
            "metric": metric,
            "new_value": current,
            "historical_value": reference,
            "difference": difference,
            "status": status,
            "reference_candidates":
                json.dumps(candidates)
        })

result = pd.DataFrame(records)

result.to_csv(
    OUT / "metric_reproduction.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(available).to_csv(
    OUT / "available_metadata_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nROC-AUC REPRODUCTION SUMMARY")

auc = result[
    result.metric == "roc_auc"
]

print(
    auc.status.value_counts().to_string()
)

print("\nALL METRICS REPRODUCTION SUMMARY")

print(
    result.status.value_counts().to_string()
)

print("\nORIGINAL VALID - TOP MODEL PER VERSION")

best = (
    metrics.sort_values(
        "roc_auc",
        ascending=False
    )
    .groupby("model_group")
    .head(1)
)

print(
    best[[
        "model_group",
        "model_id",
        "images",
        "f1",
        "roc_auc"
    ]]
    .round(4)
    .to_string(index=False)
)

review = auc[
    auc.status == "REVIEW"
]

if not review.empty:

    print("\nROC-AUC DIFFERENCES REQUIRING REVIEW")

    print(
        review[[
            "model_id",
            "historical_value",
            "new_value",
            "difference"
        ]]
        .round(6)
        .to_string(index=False)
    )

print("\nRESULTS:", OUT)
print("No new inference.")
print("No retraining.")
print("No TEST datasets accessed.")

