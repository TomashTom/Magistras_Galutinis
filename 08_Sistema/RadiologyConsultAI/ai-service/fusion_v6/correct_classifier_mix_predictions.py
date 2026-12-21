import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    brier_score_loss,
    log_loss
)

from classifier_mix_models import (
    load_model,
    read_image,
    build_model_transform,
    get_preprocessing_mode,
    predict_batch,
    sha256_file
)

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/classifier_mix_v1"

OLD = ROOT / "inference"
OUT = ROOT / "inference_corrected"

OUT.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda:0"
BATCH = 8

TARGETS = [
    "IND_DenseNet_V2A",
    "IND_DenseNet_V2B"
]

assert torch.cuda.is_available()

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

inventory = pd.read_csv(
    ROOT / "inventory/classifier_model_inventory.csv"
).set_index("model_id")

validated = pd.read_csv(
    ROOT / "model_validation/model_validation.csv"
).set_index("model_id")

fingerprints = pd.read_csv(
    ROOT / "image_fingerprints/image_fingerprints.csv",
    dtype=str
).set_index("expected_sha256")

links = pd.read_csv(
    ROOT / "dataset_links_final/final_model_dataset_links.csv"
)

old_summary = json.loads(
    (OLD / "inference_summary.json")
    .read_text(encoding="utf-8-sig")
)

old_path = OLD / "all_classifier_predictions.csv"

assert sha256_file(old_path) == (
    old_summary["prediction_registry_sha256"]
)

original = pd.read_csv(old_path)

assert len(original) == 34833

assert not original.duplicated(
    ["model_id", "sha256"]
).any()

groups = json.loads(
    (ROOT / "valid_candidates/model_groups.json")
    .read_text(encoding="utf-8-sig")
)

lock = json.loads(
    (ROOT / "validation_final/_FROZEN.json")
    .read_text(encoding="utf-8-sig")
)

assert lock["status"] == "FROZEN"


def safe_path(value):

    p = Path(value).resolve()

    assert p.is_relative_to(MAIN.resolve())

    for part in p.parts:

        s = part.lower()

        assert not (
            "locked" in s
            or "holdout" in s
            or "test50" in s
            or "test212" in s
            or "test515" in s
            or "test400" in s
            or s.startswith("test_")
            or s == "secondary_evaluation"
        ), p

    assert p.is_file()

    return p


class CorrectedDataset(Dataset):

    def __init__(self, frame, model_id, size):

        self.records = frame.to_dict("records")

        self.transform = build_model_transform(
            model_id, size
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):

        row = self.records[index]

        fp = fingerprints.loc[row["sha256"]]

        assert fp.status == "VERIFIED"

        path = safe_path(fp.image_path)

        image = read_image(path)

        return (
            self.transform(image),
            row["sha256"],
            row["label"]
        )


print("=" * 80)
print("CLASSIFIER MIX - TARGETED PREDICTION CORRECTION")
print("=" * 80)

corrected_parts = []
runtime = []

for model_id in TARGETS:

    row = inventory.loc[model_id]

    previous = original[
        original.model_id == model_id
    ].copy().sort_values("sha256")

    image_size = int(
        validated.loc[model_id, "image_size"]
    )

    model, state_hash = load_model(
        architecture=row.architecture,
        weights_path=row.weights,
        device=DEVICE,
        state_dict_key=row.state_dict_key,
        expected_sha256=row.sha256
    )

    assert state_hash == validated.loc[
        model_id, "state_dict_sha256"
    ]

    loader = DataLoader(
        CorrectedDataset(
            previous,
            model_id,
            image_size
        ),
        batch_size=BATCH,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    records = []

    for x, hashes, labels in loader:

        torch.cuda.synchronize()

        start = time.perf_counter()

        logits, probs = predict_batch(
            model,
            x,
            device=DEVICE,
            use_amp=False
        )

        torch.cuda.synchronize()

        elapsed = (
            time.perf_counter() - start
        ) * 1000 / len(hashes)

        assert np.isfinite(logits).all()
        assert np.isfinite(probs).all()

        for digest, label, z, p in zip(
            hashes,
            labels.tolist(),
            logits,
            probs
        ):

            records.append({
                "model_id": model_id,
                "sha256": digest,
                "label": int(label),
                "logit": float(z),
                "probability": float(p),
                "prediction_050": int(p >= 0.5),
                "batch_inference_ms_per_image": elapsed,
                "architecture": row.architecture,
                "model_group": row.group,
                "image_size": image_size
            })

    result = pd.DataFrame(records)

    assert len(result) == len(previous)
    assert result.sha256.is_unique

    check = previous[
        ["sha256", "label"]
    ].merge(
        result[["sha256", "label"]],
        on="sha256",
        suffixes=("_old", "_new"),
        validate="one_to_one"
    )

    assert len(check) == len(previous)
    assert (check.label_old == check.label_new).all()

    corrected_parts.append(result)

    result.to_csv(
        OUT / f"{model_id}_corrected.csv",
        index=False,
        encoding="utf-8-sig"
    )

    runtime.append({
        "model_id": model_id,
        "images": len(result),
        "batch_size": BATCH,
        "mean_batch_ms_per_image":
            float(result.batch_inference_ms_per_image.mean())
    })

    print(
        f"{model_id}: {len(result)} "
        "predictions corrected",
        flush=True
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()


# Combine corrected predictions with unchanged models.

unchanged = original[
    ~original.model_id.isin(TARGETS)
].copy()

predictions = pd.concat(
    [unchanged] + corrected_parts,
    ignore_index=True
)

assert len(predictions) == len(original)

assert not predictions.duplicated(
    ["model_id", "sha256"]
).any()

assert set(zip(
    predictions.model_id,
    predictions.sha256
)) == set(zip(
    original.model_id,
    original.sha256
))

predictions["preprocessing"] = (
    predictions.model_id.map(
        get_preprocessing_mode
    )
)

predictions["precision"] = "FP32"

predictions = predictions.sort_values(
    ["model_id", "sha256"]
).reset_index(drop=True)

# Verify that all other model predictions remain unchanged.

cols = [
    "model_id", "sha256",
    "label", "logit", "probability",
    "prediction_050"
]

pd.testing.assert_frame_equal(
    unchanged[cols].sort_values(
        ["model_id", "sha256"]
    ).reset_index(drop=True),

    predictions[
        ~predictions.model_id.isin(TARGETS)
    ][cols].sort_values(
        ["model_id", "sha256"]
    ).reset_index(drop=True)
)

output_path = OUT / "all_classifier_predictions.csv"

predictions.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Recalculate individual metrics for all groups.
# ==================================================

def calculate_metrics(y, p):

    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    pred = (p >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "images": len(y),
        "positive": int(y.sum()),
        "negative": int(len(y) - y.sum()),
        "threshold": 0.5,
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy":
            balanced_accuracy_score(y, pred),
        "sensitivity":
            recall_score(y, pred, zero_division=0),
        "specificity": tn / max(1, tn + fp),
        "precision":
            precision_score(y, pred, zero_division=0),
        "f1":
            f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc_ap": average_precision_score(y, p),
        "brier_score": brier_score_loss(y, p),
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


by_model = {
    name: frame
    for name, frame in predictions.groupby("model_id")
}

metrics = []


def evaluate(group, model_id, truth, kind):

    matched = truth[
        ["sha256", "label"]
    ].merge(
        by_model[model_id][
            ["sha256", "label", "probability"]
        ],
        on="sha256",
        suffixes=("_gt", "_pred"),
        validate="one_to_one"
    )

    assert len(matched) == len(truth)

    assert (
        matched.label_gt == matched.label_pred
    ).all()

    row = inventory.loc[model_id]

    metrics.append({
        "evaluation_group": group,
        "evaluation_type": kind,
        "model_id": model_id,
        "architecture": row.architecture,
        "model_group": row.group,
        **calculate_metrics(
            matched.label_gt,
            matched.probability
        )
    })


for entry in lock["manifests"]:

    path = safe_path(entry["path"])

    assert sha256_file(path) == entry["sha256"]

    truth = pd.read_csv(path)

    for model_id in groups[entry["group"]]:

        evaluate(
            entry["group"],
            model_id,
            truth,
            "AUDITED_COMMON_VALID"
        )


for row in links.itertuples(index=False):

    if row.split != "VALID":
        continue

    path = safe_path(row.csv_path)

    assert sha256_file(path) == row.csv_sha256

    source = pd.read_csv(path)

    label_col = (
        "label"
        if "label" in source.columns
        else "class_id"
    )

    truth = pd.DataFrame({
        "sha256": source.sha256.astype(str).str.lower(),
        "label": source[label_col].astype(int)
    })

    evaluate(
        f"OWN_{row.model_id}",
        row.model_id,
        truth,
        "ORIGINAL_VALID"
    )


metrics = pd.DataFrame(metrics)

assert len(metrics) == 184

metrics.to_csv(
    OUT / "individual_classifier_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

own = metrics[
    metrics.evaluation_type == "ORIGINAL_VALID"
]

own.to_csv(
    OUT / "original_valid_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(runtime).to_csv(
    OUT / "correction_runtime.csv",
    index=False,
    encoding="utf-8-sig"
)


# Historical ROC-AUC reproduction for corrected models.

references = pd.read_csv(
    ROOT / "metric_reproduction/metric_reproduction.csv"
)

references = references[
    references.metric == "roc_auc"
][["model_id", "historical_value"]]

comparison = own[
    own.model_id.isin(TARGETS)
][["model_id", "images", "f1", "roc_auc"]].merge(
    references,
    on="model_id",
    validate="one_to_one"
)

comparison["difference"] = (
    comparison.roc_auc
    - comparison.historical_value
)

comparison.to_csv(
    OUT / "corrected_historical_reproduction.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nCORRECTED HISTORICAL REPRODUCTION")
print(comparison.round(6).to_string(index=False))

print("\nTOP 5 - ALL37")

top = metrics[
    metrics.evaluation_group == "ALL37"
].sort_values(
    "roc_auc", ascending=False
).head(5)

print(top[[
    "model_id", "accuracy",
    "sensitivity", "specificity",
    "f1", "roc_auc"
]].round(4).to_string(index=False))


summary = {
    "status": "COMPLETED",
    "models": int(predictions.model_id.nunique()),
    "predictions": len(predictions),
    "corrected_models": TARGETS,
    "corrected_predictions": sum(
        len(p) for p in corrected_parts
    ),
    "unchanged_predictions": len(unchanged),
    "precision": "FP32",
    "metric_rows": len(metrics),
    "historical_auc_matches_corrected": int(
        (comparison.difference.abs() <= 0.0001).sum()
    ),
    "original_registry_preserved": True,
    "test_datasets_accessed": False,
    "retraining_performed": False,
    "prediction_registry_sha256":
        sha256_file(output_path),
    "preprocessing_module_sha256":
        sha256_file(EXP / "classifier_mix_models.py"),
    "validation_lock_sha256":
        sha256_file(ROOT / "validation_final/_FROZEN.json")
}

(OUT / "inference_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(summary, indent=2))

print("\nRESULTS:", OUT)
print("Original prediction registry preserved.")
print("Original datasets and models unchanged.")

