import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    accuracy_score,
    confusion_matrix
)

from classifier_mix_models import (
    load_model,
    read_image,
    build_transform,
    sha256_file
)

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/classifier_mix_v1"
OUT = ROOT / "preprocessing_precision_audit"

OUT.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda:0"

assert torch.cuda.is_available()

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

inventory = pd.read_csv(
    ROOT / "inventory/classifier_model_inventory.csv"
).set_index("model_id")

links = pd.read_csv(
    ROOT / "dataset_links_final/final_model_dataset_links.csv"
)

fingerprints = pd.read_csv(
    ROOT / "image_fingerprints/image_fingerprints.csv",
    dtype=str
).set_index("expected_sha256")

historical = pd.read_csv(
    ROOT / "metric_reproduction/metric_reproduction.csv"
)

historical = historical[
    historical.metric == "roc_auc"
].set_index("model_id")

old_metrics = pd.read_csv(
    ROOT / "inference/original_valid_metrics.csv"
).set_index("model_id")

targets = {
    "IND_DenseNet_Baseline": [
        ("PADDING", "FP32", 8),
        ("PADDING", "AMP_NATIVE", 8),
        ("PADDING", "AMP_FLOAT_SIGMOID", 8)
    ],

    "IND_DenseNet_V2A": [
        ("DIRECT", "FP32", 8)
    ],

    "IND_DenseNet_V2B": [
        ("DIRECT", "FP32", 8)
    ],

    "V4_EfficientNetV2S": [
        ("PADDING", "FP32", 4),
        ("PADDING", "AMP_NATIVE", 4),
        ("PADDING", "AMP_FLOAT_SIGMOID", 4)
    ],

    "V4_ResNet50": [
        ("PADDING", "FP32", 4),
        ("PADDING", "AMP_NATIVE", 4),
        ("PADDING", "AMP_FLOAT_SIGMOID", 4)
    ],

    "V5_EfficientNetV2S": [
        ("PADDING", "FP32", 4),
        ("PADDING", "AMP_NATIVE", 4),
        ("PADDING", "AMP_FLOAT_SIGMOID", 4)
    ],

    "V5_ResNet50": [
        ("PADDING", "FP32", 4),
        ("PADDING", "AMP_NATIVE", 4),
        ("PADDING", "AMP_FLOAT_SIGMOID", 4)
    ]
}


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


def get_original_valid(model_id):

    row = links[
        (links.model_id == model_id)
        & (links.split == "VALID")
    ].iloc[0]

    path = safe_path(row.csv_path)

    assert sha256_file(path) == row.csv_sha256

    source = pd.read_csv(path)

    label_col = (
        "label"
        if "label" in source.columns
        else "class_id"
    )

    records = []

    for item in source.to_dict("records"):

        digest = str(item["sha256"]).lower()

        fp = fingerprints.loc[digest]

        assert fp.status == "VERIFIED"

        records.append({
            "sha256": digest,
            "image_path": str(
                safe_path(fp.image_path)
            ),
            "label": int(item[label_col])
        })

    result = pd.DataFrame(records)

    assert len(result) == row.images
    assert result.sha256.is_unique

    return result


def get_transform(mode):

    if mode == "PADDING":
        return build_transform(320)

    if mode == "DIRECT":

        return transforms.Compose([
            transforms.Resize(
                (320, 320),
                interpolation=(
                    transforms.InterpolationMode.BILINEAR
                ),
                antialias=True
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)
            )
        ])

    raise ValueError(mode)


class ValidDataset(Dataset):

    def __init__(self, frame, mode):

        self.records = frame.to_dict("records")
        self.transform = get_transform(mode)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):

        row = self.records[index]

        image = read_image(row["image_path"])

        return (
            self.transform(image),
            row["label"],
            row["sha256"]
        )


def evaluate(model, frame, mode, precision, batch):

    loader = DataLoader(
        ValidDataset(frame, mode),
        batch_size=batch,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    records = []

    with torch.inference_mode():

        for images, labels, hashes in loader:

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=precision.startswith("AMP")
            ):

                output = model(images).reshape(-1)

            logits = output.float()

            if precision == "AMP_NATIVE":

                probs = torch.sigmoid(output).float()

            else:

                probs = torch.sigmoid(logits)

            assert torch.isfinite(logits).all()
            assert torch.isfinite(probs).all()

            for digest, label, z, p in zip(
                hashes,
                labels.tolist(),
                logits.cpu().numpy(),
                probs.cpu().numpy()
            ):

                records.append({
                    "sha256": digest,
                    "label": int(label),
                    "logit": float(z),
                    "probability": float(p)
                })

    result = pd.DataFrame(records)

    assert len(result) == len(frame)
    assert result.sha256.is_unique

    y = result.label.to_numpy()
    p = result.probability.to_numpy()

    pred = (p >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    metrics = {
        "roc_auc": float(
            roc_auc_score(y, p)
        ),
        "f1": float(
            f1_score(y, pred, zero_division=0)
        ),
        "accuracy": float(
            accuracy_score(y, pred)
        ),
        "sensitivity": float(
            tp / max(1, tp + fn)
        ),
        "specificity": float(
            tn / max(1, tn + fp)
        )
    }

    return result, metrics


print("=" * 80)
print("CLASSIFIER MIX - PREPROCESSING AND PRECISION AUDIT")
print("=" * 80)

records = []

for number, (model_id, variants) in enumerate(
    targets.items(), 1
):

    row = inventory.loc[model_id]

    frame = get_original_valid(model_id)

    reference = float(
        historical.loc[model_id, "historical_value"]
    )

    old_auc = float(
        old_metrics.loc[model_id, "roc_auc"]
    )

    model, state_hash = load_model(
        architecture=row.architecture,
        weights_path=row.weights,
        device=DEVICE,
        state_dict_key=row.state_dict_key,
        expected_sha256=row.sha256
    )

    print(
        f"\n[{number}/7] {model_id} "
        f"| VALID {len(frame)}",
        flush=True
    )

    for mode, precision, batch in variants:

        try:

            predictions, metrics = evaluate(
                model,
                frame,
                mode,
                precision,
                batch
            )

        except AssertionError as error:

            print(
                f"  {mode:<8} {precision:<18} "
                "FAILED - invalid numerical output or assertion",
                flush=True
            )

            failure = {
                "model_id": model_id,
                "preprocessing": mode,
                "precision": precision,
                "error": repr(error)
            }

            with (OUT / "failed_experiments.jsonl").open(
                "a", encoding="utf-8"
            ) as f:
                f.write(json.dumps(failure) + "\n")

            continue

        auc = metrics["roc_auc"]

        difference = auc - reference

        predictions.to_csv(
            OUT / (
                f"{model_id}_{mode}_"
                f"{precision}.csv"
            ),
            index=False,
            encoding="utf-8-sig"
        )

        records.append({
            "model_id": model_id,
            "preprocessing": mode,
            "precision": precision,
            "batch_size": batch,
            "images": len(frame),
            "historical_roc_auc": reference,
            "previous_roc_auc": old_auc,
            **metrics,
            "difference": difference,
            "absolute_difference": abs(difference)
        })

        print(
            f"  {mode:<8} {precision:<18} "
            f"AUC={auc:.6f} "
            f"delta={difference:+.6f}",
            flush=True
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()


result = pd.DataFrame(records)

result.to_csv(
    OUT / "preprocessing_precision_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

closest = (
    result.sort_values("absolute_difference")
    .groupby("model_id")
    .head(1)
    .copy()
)

closest["status"] = np.where(
    closest.absolute_difference <= 0.0001,
    "MATCH",
    np.where(
        closest.absolute_difference <= 0.001,
        "SMALL_DIFFERENCE",
        "REVIEW"
    )
)

closest.to_csv(
    OUT / "closest_historical_reproduction.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 80)
print("CLOSEST HISTORICAL REPRODUCTION")
print("=" * 80)

print(closest[[
    "model_id",
    "preprocessing",
    "precision",
    "historical_roc_auc",
    "roc_auc",
    "difference",
    "status"
]].round(6).to_string(index=False))

summary = {
    "models_reviewed": len(targets),
    "experiments": len(result),
    "matches": int(
        (closest.status == "MATCH").sum()
    ),
    "small_differences": int(
        (closest.status == "SMALL_DIFFERENCE").sum()
    ),
    "remaining_review": int(
        (closest.status == "REVIEW").sum()
    ),
    "original_predictions_modified": False,
    "test_datasets_accessed": False,
    "retraining_performed": False
}

(OUT / "audit_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(summary, indent=2))

print("\nRESULTS:", OUT)
print("Existing prediction registry unchanged.")
print("Original models unchanged.")
print("TEST datasets remain protected.")

