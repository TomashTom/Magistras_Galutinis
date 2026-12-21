from __future__ import annotations

import gc
import json
import time
import hashlib
from pathlib import Path
from collections import defaultdict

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
    build_transform,
    read_image,
    predict_batch,
    sha256_file
)

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/classifier_mix_v1"
INV = ROOT / "inventory"
VALID = ROOT / "validation_final"
OUT = ROOT / "inference"

CACHE = OUT / "model_predictions"

OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda:0"
INITIAL_BATCH_SIZE = 16
USE_AMP = False

assert torch.cuda.is_available()

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

inventory = pd.read_csv(
    INV / "classifier_model_inventory.csv"
)

validated = pd.read_csv(
    ROOT / "model_validation/model_validation.csv"
).set_index("model_id")

links = pd.read_csv(
    ROOT / "dataset_links_final/"
    "final_model_dataset_links.csv"
)

fingerprints = pd.read_csv(
    ROOT / "image_fingerprints/image_fingerprints.csv",
    dtype=str
).fillna("").set_index("expected_sha256")

groups = json.loads(
    (ROOT / "valid_candidates/model_groups.json")
    .read_text(encoding="utf-8-sig")
)

lock_path = VALID / "_FROZEN.json"

lock = json.loads(
    lock_path.read_text(encoding="utf-8-sig")
)

assert lock["status"] == "FROZEN"
assert lock["selected_before_inference"]
assert len(inventory) == 37
assert (validated.status == "PASSED").all()

assert sha256_file(
    ROOT / "dataset_links_final/"
    "final_model_dataset_links.csv"
) == lock["dataset_links_sha256"]

assert sha256_file(
    ROOT / "valid_candidates/model_groups.json"
) == lock["model_groups_sha256"]


def safe_path(value):

    p = Path(value).resolve()

    if not p.is_relative_to(MAIN.resolve()):
        raise RuntimeError(f"Outside project: {p}")

    for part in p.parts:

        s = part.lower()

        if (
            "locked" in s
            or "holdout" in s
            or "test50" in s
            or "test212" in s
            or "test515" in s
            or "test400" in s
            or s.startswith("test_")
            or s == "secondary_evaluation"
        ):
            raise RuntimeError(f"Protected path: {p}")

    if not p.is_file():
        raise FileNotFoundError(p)

    return p


def atomic_csv(frame, path):

    tmp = path.with_suffix(".tmp")

    frame.to_csv(
        tmp,
        index=False,
        encoding="utf-8-sig"
    )

    tmp.replace(path)


def atomic_json(data, path):

    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )

    tmp.replace(path)


# ==================================================
# 1. Verify and load frozen validation manifests
# ==================================================

evaluation_sets = {}
requirements = defaultdict(dict)

for entry in lock["manifests"]:

    name = entry["group"]
    path = safe_path(entry["path"])

    assert sha256_file(path) == entry["sha256"]

    frame = pd.read_csv(path)

    assert len(frame) == entry["images"]
    assert frame.sha256.is_unique

    evaluation_sets[name] = {
        "models": groups[name],
        "frame": frame,
        "type": "AUDITED_COMMON_VALID"
    }


# ==================================================
# 2. Original validation sets for every model
# ==================================================

original_csv_cache = {}

for row in links.itertuples(index=False):

    if row.split != "VALID":
        continue

    path = safe_path(row.csv_path)

    assert sha256_file(path) == row.csv_sha256

    if row.csv_sha256 not in original_csv_cache:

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

        frame = pd.DataFrame(records)

        assert len(frame) == row.images
        assert frame.sha256.is_unique

        original_csv_cache[row.csv_sha256] = frame

    evaluation_sets[f"OWN_{row.model_id}"] = {
        "models": [row.model_id],
        "frame": original_csv_cache[
            row.csv_sha256
        ],
        "type": "ORIGINAL_VALID"
    }


# ==================================================
# 3. Deduplicate model-image inference requests
# ==================================================

requested_pairs = 0

for name, entry in evaluation_sets.items():

    frame = entry["frame"]

    requested_pairs += (
        len(frame) * len(entry["models"])
    )

    for model_id in entry["models"]:

        for row in frame.itertuples(index=False):

            digest = str(row.sha256).lower()

            fp = fingerprints.loc[digest]

            assert fp.status == "VERIFIED"

            path = str(
                safe_path(fp.image_path)
            )

            record = {
                "sha256": digest,
                "image_path": path,
                "label": int(row.label)
            }

            previous = requirements[
                model_id
            ].get(digest)

            if previous is not None:

                assert (
                    previous["label"]
                    == record["label"]
                ), (
                    model_id, digest,
                    "Label conflict"
                )

            requirements[model_id][digest] = record

unique_pairs = sum(
    len(v) for v in requirements.values()
)

assert len(requirements) == 37

print("=" * 85)
print("CLASSIFIER MIX - VALID INFERENCE")
print("=" * 85)

print("Models:", len(requirements))
print("Evaluation sets:", len(evaluation_sets))
print("Requested pairs:", requested_pairs)
print("Unique inference pairs:", unique_pairs)
print("Repeated inference avoided:",
      requested_pairs - unique_pairs)
print("GPU:", torch.cuda.get_device_name(0))
print("Precision: FP32")

plan = []

for model_id, cases in requirements.items():

    plan.append({
        "model_id": model_id,
        "unique_images": len(cases)
    })

pd.DataFrame(plan).to_csv(
    OUT / "inference_plan.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# 4. Dataset
# ==================================================

class InferenceDataset(Dataset):

    def __init__(self, frame, image_size):

        self.records = (
            frame.to_dict("records")
        )

        self.transform = build_transform(
            image_size
        )

    def __len__(self):

        return len(self.records)

    def __getitem__(self, index):

        row = self.records[index]

        image = read_image(
            row["image_path"]
        )

        x = self.transform(image)

        return (
            x,
            row["sha256"],
            row["label"]
        )


def run_prediction(
    model,
    frame,
    image_size,
    batch_size
):

    dataset = InferenceDataset(
        frame, image_size
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False
    )

    records = []

    for x, hashes, labels in loader:

        torch.cuda.synchronize()

        start = time.perf_counter()

        logits, probs = predict_batch(
            model,
            x,
            device=DEVICE,
            use_amp=USE_AMP
        )

        torch.cuda.synchronize()

        duration_ms = (
            time.perf_counter() - start
        ) * 1000

        assert np.isfinite(logits).all()
        assert np.isfinite(probs).all()

        per_image_ms = duration_ms / len(hashes)

        for digest, label, logit, prob in zip(
            hashes,
            labels.tolist(),
            logits,
            probs
        ):

            records.append({
                "sha256": digest,
                "label": int(label),
                "logit": float(logit),
                "probability": float(prob),
                "prediction_050": int(prob >= 0.5),
                "batch_inference_ms_per_image":
                    per_image_ms
            })

    result = pd.DataFrame(records)

    assert len(result) == len(frame)
    assert result.sha256.is_unique
    assert set(result.sha256) == set(frame.sha256)

    return result


# ==================================================
# 5. Main inference loop
# ==================================================

runtime_records = []
all_predictions = []

module_hash = sha256_file(
    EXP / "classifier_mix_models.py"
)

script_hash = sha256_file(
    Path(__file__)
)

for number, row in enumerate(
    inventory.itertuples(index=False), 1
):

    model_id = row.model_id

    frame = pd.DataFrame(
        list(requirements[model_id].values())
    ).sort_values(
        "sha256"
    ).reset_index(drop=True)

    image_size = int(
        validated.loc[model_id, "image_size"]
    )

    state_hash = str(
        validated.loc[
            model_id,
            "state_dict_sha256"
        ]
    )

    request_hash = hashlib.sha256(
        frame.to_csv(index=False).encode("utf-8")
    ).hexdigest()

    cache_path = CACHE / f"{model_id}.csv"
    meta_path = CACHE / f"{model_id}.json"

    expected_meta = {
        "model_id": model_id,
        "checkpoint_sha256": row.sha256,
        "state_dict_sha256": state_hash,
        "request_sha256": request_hash,
        "module_sha256": module_hash,
        "script_sha256": script_hash,
        "image_size": image_size,
        "precision": "FP32",
        "torch_version": str(torch.__version__),
        "images": len(frame)
    }

    reused = False

    if cache_path.exists() and meta_path.exists():

        saved = json.loads(
            meta_path.read_text(
                encoding="utf-8-sig"
            )
        )

        matches = all(
            saved.get(k) == v
            for k, v in expected_meta.items()
        )

        if matches and (
            saved.get("prediction_csv_sha256")
            == sha256_file(cache_path)
        ):

            pred = pd.read_csv(cache_path)

            assert len(pred) == len(frame)
            assert pred.sha256.is_unique
            assert set(pred.sha256) == set(frame.sha256)

            check = frame[
                ["sha256", "label"]
            ].merge(
                pred[["sha256", "label"]],
                on="sha256",
                suffixes=("_expected", "_cached"),
                validate="one_to_one"
            )

            assert (
                check.label_expected
                == check.label_cached
            ).all()

            reused = True
            total_seconds = saved["runtime_seconds"]
            batch_size = saved["batch_size"]

    if not reused:

        start = time.perf_counter()

        model, loaded_hash = load_model(
            architecture=row.architecture,
            weights_path=row.weights,
            device=DEVICE,
            state_dict_key=row.state_dict_key,
            expected_sha256=row.sha256
        )

        assert loaded_hash == state_hash

        batch_size = INITIAL_BATCH_SIZE

        while True:

            retry = False

            try:

                pred = run_prediction(
                    model,
                    frame,
                    image_size,
                    batch_size
                )

            except torch.cuda.OutOfMemoryError:

                if batch_size == 1:
                    raise

                retry = True

            if not retry:
                break

            gc.collect()
            torch.cuda.empty_cache()

            batch_size = max(
                1, batch_size // 2
            )

            print(
                f"  GPU memory: batch reduced "
                f"to {batch_size}",
                flush=True
            )

        del model
        gc.collect()
        torch.cuda.empty_cache()

        total_seconds = (
            time.perf_counter() - start
        )

        pred.insert(0, "model_id", model_id)

        pred["architecture"] = row.architecture
        pred["model_group"] = row.group
        pred["image_size"] = image_size

        atomic_csv(pred, cache_path)

        payload = {
            **expected_meta,
            "batch_size": batch_size,
            "runtime_seconds": total_seconds,
            "prediction_csv_sha256":
                sha256_file(cache_path)
        }

        atomic_json(payload, meta_path)

    all_predictions.append(pred)

    runtime_records.append({
        "model_id": model_id,
        "architecture": row.architecture,
        "images": len(pred),
        "batch_size": batch_size,
        "runtime_seconds": total_seconds,
        "reused_cache": reused,
        "mean_batch_ms_per_image":
            float(
                pred.batch_inference_ms_per_image.mean()
            )
    })

    print(
        f"[{number:02d}/37] "
        f"{model_id:<30} "
        f"{len(pred):>4} images | "
        f"{'CACHED' if reused else 'DONE'}",
        flush=True
    )


# ==================================================
# 6. Combined prediction registry
# ==================================================

predictions = pd.concat(
    all_predictions,
    ignore_index=True
)

assert len(predictions) == unique_pairs

assert not predictions.duplicated(
    ["model_id", "sha256"]
).any()

atomic_csv(
    predictions,
    OUT / "all_classifier_predictions.csv"
)

atomic_csv(
    pd.DataFrame(runtime_records),
    OUT / "inference_runtime.csv"
)


# ==================================================
# 7. Individual classifier metrics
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
        "specificity":
            tn / max(1, tn + fp),
        "precision":
            precision_score(
                y, pred, zero_division=0
            ),
        "f1":
            f1_score(y, pred, zero_division=0),
        "roc_auc":
            roc_auc_score(y, p),
        "pr_auc_ap":
            average_precision_score(y, p),
        "brier_score":
            brier_score_loss(y, p),
        "log_loss":
            log_loss(y, p, labels=[0, 1]),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


pred_by_model = {
    model_id: frame
    for model_id, frame in predictions.groupby(
        "model_id"
    )
}

metrics = []

for name, entry in evaluation_sets.items():

    truth = entry["frame"][
        ["sha256", "label"]
    ].copy()

    for model_id in entry["models"]:

        matched = truth.merge(
            pred_by_model[model_id][[
                "sha256",
                "probability"
            ]],
            on="sha256",
            validate="one_to_one"
        )

        assert len(matched) == len(truth)

        result = calculate_metrics(
            matched.label,
            matched.probability
        )

        info = inventory[
            inventory.model_id == model_id
        ].iloc[0]

        metrics.append({
            "evaluation_group": name,
            "evaluation_type": entry["type"],
            "model_id": model_id,
            "architecture": info.architecture,
            "model_group": info.group,
            **result
        })

metrics = pd.DataFrame(metrics)

atomic_csv(
    metrics,
    OUT / "individual_classifier_metrics.csv"
)

original = metrics[
    metrics.evaluation_type == "ORIGINAL_VALID"
].copy()

atomic_csv(
    original,
    OUT / "original_valid_metrics.csv"
)


# ==================================================
# 8. Compact terminal summary
# ==================================================

print("\n" + "=" * 85)
print("TOP 5 MODELS - ALL37 COMMON VALID")
print("=" * 85)

top = metrics[
    metrics.evaluation_group == "ALL37"
].sort_values(
    "roc_auc", ascending=False
).head(5)

print(top[[
    "model_id",
    "accuracy",
    "sensitivity",
    "specificity",
    "f1",
    "roc_auc"
]].round(4).to_string(index=False))

print("\nBEST INDIVIDUAL MODEL PER GROUP")

best = (
    metrics[
        metrics.evaluation_type
        == "AUDITED_COMMON_VALID"
    ]
    .sort_values(
        ["evaluation_group", "roc_auc"],
        ascending=[True, False]
    )
    .groupby("evaluation_group")
    .head(1)
)

print(best[[
    "evaluation_group",
    "model_id",
    "images",
    "f1",
    "roc_auc"
]].round(4).to_string(index=False))

report = {
    "status": "COMPLETED",
    "models": predictions.model_id.nunique(),
    "unique_images":
        predictions.sha256.nunique(),
    "unique_inference_pairs": len(predictions),
    "requested_pairs": requested_pairs,
    "repeated_inference_avoided":
        requested_pairs - unique_pairs,
    "common_validation_groups": len(groups),
    "original_model_validation_sets":
        len(original),
    "metric_rows": len(metrics),
    "precision": "FP32",
    "threshold_optimized": False,
    "calibration_performed": False,
    "ensemble_optimized": False,
    "test_datasets_accessed": False,
    "retraining_performed": False,
    "prediction_registry_sha256":
        sha256_file(
            OUT / "all_classifier_predictions.csv"
        )
}

report = {
    k: int(v) if isinstance(v, np.integer) else v
    for k, v in report.items()
}

atomic_json(
    report,
    OUT / "inference_summary.json"
)

print("\nINFERENCE SUMMARY")
print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)
print("Original models unchanged.")
print("Original datasets unchanged.")
print("TEST datasets remain protected.")

