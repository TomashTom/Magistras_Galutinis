import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision

from classifier_mix_models import (
    load_model,
    predict_batch
)

EXP = Path(__file__).resolve().parent

ROOT = EXP / "results/classifier_mix_v1"
INV = ROOT / "inventory"

OUT = ROOT / "model_validation"

OUT.mkdir(parents=True, exist_ok=True)

inventory = pd.read_csv(
    INV / "classifier_model_inventory.csv"
)

metadata = json.loads(
    (INV / "model_configs_and_metadata.json")
    .read_text(encoding="utf-8-sig")
)

device = "cuda:0"

assert torch.cuda.is_available()
assert len(inventory) == 37

print("=" * 90)
print("CLASSIFIER MIX - MODEL VALIDATION")
print("=" * 90)

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("GPU:", torch.cuda.get_device_name(0))

records = []

for number, row in enumerate(
    inventory.itertuples(index=False), 1
):

    info = metadata[row.model_id]

    cfg = info.get("config", {})

    ckpt = info.get(
        "checkpoint_metadata", {}
    )

    image_size = int(
        cfg.get(
            "image_size",
            ckpt.get("image_size", 0)
        )
    )

    record = {
        "model_id": row.model_id,
        "architecture": row.architecture,
        "group": row.group,
        "image_size": image_size,
        "checkpoint_sha256": row.sha256,
        "state_dict_sha256": "",
        "parameters": 0,
        "test_logit": None,
        "test_probability": None,
        "status": "PENDING",
        "error": ""
    }

    model = None

    try:

        assert image_size in {320, 384}

        model, state_hash = load_model(
            architecture=row.architecture,
            weights_path=row.weights,
            device=device,
            state_dict_key=row.state_dict_key,
            expected_sha256=row.sha256
        )

        record["state_dict_sha256"] = state_hash

        record["parameters"] = sum(
            p.numel()
            for p in model.parameters()
        )

        x = torch.zeros(
            1, 3,
            image_size,
            image_size,
            dtype=torch.float32
        )

        logits, probs = predict_batch(
            model,
            x,
            device=device,
            use_amp=False
        )

        assert logits.shape == (1,)
        assert probs.shape == (1,)

        assert np.isfinite(logits).all()
        assert np.isfinite(probs).all()
        assert ((probs >= 0) & (probs <= 1)).all()

        record["test_logit"] = float(logits[0])

        record["test_probability"] = float(
            probs[0]
        )

        record["status"] = "PASSED"

    except Exception as error:

        record["status"] = "FAILED"
        record["error"] = str(error)

    finally:

        del model

        gc.collect()
        torch.cuda.empty_cache()

    records.append(record)

    print(
        f"[{number:02d}/37] "
        f"{row.model_id:<30} "
        f"{image_size}px | "
        f"{record['status']}",
        flush=True
    )

    if record["error"]:

        print("  ERROR:", record["error"])

df = pd.DataFrame(records)

df.to_csv(
    OUT / "model_validation.csv",
    index=False,
    encoding="utf-8-sig"
)

passed = df[
    df.status == "PASSED"
].copy()

duplicates = passed[
    passed.duplicated(
        "state_dict_sha256",
        keep=False
    )
].sort_values("state_dict_sha256")

duplicates.to_csv(
    OUT / "identical_state_dict_groups.csv",
    index=False,
    encoding="utf-8-sig"
)

summary = {
    "models": len(df),
    "passed": len(passed),
    "failed": int(
        (df.status == "FAILED").sum()
    ),
    "unique_state_dict_hashes": int(
        passed.state_dict_sha256.nunique()
    ),
    "identical_parameter_models": len(duplicates),
    "synthetic_forward_pass": True,
    "dataset_images_accessed": False,
    "test_datasets_accessed": False,
    "retraining_performed": False
}

summary["status"] = (
    "COMPLETED"
    if summary["failed"] == 0
    else "REVIEW_REQUIRED"
)

(OUT / "model_validation_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 90)
print("MODEL VALIDATION SUMMARY")
print("=" * 90)

print(json.dumps(summary, indent=2))

if not duplicates.empty:

    print("\nIDENTICAL STATE DICTIONARIES")

    print(duplicates[[
        "model_id",
        "state_dict_sha256"
    ]].to_string(index=False))

print("\nRESULTS:", OUT)
print("Original models unchanged.")
print("No dataset images accessed.")
print("No retraining.")
print("TEST datasets remain protected.")

