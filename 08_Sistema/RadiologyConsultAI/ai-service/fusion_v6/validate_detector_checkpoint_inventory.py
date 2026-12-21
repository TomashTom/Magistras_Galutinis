import gc
import json
import hashlib
from pathlib import Path
from collections.abc import Mapping

import numpy as np
import pandas as pd
import torch

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/detector_mix_v1"
INV = ROOT / "inventory"
OUT = ROOT / "checkpoint_validation"

OUT.mkdir(parents=True, exist_ok=True)

inventory = pd.read_csv(
    INV / "detector_checkpoint_inventory.csv"
).fillna("")

assert len(inventory) == 117

primary = inventory[
    inventory.checkpoint_role.isin([
        "BEST", "FINAL"
    ])
].copy()

assert len(primary) == 55


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def state_dict_hash(state):

    h = hashlib.sha256()

    count = 0
    elements = 0

    for key in sorted(state):

        value = state[key]

        if not torch.is_tensor(value):
            continue

        tensor = value.detach().cpu().contiguous()

        h.update(key.encode("utf-8"))
        h.update(str(tensor.dtype).encode("utf-8"))
        h.update(str(tuple(tensor.shape)).encode("utf-8"))

        h.update(
            tensor.reshape(-1)
            .view(torch.uint8)
            .numpy()
            .tobytes()
        )

        count += 1
        elements += tensor.numel()

    if count == 0:
        raise RuntimeError("Empty tensor state")

    return h.hexdigest(), count, elements


def extract_state(obj):

    if isinstance(obj, torch.nn.Module):

        return obj.state_dict(), "MODULE"

    if isinstance(obj, Mapping):

        if obj and all(
            torch.is_tensor(v)
            for v in obj.values()
        ):

            return obj, "DIRECT_STATE_DICT"

        for key in [
            "ema",
            "model",
            "model_state_dict",
            "state_dict",
            "model_state",
            "net"
        ]:

            if key not in obj:
                continue

            value = obj[key]

            if value is None:
                continue

            if isinstance(value, torch.nn.Module):

                return value.state_dict(), key

            if isinstance(value, Mapping):

                tensors = {
                    k: v
                    for k, v in value.items()
                    if torch.is_tensor(v)
                }

                if tensors:

                    return tensors, key

    raise RuntimeError(
        "Could not identify model state_dict"
    )


def safe_metadata(value, depth=0):

    if depth > 5:
        return str(type(value).__name__)

    if value is None:
        return None

    if isinstance(
        value, (str, int, float, bool)
    ):
        return value

    if isinstance(value, Path):
        return str(value)

    if torch.is_tensor(value):

        if value.numel() == 1:
            return value.item()

        return {
            "tensor_shape": list(value.shape),
            "dtype": str(value.dtype)
        }

    if isinstance(value, Mapping):

        return {
            str(k): safe_metadata(v, depth + 1)
            for k, v in value.items()
            if str(k) not in {
                "optimizer",
                "model",
                "ema",
                "state_dict",
                "model_state_dict"
            }
        }

    if isinstance(value, (tuple, list)):

        return [
            safe_metadata(v, depth + 1)
            for v in value[:200]
        ]

    if hasattr(value, "__dict__"):

        return safe_metadata(
            vars(value),
            depth + 1
        )

    return str(value)[:1000]


def check_path(path):

    path = Path(path).resolve()

    assert path.is_relative_to(MAIN.resolve())
    assert path.is_file()

    for part in path.relative_to(MAIN).parts:

        text = part.lower()

        assert not (
            "locked" in text
            or "holdout" in text
            or text == "test"
            or text.startswith("test_")
            or "test50" in text
            or "test212" in text
            or "test400" in text
            or "test515" in text
        )

    return path


def inspect_faster_rcnn(state):

    keys = list(state)

    cls_keys = [
        k for k in keys
        if k.endswith(
            "roi_heads.box_predictor.cls_score.weight"
        )
    ]

    box_keys = [
        k for k in keys
        if k.endswith(
            "roi_heads.box_predictor.bbox_pred.weight"
        )
    ]

    n_classes = None

    if cls_keys:

        n_classes = int(
            state[cls_keys[0]].shape[0]
        )

    bbox_outputs = None

    if box_keys:

        bbox_outputs = int(
            state[box_keys[0]].shape[0]
        )

    return {
        "classification_head_found":
            bool(cls_keys),

        "bbox_head_found":
            bool(box_keys),

        "num_classes_including_background":
            n_classes,

        "bbox_head_outputs":
            bbox_outputs,

        "fpn_keys_present": any(
            "backbone.fpn" in k
            for k in keys
        ),

        "rpn_keys_present": any(
            "rpn." in k
            for k in keys
        )
    }


print("=" * 80)
print("DETECTOR MIX - CHECKPOINT CONTENT VALIDATION")
print("=" * 80)

print("Primary files:", len(primary))

print(
    "Unique file hashes:",
    primary.weights_sha256.nunique()
)

records = []
metadata = {}
cache = {}

for row in primary.itertuples(index=False):

    path = check_path(row.weights_path)

    assert sha256_file(path) == row.weights_sha256

    record = {
        "candidate_id": row.candidate_id,
        "project_group": row.project_group,
        "architecture_family": row.architecture_family,
        "run_name": row.run_name,
        "weights_path": str(path),
        "weights_sha256": row.weights_sha256,
        "checkpoint_role": row.checkpoint_role,
        "inventory_imgsz": row.imgsz,
        "inventory_epochs": row.epochs,
        "data_reference": row.data_reference,
        "state_dict_sha256": "",
        "tensor_count": "",
        "state_elements": "",
        "checkpoint_epoch": "",
        "checkpoint_state_key": "",
        "num_classes": "",
        "task": "",
        "model_class": "",
        "status": "",
        "error": ""
    }

    try:

        if row.weights_sha256 in cache:

            details = cache[row.weights_sha256]

            record.update(details["record"])

            metadata[row.candidate_id] = (
                details["metadata"]
            )

        else:

            # External model supplied with a source
            # dataset is handled separately.
            if row.candidate_id == "DET_001":

                record["status"] = (
                    "EXTERNAL_MODEL_REVIEW"
                )

                record["error"] = (
                    "External PediaSHF custom architecture; "
                    "provenance and compatible implementation "
                    "must be established before loading."
                )

            else:

                # Only locally trained project checkpoints.
                # Full loading is required for Ultralytics
                # serialized model objects.

                checkpoint = torch.load(
                    path,
                    map_location="cpu",
                    weights_only=False
                )

                state, state_key = extract_state(
                    checkpoint
                )

                state_hash, tensor_count, elements = (
                    state_dict_hash(state)
                )

                record.update({
                    "state_dict_sha256": state_hash,
                    "tensor_count": tensor_count,
                    "state_elements": elements,
                    "checkpoint_state_key": state_key
                })

                details = {}

                if isinstance(checkpoint, Mapping):

                    record["checkpoint_epoch"] = (
                        safe_metadata(
                            checkpoint.get("epoch", "")
                        )
                    )

                    details["checkpoint_keys"] = [
                        str(k)
                        for k in checkpoint.keys()
                    ]

                    details["checkpoint_metadata"] = (
                        safe_metadata(checkpoint)
                    )

                    model = checkpoint.get("ema")

                    if model is None:
                        model = checkpoint.get("model")

                else:

                    model = checkpoint

                if isinstance(model, torch.nn.Module):

                    record["model_class"] = (
                        type(model).__name__
                    )

                    names = getattr(
                        model, "names", None
                    )

                    if isinstance(
                        names, (dict, list, tuple)
                    ):

                        record["num_classes"] = len(names)

                        details["class_names"] = (
                            safe_metadata(names)
                        )

                    record["task"] = str(
                        getattr(model, "task", "")
                    )

                    details["model_yaml"] = (
                        safe_metadata(
                            getattr(model, "yaml", {})
                        )
                    )

                    details["model_args"] = (
                        safe_metadata(
                            getattr(model, "args", {})
                        )
                    )

                    details["model_stride"] = (
                        safe_metadata(
                            getattr(model, "stride", None)
                        )
                    )

                if row.architecture_family == "FASTER_RCNN":

                    faster = inspect_faster_rcnn(state)

                    details["faster_rcnn_structure"] = (
                        faster
                    )

                    record["num_classes"] = faster[
                        "num_classes_including_background"
                    ]

                    record["task"] = "detect"

                    assert faster[
                        "classification_head_found"
                    ]

                    assert faster["bbox_head_found"]
                    assert faster["fpn_keys_present"]
                    assert faster["rpn_keys_present"]

                    assert faster[
                        "num_classes_including_background"
                    ] == 2

                    assert faster[
                        "bbox_head_outputs"
                    ] == 8

                else:

                    if record["num_classes"] != 1:

                        raise RuntimeError(
                            "Expected one fracture class; "
                            f"got {record['num_classes']}"
                        )

                record["status"] = "PASSED"

                metadata[row.candidate_id] = details

                cache[row.weights_sha256] = {
                    "record": {
                        k: record[k]
                        for k in [
                            "state_dict_sha256",
                            "tensor_count",
                            "state_elements",
                            "checkpoint_epoch",
                            "checkpoint_state_key",
                            "num_classes",
                            "task",
                            "model_class",
                            "status",
                            "error"
                        ]
                    },
                    "metadata": details
                }

                del checkpoint
                del state
                del model

    except Exception as e:

        record["status"] = "REVIEW_REQUIRED"

        record["error"] = (
            f"{type(e).__name__}: {e}"
        )

    records.append(record)

    print(
        f"{row.candidate_id} | "
        f"{row.architecture_family:<12} | "
        f"{record['status']:<22} | "
        f"{row.run_name}",
        flush=True
    )

    gc.collect()


result = pd.DataFrame(records)

passed = result[
    result.status == "PASSED"
].copy()

review = result[
    result.status != "PASSED"
].copy()

duplicates = []

for state_hash, frame in passed.groupby(
    "state_dict_sha256"
):

    if len(frame) < 2:
        continue

    duplicates.append({
        "state_dict_sha256": state_hash,
        "copies": len(frame),
        "unique_file_hashes":
            frame.weights_sha256.nunique(),
        "candidate_ids":
            ";".join(frame.candidate_id),
        "run_names":
            ";".join(frame.run_name)
    })

duplicates = pd.DataFrame(
    duplicates,
    columns=[
        "state_dict_sha256",
        "copies",
        "unique_file_hashes",
        "candidate_ids",
        "run_names"
    ]
)

result.to_csv(
    OUT / "checkpoint_validation.csv",
    index=False,
    encoding="utf-8-sig"
)

review.to_csv(
    OUT / "checkpoint_review_required.csv",
    index=False,
    encoding="utf-8-sig"
)

duplicates.to_csv(
    OUT / "identical_state_dict_groups.csv",
    index=False,
    encoding="utf-8-sig"
)

(OUT / "checkpoint_metadata.json").write_text(
    json.dumps(
        metadata,
        indent=2,
        default=str
    ),
    encoding="utf-8"
)

print("\nCHECKPOINT VALIDATION SUMMARY")

print(
    result.groupby([
        "project_group",
        "architecture_family",
        "status"
    ]).size().rename("count")
    .reset_index()
    .to_string(index=False)
)

print("\nMODERN V4/V5 CHECKPOINTS")

print(
    result[
        result.project_group.isin(["V4", "V5"])
    ][[
        "candidate_id",
        "run_name",
        "checkpoint_epoch",
        "num_classes",
        "state_elements",
        "status"
    ]].to_string(index=False)
)

print("\nIDENTICAL NEURAL NETWORK STATES")

if len(duplicates):

    print(
        duplicates[[
            "copies",
            "unique_file_hashes",
            "candidate_ids",
            "run_names"
        ]].to_string(index=False)
    )

else:

    print("None")

print("\nCHECKPOINTS REQUIRING REVIEW")

if len(review):

    print(
        review[[
            "candidate_id",
            "run_name",
            "status",
            "error"
        ]].to_string(index=False)
    )

else:

    print("None")

report = {
    "status": "COMPLETED_CHECKPOINT_AUDIT",
    "primary_checkpoint_files": len(result),
    "passed_checkpoint_files": len(passed),
    "review_required": len(review),
    "unique_passed_file_hashes":
        int(passed.weights_sha256.nunique()),
    "unique_neural_states":
        int(passed.state_dict_sha256.nunique()),
    "identical_state_dict_groups":
        len(duplicates),
    "modern_passed": int(
        passed.project_group.isin(
            ["V4", "V5"]
        ).sum()
    ),
    "full_forward_inference_verified": False,
    "dataset_independence_verified": False,
    "final_registry_frozen": False,
    "new_training_performed": False,
    "protected_test_contents_read": False
}

(OUT / "checkpoint_validation_summary.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

