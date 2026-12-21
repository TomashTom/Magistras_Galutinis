from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

OUT = EXP / "results/classifier_mix_v1/inventory"

OUT.mkdir(parents=True, exist_ok=True)

records = []
configs = {}


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def json_value(value):

    if isinstance(value, Path):
        return str(value)

    if torch.is_tensor(value):
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }

    if isinstance(value, dict):

        return {
            str(k): json_value(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            json_value(v)
            for v in value
        ]

    if isinstance(
        value,
        (str, int, float, bool)
    ) or value is None:

        return value

    return str(value)


def register(
    model_id,
    group,
    architecture,
    weights,
    config_path,
):

    records.append({
        "model_id": model_id,
        "group": group,
        "architecture": architecture,
        "weights": str(weights),
        "config_path": str(config_path),
        "weights_exists": weights.is_file(),
        "config_exists": config_path.is_file(),
    })


# ==================================================
# Original MAIN models
# ==================================================

legacy_names = {
    "Baseline": "mura_humerus_baseline_v1",
    "Scratch": "mura_humerus_scratch_v1",
}

for short, name in legacy_names.items():

    register(
        f"MAIN_DenseNet_{short}",
        "MAIN_LEGACY",
        "DenseNet161",
        MAIN / "models/densenet161" /
        name / "best_model.pt",
        MAIN / "results/classification" /
        name / "run_config.json",
    )


# ==================================================
# Independent legacy DenseNet models
# ==================================================

legacy_independent = {
    "Baseline": "mura_humerus_baseline_v1",
    "Scratch": "mura_humerus_scratch_v1",
    "V2A": "mura_mendeley_consensus_v2a",
    "V2B": "mura_mendeley_consensus_v2b_negative_572",
    "V2_Independent": "densenet161_v2_independent",
}

for short, name in legacy_independent.items():

    register(
        f"IND_DenseNet_{short}",
        "INDEPENDENT_LEGACY",
        "DenseNet161",
        EXP / "models/densenet161" /
        name / "best_model.pt",
        EXP / "results/classification" /
        name / "run_config.json",
    )


# ==================================================
# Independent DenseNet V3 A-F
# ==================================================

v3_names = {
    "A": "densenet161_v3a_lower_lr",
    "B": "densenet161_v3b_384",
    "C": "densenet161_v3c_weight_decay",
    "D": "densenet161_v3d_higher_lr",
    "E": "densenet161_v3e_augmentations",
    "F": "densenet161_v3f_weighted_sampling",
}

for variant, name in v3_names.items():

    register(
        f"V3_DenseNet_{variant}",
        "V3",
        "DenseNet161",
        EXP / "models/densenet161" /
        name / "best_model.pt",
        EXP / "results/classification" /
        name / "run_config.json",
    )


# ==================================================
# Earlier heterogeneous classifiers
# ==================================================

other_architectures = {
    "ConvNeXtTiny": (
        "ConvNeXt-Tiny",
        "convnext_tiny_v1_independent",
    ),
    "EfficientNetV2S": (
        "EfficientNetV2-S",
        "efficientnetv2_s_v1_independent",
    ),
    "ResNet50": (
        "ResNet50",
        "resnet50_v1_independent",
    ),
    "SwinTiny": (
        "Swin-Tiny",
        "swin_tiny_v1_independent",
    ),
}

for short, (architecture, name) in (
    other_architectures.items()
):

    register(
        f"IND_{short}_V1",
        "INDEPENDENT_HETEROGENEOUS",
        architecture,
        EXP / "models/classification" /
        name / "best_model.pt",
        EXP / "results/classification" /
        name / "run_config.json",
    )


# ==================================================
# V4 and V5 classifiers
# ==================================================

for version in ["V4", "V5"]:

    folder = f"classification_{version.lower()}_mixed"

    result_root = EXP / "results" / folder

    workspace = (
        result_root /
        "dense_training_workspace"
    )

    for variant in "ABCDEF":

        name = f"DenseNet_V3{variant}"

        register(
            f"{version}_DenseNet_{variant}",
            version,
            "DenseNet161",
            workspace /
            "models/densenet161" /
            name / "best_model.pt",
            workspace /
            "results/classification" /
            name / "run_config.json",
        )

    for short, (architecture, _) in (
        other_architectures.items()
    ):

        register(
            f"{version}_{short}",
            version,
            architecture,
            EXP / "models" / folder /
            short / "best_model.pt",
            result_root / "training" /
            short / "run_config.json",
        )


# ==================================================
# Inventory verification
# ==================================================

print("=" * 100)
print("CLASSIFIER MIX - VERIFIED MODEL INVENTORY")
print("=" * 100)

print("Registered candidates:", len(records))

for index, row in enumerate(records, 1):

    weights = Path(row["weights"])
    config_path = Path(row["config_path"])

    model_id = row["model_id"]

    print(
        f"\n[{index}/{len(records)}]",
        model_id,
        flush=True
    )

    row["sha256"] = ""
    row["size_mb"] = 0.0
    row["checkpoint_keys"] = ""
    row["state_dict_key"] = ""
    row["tensor_count"] = 0
    row["status"] = "PENDING"
    row["checkpoint_error"] = ""

    if not weights.is_file():

        row["status"] = "MISSING_WEIGHTS"
        print("MISSING WEIGHTS")
        continue

    row["sha256"] = sha256(weights)

    row["size_mb"] = round(
        weights.stat().st_size / 1024**2,
        2
    )

    if config_path.is_file():

        config = json.loads(
            config_path.read_text(
                encoding="utf-8-sig"
            )
        )

        configs[model_id] = {
            "config": config,
            "checkpoint_metadata": {},
        }

        print(
            "Config keys:",
            list(config.keys())
        )

    else:

        configs[model_id] = {
            "config": {},
            "checkpoint_metadata": {},
        }

        print("MISSING CONFIG")

    # Read trusted local training checkpoints.
    # No model initialization or inference.

    try:

        checkpoint = torch.load(
            weights,
            map_location="cpu",
            weights_only=True
        )

        if not isinstance(checkpoint, dict):

            raise TypeError(
                "Unexpected checkpoint type"
            )

        keys = list(checkpoint.keys())

        row["checkpoint_keys"] = json.dumps(
            [str(k) for k in keys[:30]]
        )

        state_dict = None
        state_key = None

        for key in [
            "model_state_dict",
            "state_dict",
            "model",
            "net",
            "network",
        ]:

            value = checkpoint.get(key)

            if isinstance(value, dict) and any(
                torch.is_tensor(v)
                for v in value.values()
            ):

                state_dict = value
                state_key = key
                break

        if state_dict is None:

            if checkpoint and all(
                torch.is_tensor(v)
                for v in checkpoint.values()
            ):

                state_dict = checkpoint
                state_key = "ROOT_STATE_DICT"

        if state_dict is None:

            raise RuntimeError(
                "State dictionary not identified"
            )

        row["state_dict_key"] = state_key

        tensors = {
            key: value
            for key, value in state_dict.items()
            if torch.is_tensor(value)
        }

        row["tensor_count"] = len(tensors)

        row["parameter_elements_in_state_dict"] = sum(
            value.numel()
            for value in tensors.values()
        )

        signature = [
            {
                "key": key,
                "shape": list(value.shape),
                "dtype": str(value.dtype),
            }
            for key, value in tensors.items()
        ]

        configs[model_id][
            "state_dict_signature"
        ] = {
            "first_tensors": signature[:8],
            "last_tensors": signature[-12:],
        }

        metadata = {}

        if state_key != "ROOT_STATE_DICT":

            for key, value in checkpoint.items():

                if key == state_key:

                    continue

                if any(
                    term in str(key).lower()
                    for term in [
                        "optimizer",
                        "scheduler",
                        "scaler",
                    ]
                ):

                    continue

                if isinstance(
                    value,
                    (str, int, float, bool, list, tuple)
                ) or value is None:

                    metadata[key] = json_value(value)

                elif isinstance(value, dict):

                    if len(value) < 100:

                        metadata[key] = json_value(value)

        configs[model_id][
            "checkpoint_metadata"
        ] = metadata

        row["status"] = (
            "VERIFIED"
            if row["config_exists"]
            else "CONFIG_REQUIRED"
        )

        print(
            "State dict:", state_key,
            "| Tensors:", len(tensors),
            "| Status:", row["status"]
        )

        del state_dict
        del tensors
        del checkpoint

    except Exception as error:

        row["status"] = "CHECKPOINT_REVIEW_REQUIRED"

        row["checkpoint_error"] = str(error)

        print(
            "CHECKPOINT REVIEW REQUIRED:",
            error
        )

    print("SHA256:", row["sha256"])


# ==================================================
# Exact duplicate checkpoint detection
# ==================================================

df = pd.DataFrame(records)

valid_hashes = df[
    df.sha256 != ""
].copy()

duplicates = valid_hashes[
    valid_hashes.duplicated(
        "sha256",
        keep=False
    )
].sort_values("sha256")

duplicate_group = {}

for digest, group in duplicates.groupby("sha256"):

    ids = group.model_id.tolist()

    for model_id in ids:

        duplicate_group[model_id] = ";".join(
            item
            for item in ids
            if item != model_id
        )

df["identical_checkpoint_models"] = (
    df.model_id.map(duplicate_group).fillna("")
)

df.to_csv(
    OUT / "classifier_model_inventory.csv",
    index=False,
    encoding="utf-8-sig"
)

duplicates.to_csv(
    OUT / "identical_checkpoint_groups.csv",
    index=False,
    encoding="utf-8-sig"
)

(OUT / "model_configs_and_metadata.json").write_text(
    json.dumps(
        configs,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)


# ==================================================
# Print results
# ==================================================

print("\n" + "=" * 100)
print("MODEL INVENTORY")
print("=" * 100)

print(
    df[[
        "model_id",
        "architecture",
        "status",
        "identical_checkpoint_models",
    ]].to_string(index=False)
)

print("\nMODELS BY ARCHITECTURE")

print(
    df.groupby(
        ["architecture", "group"]
    ).size().unstack(
        fill_value=0
    ).to_string()
)

print("\nSTATUS COUNTS")

print(
    df.status.value_counts().to_string()
)

print("\nEXACT DUPLICATE CHECKPOINTS")

if duplicates.empty:

    print("No identical checkpoints.")

else:

    for digest, group in (
        duplicates.groupby("sha256")
    ):

        print(
            "\nSHA256:",
            digest
        )

        for model_id in group.model_id:

            print("  ", model_id)

print("\n" + "=" * 100)
print("TRAINING CONFIGURATIONS")
print("=" * 100)

# Print full configurations so that dataset roots,
# input sizes, class mappings and preprocessing
# can be identified without guessing.

for model_id, info in configs.items():

    print("\nMODEL:", model_id)

    print(
        json.dumps(
            info["config"],
            indent=2,
            ensure_ascii=False
        )
    )

    print(
        "CHECKPOINT METADATA:",
        json.dumps(
            info["checkpoint_metadata"],
            ensure_ascii=False
        )
    )

summary = {
    "registered_candidates": len(df),
    "existing_weights": int(
        df.weights_exists.sum()
    ),
    "existing_configs": int(
        df.config_exists.sum()
    ),
    "unique_checkpoint_hashes": int(
        valid_hashes.sha256.nunique()
    ),
    "architectures": sorted(
        df.architecture.unique().tolist()
    ),
    "status_counts": {
        str(k): int(v)
        for k, v in
        df.status.value_counts().items()
    },
    "inference_performed": False,
    "retraining_performed": False,
    "test_datasets_evaluated": False,
}

(OUT / "inventory_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 100)
print("CLASSIFIER INVENTORY SUMMARY")
print("=" * 100)

print(
    json.dumps(
        summary,
        indent=2
    )
)

print("\nRESULTS:", OUT)
print("Original models unchanged.")
print("Original datasets unchanged.")
print("No neural network inference.")
print("No retraining.")
print("TEST50, TEST212, TEST515 not evaluated.")

