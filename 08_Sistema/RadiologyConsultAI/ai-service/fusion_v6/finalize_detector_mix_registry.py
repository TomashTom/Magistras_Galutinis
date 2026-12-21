import json
import hashlib
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/detector_mix_v1"
INV = ROOT / "inventory"
VAL = ROOT / "checkpoint_validation"
OUT = ROOT / "registry"

OUT.mkdir(parents=True, exist_ok=True)


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


inventory_path = (
    INV / "detector_checkpoint_inventory.csv"
)

validation_path = (
    VAL / "checkpoint_validation.csv"
)

inventory = pd.read_csv(
    inventory_path
).fillna("")

validated = pd.read_csv(
    validation_path
).fillna("")

metadata = json.loads(
    (VAL / "checkpoint_metadata.json")
    .read_text(encoding="utf-8-sig")
)

inventory_metadata = json.loads(
    (INV / "detector_metadata.json")
    .read_text(encoding="utf-8-sig")
)

assert len(inventory) == 117
assert len(validated) == 55

assert inventory.candidate_id.is_unique
assert validated.candidate_id.is_unique

assert (
    validated.status == "PASSED"
).sum() == 54

EXCLUSIONS = {

    "DET_001": (
        "EXTERNAL_MODEL_PENDING",
        "",
        "External PediaSHF model; architecture "
        "and dataset provenance not verified"
    ),

    "DET_030": (
        "EXACT_DUPLICATE",
        "DET_054",
        "Identical V4 YOLOv8 A backup"
    ),

    "DET_032": (
        "EXACT_DUPLICATE",
        "DET_056",
        "Identical V4 YOLOv8 B backup"
    ),

    "DET_034": (
        "EXACT_DUPLICATE",
        "DET_058",
        "Identical V4 YOLOv8 C backup"
    ),

    "DET_104": (
        "IDENTICAL_NEURAL_STATE",
        "DET_106",
        "Different checkpoint file, identical model state"
    ),

    "DET_028": (
        "INTERMEDIATE_CHECKPOINT",
        "DET_042",
        "Earlier checkpoint of V4 YOLO11 A"
    ),

    "DET_107": (
        "PRE_RESUME_CHECKPOINT",
        "DET_106",
        "Checkpoint before training continuation"
    ),

    "DET_110": (
        "INTERMEDIATE_CHECKPOINT",
        "DET_112",
        "Early MAIN YOLO26 checkpoint"
    )
}

indexed = validated.set_index("candidate_id")

# Verify actual duplicates before excluding them.

for excluded_id, decision in EXCLUSIONS.items():

    reason, replacement, description = decision

    if reason in {
        "EXACT_DUPLICATE",
        "IDENTICAL_NEURAL_STATE"
    }:

        assert indexed.loc[
            excluded_id, "state_dict_sha256"
        ] == indexed.loc[
            replacement, "state_dict_sha256"
        ]

    if reason == "EXACT_DUPLICATE":

        assert indexed.loc[
            excluded_id, "weights_sha256"
        ] == indexed.loc[
            replacement, "weights_sha256"
        ]


print("=" * 80)
print("DETECTOR MIX - PRIMARY MODEL REGISTRY")
print("=" * 80)

records = []
decisions = []
registry_metadata = {}

inv = inventory.set_index("candidate_id")

for row in validated.itertuples(index=False):

    candidate_id = row.candidate_id

    if candidate_id in EXCLUSIONS:

        reason, replacement, description = (
            EXCLUSIONS[candidate_id]
        )

        decisions.append({
            "candidate_id": candidate_id,
            "decision": reason,
            "replacement_candidate": replacement,
            "run_name": row.run_name,
            "reason": description,
            "weights_path": row.weights_path
        })

        continue

    assert row.status == "PASSED"

    original = inv.loc[candidate_id]

    path = Path(row.weights_path).resolve()

    assert path.is_file()

    assert path.is_relative_to(
        MAIN.resolve()
    )

    assert sha256_file(path) == (
        row.weights_sha256
    )

    # Reuse actual training run names as stable identifiers.

    group = row.project_group

    if group in {"V4", "V5"}:

        model_id = row.run_name

    elif group == "MAIN_LEGACY":

        model_id = (
            "MAIN_" + row.run_name
        )

    else:

        relative = Path(
            original.relative_weights_path
        )

        if "fracture_detection_A" in relative.parts:

            prefix = "IND_DETECTION_A_"

        elif "fracture_detection_B" in relative.parts:

            prefix = "IND_DETECTION_B_"

        elif "fracture_yolo" in relative.parts:

            prefix = "IND_FRACTURE_YOLO_"

        else:

            prefix = "IND_"

        model_id = prefix + row.run_name

    checkpoint_meta = metadata.get(
        candidate_id, {}
    )

    original_meta = inventory_metadata.get(
        candidate_id, {}
    )

    args = original_meta.get(
        "args", {}
    )

    run_config = original_meta.get(
        "run_config", {}
    )

    model_args = checkpoint_meta.get(
        "model_args", {}
    )

    if not isinstance(model_args, dict):
        model_args = {}

    data_ref = str(
        original.data_reference
    )

    embedded_data_ref = str(
        model_args.get("data", "")
    )

    if data_ref:

        dataset_link_status = (
            "REFERENCE_AVAILABLE_NOT_VERIFIED"
        )

    elif embedded_data_ref:

        dataset_link_status = (
            "EMBEDDED_REFERENCE_NOT_VERIFIED"
        )

    else:

        dataset_link_status = (
            "MANUAL_PROVENANCE_REQUIRED"
        )

    record = {
        "model_id": model_id,
        "candidate_id": candidate_id,
        "group": group,

        "architecture_family":
            row.architecture_family,

        "run_name": row.run_name,

        "weights_path": str(path),

        "relative_weights_path":
            str(path.relative_to(MAIN)),

        "checkpoint_sha256":
            row.weights_sha256,

        "state_dict_sha256":
            row.state_dict_sha256,

        "checkpoint_state_key":
            row.checkpoint_state_key,

        "checkpoint_epoch":
            row.checkpoint_epoch,

        "num_classes":
            row.num_classes,

        "state_elements":
            row.state_elements,

        "imgsz":
            original.imgsz,

        "configured_epochs":
            original.epochs,

        "configured_batch":
            original.batch,

        "args_path":
            original.args_path,

        "run_config_path":
            original.run_config_path,

        "local_data_yaml":
            original.local_data_yaml,

        "results_csv":
            original.results_csv,

        "data_reference":
            data_ref,

        "embedded_data_reference":
            embedded_data_ref,

        "dataset_link_status":
            dataset_link_status,

        "checkpoint_validation":
            "PASSED",

        "forward_inference_validation":
            "PENDING",

        "train_valid_provenance":
            "PENDING",

        "registry_status":
            "PRIMARY_CANDIDATE"
    }

    records.append(record)

    registry_metadata[model_id] = {
        "candidate_id": candidate_id,
        "checkpoint_metadata": checkpoint_meta,
        "args": args,
        "run_config": run_config
    }

    decisions.append({
        "candidate_id": candidate_id,
        "decision": "PRIMARY_INCLUDED",
        "replacement_candidate": "",
        "run_name": row.run_name,
        "reason": (
            "Validated unique primary checkpoint"
        ),
        "weights_path": row.weights_path
    })


registry = pd.DataFrame(records)

assert len(registry) == 47

assert registry.model_id.is_unique

assert registry.state_dict_sha256.is_unique

assert registry.checkpoint_sha256.is_unique

expected_groups = {
    "MAIN_LEGACY": 8,
    "INDEPENDENT_LEGACY": 15,
    "V4": 12,
    "V5": 12
}

assert (
    registry.groupby("group")
    .size().to_dict()
    == expected_groups
)

expected_architectures = {
    "YOLOV8": 17,
    "YOLO11": 10,
    "YOLO26": 10,
    "FASTER_RCNN": 10
}

assert (
    registry.groupby("architecture_family")
    .size().to_dict()
    == expected_architectures
)

# Verify the full modern experiment matrix.

modern = registry[
    registry.group.isin(["V4", "V5"])
]

assert len(modern) == 24

modern_counts = (
    modern.groupby([
        "group",
        "architecture_family"
    ]).size()
)

assert len(modern_counts) == 8

assert (modern_counts == 3).all()

# ==================================================
# Save primary registry and audit decisions.
# ==================================================

registry_path = (
    OUT / "detector_model_registry.csv"
)

registry.to_csv(
    registry_path,
    index=False,
    encoding="utf-8-sig"
)

decisions = pd.DataFrame(decisions)

decisions.to_csv(
    OUT / "checkpoint_selection_decisions.csv",
    index=False,
    encoding="utf-8-sig"
)

(OUT / "detector_registry_metadata.json").write_text(
    json.dumps(
        registry_metadata,
        indent=2,
        default=str
    ),
    encoding="utf-8"
)

# ==================================================
# Dataset reference audit.
# References are not yet verified dataset links.
# ==================================================

reference_summary = (
    registry.groupby([
        "group",
        "dataset_link_status"
    ])
    .size()
    .rename("models")
    .reset_index()
)

reference_summary.to_csv(
    OUT / "dataset_reference_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

missing = registry[
    registry.dataset_link_status
    == "MANUAL_PROVENANCE_REQUIRED"
]

missing.to_csv(
    OUT / "models_requiring_dataset_provenance.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Terminal summary.
# ==================================================

print("\nPRIMARY MODEL REGISTRY")

print(registry[[
    "model_id",
    "candidate_id",
    "group",
    "architecture_family",
    "imgsz",
    "checkpoint_epoch"
]].to_string(index=False))

print("\nREGISTRY ARCHITECTURE SUMMARY")

print(
    pd.crosstab(
        registry.architecture_family,
        registry.group,
        margins=True
    ).to_string()
)

print("\nEXCLUDED PRIMARY CHECKPOINTS")

print(
    decisions[
        decisions.decision != "PRIMARY_INCLUDED"
    ][[
        "candidate_id",
        "decision",
        "replacement_candidate"
    ]].to_string(index=False)
)

print("\nDATASET REFERENCE SUMMARY")

print(
    reference_summary.to_string(index=False)
)

print("\nMODELS REQUIRING DATASET PROVENANCE")

if len(missing):

    print(
        missing[[
            "model_id",
            "candidate_id",
            "group",
            "architecture_family"
        ]].to_string(index=False)
    )

else:

    print("None")

report = {
    "status": "PRIMARY_REGISTRY_PREPARED",

    "primary_checkpoint_files":
        len(validated),

    "primary_models":
        len(registry),

    "unique_checkpoint_hashes":
        int(registry.checkpoint_sha256.nunique()),

    "unique_neural_states":
        int(registry.state_dict_sha256.nunique()),

    "modern_v4_models":
        int((registry.group == "V4").sum()),

    "modern_v5_models":
        int((registry.group == "V5").sum()),

    "legacy_models":
        int(
            registry.group.isin([
                "MAIN_LEGACY",
                "INDEPENDENT_LEGACY"
            ]).sum()
        ),

    "excluded_exact_duplicates": 3,

    "excluded_identical_neural_states": 1,

    "excluded_intermediate_checkpoints": 3,

    "external_models_pending": 1,

    "missing_dataset_references":
        len(missing),

    "all_checkpoint_hashes_verified": True,

    "dataset_provenance_verified": False,

    "forward_inference_verified": False,

    "final_registry_frozen": False,

    "inventory_sha256":
        sha256_file(inventory_path),

    "validation_sha256":
        sha256_file(validation_path),

    "registry_sha256":
        sha256_file(registry_path),

    "test_datasets_accessed": False,

    "new_training_performed": False,

    "classifier_mix_modified": False,

    "anatomy_mix_modified": False
}

(OUT / "registry_summary.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

