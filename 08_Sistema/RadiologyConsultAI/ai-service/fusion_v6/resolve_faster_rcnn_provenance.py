import ast
import json
import hashlib
import re
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/detector_mix_v1"
PROV = ROOT / "dataset_provenance"
REG = ROOT / "registry"

OUT = ROOT / "faster_rcnn_provenance"
OUT.mkdir(parents=True, exist_ok=True)

registry = pd.read_csv(
    REG / "detector_model_registry.csv"
).fillna("")

metadata = json.loads(
    (REG / "detector_registry_metadata.json")
    .read_text(encoding="utf-8-sig")
)

faster = registry[
    registry.architecture_family == "FASTER_RCNN"
].copy()

assert len(faster) == 10

datasets = pd.read_csv(
    PROV / "dataset_yaml_inventory.csv"
).fillna("")

manifest_candidates = pd.read_csv(
    PROV / "source_manifest_candidates.csv"
).fillna("")


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def allowed(path):

    path = Path(path).resolve()

    if not path.is_relative_to(MAIN.resolve()):
        return False

    for part in path.relative_to(MAIN).parts:

        s = part.lower()

        if (
            "locked" in s
            or "holdout" in s
            or re.search(
                r"(^|[_-])test([_.-]|$|\d)",
                s
            )
            or any(
                x in s for x in [
                    "test50",
                    "test212",
                    "test400",
                    "test515"
                ]
            )
        ):

            return False

    return True


def flatten(value, prefix=""):

    result = []

    if isinstance(value, dict):

        for key, item in value.items():

            new_prefix = (
                f"{prefix}.{key}"
                if prefix else str(key)
            )

            result.extend(
                flatten(item, new_prefix)
            )

    elif isinstance(value, (tuple, list)):

        for i, item in enumerate(value):

            result.extend(
                flatten(
                    item,
                    f"{prefix}[{i}]"
                )
            )

    elif isinstance(
        value, (str, int, float, bool)
    ):

        result.append((prefix, value))

    return result


# ==================================================
# Original training script mapping.
# ==================================================

script_map = {
    "DET_006":
        EXP / "train_faster_rcnn_independent.py",

    "DET_008":
        EXP / "scripts/train_fasterrcnn_A_v1.py",

    "DET_016":
        EXP / "scripts/train_fasterrcnn_B_v1.py",

    "DET_092":
        MAIN / "scripts/run_faster_rcnn_fracture_full_experiment.py"
}

for row in faster.itertuples(index=False):

    if row.group == "V4":

        script_map[row.candidate_id] = (
            EXP / "run_v4_detector_stage1_12.py"
        )

    elif row.group == "V5":

        script_map[row.candidate_id] = (
            EXP / "run_v5_detector_stage1_12.py"
        )


print("=" * 80)
print("DETECTOR MIX - FASTER RCNN PROVENANCE")
print("=" * 80)

print("Faster R-CNN models:", len(faster))


# ==================================================
# Extract complete checkpoint metadata.
# ==================================================

metadata_records = []
hash_targets = []
config_records = []

for row in faster.itertuples(index=False):

    model_meta = metadata[row.model_id]

    checkpoint = model_meta.get(
        "checkpoint_metadata", {}
    ).get(
        "checkpoint_metadata", {}
    )

    config = checkpoint.get("config", {})

    if not isinstance(config, dict):
        config = {}

    expected_hash = str(
        checkpoint.get("manifest_sha256", "")
    )

    if re.fullmatch(
        r"[0-9a-fA-F]{64}", expected_hash
    ):

        hash_targets.append({
            "model_id": row.model_id,
            "candidate_id": row.candidate_id,
            "expected_manifest_sha256":
                expected_hash.lower()
        })

    config_records.append({
        "model_id": row.model_id,
        "candidate_id": row.candidate_id,
        "group": row.group,

        "epoch": checkpoint.get("epoch", ""),

        "imgsz": config.get(
            "imgsz",
            config.get("image_size", "")
        ),

        "train_images":
            config.get("train_images", ""),

        "valid_images":
            config.get("valid_images", ""),

        "batch": config.get("batch", ""),

        "lr": config.get("lr", ""),

        "manifest_sha256": expected_hash,

        "training_script": str(
            script_map[row.candidate_id]
        )
    })

    for key, value in flatten(checkpoint):

        metadata_records.append({
            "model_id": row.model_id,
            "key": key,
            "value": str(value)
        })


configs = pd.DataFrame(config_records)

configs.to_csv(
    OUT / "faster_rcnn_checkpoint_configs.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(metadata_records).to_csv(
    OUT / "complete_checkpoint_metadata.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Locate the original manifest by SHA256.
# Only targeted non-test candidates.
# ==================================================

target_hashes = {
    x["expected_manifest_sha256"]
    for x in hash_targets
}

candidate_paths = set()

for row in manifest_candidates.itertuples(index=False):

    path = Path(row.path).resolve()

    if not allowed(path):
        continue

    text = str(path).lower()

    if not any(
        term in text for term in [
            "detection",
            "fracture_yolo",
            "faster_rcnn",
            "fasterrcnn"
        ]
    ):
        continue

    if path.is_file():

        candidate_paths.add(path)


# Also inspect the exact dataset/run folders,
# including manifests without image-path columns.

for row in datasets.itertuples(index=False):

    if str(row.class_names).lower() != "fracture":
        continue

    directory = Path(row.yaml_path).parent

    if not allowed(directory):
        continue

    for path in directory.glob("*.csv"):

        if allowed(path):
            candidate_paths.add(path.resolve())


for row in faster.itertuples(index=False):

    directory = Path(row.weights_path).parent

    if not allowed(directory):
        continue

    for parent in [directory, directory.parent]:

        for path in parent.glob("*.csv"):

            if allowed(path):

                candidate_paths.add(path.resolve())


hash_records = []
hash_matches = []

for path in sorted(candidate_paths):

    digest = sha256_file(path)

    hash_records.append({
        "path": str(path),
        "sha256": digest,
        "matches_checkpoint_manifest":
            digest in target_hashes
    })

    if digest in target_hashes:

        for target in hash_targets:

            if (
                target["expected_manifest_sha256"]
                == digest
            ):

                hash_matches.append({
                    **target,
                    "manifest_path": str(path),
                    "actual_sha256": digest,
                    "status": "EXACT_SHA256_MATCH"
                })


pd.DataFrame(hash_records).to_csv(
    OUT / "manifest_hash_inventory.csv",
    index=False,
    encoding="utf-8-sig"
)

matches = pd.DataFrame(
    hash_matches,
    columns=[
        "model_id",
        "candidate_id",
        "expected_manifest_sha256",
        "manifest_path",
        "actual_sha256",
        "status"
    ]
)

matches.to_csv(
    OUT / "checkpoint_manifest_matches.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Inspect exact original training scripts.
# ==================================================

script_records = []
evidence_records = []

pattern = re.compile(
    r"DATASET|DATA_ROOT|DATA_DIR|DATA_YAML"
    r"|TRAIN_DIR|VAL_DIR|VALID_DIR"
    r"|TRAIN_IMAGES|VALID_IMAGES"
    r"|TRAIN_LABELS|VALID_LABELS"
    r"|MANIFEST|manifest_sha256"
    r"|fasterrcnn_resnet50_fpn"
    r"|FastRCNNPredictor"
    r"|min_size|max_size"
    r"|image_mean|image_std"
    r"|Resize|Normalize|ToTensor"
    r"|image_size|imgsz"
    r"|score_thresh|nms_thresh"
    r"|box_detections_per_img"
    r"|rpn_pre_nms|rpn_post_nms"
    r"|AnchorGenerator"
    r"|class_id|labels.append"
    r"|xywh|xyxy"
    r"|read_yolo|load_boxes"
    r"|weights_backbone"
    r"|trainable_backbone_layers",
    re.IGNORECASE
)

for path in sorted(set(script_map.values())):

    assert allowed(path)

    if not path.is_file():

        script_records.append({
            "script": str(path),
            "status": "NOT_FOUND",
            "evidence_lines": 0
        })

        continue

    text = path.read_text(
        encoding="utf-8-sig",
        errors="replace"
    )

    lines = text.splitlines()

    hits = set()

    for i, line in enumerate(lines):

        if pattern.search(line):

            for j in range(
                max(0, i - 2),
                min(len(lines), i + 3)
            ):

                hits.add(j)

    for i in sorted(hits):

        evidence_records.append({
            "script": str(path),
            "line_number": i + 1,
            "line": lines[i]
        })

    script_records.append({
        "script": str(path),
        "script_sha256": sha256_file(path),
        "status": "FOUND",
        "evidence_lines": len(hits)
    })

    # Save the source code for local reproducibility.
    # No execution or modification of training scripts.

    (OUT / f"source_{path.name}.txt").write_text(
        text,
        encoding="utf-8"
    )


pd.DataFrame(script_records).to_csv(
    OUT / "training_script_inventory.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(evidence_records).to_csv(
    OUT / "training_script_evidence.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Compare expected dataset sizes for A/B.
# ==================================================

size_checks = []

mapping = {
    "DET_008": "fracture_detection_A_v1",
    "DET_016": "fracture_detection_B_500pedia_v1"
}

for row in configs.itertuples(index=False):

    if row.candidate_id not in mapping:
        continue

    name = mapping[row.candidate_id]

    dataset = datasets[
        datasets.dataset_name == name
    ]

    assert len(dataset) == 1

    dataset = dataset.iloc[0]

    train_equal = (
        int(row.train_images)
        == int(dataset.train_images)
    )

    valid_equal = (
        int(row.valid_images)
        == int(dataset.valid_images)
    )

    size_checks.append({
        "model_id": row.model_id,
        "dataset_name": name,

        "checkpoint_train":
            int(row.train_images),

        "dataset_train":
            int(dataset.train_images),

        "checkpoint_valid":
            int(row.valid_images),

        "dataset_valid":
            int(dataset.valid_images),

        "train_count_matches":
            train_equal,

        "valid_count_matches":
            valid_equal,

        "status": (
            "SIZE_MATCH"
            if train_equal and valid_equal
            else "REVIEW"
        )
    })


sizes = pd.DataFrame(size_checks)

sizes.to_csv(
    OUT / "dataset_size_checks.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Terminal results.
# ==================================================

print("\nFASTER RCNN CHECKPOINT CONFIGURATIONS")

print(
    configs.drop(columns=["training_script"])
    .to_string(index=False)
)

print("\nCHECKPOINT MANIFEST SHA256 MATCHES")

if len(matches):

    display = matches.copy()

    display["manifest_path"] = (
        display.manifest_path.map(
            lambda p: str(
                Path(p).relative_to(MAIN)
            )
        )
    )

    print(
        display[[
            "model_id",
            "manifest_path",
            "status"
        ]].to_string(index=False)
    )

else:

    print("No exact file SHA256 matches")


print("\nDATASET SIZE CHECKS")

print(sizes.to_string(index=False))


print("\nORIGINAL TRAINING SCRIPT EVIDENCE")

evidence = pd.DataFrame(evidence_records)

important_pattern = re.compile(
    r"DATASET|DATA_ROOT|DATA_DIR|DATA_YAML"
    r"|MANIFEST|manifest_sha256"
    r"|fasterrcnn_resnet50_fpn"
    r"|FastRCNNPredictor"
    r"|min_size|max_size"
    r"|image_mean|image_std"
    r"|score_thresh|nms_thresh"
    r"|box_detections_per_img"
    r"|Resize|Normalize"
    r"|train_images|val_images"
    r"|valid_images|train_labels"
    r"|valid_labels",
    re.IGNORECASE
)

for path in sorted(set(script_map.values())):

    print("\nSCRIPT:", path.relative_to(MAIN))

    frame = evidence[
        evidence.script == str(path)
    ]

    if frame.empty:

        print("No evidence")
        continue

    selected = frame[
        frame.line.str.contains(
            important_pattern,
            na=False
        )
    ]

    for row in selected.head(60).itertuples(
        index=False
    ):

        print(
            f"{row.line_number:4d}: "
            f"{row.line.strip()}"
        )


print("\nMANIFEST HASH COVERAGE")

matched_models = set(matches.model_id)

for target in hash_targets:

    print(
        target["model_id"],
        "|",
        (
            "MATCH"
            if target["model_id"] in matched_models
            else "REVIEW_REQUIRED"
        )
    )


report = {
    "status": "TARGETED_PROVENANCE_AUDIT_COMPLETED",
    "faster_rcnn_models": len(faster),
    "checkpoint_manifest_hashes": len(hash_targets),
    "unique_checkpoint_manifest_hashes":
        len(target_hashes),

    "manifest_files_hashed":
        len(hash_records),

    "models_with_exact_manifest_match":
        len(matched_models),

    "models_with_unresolved_manifest_hash":
        len(hash_targets) - len(matched_models),

    "dataset_size_checks":
        len(sizes),

    "dataset_size_checks_passed":
        int((sizes.status == "SIZE_MATCH").sum()),

    "training_scripts_found":
        sum(
            r["status"] == "FOUND"
            for r in script_records
        ),

    "training_script_evidence_lines":
        len(evidence_records),

    "training_scripts_executed": False,
    "dataset_membership_verified": False,
    "patient_independence_verified": False,
    "image_contents_read": False,
    "new_inference_performed": False,
    "new_training_performed": False,
    "classifier_mix_modified": False,
    "anatomy_mix_modified": False
}

(OUT / "faster_rcnn_provenance_summary.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

