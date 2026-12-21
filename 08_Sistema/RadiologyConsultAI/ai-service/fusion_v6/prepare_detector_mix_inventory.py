import json
import hashlib
import re
from pathlib import Path
from collections import defaultdict

import pandas as pd
import yaml

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/detector_mix_v1"
OUT = ROOT / "inventory"

OUT.mkdir(parents=True, exist_ok=True)

WEIGHT_EXTENSIONS = {
    ".pt",
    ".pth",
    ".ckpt"
}

CONFIG_NAMES = {
    "args.yaml",
    "args.yml",
    "data.yaml",
    "data.yml",
    "run_config.json",
    "training_config.json",
    "train_config.json",
    "config.json",
    "config.yaml",
    "config.yml",
    "hyp.yaml",
    "results.csv",
    "summary.json",
    "metrics.json",
    "training_summary.json"
}

SKIP_DIRS = {
    ".venv",
    "venv",
    ".git",
    ".idea",
    ".vscode",
    "__pycache__",
    "node_modules",
    "site-packages",
    "bin",
    "obj"
}

BASE_YOLO_NAMES = {
    "yolov8n",
    "yolov8s",
    "yolov8m",
    "yolov8l",
    "yolov8x",
    "yolo11n",
    "yolo11s",
    "yolo11m",
    "yolo11l",
    "yolo11x",
    "yolo26n",
    "yolo26s",
    "yolo26m",
    "yolo26l",
    "yolo26x"
}


def sha256_file(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def relative(path):

    return str(
        path.relative_to(MAIN)
    )


def skipped(path):

    parts = {
        x.lower()
        for x in path.parts
    }

    return bool(parts & SKIP_DIRS)


def protected(path):

    for part in path.relative_to(MAIN).parts:

        p = part.lower()

        if (
            "locked" in p
            or "holdout" in p
            or "test50" in p
            or "test212" in p
            or "test400" in p
            or "test515" in p
            or p == "test"
            or p.startswith("test_")
        ):

            return True

    return False


def project_group(path):

    if path.is_relative_to(EXP):

        text = str(
            path.relative_to(EXP)
        ).lower()

        if re.search(
            r"(^|[\\/_-])v5([\\/_-]|$)",
            text
        ):
            return "V5"

        if re.search(
            r"(^|[\\/_-])v4([\\/_-]|$)",
            text
        ):
            return "V4"

        return "INDEPENDENT_LEGACY"

    return "MAIN_LEGACY"


def classify_path(path):

    text = relative(path).lower()

    # Exclude already studied classification models.

    classification_terms = [
        "classification",
        "classifier_mix",
        "densenet161",
        "convnext",
        "efficientnet",
        "swin_tiny",
        "swintiny"
    ]

    if any(
        t in text
        for t in classification_terms
    ):

        if not any(
            t in text
            for t in [
                "faster_rcnn",
                "faster-rcnn",
                "fasterrcnn"
            ]
        ):

            return "CLASSIFIER_EXCLUDED"

    # Exclude anatomy segmentation.

    anatomy_terms = [
        "anatomy",
        "anatomijos",
        "segmentation",
        "yolov8s-seg",
        "yolov8s_seg",
        "yolo11s-seg",
        "yolo26s-seg"
    ]

    if any(
        t in text
        for t in anatomy_terms
    ):
        return "SEGMENTATION_EXCLUDED"

    if any(
        t in text
        for t in [
            "faster_rcnn",
            "faster-rcnn",
            "fasterrcnn",
            "faster rcnn"
        ]
    ):
        return "FASTER_RCNN"

    if "yolo26" in text:
        return "YOLO26"

    if "yolo11" in text or "yolov11" in text:
        return "YOLO11"

    if "yolov8" in text or "yolo8" in text:
        return "YOLOV8"

    if any(
        t in text
        for t in [
            "detection",
            "detector",
            "localization",
            "bounding_box",
            "bbox"
        ]
    ):
        return "DETECTOR_UNKNOWN"

    if "yolo" in text:
        return "YOLO_UNKNOWN"

    return "UNKNOWN"


def checkpoint_role(path):

    stem = path.stem.lower()

    if stem in BASE_YOLO_NAMES:

        return "POSSIBLE_BASE_PRETRAINED"

    if stem == "best":
        return "BEST"

    if stem == "best_model":
        return "BEST"

    if "best" in stem:
        return "BEST"

    if stem == "last":
        return "LAST"

    if "last" in stem:
        return "LAST"

    if re.search(r"epoch[_-]?\d+", stem):
        return "EPOCH_CHECKPOINT"

    if "checkpoint" in stem:
        return "CHECKPOINT"

    if "final" in stem:
        return "FINAL"

    return "OTHER"


def possible_run_dir(path):

    if path.parent.name.lower() in {
        "weights",
        "checkpoints"
    }:

        return path.parent.parent

    return path.parent


def read_config(path):

    try:

        if path.suffix.lower() == ".json":

            return json.loads(
                path.read_text(
                    encoding="utf-8-sig"
                )
            )

        if path.suffix.lower() in {
            ".yaml",
            ".yml"
        }:

            return yaml.safe_load(
                path.read_text(
                    encoding="utf-8-sig"
                )
            )

    except Exception as e:

        return {
            "_read_error": str(e)
        }

    return None


print("=" * 80)
print("DETECTOR MIX - MODEL INVENTORY")
print("=" * 80)

print("MAIN:", MAIN)
print("INDEPENDENT:", EXP)

# ==================================================
# Scan project files.
# ==================================================

weight_paths = []
config_paths = []

for path in MAIN.rglob("*"):

    if not path.is_file():
        continue

    if skipped(path):
        continue

    if protected(path):
        continue

    if path.is_relative_to(OUT):
        continue

    if path.suffix.lower() in WEIGHT_EXTENSIONS:

        weight_paths.append(path)

    elif path.name.lower() in CONFIG_NAMES:

        config_paths.append(path)

weight_paths.sort()
config_paths.sort()

print("\nAll discovered weight files:", len(weight_paths))
print("All discovered config files:", len(config_paths))

config_by_parent = defaultdict(list)

for path in config_paths:

    config_by_parent[path.parent].append(path)

records = []
excluded = []
unknown = []
config_records = []
metadata = {}

# ==================================================
# Inspect candidate weight files.
# ==================================================

for path in weight_paths:

    family = classify_path(path)
    role = checkpoint_role(path)

    if family in {
        "CLASSIFIER_EXCLUDED",
        "SEGMENTATION_EXCLUDED"
    }:

        excluded.append({
            "path": str(path),
            "relative_path": relative(path),
            "reason": family
        })

        continue

    if family == "UNKNOWN":

        unknown.append({
            "path": str(path),
            "relative_path": relative(path),
            "size_mb": round(
                path.stat().st_size / 1024**2,
                3
            ),
            "checkpoint_role": role
        })

        continue

    run_dir = possible_run_dir(path)

    candidates = set()

    search_dirs = [
        path.parent,
        run_dir,
        run_dir.parent
    ]

    for directory in search_dirs:

        candidates.update(
            config_by_parent.get(
                directory, []
            )
        )

    local_configs = sorted(candidates)

    args_path = None
    data_path = None
    results_path = None
    run_config_path = None

    for config in local_configs:

        if config.name.lower() in {
            "args.yaml", "args.yml"
        }:

            if args_path is None:
                args_path = config

        elif config.name.lower() in {
            "data.yaml", "data.yml"
        }:

            if data_path is None:
                data_path = config

        elif config.name.lower() == "results.csv":

            if results_path is None:
                results_path = config

        elif config.name.lower() in {
            "run_config.json",
            "training_config.json",
            "train_config.json"
        }:

            if run_config_path is None:
                run_config_path = config

    args = (
        read_config(args_path)
        if args_path
        else {}
    )

    if not isinstance(args, dict):
        args = {}

    run_config = (
        read_config(run_config_path)
        if run_config_path
        else {}
    )

    if not isinstance(run_config, dict):
        run_config = {}

    task = str(
        args.get(
            "task",
            run_config.get("task", "")
        )
    ).lower()

    if task in {
        "segment",
        "classify",
        "pose",
        "obb"
    }:

        excluded.append({
            "path": str(path),
            "relative_path": relative(path),
            "reason": f"TASK_{task.upper()}"
        })

        continue

    data_reference = args.get(
        "data",
        run_config.get(
            "data_yaml",
            run_config.get("dataset", "")
        )
    )

    checkpoint_hash = sha256_file(path)

    candidate_id = (
        f"DET_{len(records)+1:03d}"
    )

    record = {
        "candidate_id": candidate_id,
        "project_group": project_group(path),
        "architecture_family": family,
        "checkpoint_role": role,

        "run_name": run_dir.name,
        "run_directory": str(run_dir),

        "weights_path": str(path),
        "relative_weights_path": relative(path),

        "weights_sha256": checkpoint_hash,

        "size_mb": round(
            path.stat().st_size / 1024**2,
            3
        ),

        "args_path": (
            str(args_path)
            if args_path else ""
        ),

        "run_config_path": (
            str(run_config_path)
            if run_config_path else ""
        ),

        "local_data_yaml": (
            str(data_path)
            if data_path else ""
        ),

        "results_csv": (
            str(results_path)
            if results_path else ""
        ),

        "data_reference": str(data_reference),

        "task": task,

        "model_reference": str(
            args.get(
                "model",
                run_config.get("model", "")
            )
        ),

        "imgsz": str(
            args.get(
                "imgsz",
                run_config.get("image_size", "")
            )
        ),

        "epochs": args.get(
            "epochs",
            run_config.get("epochs", "")
        ),

        "batch": args.get(
            "batch",
            run_config.get("batch_size", "")
        ),

        "local_config_count":
            len(local_configs),

        "inventory_status":
            "CANDIDATE"
    }

    records.append(record)

    metadata[candidate_id] = {
        "args": args,
        "run_config": run_config
    }

    for config in local_configs:

        config_records.append({
            "candidate_id": candidate_id,
            "config_name": config.name,
            "config_path": str(config),
            "relative_config_path":
                relative(config),
            "config_sha256":
                sha256_file(config)
        })

    print(
        f"{candidate_id} | "
        f"{record['project_group']:<19} | "
        f"{family:<16} | "
        f"{role:<24} | "
        f"{relative(path)}",
        flush=True
    )


inventory = pd.DataFrame(records)

if inventory.empty:

    raise RuntimeError(
        "No detector candidates discovered"
    )

# ==================================================
# Identify exact checkpoint duplicates.
# ==================================================

duplicate_records = []

inventory["identical_checkpoint_count"] = (
    inventory.groupby(
        "weights_sha256"
    ).candidate_id.transform("size")
)

for checkpoint_hash, frame in inventory.groupby(
    "weights_sha256"
):

    if len(frame) < 2:
        continue

    duplicate_records.append({
        "weights_sha256": checkpoint_hash,
        "copies": len(frame),
        "candidate_ids": ";".join(
            frame.candidate_id.tolist()
        ),
        "project_groups": ";".join(
            sorted(set(frame.project_group))
        ),
        "paths": ";".join(
            frame.relative_weights_path.tolist()
        )
    })

duplicates = pd.DataFrame(
    duplicate_records,
    columns=[
        "weights_sha256",
        "copies",
        "candidate_ids",
        "project_groups",
        "paths"
    ]
)

# ==================================================
# Preliminary best/final checkpoints.
# Do not silently remove unclear variants.
# ==================================================

primary = inventory[
    inventory.checkpoint_role.isin([
        "BEST",
        "FINAL"
    ])
].copy()

review = inventory[
    inventory.checkpoint_role.isin([
        "OTHER",
        "CHECKPOINT",
        "POSSIBLE_BASE_PRETRAINED"
    ])
    | (
        inventory.architecture_family.isin([
            "DETECTOR_UNKNOWN",
            "YOLO_UNKNOWN"
        ])
    )
].copy()

summary = (
    inventory.groupby([
        "project_group",
        "architecture_family",
        "checkpoint_role"
    ])
    .size()
    .rename("checkpoints")
    .reset_index()
)

primary_summary = (
    primary.groupby([
        "project_group",
        "architecture_family"
    ])
    .agg(
        checkpoint_files=(
            "candidate_id", "size"
        ),
        unique_checkpoint_hashes=(
            "weights_sha256", "nunique"
        )
    )
    .reset_index()
)

# ==================================================
# Save inventory artifacts.
# ==================================================

inventory.to_csv(
    OUT / "detector_checkpoint_inventory.csv",
    index=False,
    encoding="utf-8-sig"
)

primary.to_csv(
    OUT / "primary_detector_candidates.csv",
    index=False,
    encoding="utf-8-sig"
)

review.to_csv(
    OUT / "detector_candidates_review.csv",
    index=False,
    encoding="utf-8-sig"
)

duplicates.to_csv(
    OUT / "identical_checkpoint_groups.csv",
    index=False,
    encoding="utf-8-sig"
)

summary.to_csv(
    OUT / "checkpoint_group_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

primary_summary.to_csv(
    OUT / "primary_candidate_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    excluded,
    columns=[
        "path",
        "relative_path",
        "reason"
    ]
).to_csv(
    OUT / "excluded_non_detector_weights.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    unknown,
    columns=[
        "path",
        "relative_path",
        "size_mb",
        "checkpoint_role"
    ]
).to_csv(
    OUT / "unclassified_weight_files.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(config_records).to_csv(
    OUT / "detector_config_links.csv",
    index=False,
    encoding="utf-8-sig"
)

(OUT / "detector_metadata.json").write_text(
    json.dumps(
        metadata,
        indent=2,
        default=str
    ),
    encoding="utf-8"
)

# ==================================================
# Compact terminal results.
# ==================================================

print("\nCHECKPOINT GROUP SUMMARY")

print(
    summary.to_string(index=False)
)

print("\nPRIMARY DETECTOR CANDIDATES")

print(
    primary[[
        "candidate_id",
        "project_group",
        "architecture_family",
        "run_name",
        "checkpoint_role",
        "imgsz",
        "epochs"
    ]].to_string(index=False)
)

print("\nPRIMARY CANDIDATE SUMMARY")

print(
    primary_summary.to_string(index=False)
)

print("\nEXACT CHECKPOINT DUPLICATES")

if len(duplicates):

    print(
        duplicates[[
            "copies",
            "candidate_ids",
            "project_groups"
        ]].to_string(index=False)
    )

else:

    print("No exact checkpoint duplicates")

print("\nCANDIDATES REQUIRING REVIEW")

if len(review):

    print(
        review[[
            "candidate_id",
            "project_group",
            "architecture_family",
            "checkpoint_role",
            "relative_weights_path"
        ]].head(60).to_string(index=False)
    )

else:

    print("None")

print("\nUNCLASSIFIED WEIGHT FILES")

if len(unknown):

    print(
        pd.DataFrame(unknown)[[
            "relative_path",
            "size_mb"
        ]].head(40).to_string(index=False)
    )

else:

    print("None")

report = {
    "status": "COMPLETED_PRELIMINARY_INVENTORY",

    "all_weight_files_found": len(weight_paths),

    "detector_checkpoint_candidates":
        len(inventory),

    "unique_detector_checkpoint_hashes":
        int(inventory.weights_sha256.nunique()),

    "primary_best_final_candidates":
        len(primary),

    "unique_primary_checkpoint_hashes":
        int(primary.weights_sha256.nunique()),

    "candidate_review_required":
        len(review),

    "exact_duplicate_checkpoint_groups":
        len(duplicates),

    "excluded_non_detector_weights":
        len(excluded),

    "unclassified_weight_files":
        len(unknown),

    "config_links": len(config_records),

    "checkpoint_contents_loaded": False,

    "dataset_independence_verified": False,

    "detector_registry_finalized": False,

    "new_inference_performed": False,

    "neural_network_retraining": False,

    "protected_test_contents_read": False,

    "classifier_mix_modified": False,

    "anatomy_mix_modified": False
}

(OUT / "inventory_summary.json").write_text(
    json.dumps(
        report,
        indent=2
    ),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(
    json.dumps(
        report,
        indent=2
    )
)

print("\nRESULTS:", OUT)

