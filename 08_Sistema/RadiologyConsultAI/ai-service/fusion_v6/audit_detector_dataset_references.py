import os
import re
import json
import hashlib

from pathlib import Path
from collections import defaultdict

import pandas as pd
import yaml

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/detector_mix_v1"
REG = ROOT / "registry"
OUT = ROOT / "dataset_provenance"

OUT.mkdir(parents=True, exist_ok=True)

registry_path = REG / "detector_model_registry.csv"

registry = pd.read_csv(
    registry_path
).fillna("")

metadata = json.loads(
    (REG / "detector_registry_metadata.json")
    .read_text(encoding="utf-8-sig")
)

assert len(registry) == 47

assert registry.model_id.is_unique

SKIP_DIRS = {
    ".venv", "venv", ".git",
    "__pycache__", "node_modules",
    "bin", "obj", ".idea", ".vscode"
}

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg",
    ".bmp", ".tif", ".tiff", ".webp"
}


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def protected_name(name):

    s = str(name).lower()

    return (
        "locked" in s
        or "holdout" in s
        or s == "test"
        or s.startswith("test_")
        or s.startswith("test.")
        or "test50" in s
        or "test212" in s
        or "test400" in s
        or "test515" in s
    )


def allowed(path):

    path = Path(path).resolve()

    if not path.is_relative_to(
        MAIN.resolve()
    ):
        return False

    parts = path.relative_to(MAIN).parts

    return not any(
        protected_name(p)
        or p.lower() in SKIP_DIRS
        for p in parts
    )


def read_yaml(path):

    with Path(path).open(
        encoding="utf-8-sig"
    ) as f:

        value = yaml.safe_load(f)

    return value if isinstance(
        value, dict
    ) else {}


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

    elif isinstance(value, list):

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


def relevant_metadata_key(key):

    key = key.lower()

    return any(
        term in key
        for term in [
            "data", "train", "valid",
            "val_", "image_size", "imgsz",
            "min_size", "max_size",
            "backbone", "anchor",
            "nms", "score_thresh",
            "box_detections",
            "pretrained"
        ]
    )


def resolve_reference(value, bases):

    value = str(value).strip().strip('"')

    if not value:
        return []

    path = Path(value)

    possibilities = []

    if path.is_absolute():

        possibilities.append(path)

    else:

        for base in bases:

            possibilities.append(
                Path(base) / path
            )

    result = []

    for candidate in possibilities:

        candidate = candidate.resolve()

        if (
            allowed(candidate)
            and candidate.is_file()
            and candidate.suffix.lower()
            in {".yaml", ".yml"}
        ):

            result.append(candidate)

    return sorted(set(result))


# ==================================================
# Scan only non-protected project paths.
# ==================================================

yaml_paths = []
manifest_paths = []
training_scripts = []

for directory, dirs, files in os.walk(MAIN):

    directory = Path(directory)

    dirs[:] = [
        d for d in dirs
        if d.lower() not in SKIP_DIRS
        and not protected_name(d)
        and allowed(directory / d)
        and not (
            directory / d
        ).is_symlink()
    ]

    for name in files:

        if protected_name(name):
            continue

        path = directory / name

        if not allowed(path):
            continue

        lower = name.lower()

        if lower in {
            "data.yaml", "data.yml",
            "dataset.yaml", "dataset.yml"
        }:

            yaml_paths.append(path)

        elif path.suffix.lower() == ".csv":

            if any(
                term in lower
                for term in [
                    "manifest",
                    "train",
                    "valid",
                    "val",
                    "source",
                    "mapping",
                    "inventory"
                ]
            ):

                if not path.is_relative_to(ROOT):

                    manifest_paths.append(path)

        elif path.suffix.lower() == ".py":

            text = str(path).lower()

            if (
                any(
                    term in text
                    for term in [
                        "faster",
                        "rcnn",
                        "detect",
                        "fracture_yolo",
                        "train_yolo"
                    ]
                )
                and not path.is_relative_to(ROOT)
                and path.resolve()
                != Path(__file__).resolve()
            ):

                training_scripts.append(path)


yaml_paths = sorted(set(yaml_paths))
manifest_paths = sorted(set(manifest_paths))
training_scripts = sorted(set(training_scripts))

print("=" * 80)
print("DETECTOR MIX - DATASET PROVENANCE AUDIT")
print("=" * 80)

print("Registered detectors:", len(registry))
print("Dataset YAML files:", len(yaml_paths))
print("Manifest candidates:", len(manifest_paths))
print("Training script candidates:", len(training_scripts))


# ==================================================
# Resolve YAML dataset directories.
# ==================================================

def split_options(value, bases):

    if value is None:
        return []

    values = (
        value
        if isinstance(value, list)
        else [value]
    )

    result = []

    for item in values:

        path = Path(str(item))

        candidates = (
            [path]
            if path.is_absolute()
            else [base / path for base in bases]
        )

        for candidate in candidates:

            candidate = candidate.resolve()

            if (
                allowed(candidate)
                and candidate.exists()
            ):

                result.append(candidate)

    return sorted(set(result))


def image_label_directory(path):

    parts = list(path.parts)

    indices = [
        i for i, part in enumerate(parts)
        if part.lower() == "images"
    ]

    if not indices:
        return None

    parts[indices[-1]] = "labels"

    result = Path(*parts)

    if allowed(result):
        return result

    return None


def count_images(path):

    if not path.is_dir():
        return None

    count = 0

    for directory, dirs, files in os.walk(path):

        dirs[:] = [
            d for d in dirs
            if not protected_name(d)
            and not (Path(directory) / d).is_symlink()
        ]

        count += sum(
            Path(name).suffix.lower()
            in IMAGE_EXTENSIONS
            for name in files
            if not protected_name(name)
        )

    return count


def count_labels(path):

    if path is None or not path.is_dir():
        return None

    return sum(
        1 for p in path.rglob("*.txt")
        if allowed(p)
    )


dataset_records = []
dataset_info = {}

for path in yaml_paths:

    try:

        data = read_yaml(path)

        # Only TRAIN and VALID definitions are used.
        if "train" not in data:
            continue

        if "val" not in data:
            continue

        raw_base = data.get("path")

        bases = []

        if raw_base:

            base = Path(str(raw_base))

            if base.is_absolute():

                bases.append(base)

            else:

                bases.extend([
                    path.parent / base,
                    MAIN / base,
                    EXP / base
                ])

        bases.append(path.parent)

        train_options = split_options(
            data.get("train"), bases
        )

        val_options = split_options(
            data.get("val"), bases
        )

        train = (
            train_options[0]
            if len(train_options) == 1
            else None
        )

        valid = (
            val_options[0]
            if len(val_options) == 1
            else None
        )

        train_labels = (
            image_label_directory(train)
            if train is not None
            else None
        )

        val_labels = (
            image_label_directory(valid)
            if valid is not None
            else None
        )

        names = data.get("names", {})

        if isinstance(names, dict):

            class_names = [
                str(v) for v in names.values()
            ]

        elif isinstance(names, list):

            class_names = [
                str(v) for v in names
            ]

        else:

            class_names = []

        status = (
            "PATHS_RESOLVED"
            if train is not None
            and valid is not None
            else "PATH_REVIEW_REQUIRED"
        )

        record = {
            "yaml_path": str(path),
            "yaml_sha256": sha256_file(path),

            "dataset_name": path.parent.name,

            "class_count": data.get(
                "nc", len(class_names)
            ),

            "class_names": ";".join(
                class_names
            ),

            "train_reference": str(
                data.get("train", "")
            ),

            "valid_reference": str(
                data.get("val", "")
            ),

            "train_path": (
                str(train)
                if train else ""
            ),

            "valid_path": (
                str(valid)
                if valid else ""
            ),

            "train_images": (
                count_images(train)
                if train else None
            ),

            "valid_images": (
                count_images(valid)
                if valid else None
            ),

            "train_labels": count_labels(
                train_labels
            ),

            "valid_labels": count_labels(
                val_labels
            ),

            "train_options": ";".join(
                map(str, train_options)
            ),

            "valid_options": ";".join(
                map(str, val_options)
            ),

            "status": status
        }

        dataset_records.append(record)

        dataset_info[str(path.resolve())] = record

    except Exception as e:

        dataset_records.append({
            "yaml_path": str(path),
            "dataset_name": path.parent.name,
            "status": "READ_ERROR",
            "error": str(e)
        })


datasets = pd.DataFrame(dataset_records)

datasets.to_csv(
    OUT / "dataset_yaml_inventory.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Find direct detector-to-dataset references.
# ==================================================

reference_records = []
metadata_records = []
model_links = []

for row in registry.itertuples(index=False):

    model_id = row.model_id

    meta = metadata[model_id]

    values = flatten(meta)

    references = []

    for key, value in values:

        if relevant_metadata_key(key):

            metadata_records.append({
                "model_id": model_id,
                "key": key,
                "value": str(value)
            })

        if isinstance(value, str):

            if value.lower().endswith(
                (".yaml", ".yml")
            ):

                references.append((
                    key, value
                ))

    for key in [
        "data_reference",
        "embedded_data_reference",
        "local_data_yaml"
    ]:

        value = getattr(row, key, "")

        if value:

            references.append((
                f"registry.{key}",
                str(value)
            ))

    run_dir = Path(row.weights_path).parent

    if run_dir.name == "weights":

        run_dir = run_dir.parent

    bases = [
        run_dir,
        run_dir.parent,
        EXP,
        MAIN
    ]

    for key in [
        "args_path",
        "run_config_path"
    ]:

        value = getattr(row, key, "")

        if value:

            bases.append(
                Path(value).parent
            )

    direct_paths = set()

    for key, value in references:

        resolved = resolve_reference(
            value, bases
        )

        for path in resolved:

            if str(path) in dataset_info:

                direct_paths.add(str(path))

        reference_records.append({
            "model_id": model_id,
            "reference_key": key,
            "reference_value": value,
            "resolved_paths": ";".join(
                map(str, resolved)
            ),
            "resolved_count": len(resolved)
        })

    if len(direct_paths) == 1:

        selected = next(iter(direct_paths))

        info = dataset_info[selected]

        status = (
            "DIRECT_YAML_RESOLVED"
            if info["status"] == "PATHS_RESOLVED"
            else "YAML_PATH_REVIEW_REQUIRED"
        )

        model_links.append({
            "model_id": model_id,
            "group": row.group,
            "architecture_family":
                row.architecture_family,
            "dataset_yaml": selected,
            "dataset_name": info["dataset_name"],
            "train_path": info["train_path"],
            "valid_path": info["valid_path"],
            "train_images": info["train_images"],
            "valid_images": info["valid_images"],
            "class_names": info["class_names"],
            "status": status
        })

    else:

        model_links.append({
            "model_id": model_id,
            "group": row.group,
            "architecture_family":
                row.architecture_family,
            "dataset_yaml": ";".join(
                sorted(direct_paths)
            ),
            "status": (
                "MULTIPLE_YAML_REFERENCES"
                if direct_paths
                else "PROVENANCE_REQUIRED"
            )
        })


links = pd.DataFrame(model_links)

links.to_csv(
    OUT / "preliminary_detector_dataset_links.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(reference_records).to_csv(
    OUT / "detector_reference_evidence.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(metadata_records).to_csv(
    OUT / "detector_training_metadata.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Faster R-CNN training scripts.
# ==================================================

script_records = []
script_evidence = []

pattern = re.compile(
    r"data(?:set)?[_ ]?(?:root|dir|path)?"
    r"|train[_ ]?(?:dir|path|csv|images|labels)"
    r"|val(?:id)?[_ ]?(?:dir|path|csv|images|labels)"
    r"|min_size|max_size|fasterrcnn_resnet50"
    r"|score_thresh|nms_thresh"
    r"|box_detections_per_img"
    r"|AnchorGenerator"
    r"|source_manifest",
    re.IGNORECASE
)

for path in training_scripts:

    try:

        text = path.read_text(
            encoding="utf-8-sig",
            errors="replace"
        )

        if not (
            "fasterrcnn" in text.lower()
            or "faster_rcnn" in text.lower()
        ):
            continue

        hits = []

        for i, line in enumerate(
            text.splitlines(), 1
        ):

            if pattern.search(line):

                hits.append({
                    "script": str(path),
                    "line_number": i,
                    "line": line.strip()[:500]
                })

        script_records.append({
            "script": str(path),
            "script_sha256": sha256_file(path),
            "evidence_lines": len(hits)
        })

        script_evidence.extend(hits)

    except Exception:

        continue


pd.DataFrame(
    script_records,
    columns=[
        "script",
        "script_sha256",
        "evidence_lines"
    ]
).to_csv(
    OUT / "faster_rcnn_script_inventory.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    script_evidence,
    columns=[
        "script",
        "line_number",
        "line"
    ]
).to_csv(
    OUT / "faster_rcnn_script_evidence.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Manifest candidate headers only.
# No image data read.
# ==================================================

manifest_records = []

for path in manifest_paths:

    try:

        columns = pd.read_csv(
            path,
            nrows=0
        ).columns.tolist()

        lower = {
            c.lower() for c in columns
        }

        has_image = any(
            "image" in c
            or c in {
                "path",
                "filename",
                "canonical_source_ref"
            }
            for c in lower
        )

        has_identity = any(
            "sha256" in c
            or "patient" in c
            or "source" in c
            for c in lower
        )

        if not (
            has_image and has_identity
        ):
            continue

        manifest_records.append({
            "path": str(path),
            "relative_path": str(
                path.relative_to(MAIN)
            ),
            "columns": ";".join(columns),
            "has_sha256": any(
                "sha256" in c for c in lower
            ),
            "has_patient_id": any(
                "patient" in c for c in lower
            ),
            "has_source": any(
                "source" in c for c in lower
            )
        })

    except Exception:

        continue


manifests = pd.DataFrame(
    manifest_records
)

manifests.to_csv(
    OUT / "source_manifest_candidates.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Terminal results
# ==================================================

print("\nDATASET YAML INVENTORY")

if len(datasets):

    cols = [
        "dataset_name",
        "train_images",
        "valid_images",
        "train_labels",
        "valid_labels",
        "class_names",
        "status"
    ]

    print(
        datasets.reindex(columns=cols)
        .to_string(index=False)
    )


print("\nPRELIMINARY DETECTOR DATASET LINKS")

print(
    links.reindex(columns=[
        "model_id",
        "dataset_name",
        "train_images",
        "valid_images",
        "status"
    ]).to_string(index=False)
)


print("\nDATASET LINK STATUS")

print(
    links.groupby([
        "group", "status"
    ]).size().rename("models")
    .reset_index()
    .to_string(index=False)
)


print("\nUNRESOLVED DETECTOR DATASET LINKS")

unresolved = links[
    links.status != "DIRECT_YAML_RESOLVED"
]

print(
    unresolved[[
        "model_id",
        "architecture_family",
        "status"
    ]].to_string(index=False)
)


print("\nFASTER RCNN TRAINING SCRIPT CANDIDATES")

for row in script_records:

    print(
        Path(row["script"]).relative_to(MAIN),
        "| evidence lines:",
        row["evidence_lines"]
    )


print("\nFASTER RCNN CHECKPOINT METADATA")

meta_df = pd.DataFrame(
    metadata_records
)

faster_ids = set(
    registry[
        registry.architecture_family
        == "FASTER_RCNN"
    ].model_id
)

if len(meta_df):

    faster_meta = meta_df[
        meta_df.model_id.isin(faster_ids)
    ]

    print(
        faster_meta.head(100)
        .to_string(index=False)
    )


print("\nSOURCE MANIFEST CANDIDATES")

if len(manifests):

    print(
        manifests[[
            "relative_path",
            "has_sha256",
            "has_patient_id"
        ]].head(100).to_string(index=False)
    )


report = {
    "status": "PRELIMINARY_PROVENANCE_AUDIT",
    "registered_detectors": len(registry),
    "dataset_yaml_candidates": len(datasets),

    "direct_dataset_links_resolved": int(
        (
            links.status == "DIRECT_YAML_RESOLVED"
        ).sum()
    ),

    "unresolved_detector_links":
        len(unresolved),

    "faster_rcnn_script_candidates":
        len(script_records),

    "faster_rcnn_script_evidence_lines":
        len(script_evidence),

    "source_manifest_candidates":
        len(manifests),

    "registry_sha256":
        sha256_file(registry_path),

    "dataset_membership_verified": False,

    "patient_independence_verified": False,

    "image_duplicates_audited": False,

    "image_contents_read": False,

    "new_inference_performed": False,

    "new_training_performed": False,

    "classifier_mix_modified": False,

    "anatomy_mix_modified": False
}

(OUT / "provenance_audit_summary.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

