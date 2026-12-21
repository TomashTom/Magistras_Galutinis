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
FRCNN = ROOT / "faster_rcnn_provenance"
REG = ROOT / "registry"
OUT = ROOT / "dataset_links_final"

OUT.mkdir(parents=True, exist_ok=True)

registry = pd.read_csv(
    REG / "detector_model_registry.csv"
).fillna("")

datasets = pd.read_csv(
    PROV / "dataset_yaml_inventory.csv"
).fillna("")

preliminary = pd.read_csv(
    PROV / "preliminary_detector_dataset_links.csv"
).fillna("")

configs = pd.read_csv(
    FRCNN / "faster_rcnn_checkpoint_configs.csv"
).fillna("")

matches = pd.read_csv(
    FRCNN / "checkpoint_manifest_matches.csv"
).fillna("")

assert len(registry) == 47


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
        ):

            return False

    return True


print("=" * 80)
print("DETECTOR MIX - FINAL DATASET LINK AUDIT")
print("=" * 80)

# ==================================================
# Read original Faster R-CNN source without execution.
# ==================================================

script_map = {
    "MAIN": (
        MAIN
        / "scripts/run_faster_rcnn_fracture_full_experiment.py"
    ),
    "INDEPENDENT": (
        EXP
        / "train_faster_rcnn_independent.py"
    ),
    "A": (
        EXP
        / "scripts/train_fasterrcnn_A_v1.py"
    ),
    "B": (
        EXP
        / "scripts/train_fasterrcnn_B_v1.py"
    ),
    "V4": (
        EXP
        / "run_v4_detector_stage1_12.py"
    ),
    "V5": (
        EXP
        / "run_v5_detector_stage1_12.py"
    )
}

script_constants = []
constructor_records = []
dataset_class_records = []

for group, path in script_map.items():

    assert path.is_file()
    assert allowed(path)

    text = path.read_text(
        encoding="utf-8-sig"
    )

    tree = ast.parse(text)

    # Extract top-level assignments relevant to inference
    # and dataset provenance.

    for node in tree.body:

        if isinstance(node, ast.Assign):

            names = [
                x.id for x in node.targets
                if isinstance(x, ast.Name)
            ]

        elif isinstance(node, ast.AnnAssign):

            names = (
                [node.target.id]
                if isinstance(node.target, ast.Name)
                else []
            )

        else:

            continue

        for name in names:

            if any(
                term in name.upper()
                for term in [
                    "ROOT", "BASE", "DATA",
                    "MANIFEST", "IMAGE_SIZE",
                    "IMG_SIZE", "MIN_SIZE",
                    "MAX_SIZE", "DETECTION",
                    "NMS", "CONF", "SCORE",
                    "OUTPUT", "MODEL_DIR",
                    "WEIGHTS"
                ]
            ):

                script_constants.append({
                    "group": group,
                    "script": str(path),
                    "line": node.lineno,
                    "name": name,
                    "expression": ast.unparse(
                        node.value
                    ) if node.value is not None else ""
                })

    for node in ast.walk(tree):

        if isinstance(node, ast.Call):

            function = ast.unparse(node.func)

            if function.endswith(
                "fasterrcnn_resnet50_fpn"
            ):

                constructor_records.append({
                    "group": group,
                    "line": node.lineno,
                    "constructor": ast.unparse(node)
                })

        if isinstance(node, ast.ClassDef):

            if "dataset" not in node.name.lower():
                continue

            for child in node.body:

                if (
                    isinstance(child, ast.FunctionDef)
                    and child.name == "__getitem__"
                ):

                    dataset_class_records.append({
                        "group": group,
                        "class": node.name,
                        "line": child.lineno,
                        "getitem_source": ast.unparse(child)
                    })


constants = pd.DataFrame(script_constants)

constructors = pd.DataFrame(
    constructor_records
)

dataset_classes = pd.DataFrame(
    dataset_class_records
)

constants.to_csv(
    OUT / "faster_rcnn_source_constants.csv",
    index=False,
    encoding="utf-8-sig"
)

constructors.to_csv(
    OUT / "faster_rcnn_constructors.csv",
    index=False,
    encoding="utf-8-sig"
)

dataset_classes.to_csv(
    OUT / "faster_rcnn_preprocessing_source.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Resolve Faster R-CNN dataset links.
# ==================================================

dataset_index = datasets.set_index(
    "dataset_name"
)

mapping = {
    "DET_006": "detection_dataset_v1",
    "DET_008": "fracture_detection_A_v1",
    "DET_016": "fracture_detection_B_500pedia_v1",

    "DET_036": "detection_v4_mixed_v1",
    "DET_038": "detection_v4_mixed_v1",
    "DET_040": "detection_v4_mixed_v1",

    "DET_060": "detection_v5_mixed_v1",
    "DET_062": "detection_v5_mixed_v1",
    "DET_064": "detection_v5_mixed_v1"
}

# MAIN Faster R-CNN remains pending until its complete
# manifest path is confirmed from the original source.

links = []

prelim = preliminary.set_index("model_id")

match_ids = set(matches.model_id)

for row in registry.itertuples(index=False):

    model_id = row.model_id

    record = {
        "model_id": model_id,
        "candidate_id": row.candidate_id,
        "group": row.group,
        "architecture_family": row.architecture_family,
        "weights_sha256": row.checkpoint_sha256
    }

    if row.architecture_family != "FASTER_RCNN":

        source = prelim.loc[model_id]

        assert source.status == "DIRECT_YAML_RESOLVED"

        dataset_name = source.dataset_name

        evidence = "ORIGINAL_YOLO_DATA_REFERENCE"

    elif row.candidate_id in mapping:

        dataset_name = mapping[
            row.candidate_id
        ]

        if model_id in match_ids:

            evidence = "CHECKPOINT_MANIFEST_SHA256"

        elif row.candidate_id in {
            "DET_008", "DET_016"
        }:

            evidence = "TRAINING_SOURCE_AND_COUNTS"

        else:

            evidence = "ORIGINAL_TRAINING_MANIFEST_REFERENCE"

    else:

        record.update({
            "dataset_name": "",
            "status": "MAIN_MANIFEST_PENDING",
            "evidence": "ORIGINAL_SOURCE_REVIEW_REQUIRED"
        })

        links.append(record)
        continue

    source = dataset_index.loc[
        dataset_name
    ]

    assert source.status == "PATHS_RESOLVED"

    record.update({
        "dataset_name": dataset_name,
        "dataset_yaml": source.yaml_path,
        "dataset_yaml_sha256": source.yaml_sha256,
        "train_path": source.train_path,
        "valid_path": source.valid_path,
        "train_images": int(source.train_images),
        "valid_images": int(source.valid_images),
        "train_labels": int(source.train_labels),
        "valid_labels": int(source.valid_labels),
        "evidence": evidence,
        "status": "DATASET_LINK_ESTABLISHED"
    })

    links.append(record)


links = pd.DataFrame(links)

links.to_csv(
    OUT / "detector_dataset_links.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Dataset manifest inventory.
# Only inspect file headers, never protected rows.
# ==================================================

dataset_records = []

for name in sorted(
    set(links.dataset_name) - {""}
):

    row = dataset_index.loc[name]

    yaml_path = Path(row.yaml_path)

    folders = [
        yaml_path.parent,
        MAIN / "data/splits" / name,
        EXP / "data/splits" / name
    ]

    candidates = set()

    for folder in folders:

        if not folder.is_dir():
            continue

        if not allowed(folder):
            continue

        for path in folder.glob("*.csv"):

            if not allowed(path):
                continue

            if (
                "manifest" in path.name.lower()
                or path.stem.lower() in {
                    "train", "val", "valid"
                }
            ):

                candidates.add(path.resolve())

    for path in sorted(candidates):

        columns = pd.read_csv(
            path,
            nrows=0
        ).columns.tolist()

        dataset_records.append({
            "dataset_name": name,
            "manifest_path": str(path),
            "manifest_sha256": sha256_file(path),
            "columns": ";".join(columns)
        })


manifest_inventory = pd.DataFrame(
    dataset_records
)

manifest_inventory.to_csv(
    OUT / "detector_dataset_manifest_inventory.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Inspect modern YOLO experiment metadata.
# ==================================================

modern_records = []

for row in registry.itertuples(index=False):

    if row.group not in {"V4", "V5"}:
        continue

    if row.architecture_family == "FASTER_RCNN":
        continue

    run_dir = Path(row.weights_path).parent.parent

    dataset_name = (
        "detection_v4_mixed_v1"
        if row.group == "V4"
        else "detection_v5_mixed_v1"
    )

    manifest_path = (
        Path(dataset_index.loc[
            dataset_name, "yaml_path"
        ]).parent / "source_manifest.csv"
    )

    assert manifest_path.is_file()
    assert allowed(manifest_path)

    current_hash = sha256_file(
        manifest_path
    )

    found = []

    for folder in [
        run_dir,
        run_dir.parent
    ]:

        for path in folder.glob("*.json"):

            if not allowed(path):
                continue

            try:

                value = json.loads(
                    path.read_text(
                        encoding="utf-8-sig"
                    )
                )

                if not isinstance(value, dict):
                    continue

                config = value.get("config", {})

                if not isinstance(config, dict):
                    config = {}

                if (
                    config.get("name") != row.run_name
                    and (
                        path.parent != run_dir
                        or config.get("name")
                    )
                ):
                    continue

                expected = value.get(
                    "manifest_sha256"
                )

                if expected:

                    found.append({
                        "model_id": row.model_id,
                        "metadata_path": str(path),
                        "expected_sha256": expected,
                        "actual_sha256": current_hash,
                        "status": (
                            "MATCH"
                            if expected == current_hash
                            else "MISMATCH"
                        )
                    })

            except Exception:
                continue

    if found:

        modern_records.extend(found)

    else:

        modern_records.append({
            "model_id": row.model_id,
            "metadata_path": "",
            "expected_sha256": "",
            "actual_sha256": current_hash,
            "status": "NO_HASH_METADATA_FOUND"
        })


modern_checks = pd.DataFrame(
    modern_records
)

modern_checks.to_csv(
    OUT / "modern_yolo_manifest_checks.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Terminal output
# ==================================================

print("\nMAIN FASTER RCNN SOURCE CONSTANTS")

print(
    constants[
        constants.group == "MAIN"
    ][[
        "name", "expression"
    ]].to_string(index=False)
)

print("\nINDEPENDENT FASTER RCNN SOURCE CONSTANTS")

print(
    constants[
        constants.group == "INDEPENDENT"
    ][[
        "name", "expression"
    ]].to_string(index=False)
)

print("\nFASTER RCNN CONSTRUCTORS")

for row in constructors.itertuples(index=False):

    print(
        f"{row.group}: {row.constructor}"
    )

print("\nFASTER RCNN PREPROCESSING")

for row in dataset_classes.itertuples(index=False):

    print(f"\n{row.group} | {row._1 if False else row.group}")
    print(row.getitem_source)

print("\nDETECTOR DATASET LINK SUMMARY")

print(
    links.groupby([
        "dataset_name",
        "status"
    ]).size().rename("models")
    .reset_index()
    .to_string(index=False)
)

print("\nDATASET LINK EVIDENCE")

print(
    links.groupby("evidence")
    .size().rename("models")
    .to_string()
)

print("\nMODERN YOLO MANIFEST HASH CHECKS")

print(
    modern_checks[[
        "model_id",
        "status"
    ]].to_string(index=False)
)

print("\nDATASET MANIFEST STRUCTURES")

for row in manifest_inventory.itertuples(index=False):

    print(
        f"\n{row.dataset_name} | "
        f"{Path(row.manifest_path).name}"
    )

    print(row.columns)

report = {
    "status": "DATASET_LINK_AUDIT",
    "registered_models": len(registry),

    "established_dataset_links": int(
        (
            links.status == "DATASET_LINK_ESTABLISHED"
        ).sum()
    ),

    "pending_dataset_links": int(
        (
            links.status != "DATASET_LINK_ESTABLISHED"
        ).sum()
    ),

    "linked_datasets": len(
        set(links.dataset_name) - {""}
    ),

    "manifest_files_found": len(
        manifest_inventory
    ),

    "modern_yolo_manifest_matches": int(
        modern_checks[
            modern_checks.status == "MATCH"
        ].model_id.nunique()
    ),

    "modern_yolo_manifest_mismatches": int(
        modern_checks[
            modern_checks.status == "MISMATCH"
        ].model_id.nunique()
    ),

    "training_scripts_executed": False,
    "dataset_membership_verified": False,
    "patient_independence_verified": False,
    "image_contents_read": False,
    "new_training_performed": False,
    "new_inference_performed": False,
    "classifier_mix_modified": False,
    "anatomy_mix_modified": False
}

(OUT / "dataset_link_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

