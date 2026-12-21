import ast
import json
import hashlib
from pathlib import Path
from collections import Counter

import pandas as pd
import numpy as np

from PIL import Image

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

RESULTS = EXP / "results"
FUSION = RESULTS / "fusion_v6"
FINAL = FUSION / "final_component"

OUT = FUSION / "final_test_evaluation/TEST212"
PREP = OUT / "preparation"

PREP.mkdir(parents=True, exist_ok=True)

print("=" * 75)
print("TEST212 - FULL FUSION V6 END-TO-END PREPARATION")
print("=" * 75)


def sha(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def entry(path):

    path = Path(path).resolve()

    return {
        "path": str(path),
        "sha256": sha(path)
    }


def verify(item):

    path = Path(item["path"])

    assert path.is_file(), path

    assert sha(path) == item["sha256"], path

    return path


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def save_csv(frame, name):

    path = PREP / f"{name}.csv"

    frame.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    return entry(path)


# ==================================================
# 1. Verify complete Fusion V6 freeze.
# ==================================================

lock_path = FINAL / "fusion_v6_FROZEN.json"
lock = read_json(lock_path)

assert lock["status"] == "FULL_FUSION_V6_FROZEN"

assert sha(lock_path) == (

    FINAL / "fusion_v6_FROZEN.sha256"

).read_text(
    encoding="utf-8-sig"
).split()[0]


def verify_frozen():

    verify(lock["configuration"])
    verify(lock["source_code"])

    for component in lock["frozen_components"].values():

        for item in component.values():

            verify(item)

    for item in lock["algorithm_dependencies"].values():

        verify(item)

    for item in lock["model_artifacts"].values():

        verify(item)

    verify(lock["protected_test_registry"])


verify_frozen()

print("Full Fusion V6 FROZEN: PASS")


# ==================================================
# 2. Verify completed component archives.
# ==================================================

archive_root = (

    RESULTS / "thesis_results_archive"
    / "final_test_results"
)

archive_paths = {

    "ANATOMY":

        archive_root / "TEST50/archive_summary.json",

    "CLASSIFIER":

        archive_root / "TEST515/classification/archive_summary.json",

    "DETECTOR":

        archive_root / "TEST515/detection/archive_summary.json",

    "GRADCAM":

        archive_root / "TEST515/gradcam/archive_summary.json"
}

archive_records = []

for component, path in archive_paths.items():

    assert path.is_file(), path

    archive = read_json(path)

    assert "COMPLETE" in archive["status"]

    archive_records.append({

        "component": component,

        "status": archive["status"],

        "path": str(path),

        "sha256": sha(path)
    })

    print(component, "archive: PASS")


# ==================================================
# 3. Read original locked TEST212.
# ==================================================

original_manifest_path = (

    EXP / "data/splits/locked_test_212"
    / "locked_test_212.csv"
)

assert original_manifest_path.is_file()

original = pd.read_csv(

    original_manifest_path,

    keep_default_na=False
)

required = {

    "test_id",

    "sha256",

    "gt_fracture",

    "gt_zone",

    "source",

    "image_path"
}

assert required.issubset(original.columns)

assert len(original) == 212

assert original.sha256.is_unique

assert original.test_id.is_unique

print("\nORIGINAL TEST212")

print("Columns:", list(original.columns))

print(
    original.head(3).to_string(index=False)
)

print("\nOriginal label distribution:")

print(
    original.gt_fracture.value_counts().to_string()
)

print("\nOriginal zone distribution:")

print(
    original.gt_zone.value_counts().to_string()
)

print("\nOriginal source distribution:")

print(
    original.source.value_counts().to_string()
)


def normalize_binary(value):

    text = str(value).strip().lower()

    if text in {

        "1", "1.0", "true", "fracture",
        "positive", "yes"

    }:

        return 1

    if text in {

        "0", "0.0", "false", "no_fracture",
        "no fracture", "negative", "normal", "no"

    }:

        return 0

    raise ValueError(f"Unknown binary label: {value!r}")


original["label"] = original.gt_fracture.map(
    normalize_binary
)

assert original.label.sum() == 106

assert original.label.eq(0).sum() == 106


# ==================================================
# 4. Verify original images and protected identities.
# ==================================================

protected = pd.read_csv(

    verify(lock["protected_test_registry"]),

    dtype=str,

    keep_default_na=False
)

protected_ids = set(

    protected.loc[

        protected.test_set.eq("TEST212"),

        "sha256"
    ]
)

assert len(protected_ids) == 212

assert set(original.sha256) == protected_ids


def resolve_image(value):

    path = Path(value)

    candidates = [

        path,

        MAIN / path,

        EXP / path
    ]

    for candidate in candidates:

        if candidate.is_file():

            return candidate.resolve()

    raise FileNotFoundError(value)


records = []

for row in original.itertuples(index=False):

    path = resolve_image(row.image_path)

    assert sha(path) == row.sha256, path

    with Image.open(path) as image:

        width, height = image.size

        mode = image.mode

        image.verify()

    record = row._asdict()

    record.update({

        "resolved_image_path": str(path),

        "verified_image_sha256": sha(path),

        "width": width,

        "height": height,

        "image_mode": mode,

        "image_integrity_verified": True
    })

    records.append(record)

manifest = pd.DataFrame(records)

print("\nOriginal TEST212 images verified:", len(manifest))

print("Protected TEST212 identity match: PASS")


# ==================================================
# 5. Confirm overlap with other protected TEST sets.
# ==================================================

overlap_records = []

for name in sorted(protected.test_set.unique()):

    ids = set(

        protected.loc[

            protected.test_set.eq(name),

            "sha256"
        ]
    )

    overlap_records.append({

        "test_set": name,

        "registered_images": len(ids),

        "overlap_with_TEST212":

            len(ids & protected_ids)
    })

overlap = pd.DataFrame(overlap_records)

print("\nPROTECTED TEST OVERLAP")

print(overlap.to_string(index=False))


# ==================================================
# 6. Locate existing TEST212 evidence.
#
# Read-only search of existing project results.
# No new dataset creation or model selection.
# ==================================================

evidence_records = []

search_roots = [

    MAIN / "results",

    EXP / "results",

    MAIN / "data/splits",

    EXP / "data/splits"
]

seen = set()

allowed_suffixes = {

    ".csv", ".json", ".yaml", ".yml", ".txt"
}

for search_root in search_roots:

    if not search_root.exists():

        continue

    for path in search_root.rglob("*"):

        if not path.is_file():

            continue

        resolved = path.resolve()

        if resolved in seen:

            continue

        seen.add(resolved)

        if path.is_relative_to(OUT):

            continue

        if "thesis_results_archive" in path.parts:

            continue

        if path.suffix.lower() not in allowed_suffixes:

            continue

        relative = str(
            path.relative_to(search_root)
        ).lower()

        normalized = (

            relative.replace("_", "")

            .replace("-", "")

            .replace(" ", "")
        )

        if not any(

            key in normalized

            for key in [

                "test212",

                "locked212",

                "lockedtest212",

                "fusionv2"
            ]
        ):

            continue

        record = {

            "path": str(resolved),

            "file": path.name,

            "size_bytes": path.stat().st_size,

            "sha256": sha(path),

            "rows": None,

            "columns": "",

            "TEST212_sha_overlap": None
        }

        if path.suffix.lower() == ".csv":

            try:

                frame = pd.read_csv(

                    path,

                    keep_default_na=False
                )

                record["rows"] = len(frame)

                record["columns"] = json.dumps(
                    list(frame.columns)
                )

                for column in [

                    "sha256",

                    "image_sha256",

                    "original_sha256"
                ]:

                    if column in frame.columns:

                        record["TEST212_sha_overlap"] = len(

                            set(frame[column].astype(str))

                            & protected_ids
                        )

                        break

            except Exception as exc:

                record["read_error"] = repr(exc)

        evidence_records.append(record)

evidence = pd.DataFrame(evidence_records)

print("\nEXISTING TEST212 EVIDENCE")

if not evidence.empty:

    for row in evidence.itertuples(index=False):

        print(

            row.path,

            "| rows:", row.rows,

            "| overlap:", row.TEST212_sha_overlap
        )

        if row.columns:

            print("  columns:", row.columns)


# ==================================================
# 7. Check detection dataset manifests for exact
# TEST212 image identities and annotation candidates.
# ==================================================

annotation_records = []

for data_root in [

    MAIN / "data/derived",

    EXP / "data/derived"
]:

    if not data_root.exists():

        continue

    for dataset in sorted(data_root.iterdir()):

        if not dataset.is_dir():

            continue

        if not any(

            word in dataset.name.lower()

            for word in [

                "detection",

                "fracture_yolo",

                "fracture_detection"
            ]
        ):

            continue

        for split in [

            "train",

            "val",

            "valid",

            "test"
        ]:

            images = dataset / "images" / split

            labels = dataset / "labels" / split

            if not images.is_dir():

                continue

            if not labels.is_dir():

                continue

            for label_path in labels.glob("*.txt"):

                digest = label_path.stem.lower()

                # Many derived datasets use SHA256
                # as the image and label filename.

                if digest not in protected_ids:

                    continue

                image_paths = [

                    p for p in images.glob(

                        label_path.stem + ".*"
                    )

                    if p.is_file()
                ]

                for image_path in image_paths:

                    actual_hash = sha(image_path)

                    if actual_hash != digest:

                        continue

                    annotation_records.append({

                        "sha256": digest,

                        "dataset": str(dataset),

                        "split": split,

                        "image_path": str(image_path),

                        "label_path": str(label_path),

                        "label_sha256": sha(label_path),

                        "annotation_text":

                            label_path.read_text(

                                encoding="utf-8-sig"

                            ).strip(),

                        "annotation_approved_for_TEST212":

                            False
                    })

annotations = pd.DataFrame(

    annotation_records,

    columns=[

        "sha256",

        "dataset",

        "split",

        "image_path",

        "label_path",

        "label_sha256",

        "annotation_text",

        "annotation_approved_for_TEST212"
    ]
)

print("\nEXACT HASH ANNOTATION CANDIDATES")

print("Candidate records:", len(annotations))

print("Unique TEST212 images:", annotations.sha256.nunique())

if not annotations.empty:

    print(

        annotations.groupby(

            ["dataset", "split"]

        ).sha256.nunique().to_string()
    )


# ==================================================
# 8. Inspect exact frozen end-to-end runtime.
# ==================================================

config_path = verify(lock["configuration"])

runtime_path = verify(lock["source_code"])

config = read_json(config_path)

print("\nFULL FUSION V6 CONFIGURATION")

print(

    json.dumps(

        config,

        indent=2,

        ensure_ascii=False
    )
)

runtime_text = runtime_path.read_text(

    encoding="utf-8-sig"
)

tree = ast.parse(runtime_text)

print("\nFULL FUSION V6 RUNTIME CONTRACT")

for node in tree.body:

    if isinstance(node, ast.FunctionDef):

        print(

            node.name,

            "(" + ast.unparse(node.args) + ")"
        )

    elif isinstance(node, ast.ClassDef):

        print("\nCLASS:", node.name)

        for method in node.body:

            if isinstance(method, ast.FunctionDef):

                print(

                    " ",

                    method.name,

                    "(" + ast.unparse(method.args) + ")"
                )

                if method.name in [

                    "__init__",

                    "predict",

                    "fuse_cached",

                    "close"
                ]:

                    print(ast.unparse(method))


# ==================================================
# 9. Save prepared TEST212 inputs.
# ==================================================

outputs = {

    "evaluation_manifest":

        save_csv(

            manifest,

            "test212_evaluation_manifest"
        ),

    "protected_test_overlap":

        save_csv(

            overlap,

            "test212_protected_overlap"
        ),

    "completed_component_archives":

        save_csv(

            pd.DataFrame(archive_records),

            "completed_component_archives"
        ),

    "historical_evidence_registry":

        save_csv(

            evidence,

            "test212_historical_evidence_registry"
        ),

    "annotation_candidate_registry":

        save_csv(

            annotations,

            "test212_annotation_candidate_registry"
        )
}

verify_frozen()

print("\nPOST-PREPARATION FROZEN INTEGRITY: PASS")

report = {

    "status":

        "TEST212_FULL_FUSION_V6_INPUTS_PREPARED",

    "test212_images": len(manifest),

    "positive_images":

        int(manifest.label.sum()),

    "negative_images":

        int(manifest.label.eq(0).sum()),

    "verified_original_images": 212,

    "protected_identity_match": True,

    "completed_component_archives":

        len(archive_records),

    "historical_evidence_files":

        len(evidence),

    "annotation_candidate_records":

        len(annotations),

    "annotation_candidate_images":

        int(annotations.sha256.nunique()),

    "bbox_annotation_provenance_finalized":

        False,

    "historical_exposure_audit_finalized":

        False,

    "planned_inference_mode":

        "LIVE_FULL_FUSION_V6_PREDICT",

    "cached_component_predictions_as_inference":

        False,

    "new_model_inference": False,

    "new_model_training": False,

    "parameter_optimization": False,

    "test_based_model_selection": False,

    "frozen_integrity_verified": True,

    "original_test212_manifest":

        entry(original_manifest_path),

    "fusion_frozen_lock":

        entry(lock_path),

    "fusion_configuration":

        entry(config_path),

    "fusion_runtime":

        entry(runtime_path),

    "outputs": outputs
}

(PREP / "test212_preparation_report.json").write_text(

    json.dumps(

        report,

        indent=2,

        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(

    json.dumps({

        key: value

        for key, value in report.items()

        if not isinstance(value, dict)

    }, indent=2)
)

print("\nRESULTS:", PREP)

