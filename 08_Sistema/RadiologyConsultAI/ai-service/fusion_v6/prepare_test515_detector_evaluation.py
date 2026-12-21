import ast
import json
import hashlib
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"

FUSION = RESULTS / "fusion_v6"
FINAL = FUSION / "final_component"

TEST = FUSION / "final_test_evaluation/TEST515"

DET = RESULTS / "detector_mix_v1"

OUT = TEST / "detector_preparation"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 75)
print("TEST515 - FINAL DETECTOR PREPARATION")
print("=" * 75)


def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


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


# ==================================================
# 1. Verify complete Fusion V6 freeze.
# ==================================================

lock_path = FINAL / "fusion_v6_FROZEN.json"
lock = read_json(lock_path)

assert lock["status"] == "FULL_FUSION_V6_FROZEN"

assert sha(lock_path) == (
    FINAL / "fusion_v6_FROZEN.sha256"
).read_text(encoding="utf-8-sig").split()[0]

verify(lock["configuration"])
verify(lock["source_code"])

for component in lock["frozen_components"].values():

    for item in component.values():
        verify(item)

for item in lock["algorithm_dependencies"].values():
    verify(item)

for item in lock["model_artifacts"].values():
    verify(item)

print("FULL FUSION V6 FROZEN: PASS")


# ==================================================
# 2. Verify completed classification archive.
# ==================================================

classifier_archive = (
    RESULTS / "thesis_results_archive"
    / "final_test_results/TEST515/classification"
)

archive_report = read_json(
    classifier_archive / "archive_summary.json"
)

assert archive_report["status"] == (
    "TEST515_CLASSIFIER_ARCHIVE_COMPLETE"
)

assert archive_report["classification_methods"] == 44

assert archive_report["word_document_created"]

print("Classification scientific archive: PASS")


# ==================================================
# 3. Load protected TEST515 manifest.
# ==================================================

prep = read_json(
    TEST / "test515_preparation_report.json"
)

manifest_path = verify(
    prep["test515_manifest"]
)

manifest = pd.read_csv(
    manifest_path,
    keep_default_na=False
)

assert len(manifest) == 515
assert manifest.sha256.is_unique

expected = set(manifest.sha256)

reference = manifest.set_index("sha256")

duplicate_sha = prep["known_duplicate_sha256"]

print("TEST515 protected manifest: PASS")


# ==================================================
# 4. Original YOLO bounding-box parser.
# ==================================================

def read_boxes(path):

    boxes = []

    for line in Path(path).read_text(
        encoding="utf-8-sig"
    ).splitlines():

        if not line.strip():
            continue

        values = list(map(float, line.split()))

        assert len(values) == 5, path
        assert np.isfinite(values).all(), path

        cls, cx, cy, width, height = values

        assert cls == 0, path

        assert 0 <= cx <= 1, path
        assert 0 <= cy <= 1, path

        assert 0 < width <= 1, path
        assert 0 < height <= 1, path

        x1 = cx - width/2
        y1 = cy - height/2

        x2 = cx + width/2
        y2 = cy + height/2

        assert x1 >= -1e-5, path
        assert y1 >= -1e-5, path
        assert x2 <= 1+1e-5, path
        assert y2 <= 1+1e-5, path

        boxes.append([
            cx, cy, width, height
        ])

    return sorted(boxes)


# ==================================================
# 5. Verify V4 and V5 detection datasets.
# ==================================================

datasets = {}

for version, folder_name in [

    ("V4", "detection_v4_mixed_v1"),

    ("V5", "detection_v5_mixed_v1")

]:

    print("\nDATASET:", version)

    root = EXP / "data/derived" / folder_name

    image_dir = root / "images/test"
    label_dir = root / "labels/test"

    images = [

        p for p in image_dir.iterdir()

        if p.is_file()

        and p.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".bmp"
        }
    ]

    labels = list(label_dir.glob("*.txt"))

    assert len(images) == 515
    assert len(labels) == 515

    assert len({p.stem for p in images}) == 515

    assert {p.stem for p in images} == expected
    assert {p.stem for p in labels} == expected

    records = []

    for image_path in sorted(images):

        identity = image_path.stem

        label_path = label_dir / (
            identity + ".txt"
        )

        assert label_path.is_file()

        source = reference.loc[identity]

        boxes = read_boxes(label_path)

        label = int(source.label)

        assert bool(boxes) == bool(label), identity

        with Image.open(image_path) as image:

            width, height = image.size

        with Image.open(source.image_path) as image:

            original_width, original_height = image.size

        assert width == original_width, identity
        assert height == original_height, identity

        image_hash = sha(image_path)

        records.append({

            "sha256": identity,

            "image_path": str(image_path),

            "image_file_sha256": image_hash,

            "original_image_sha256": identity,

            "exact_image_match": image_hash == identity,

            "label_path": str(label_path),

            "label_sha256": sha(label_path),

            "label": label,

            "source": source.source,

            "patient_group": source.patient_group,

            "width": width,

            "height": height,

            "bbox_count": len(boxes),

            "gt_boxes_xywh": json.dumps(boxes)
        })

    frame = pd.DataFrame(records)

    assert len(frame) == 515
    assert frame.sha256.is_unique

    path = OUT / f"test515_detection_{version}_manifest.csv"

    frame.to_csv(
        path, index=False, encoding="utf-8-sig"
    )

    datasets[version] = frame

    print("Images:", len(frame))
    print("Positive:", int(frame.label.sum()))
    print("Negative:", int(frame.label.eq(0).sum()))
    print("GT bounding boxes:", int(frame.bbox_count.sum()))
    print("Exact original image matches:",
          int(frame.exact_image_match.sum()))

    print("Bounding boxes per positive image:")

    print(
        frame.loc[
            frame.label.eq(1),
            "bbox_count"
        ].value_counts().sort_index().to_string()
    )


# ==================================================
# 6. Compare annotation coordinates.
# ==================================================

v4 = datasets["V4"].set_index("sha256")
v5 = datasets["V5"].set_index("sha256")

assert set(v4.index) == set(v5.index)

comparison = []

for identity in sorted(expected):

    a = v4.loc[identity]
    b = v5.loc[identity]

    boxes_a = np.asarray(
        json.loads(a.gt_boxes_xywh),
        dtype=float
    ).reshape(-1,4)

    boxes_b = np.asarray(
        json.loads(b.gt_boxes_xywh),
        dtype=float
    ).reshape(-1,4)

    same_count = len(boxes_a) == len(boxes_b)

    same_coordinates = (

        same_count

        and np.allclose(
            boxes_a,
            boxes_b,
            atol=1e-6,
            rtol=0
        )
    )

    comparison.append({

        "sha256": identity,

        "label": int(a.label),

        "source": a.source,

        "v4_bbox_count": len(boxes_a),

        "v5_bbox_count": len(boxes_b),

        "same_bbox_count": same_count,

        "same_coordinates": same_coordinates,

        "same_image_bytes":
            a.image_file_sha256 == b.image_file_sha256,

        "v4_original_image_match":
            bool(a.exact_image_match),

        "v5_original_image_match":
            bool(b.exact_image_match)
    })

comparison = pd.DataFrame(comparison)

comparison_path = OUT / "V4_V5_TEST515_annotation_comparison.csv"

comparison.to_csv(
    comparison_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nV4 / V5 ANNOTATION COMPARISON")

print("Matching image identities:", len(comparison))

print("Matching BBox counts:",
      int(comparison.same_bbox_count.sum()))

print("Matching BBox coordinates:",
      int(comparison.same_coordinates.sum()))

print("Matching image bytes:",
      int(comparison.same_image_bytes.sum()))

different = comparison[
    ~comparison.same_coordinates
]

print("Annotation differences:", len(different))

if len(different):

    print(
        different.head(10)
        .to_string(index=False)
    )


# ==================================================
# 7. Frozen detector configuration.
# ==================================================

detector = lock["frozen_components"]["DETECTOR"]

config_path = verify(
    detector["configuration"]
)

config = read_json(config_path)

print("\nFROZEN DETECTOR CONFIGURATION")

print("Configuration keys:", list(config))

for key in [

    "primary_method",
    "default_method",
    "model_ids",
    "models",
    "methods",
    "inference"

]:

    if key not in config:
        continue

    value = config[key]

    if key in ["models", "methods"] and isinstance(value,dict):

        print(key, ":", list(value))

    else:

        print(
            key,
            ":",
            json.dumps(value,ensure_ascii=False)
        )

print("\nFROZEN DETECTOR METHODS")

if isinstance(config.get("methods"), dict):

    for method, method_config in config["methods"].items():

        print("\nMETHOD:", method)

        print(
            json.dumps(method_config, indent=2)
        )


# ==================================================
# 8. Historical detector checkpoint inventory.
# ==================================================

inventory_path = (
    DET / "inventory/detector_checkpoint_inventory.csv"
)

inventory = pd.read_csv(
    inventory_path,
    keep_default_na=False
)

print("\nDETECTOR MODEL INVENTORY")

print("Rows:", len(inventory))
print("Columns:", list(inventory.columns))

columns = [

    c for c in inventory.columns

    if c.lower() in {

        "model",
        "model_id",
        "model_group",
        "group",
        "architecture",
        "family",
        "framework",
        "status",
        "image_size",
        "dataset"
    }
]

if columns:

    print(
        inventory[columns]
        .to_string(index=False)
    )


# ==================================================
# 9. Original detector runtime interfaces.
# ==================================================

runtime_path = verify(
    detector["source_code"]
)

tree = ast.parse(
    runtime_path.read_text(encoding="utf-8-sig")
)

print("\nFROZEN DETECTOR RUNTIME")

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

selected = {
    "predict_individual",
    "predict_all_methods",
    "fuse_cached",
    "load_models",
    "load_model"
}

print("\nRELEVANT DETECTOR IMPLEMENTATION")

for node in ast.walk(tree):

    if (

        isinstance(node, ast.FunctionDef)

        and node.name in selected
    ):

        print("\n" + ast.unparse(node))


# ==================================================
# 10. Identify original inference implementations.
# ==================================================

print("\nHISTORICAL DETECTOR INFERENCE SCRIPTS")

for path in sorted(EXP.glob("*.py")):

    name = path.name.lower()

    if (

        any(
            x in name
            for x in [
                "detector", "detection", "faster_rcnn"
            ]
        )

        and any(
            x in name
            for x in [
                "inference", "predict", "models"
            ]
        )
    ):

        print(path.name)


# ==================================================
# 11. Save final preparation report.
# ==================================================

all_coordinates_match = bool(
    comparison.same_coordinates.all()
)

all_original_bytes_match = bool(

    comparison.v4_original_image_match.all()

    and comparison.v5_original_image_match.all()
)

status = (

    "TEST515_DETECTOR_INPUTS_READY"

    if all_coordinates_match and all_original_bytes_match

    else "TEST515_DETECTOR_INPUT_REVIEW_REQUIRED"
)

report = {

    "status": status,

    "test515_images":515,

    "test514_images":514,

    "positive_images":255,

    "negative_images":260,

    "v4_gt_boxes":
        int(v4.bbox_count.sum()),

    "v5_gt_boxes":
        int(v5.bbox_count.sum()),

    "matching_annotation_coordinates":
        int(comparison.same_coordinates.sum()),

    "annotation_differences":
        len(different),

    "all_original_image_bytes_match":
        all_original_bytes_match,

    "detector_inventory_rows":
        len(inventory),

    "known_duplicate_sha256":
        duplicate_sha,

    "classification_archive_verified":True,

    "frozen_integrity_verified":True,

    "new_model_inference":False,

    "parameter_optimization":False,

    "test_based_model_selection":False,

    "fusion_frozen_lock":entry(lock_path),

    "detector_configuration":entry(config_path),

    "detector_inventory":entry(inventory_path),

    "detector_runtime":entry(runtime_path),

    "annotation_comparison":entry(comparison_path),

    "v4_manifest":entry(
        OUT / "test515_detection_V4_manifest.csv"
    ),

    "v5_manifest":entry(
        OUT / "test515_detection_V5_manifest.csv"
    )
}

(OUT / "test515_detector_preparation_report.json").write_text(

    json.dumps(report,indent=2,allow_nan=False),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key:value

    for key,value in report.items()

    if not isinstance(value,dict)

},indent=2))

print("\nRESULTS:",OUT)

