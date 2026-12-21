import ast
import re
import json
import hashlib
import zipfile
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"

FUSION = RESULTS / "fusion_v6"
FINAL = FUSION / "final_component"

OUT = FUSION / "final_test_evaluation/TEST50"

DATA = EXP / "data/anatomy_segmentation_test_v1"

ZIP = Path.home() / "Downloads/v5_test.v1i.yolov8.zip"

MANIFEST = (
    RESULTS / "anatomy_test50_roboflow_import_v1"
    / "test50_import_manifest.csv"
)

OUT.mkdir(parents=True, exist_ok=True)

print("=" * 75)
print("TEST50 - FINAL EVALUATION INPUTS")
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


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def extract_id(filename):
    match = re.search(
        r"[a-fA-F0-9]{64}",
        Path(filename).name
    )

    return match.group(0).lower() if match else None


# ==================================================
# 1. Verify frozen Fusion V6.
# ==================================================

lock_path = FINAL / "fusion_v6_FROZEN.json"

lock = read_json(lock_path)

assert lock["status"] == "FULL_FUSION_V6_FROZEN"

expected_lock_hash = (
    FINAL / "fusion_v6_FROZEN.sha256"
).read_text(encoding="utf-8-sig").split()[0]

assert sha(lock_path) == expected_lock_hash

print("Fusion V6 FROZEN: PASS")


# ==================================================
# 2. Verify protected TEST50 identities.
# ==================================================

protected_path = Path(
    lock["protected_test_registry"]["path"]
)

assert sha(protected_path) == (
    lock["protected_test_registry"]["sha256"]
)

protected = pd.read_csv(
    protected_path,
    dtype=str
)

protected_ids = set(
    protected.loc[
        protected.test_set.eq("TEST50"),
        "sha256"
    ]
)

manifest = pd.read_csv(
    MANIFEST,
    keep_default_na=False
)

assert len(manifest) == 50
assert manifest.sha256.is_unique

assert set(manifest.sha256) == protected_ids

print("Protected TEST50 identities: PASS")


# ==================================================
# 3. Load project images and labels.
# ==================================================

image_extensions = {
    ".png", ".jpg", ".jpeg", ".bmp", ".webp"
}

images = [
    p for p in (DATA / "images/test").rglob("*")
    if p.is_file()
    and p.suffix.lower() in image_extensions
]

labels = list(
    (DATA / "labels/test").rglob("*.txt")
)

assert len(images) == 50
assert len(labels) == 50

image_lookup = {
    extract_id(p.name): p for p in images
}

label_lookup = {
    extract_id(p.name): p for p in labels
}

assert set(image_lookup) == protected_ids
assert set(label_lookup) == protected_ids

print("Project images and labels: PASS")


# ==================================================
# 4. Compare with original Roboflow export.
# ==================================================

records = []
geometry_review = []

polygon_counts = Counter()
zone_presence = Counter()

with zipfile.ZipFile(ZIP) as archive:

    names = archive.namelist()

    zip_images = {
        extract_id(name): name
        for name in names
        if Path(name).suffix.lower() in image_extensions
    }

    zip_labels = {
        extract_id(name): name
        for name in names
        if name.endswith(".txt")
        and "/labels/" in "/" + name
    }

    assert set(zip_images) == protected_ids
    assert set(zip_labels) == protected_ids

    yaml_names = [
        name for name in names
        if Path(name).name == "data.yaml"
    ]

    assert len(yaml_names) == 1

    yaml_text = archive.read(
        yaml_names[0]
    ).decode("utf-8-sig")

    assert "names: ['Distal', 'Proximal', 'Shaft']" in yaml_text

    for row in manifest.itertuples(index=False):

        digest = row.sha256

        original_path = Path(row.original_image_path)
        image_path = image_lookup[digest]
        label_path = label_lookup[digest]

        assert sha(original_path) == digest

        # Verify that project annotations match
        # the original Roboflow export.

        project_label = label_path.read_text(
            encoding="utf-8-sig"
        )

        export_label = archive.read(
            zip_labels[digest]
        ).decode("utf-8-sig")

        def normalized_label(text):

            return sorted(
                tuple(float(v) for v in line.split())
                for line in text.splitlines()
                if line.strip()
            )

        label_match = (
            normalized_label(project_label)
            == normalized_label(export_label)
        )

        assert label_match, digest

        # Verify the exported image.

        project_hash = sha(image_path)

        export_hash = hashlib.sha256(
            archive.read(zip_images[digest])
        ).hexdigest()

        export_image_match = (
            project_hash == export_hash
        )

        original = cv2.imread(
            str(original_path),
            cv2.IMREAD_GRAYSCALE
        )

        exported = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )

        assert original is not None
        assert exported is not None

        oh, ow = original.shape
        eh, ew = exported.shape

        original_ratio = ow / oh
        exported_ratio = ew / eh

        aspect_difference = abs(
            original_ratio - exported_ratio
        ) / original_ratio

        # Diagnostic comparison only.
        # Do not alter source images.

        resized = cv2.resize(
            original,
            (ew, eh),
            interpolation=cv2.INTER_AREA
        )

        difference = (
            resized.astype(np.float32)
            - exported.astype(np.float32)
        )

        mae = float(
            np.abs(difference).mean()
        )

        a = resized.astype(np.float64).ravel()
        b = exported.astype(np.float64).ravel()

        correlation = float(
            np.corrcoef(a, b)[0, 1]
        )

        # Flag suspicious transformations.
        # These are engineering review criteria.

        geometry_flag = (
            not np.isfinite(correlation)
            or correlation < 0.95
            or aspect_difference > 0.02
        )

        if geometry_flag:

            geometry_review.append({
                "sha256": digest,
                "review_id": row.review_id,
                "correlation": correlation,
                "aspect_ratio_difference": aspect_difference
            })

        present = set()

        for line in project_label.splitlines():

            if not line.strip():
                continue

            values = list(map(float, line.split()))

            cls = int(values[0])

            assert values[0] == cls
            assert cls in [0, 1, 2]

            assert len(values) >= 7
            assert (len(values)-1) % 2 == 0

            coords = np.asarray(values[1:])

            assert np.isfinite(coords).all()
            assert ((coords >= 0) & (coords <= 1)).all()

            polygon_counts[cls] += 1
            present.add(cls)

        assert present

        zone_presence.update(present)

        records.append({
            "review_id": row.review_id,
            "original_sha256": digest,
            "region": row.region,
            "patient_group": row.patient_group,
            "original_image_path": str(original_path),
            "image_path": str(image_path.resolve()),
            "image_sha256": project_hash,
            "label_path": str(label_path.resolve()),
            "label_sha256": sha(label_path),
            "original_width": ow,
            "original_height": oh,
            "width": ew,
            "height": eh,
            "export_image_exact_match": export_image_match,
            "export_annotation_match": label_match,
            "aspect_ratio_difference": aspect_difference,
            "pixel_mae": mae,
            "pixel_correlation": correlation,
            "geometry_review_required": geometry_flag,
            "distal_present": int(0 in present),
            "proximal_present": int(1 in present),
            "shaft_present": int(2 in present)
        })


frame = pd.DataFrame(records)

assert len(frame) == 50

print("\nANNOTATION INTEGRITY")

print(
    "Roboflow label matches:",
    int(frame.export_annotation_match.sum())
)

print(
    "Roboflow image byte matches:",
    int(frame.export_image_exact_match.sum())
)

print("Polygon counts:", dict(polygon_counts))

print(
    "Images containing each zone:",
    dict(zone_presence)
)

print("\nIMAGE GEOMETRY")

print(
    "Minimum pixel correlation:",
    frame.pixel_correlation.min()
)

print(
    "Mean pixel correlation:",
    frame.pixel_correlation.mean()
)

print(
    "Maximum aspect ratio difference:",
    frame.aspect_ratio_difference.max()
)

print(
    "Geometry review cases:",
    len(geometry_review)
)


# ==================================================
# 5. Historical model inventory.
# ==================================================

inventory_dir = (
    RESULTS / "anatomy_mix_v1/inventory"
)

print("\nANATOMY MODEL INVENTORY")

inventory_path = inventory_dir / "model_inventory.csv"

assert inventory_path.is_file(), inventory_path

inventory = pd.read_csv(
    inventory_path,
    keep_default_na=False
)

print("Inventory columns:", list(inventory.columns))
print("Inventory rows:", len(inventory))

display_columns = [
    col for col in inventory.columns
    if any(
        key in col.lower()
        for key in [
            "model_id",
            "weight",
            "checkpoint",
            "sha256",
            "architecture"
        ]
    )
]

if display_columns:

    print(
        inventory[display_columns]
        .to_string(index=False)
    )


# ==================================================
# 6. Original metric definitions.
# ==================================================

source_path = EXP / "run_anatomy_mix_inference.py"

tree = ast.parse(
    source_path.read_text(encoding="utf-8-sig")
)

required_functions = {
    "read_ground_truth",
    "mask_metrics",
    "summarize",
    "predict"
}

functions = {}

for node in tree.body:

    if isinstance(node, ast.FunctionDef):

        if node.name in required_functions:

            functions[node.name] = ast.unparse(node)

assert set(functions) == required_functions

print("\nORIGINAL GROUND TRUTH READER")
print(functions["read_ground_truth"])

print("\nORIGINAL MASK METRICS")
print(functions["mask_metrics"])

print("\nORIGINAL SUMMARY METRICS")
print(functions["summarize"])

print("\nORIGINAL INDIVIDUAL INFERENCE")
print(functions["predict"])


# ==================================================
# 7. Save evaluation input registry.
# ==================================================

output_manifest = OUT / "test50_evaluation_manifest.csv"

frame.to_csv(
    output_manifest,
    index=False,
    encoding="utf-8-sig"
)

geometry_path = OUT / "test50_geometry_review.csv"

pd.DataFrame(
    geometry_review,
    columns=[
        "sha256",
        "review_id",
        "correlation",
        "aspect_ratio_difference"
    ]
).to_csv(
    geometry_path,
    index=False,
    encoding="utf-8-sig"
)

report = {
    "status": (
        "TEST50_EVALUATION_INPUTS_READY"
        if not geometry_review
        else "TEST50_GEOMETRY_REVIEW_REQUIRED"
    ),
    "images": 50,
    "protected_identity_matches": 50,
    "annotation_export_matches":
        int(frame.export_annotation_match.sum()),
    "image_export_byte_matches":
        int(frame.export_image_exact_match.sum()),
    "polygons": dict(polygon_counts),
    "zone_presence": dict(zone_presence),
    "geometry_review_cases": len(geometry_review),
    "model_inventory_rows": len(inventory),
    "evaluation_manifest": entry(output_manifest),
    "geometry_review": entry(geometry_path),
    "roboflow_export": entry(ZIP),
    "model_inventory": entry(inventory_path),
    "original_metric_source": entry(source_path),
    "fusion_frozen_lock": entry(lock_path),
    "test_inference_performed": False,
    "model_weights_modified": False,
    "parameter_optimization": False
}

(OUT / "test50_evaluation_inputs_report.json").write_text(
    json.dumps(report, indent=2, allow_nan=False),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({
    key: value
    for key, value in report.items()
    if not isinstance(value, dict)
}, indent=2))

print("\nRESULTS:", OUT)

