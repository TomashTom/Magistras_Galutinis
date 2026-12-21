import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image, ImageOps

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/detector_mix_v1"
REVIEW = ROOT / "bbox_manual_review"
MEM = ROOT / "dataset_membership"
OUT = ROOT / "annotation_registry"

OUT.mkdir(parents=True, exist_ok=True)

queue = pd.read_csv(
    REVIEW / "bbox_review_queue.csv"
).fillna("")

variants = pd.read_csv(
    REVIEW / "bbox_review_variants.csv"
).fillna("")

membership = pd.read_csv(
    MEM / "all_detector_dataset_membership.csv"
).fillna("")

decisions = json.loads(
    (REVIEW / "bbox_review_decisions.json")
    .read_text(encoding="utf-8-sig")
)

assert len(queue) == 35
assert len(decisions) == 35
assert len(membership) == 18113

def sha256_file(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

def xywh_to_xyxy(box):
    x, y, w, h = map(float, box)
    return np.array([
        x - w / 2,
        y - h / 2,
        x + w / 2,
        y + h / 2
    ])

def read_boxes(path):

    boxes = []

    for line in Path(path).read_text(
        encoding="utf-8-sig"
    ).splitlines():

        if not line.strip():
            continue

        values = list(map(float, line.split()))

        assert len(values) == 5
        assert values[0] == 0
        assert np.isfinite(values).all()

        box = xywh_to_xyxy(values[1:])

        assert box.min() >= -1e-8
        assert box.max() <= 1 + 1e-8
        assert box[2] > box[0]
        assert box[3] > box[1]

        boxes.append(box.tolist())

    return np.asarray(boxes).reshape(-1, 4)

print("=" * 75)
print("DETECTOR MIX - FINAL ANNOTATION REGISTRY")
print("=" * 75)

records = []

for row in queue.itertuples(index=False):

    item = decisions[row.sha256]

    assert item["decision"] == "SELECT_VARIANT"

    number = int(item["selected_variant"])

    selected = variants[
        (variants.sha256 == row.sha256)
        & (variants.variant == number)
    ]

    assert len(selected) == 1

    selected = selected.iloc[0]

    label = Path(
        item["reviewed_label_path"]
    ).resolve()

    assert label.is_relative_to(
        (REVIEW / "reviewed_labels").resolve()
    )

    assert label.is_file()

    actual = read_boxes(label)

    expected = np.asarray([
        xywh_to_xyxy(x)
        for x in json.loads(
            selected.boxes_json
        )
    ])

    expected = np.clip(
        expected, 0.0, 1.0
    )

    assert len(actual) == 1

    assert np.allclose(
        actual, expected,
        atol=1e-8,
        rtol=0
    )

    assert np.allclose(
        actual,
        np.asarray(item["boxes_xyxy"]),
        atol=1e-8,
        rtol=0
    )

    records.append({
        "review_id": row.review_id,
        "sha256": row.sha256,
        "selected_variant": number,
        "selected_datasets": selected.datasets,
        "selected_splits": selected.splits,
        "appears_in_valid": row.appears_in_valid,
        "original_pairwise_iou":
            row.minimum_pairwise_iou,
        "reviewed_label_path": str(label),
        "reviewed_label_sha256": sha256_file(label),
        "boxes_xyxy_json": json.dumps(
            actual.tolist()
        ),
        "bbox_count": len(actual),
        "coordinate_frame": item["coordinate_frame"],
        "exif_orientation": item["exif_orientation"],
        "reviewed_at": item["reviewed_at"],
        "clinical_expert_verified": False,
        "status": "HUMAN_SELECTED_VERIFIED"
    })

reviewed = pd.DataFrame(records)

reviewed.to_csv(
    OUT / "reviewed_annotation_registry.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nREVIEW VALIDATION")
print("Reviewed images:", len(reviewed))
print("Verified labels:", len(reviewed))
print("Invalid labels: 0")

print("\nSELECTED VARIANTS")

print(
    reviewed.groupby("selected_variant")
    .size().rename("images").to_string()
)

print("\nSELECTED ANNOTATION SOURCES")

print(
    reviewed.groupby("selected_datasets")
    .size().rename("images").to_string()
)

print("\nSELECTED SOURCES - VALID CASES")

print(
    reviewed[
        reviewed.appears_in_valid == True
    ].groupby("selected_datasets")
    .size().rename("images").to_string()
)

print("\nEXIF ORIENTATION")

print(
    reviewed.groupby("exif_orientation")
    .size().rename("images").to_string()
)

# ==================================================
# Attach reviewed annotations without overwriting
# historical dataset labels.
# ==================================================

review_map = reviewed.set_index("sha256")

output = membership.copy()

output["evaluation_label_path"] = (
    output.label_path
)

output["evaluation_label_sha256"] = (
    output.label_sha256
)

output["evaluation_annotation_origin"] = (
    "ORIGINAL_DATASET_LABEL"
)

output["evaluation_boxes_json"] = (
    output.boxes_json
)

output["evaluation_bbox_count"] = (
    output.bbox_count
)

output["human_reviewed"] = False

output["reviewed_coordinate_frame"] = ""
output["reviewed_exif_orientation"] = ""

for digest, item in review_map.iterrows():

    mask = output.sha256 == digest

    boxes_xyxy = json.loads(
        item.boxes_xyxy_json
    )

    boxes_xywh = []

    for x1, y1, x2, y2 in boxes_xyxy:

        boxes_xywh.append([
            (x1 + x2) / 2,
            (y1 + y2) / 2,
            x2 - x1,
            y2 - y1
        ])

    output.loc[
        mask, "evaluation_label_path"
    ] = item.reviewed_label_path

    output.loc[
        mask, "evaluation_label_sha256"
    ] = item.reviewed_label_sha256

    output.loc[
        mask, "evaluation_annotation_origin"
    ] = "HUMAN_SELECTED_ANNOTATION"

    output.loc[
        mask, "evaluation_boxes_json"
    ] = json.dumps(boxes_xywh)

    output.loc[
        mask, "evaluation_bbox_count"
    ] = item.bbox_count

    output.loc[
        mask, "human_reviewed"
    ] = True

    output.loc[
        mask, "reviewed_coordinate_frame"
    ] = item.coordinate_frame

    output.loc[
        mask, "reviewed_exif_orientation"
    ] = str(item.exif_orientation)

output.to_csv(
    OUT / "detector_membership_with_reviewed_annotations.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nREVIEWED ANNOTATION COVERAGE")

print(
    output[
        output.human_reviewed
    ].groupby([
        "dataset_name", "split"
    ]).size().rename("memberships")
    .reset_index().to_string(index=False)
)

# ==================================================
# Verify Independent V3 manifest discrepancy.
# ==================================================

OLD_SHA = (
    "f87c58c3a508048da4dc3b75fa56fa91731752d26c426bd312347b1f60cfdcf2"
)

NEW_SHA = (
    "e057aed72cdec6da159361728a2529c9f4ea577b489410a7c34108e675845e32"
)

original = (
    MAIN / "data/raw/PediaSHF-DX"
    / "01.train/train_2015.jpg"
)

actual = (
    EXP / "data/detection_dataset_v1"
    / "images/train"
    / f"{OLD_SHA}.jpg"
)

assert original.is_file()
assert actual.is_file()

original_hash = sha256_file(original)
actual_hash = sha256_file(actual)

assert actual_hash == NEW_SHA

with Image.open(original) as im:
    a = ImageOps.exif_transpose(im).convert("RGB")
    a = np.asarray(a)

with Image.open(actual) as im:
    b = ImageOps.exif_transpose(im).convert("RGB")
    b = np.asarray(b)

same_shape = a.shape == b.shape

pixel_equal = (
    bool(np.array_equal(a, b))
    if same_shape else False
)

mae = None
rmse = None
changed_pixels = None

if same_shape:

    diff = a.astype(np.float32) - b.astype(np.float32)

    mae = float(np.abs(diff).mean())

    rmse = float(
        np.sqrt(np.mean(diff ** 2))
    )

    changed_pixels = float(
        np.any(a != b, axis=2).mean() * 100
    )

if pixel_equal:

    status = "IDENTICAL_PIXELS_DIFFERENT_FILE"

elif same_shape:

    status = "PIXELS_DIFFER_REVIEW_REQUIRED"

else:

    status = "IMAGE_DIMENSIONS_DIFFER_REVIEW_REQUIRED"

discrepancy = {
    "manifest_sha256": OLD_SHA,
    "original_source_sha256": original_hash,
    "actual_dataset_sha256": actual_hash,
    "original_matches_manifest":
        original_hash == OLD_SHA,

    "original_path": str(original),
    "actual_path": str(actual),

    "original_shape": list(a.shape),
    "actual_shape": list(b.shape),

    "same_dimensions": same_shape,
    "identical_pixels": pixel_equal,

    "pixel_mae": mae,
    "pixel_rmse": rmse,
    "changed_pixels_percent": changed_pixels,

    "status": status,

    "original_files_modified": False,
    "manifest_modified": False
}

(OUT / "v3_manifest_discrepancy.json").write_text(
    json.dumps(discrepancy, indent=2),
    encoding="utf-8"
)

print("\nV3 MANIFEST DISCREPANCY")
print(json.dumps(discrepancy, indent=2))

report = {
    "status": "ANNOTATION_REGISTRY_PREPARED",

    "reviewed_images": len(reviewed),

    "verified_reviewed_labels": len(reviewed),

    "reviewed_valid_images": int(
        reviewed.appears_in_valid.sum()
    ),

    "total_dataset_memberships": len(output),

    "memberships_with_reviewed_annotation": int(
        output.human_reviewed.sum()
    ),

    "reviewed_nonstandard_exif": int(
        (reviewed.exif_orientation != 1).sum()
    ),

    "reviewed_annotations_clinically_verified": False,

    "v3_manifest_discrepancy_status": status,

    "historical_labels_preserved_by_this_script": True,

    "evaluation_labels_separated": True,

    "patient_independence_verified": False,

    "visual_duplicate_audit_completed": False,

    "protected_test_images_opened": False,

    "model_predictions_used": False,

    "new_training_performed": False,

    "new_inference_performed": False
}

(OUT / "annotation_registry_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

