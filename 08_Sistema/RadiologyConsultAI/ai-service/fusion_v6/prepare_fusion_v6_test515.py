from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from PIL import Image

P = Path(__file__).resolve().parent
R = P / "results"
F = R / "fusion_v6"
T = F / "final_test_evaluation/TEST515"

OUT = T / "end_to_end_preparation"

TEST_MANIFEST = T / "test515_evaluation_manifest.csv"

DETECTION_MANIFEST = (
    T / "detector_preparation"
    / "test515_detection_V5_manifest.csv"
)

ZONE_MANIFEST = (
    P / "data/registry_v3"
    / "fracture_detection_candidates_with_zones_v3.csv"
)

def sha(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

def xywh_to_xyxy(box):

    cx, cy, w, h = map(float, box)

    assert np.isfinite([cx, cy, w, h]).all()
    assert w > 0 and h > 0

    result = [
        cx - w / 2,
        cy - h / 2,
        cx + w / 2,
        cy + h / 2
    ]

    assert min(result) >= -1e-5, result
    assert max(result) <= 1 + 1e-5, result

    return [
        float(np.clip(v, 0, 1))
        for v in result
    ]

print("=" * 80)
print("FUSION V6 - TEST515 END-TO-END PREPARATION")
print("=" * 80)

input_hashes = {
    str(path): sha(path)
    for path in [
        TEST_MANIFEST,
        DETECTION_MANIFEST,
        ZONE_MANIFEST
    ]
}

test = pd.read_csv(TEST_MANIFEST)
det = pd.read_csv(DETECTION_MANIFEST)
zones = pd.read_csv(ZONE_MANIFEST)

assert len(test) == 515
assert len(det) == 515

assert test.sha256.is_unique
assert det.sha256.is_unique

assert set(test.sha256) == set(det.sha256)

assert test.label.eq(1).sum() == 255
assert test.label.eq(0).sum() == 260

assert det.bbox_count.sum() == 260

print("\n[1] DATASET INTEGRITY: PASS")

df = test.merge(
    det,
    on="sha256",
    suffixes=("_original", "_det"),
    validate="one_to_one"
)

assert df.label_original.eq(df.label_det).all()
assert df.source_original.eq(df.source_det).all()

zones = zones[
    zones.sha256.isin(test.sha256)
].copy()

assert zones.sha256.is_unique

zone_lookup = zones.set_index("sha256").to_dict("index")

records = []
lesions = []
orientation_issues = []

print("\n[2] IMAGE AND BBOX VERIFICATION")

for index, row in enumerate(
    df.sort_values("sha256").itertuples(index=False),
    1
):

    image_path = Path(row.image_path_det)
    original_path = Path(row.image_path_original)
    label_path = Path(row.label_path)

    assert image_path.is_file(), image_path
    assert original_path.is_file(), original_path
    assert label_path.is_file(), label_path

    assert sha(image_path) == row.sha256
    assert sha(original_path) == row.sha256
    assert sha(label_path) == row.label_sha256

    with Image.open(image_path) as image:

        width, height = image.size
        orientation = int(image.getexif().get(274, 1))

    assert width == int(row.width)
    assert height == int(row.height)

    if orientation != 1:

        orientation_issues.append({
            "sha256": row.sha256,
            "image_path": str(image_path),
            "orientation": orientation,
            "width": width,
            "height": height
        })

    raw_boxes = json.loads(row.gt_boxes_xywh)

    assert len(raw_boxes) == int(row.bbox_count)

    file_boxes = []

    for line in label_path.read_text(
        encoding="utf-8-sig"
    ).splitlines():

        if not line.strip():
            continue

        values = line.split()

        assert len(values) == 5, line

        class_id = float(values[0])

        assert class_id.is_integer()

        file_boxes.append([
            float(v) for v in values[1:]
        ])

    assert len(file_boxes) == len(raw_boxes)

    if raw_boxes:

        a = np.asarray(sorted(raw_boxes))
        b = np.asarray(sorted(file_boxes))

        assert np.allclose(
            a, b,
            atol=1e-6,
            rtol=0
        ), row.sha256

    label = int(row.label_original)

    assert bool(raw_boxes) == bool(label)

    candidate = zone_lookup.get(row.sha256, {})

    candidate_zone = candidate.get("zone", "")
    zone_method = candidate.get("zone_method", "")
    zone_status = candidate.get("status", "")

    if label == 0:

        gt_zone = "No fracture"
        zone_gt_available = True

    else:

        # Positive zones remain unverified.
        # Candidate annotations are stored separately.

        gt_zone = ""
        zone_gt_available = False

    boxes = []

    for lesion_id, raw_box in enumerate(raw_boxes, 1):

        converted = xywh_to_xyxy(raw_box)

        box = {
            "lesion_id": lesion_id,
            "xywh": raw_box,
            "xyxy": converted
        }

        boxes.append(box)

        lesions.append({
            "test_id": f"TEST515_{index:04d}",
            "sha256": row.sha256,
            "source": row.source_original,
            "lesion_id": lesion_id,
            "x1": converted[0],
            "y1": converted[1],
            "x2": converted[2],
            "y2": converted[3]
        })

    excluded = str(
        row.excluded_from_TEST514
    ).lower() in ["true", "1"]

    patient_group = (
        ""
        if pd.isna(row.patient_group_original)
        else str(row.patient_group_original)
    )

    records.append({
        "test_id": f"TEST515_{index:04d}",
        "sha256": row.sha256,

        "source": row.source_original,

        "image_path": str(image_path),
        "original_image_path": str(original_path),

        "label_path": str(label_path),
        "label_sha256": row.label_sha256,

        "width": width,
        "height": height,
        "exif_orientation": orientation,

        "label": label,
        "gt_fracture": label,

        "gt_zone": gt_zone,
        "zone_gt_available": zone_gt_available,

        "candidate_zone": candidate_zone,
        "candidate_zone_method": zone_method,
        "candidate_zone_status": zone_status,

        "bbox_count": len(boxes),
        "boxes_json": json.dumps(boxes),

        "patient_group": patient_group,
        "patient_identity_known": bool(patient_group),

        "excluded_from_TEST514": excluded
    })

    if index % 100 == 0 or index == len(df):
        print(f"Verified {index}/{len(df)}")

manifest = pd.DataFrame(records)
lesion_df = pd.DataFrame(lesions)

assert len(manifest) == 515
assert manifest.sha256.is_unique

assert len(lesion_df) == 260
assert manifest.bbox_count.sum() == 260

assert manifest.excluded_from_TEST514.sum() == 1

assert manifest.label.eq(1).sum() == 255
assert manifest.label.eq(0).sum() == 260

print("\n[3] ANNOTATION SUMMARY")

print("Images:", len(manifest))
print("Positive:", manifest.label.eq(1).sum())
print("Negative:", manifest.label.eq(0).sum())
print("Lesions:", len(lesion_df))

print("\nBBox count distribution:")
print(
    manifest.bbox_count.value_counts()
    .sort_index().to_string()
)

print("\n[4] POSITIVE ZONE CANDIDATES")

positive = manifest[manifest.label.eq(1)]

print(
    pd.crosstab(
        positive.candidate_zone_method.fillna(""),
        positive.candidate_zone.fillna(""),
        margins=True
    ).to_string()
)

print("\n[5] EXIF ORIENTATION")

print("Non-standard orientation:", len(orientation_issues))

for item in orientation_issues:
    print(json.dumps(item, indent=2))

print("\n[6] TEST514 SUBSET")

subset = manifest[
    ~manifest.excluded_from_TEST514
]

print("Images:", len(subset))
print("Positive:", subset.label.eq(1).sum())
print("Negative:", subset.label.eq(0).sum())

assert len(subset) == 514

print("\n[7] FROZEN FUSION IDENTITY")

expected = {
    "fusion_v6_config.json":
        "7dc52f5eac67b828adc1a1645bf71869c058cf982e41c3a48c4161b0d8adbdd4",

    "fusion_v6_FROZEN.json":
        "8f3071e3c20c5986842101ad81cd50c7d3102152d73abb6ad9c2adc6422937d1"
}

for name, expected_hash in expected.items():

    actual = sha(F / "final_component" / name)

    assert actual == expected_hash

    print(name, "PASS")

for path, original_hash in input_hashes.items():

    assert sha(path) == original_hash

OUT.mkdir(parents=True, exist_ok=True)

manifest.to_csv(
    OUT / "test515_end_to_end_manifest.csv",
    index=False
)

lesion_df.to_csv(
    OUT / "test515_lesion_annotations.csv",
    index=False
)

positive.to_csv(
    OUT / "test515_positive_zone_candidates.csv",
    index=False
)

summary = {
    "status": (
        "READY_FOR_PROTOCOL_FREEZE"
        if not orientation_issues
        else "EXIF_REVIEW_REQUIRED"
    ),

    "images": 515,
    "positive_images": 255,
    "negative_images": 260,
    "lesions": 260,

    "test514_images": 514,

    "manual_zone_candidates": int(
        positive.candidate_zone_method.eq("V3_MANUAL").sum()
    ),

    "metadata_zone_candidates": int(
        positive.candidate_zone_method.eq(
            "MENDELEY_METADATA"
        ).sum()
    ),

    "verified_positive_zone_annotations": 0,

    "orientation_issues": orientation_issues,

    "bbox_format": "NORMALIZED_XYXY",

    "input_artifacts": input_hashes,

    "output_manifest_sha256": sha(
        OUT / "test515_end_to_end_manifest.csv"
    ),

    "lesion_annotations_sha256": sha(
        OUT / "test515_lesion_annotations.csv"
    ),

    "original_datasets_modified": False,
    "fusion_configuration_modified": False,
    "model_inference_performed": False,
    "model_training_performed": False,
    "threshold_optimization_performed": False,

    "complete_independence_verified": False,
    "clinical_validation_completed": False
}

with (OUT / "preparation_report.json").open(
    "w", encoding="utf-8"
) as f:

    json.dump(
        summary, f,
        indent=2,
        ensure_ascii=False
    )

print("\n[8] FINAL PREPARATION SUMMARY")

print(json.dumps(summary, indent=2))

print("\nRESULTS:", OUT)

print("=" * 80)
print("TEST515 PREPARATION COMPLETE")
print("=" * 80)
