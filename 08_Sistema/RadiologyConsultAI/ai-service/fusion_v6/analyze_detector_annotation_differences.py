import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/detector_mix_v1"
MEM = ROOT / "dataset_membership"
OUT = ROOT / "annotation_difference_audit"

OUT.mkdir(parents=True, exist_ok=True)

membership = pd.read_csv(
    MEM / "all_detector_dataset_membership.csv"
).fillna("")

conflicts = pd.read_csv(
    MEM / "cross_dataset_bbox_differences.csv"
)

manifest_issues = pd.read_csv(
    MEM / "manifest_membership_issues.csv"
)

annotation_issues = pd.read_csv(
    MEM / "annotation_issues.csv"
)

assert len(membership) == 18113
assert len(conflicts) == 34
assert len(manifest_issues) == 2
assert len(annotation_issues) == 3


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def xywh_to_xyxy(box):

    x, y, w, h = map(float, box)

    return np.array([
        x - w / 2,
        y - h / 2,
        x + w / 2,
        y + h / 2
    ])


def area(box):

    return max(
        0.0, box[2] - box[0]
    ) * max(
        0.0, box[3] - box[1]
    )


def iou(a, b):

    intersection = max(
        0.0,
        min(a[2], b[2]) - max(a[0], b[0])
    ) * max(
        0.0,
        min(a[3], b[3]) - max(a[1], b[1])
    )

    union = area(a) + area(b) - intersection

    return (
        intersection / union
        if union > 0 else 0.0
    )


def compare_boxes(a, b):

    a = np.asarray([
        xywh_to_xyxy(x)
        for x in a
    ]).reshape(-1, 4)

    b = np.asarray([
        xywh_to_xyxy(x)
        for x in b
    ]).reshape(-1, 4)

    if len(a) == 0 and len(b) == 0:

        return {
            "mean_matched_iou": 1.0,
            "min_matched_iou": 1.0,
            "matched_boxes": 0,
            "unmatched_boxes": 0,
            "max_center_distance": 0.0,
            "max_area_relative_difference": 0.0
        }

    if len(a) == 0 or len(b) == 0:

        return {
            "mean_matched_iou": 0.0,
            "min_matched_iou": 0.0,
            "matched_boxes": 0,
            "unmatched_boxes": len(a) + len(b),
            "max_center_distance": None,
            "max_area_relative_difference": None
        }

    matrix = np.asarray([
        [iou(x, y) for y in b]
        for x in a
    ])

    rows, cols = linear_sum_assignment(
        1.0 - matrix
    )

    values = matrix[rows, cols]

    center_distances = []
    area_differences = []

    for i, j in zip(rows, cols):

        x = a[i]
        y = b[j]

        cx = (
            x[:2] + x[2:]
        ) / 2

        cy = (
            y[:2] + y[2:]
        ) / 2

        center_distances.append(
            float(np.linalg.norm(cx - cy))
        )

        area_differences.append(
            abs(area(x) - area(y))
            / max(area(x), area(y), 1e-12)
        )

    return {
        "mean_matched_iou": float(values.mean()),
        "min_matched_iou": float(values.min()),
        "matched_boxes": len(values),

        "unmatched_boxes":
            len(a) + len(b) - 2 * len(values),

        "max_center_distance":
            max(center_distances),

        "max_area_relative_difference":
            max(area_differences)
    }


print("=" * 80)
print("DETECTOR MIX - ANNOTATION DIFFERENCE AUDIT")
print("=" * 80)

# ==================================================
# Compare distinct annotations for identical images.
# ==================================================

pair_records = []
image_records = []

for digest in conflicts.sha256:

    frame = membership[
        (membership.sha256 == digest)
        & membership.annotation_status.str.startswith(
            "VALID_"
        )
    ].copy()

    variants = frame.drop_duplicates(
        "bbox_signature"
    )

    local = []

    items = list(
        variants.itertuples(index=False)
    )

    for i in range(len(items)):

        for j in range(i + 1, len(items)):

            a = items[i]
            b = items[j]

            boxes_a = json.loads(a.boxes_json)
            boxes_b = json.loads(b.boxes_json)

            result = compare_boxes(
                boxes_a, boxes_b
            )

            record = {
                "sha256": digest,

                "dataset_a": a.dataset_name,
                "dataset_b": b.dataset_name,

                "split_a": a.split,
                "split_b": b.split,

                "signature_a": a.bbox_signature,
                "signature_b": b.bbox_signature,

                "label_path_a": a.label_path,
                "label_path_b": b.label_path,

                "boxes_a": len(boxes_a),
                "boxes_b": len(boxes_b),

                **result
            }

            local.append(record)
            pair_records.append(record)

    assert local

    minimum = min(
        r["min_matched_iou"]
        for r in local
    )

    unmatched = max(
        r["unmatched_boxes"]
        for r in local
    )

    if unmatched > 0:

        severity = "BOX_COUNT_CONFLICT"

    elif minimum >= 0.99:

        severity = "NEGLIGIBLE_DIFFERENCE"

    elif minimum >= 0.90:

        severity = "MINOR_DIFFERENCE"

    elif minimum >= 0.75:

        severity = "MODERATE_DIFFERENCE"

    elif minimum >= 0.50:

        severity = "SIGNIFICANT_DIFFERENCE"

    else:

        severity = "SEVERE_DIFFERENCE"

    image_records.append({
        "sha256": digest,

        "dataset_count":
            frame.dataset_name.nunique(),

        "annotation_variants":
            len(variants),

        "pair_comparisons":
            len(local),

        "minimum_pairwise_iou":
            minimum,

        "maximum_unmatched_boxes":
            unmatched,

        "appears_in_valid":
            bool((frame.split == "VALID").any()),

        "severity": severity,

        "datasets": ";".join(
            sorted(set(frame.dataset_name))
        ),

        "image_path": frame.iloc[0].image_path
    })


pairs = pd.DataFrame(pair_records)

images = pd.DataFrame(image_records)

pairs.to_csv(
    OUT / "bbox_pairwise_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

images.to_csv(
    OUT / "bbox_difference_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

review = images[
    images.severity.isin([
        "MODERATE_DIFFERENCE",
        "SIGNIFICANT_DIFFERENCE",
        "SEVERE_DIFFERENCE",
        "BOX_COUNT_CONFLICT"
    ])
].copy()

review = review.sort_values([
    "appears_in_valid",
    "minimum_pairwise_iou"
], ascending=[False, True])

review.to_csv(
    OUT / "bbox_manual_review_candidates.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Examine invalid historical annotations.
# ==================================================

invalid_records = []

for row in annotation_issues.itertuples(index=False):

    path = Path(row.label_path)

    assert path.is_file()

    for number, line in enumerate(
        path.read_text(
            encoding="utf-8-sig"
        ).splitlines(),
        1
    ):

        if not line.strip():
            continue

        values = line.split()

        if len(values) != 5:
            continue

        cls, x, y, w, h = map(float, values)

        box = xywh_to_xyxy([
            x, y, w, h
        ])

        overflow = max(
            0.0,
            -box[0],
            -box[1],
            box[2] - 1.0,
            box[3] - 1.0
        )

        clipped = np.clip(
            box, 0.0, 1.0
        )

        invalid_records.append({
            "dataset_name": row.dataset_name,

            "sha256": row.sha256,
            "label_path": str(path),

            "line": number,
            "class": cls,

            "x_min": box[0],
            "y_min": box[1],
            "x_max": box[2],
            "y_max": box[3],

            "maximum_boundary_overflow":
                overflow,

            "overflow_percent":
                overflow * 100,

            "iou_after_clipping":
                iou(box, clipped),

            "original_label_unchanged": True
        })


invalid = pd.DataFrame(invalid_records)

invalid.to_csv(
    OUT / "invalid_annotation_details.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Independent V3 manifest discrepancy.
# ==================================================

manifest_path = (
    EXP
    / "data/detection_dataset_v1/split_manifest.csv"
)

assert manifest_path.is_file()

manifest = pd.read_csv(manifest_path).fillna("")

manifest = manifest[
    manifest.split.astype(str)
    .str.lower() == "train"
].copy()

v3 = membership[
    (
        membership.dataset_name
        == "detection_dataset_v1"
    )
    & (membership.split == "TRAIN")
]

details = []

for row in manifest_issues.itertuples(index=False):

    digest = row.sha256

    if row.reason == "ACTUAL_NOT_IN_MANIFEST":

        frame = v3[
            v3.sha256 == digest
        ]

        for item in frame.to_dict("records"):

            details.append({
                "reason": row.reason,
                "sha256": digest,
                "image_path": item["image_path"],
                "label_path": item["label_path"],
                "bbox_count": item["bbox_count"],
                "class_id": item["class_id"],
                "filename": Path(
                    item["image_path"]
                ).name
            })

    elif row.reason == "MANIFEST_NOT_IN_ACTUAL":

        frame = manifest[
            manifest.sha256 == digest
        ]

        for item in frame.to_dict("records"):

            details.append({
                "reason": row.reason,
                "sha256": digest,

                "image_path":
                    item.get("dataset_image", ""),

                "label_path":
                    item.get("dataset_label", ""),

                "original_image_path":
                    item.get("original_image_path", ""),

                "bbox_count":
                    item.get("bbox_count", ""),

                "class_id":
                    item.get("class", ""),

                "patient_id":
                    item.get("patient_id", ""),

                "filename": Path(
                    item.get("dataset_image", "")
                ).name
            })


details = pd.DataFrame(details)

details.to_csv(
    OUT / "manifest_discrepancy_details.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Check label agreement between classifiers/detectors.
# ==================================================

class_records = []
class_mismatch_records = []

for version in ["v4", "v5"]:

    class_dir = (
        EXP
        / f"results/classification_{version}_mixed"
        / f"{version}_training_input"
    )

    for split, filename in [
        ("TRAIN", "train.csv"),
        ("VALID", "val.csv")
    ]:

        classification = pd.read_csv(
            class_dir / filename
        )

        detection = membership[
            (
                membership.dataset_name
                == f"detection_{version}_mixed_v1"
            )
            & (membership.split == split)
        ]

        assert classification.sha256.is_unique
        assert detection.sha256.is_unique

        joined = classification[
            ["sha256", "class_id"]
        ].merge(
            detection[
                ["sha256", "class_id", "image_path"]
            ],
            on="sha256",
            suffixes=(
                "_classification",
                "_detection"
            ),
            validate="one_to_one"
        )

        mismatches = joined[
            joined.class_id_classification.astype(int)
            != joined.class_id_detection.astype(int)
        ]

        for item in mismatches.to_dict("records"):

            class_mismatch_records.append({
                "version": version.upper(),
                "split": split,
                **item
            })

        class_records.append({
            "version": version.upper(),
            "split": split,
            "shared_images": len(joined),

            "matching_labels":
                len(joined) - len(mismatches),

            "conflicting_labels":
                len(mismatches)
        })


class_agreement = pd.DataFrame(
    class_records
)

class_agreement.to_csv(
    OUT / "classification_detection_label_agreement.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    class_mismatch_records,
    columns=[
        "version", "split", "sha256",
        "class_id_classification",
        "class_id_detection",
        "image_path"
    ]
).to_csv(
    OUT / "classification_detection_label_conflicts.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Terminal summary.
# ==================================================

print("\nBBOX DIFFERENCE SEVERITY")

print(
    images.groupby([
        "severity",
        "appears_in_valid"
    ]).size().rename("images")
    .reset_index()
    .to_string(index=False)
)

print("\nBBOX DIFFERENCE DETAILS")

print(
    images[[
        "sha256",
        "annotation_variants",
        "minimum_pairwise_iou",
        "maximum_unmatched_boxes",
        "appears_in_valid",
        "severity"
    ]].sort_values(
        "minimum_pairwise_iou"
    ).round(6).to_string(index=False)
)

print("\nMANUAL REVIEW CANDIDATES")

if len(review):

    print(
        review[[
            "sha256",
            "minimum_pairwise_iou",
            "appears_in_valid",
            "severity"
        ]].round(6).to_string(index=False)
    )

else:

    print("None")

print("\nINVALID HISTORICAL ANNOTATIONS")

print(
    invalid[[
        "dataset_name",
        "x_min",
        "y_min",
        "x_max",
        "y_max",
        "overflow_percent",
        "iou_after_clipping"
    ]].round(8).to_string(index=False)
)

print("\nMANIFEST DISCREPANCY DETAILS")

print(
    details.to_string(index=False)
)

print("\nCLASSIFICATION DETECTION LABEL AGREEMENT")

print(
    class_agreement.to_string(index=False)
)

if class_mismatch_records:

    print("\nLABEL CONFLICTS")

    print(
        pd.DataFrame(
            class_mismatch_records
        ).to_string(index=False)
    )

report = {
    "status": "ANNOTATION_DIFFERENCE_AUDIT_COMPLETED",

    "images_with_annotation_differences":
        len(images),

    "annotation_pair_comparisons":
        len(pairs),

    "negligible_differences": int(
        (
            images.severity
            == "NEGLIGIBLE_DIFFERENCE"
        ).sum()
    ),

    "minor_differences": int(
        (
            images.severity
            == "MINOR_DIFFERENCE"
        ).sum()
    ),

    "manual_review_candidates":
        len(review),

    "manual_review_candidates_in_any_valid": int(
        review.appears_in_valid.sum()
    ),

    "invalid_annotation_memberships":
        len(annotation_issues),

    "unique_images_with_invalid_annotations":
        annotation_issues.sha256.nunique(),

    "manifest_discrepancies":
        len(details),

    "classification_detection_label_conflicts":
        len(class_mismatch_records),

    "original_images_modified": False,
    "original_annotations_modified": False,

    "protected_test_images_opened": False,

    "new_training_performed": False,
    "new_inference_performed": False
}

(OUT / "annotation_difference_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

