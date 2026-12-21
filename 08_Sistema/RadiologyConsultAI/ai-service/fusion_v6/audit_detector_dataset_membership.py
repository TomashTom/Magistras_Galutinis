import csv
import json
import hashlib
import re
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/detector_mix_v1"
LINKS = ROOT / "dataset_links_final"
OUT = ROOT / "dataset_membership"

OUT.mkdir(parents=True, exist_ok=True)

links = pd.read_csv(
    LINKS / "detector_dataset_links.csv"
).fillna("")

assert len(links) == 47

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg",
    ".bmp", ".tif", ".tiff", ".webp"
}

hash_cache = {}


def sha256_file(path):

    path = Path(path).resolve()

    if path not in hash_cache:

        h = hashlib.sha256()

        with path.open("rb") as f:

            for block in iter(
                lambda: f.read(1024 * 1024),
                b""
            ):

                h.update(block)

        hash_cache[path] = h.hexdigest()

    return hash_cache[path]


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


def normalize_split(value):

    value = str(value).strip().lower()

    if value == "train":
        return "TRAIN"

    if value in {
        "val", "valid", "validation"
    }:
        return "VALID"

    return None


def read_train_valid_manifest(path, forced_split=None):

    path = Path(path)

    assert path.is_file()
    assert allowed(path)

    records = []

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            split = (
                forced_split
                if forced_split is not None
                else normalize_split(
                    row.get("split", "")
                )
            )

            # Never retain TEST records.

            if split not in {"TRAIN", "VALID"}:
                continue

            row = dict(row)
            row["_audit_split"] = split

            records.append(row)

    return pd.DataFrame(records).fillna("")


def first_value(row, fields):

    for field in fields:

        value = row.get(field, "")

        if pd.notna(value):

            value = str(value).strip()

            if value and value.lower() not in {
                "nan", "none", "null"
            }:

                return value

    return ""


def get_patient(row):

    value = first_value(
        row,
        [
            "patient_id",
            "mura_patient_id",
            "patient_group"
        ]
    )

    if value and not value.lower().startswith(
        ("unknown", "none", "nan")
    ):

        return value

    for field in [
        "original_image_path",
        "source_image",
        "canonical_source_ref",
        "raw_image_path",
        "image_path"
    ]:

        value = str(row.get(field, ""))

        match = re.search(
            r"(?i)(patient\d+)",
            value
        )

        if match:
            return match.group(1).lower()

    return ""


def parse_label(path):

    if not path.is_file():

        return {
            "status": "MISSING_LABEL",
            "bbox_count": None,
            "bbox_signature": "",
            "boxes": [],
            "error": "Label file missing"
        }

    boxes = []
    errors = []

    for line_number, line in enumerate(
        path.read_text(
            encoding="utf-8-sig"
        ).splitlines(),
        1
    ):

        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:

            errors.append(
                f"Line {line_number}: expected 5 values"
            )

            continue

        try:

            cls, x, y, w, h = map(
                float, parts
            )

            values = np.asarray([
                cls, x, y, w, h
            ])

            if not np.isfinite(values).all():

                raise ValueError(
                    "Non-finite annotation"
                )

            if cls != 0:

                raise ValueError(
                    f"Unexpected class {cls}"
                )

            if w <= 0 or h <= 0:

                raise ValueError(
                    "Non-positive box size"
                )

            # Small tolerance for numerical rounding.

            tolerance = 1e-5

            if (
                x - w / 2 < -tolerance
                or y - h / 2 < -tolerance
                or x + w / 2 > 1 + tolerance
                or y + h / 2 > 1 + tolerance
            ):

                raise ValueError(
                    "Box outside image boundaries"
                )

            boxes.append([
                x, y, w, h
            ])

        except ValueError as e:

            errors.append(
                f"Line {line_number}: {e}"
            )

    canonical = sorted(
        tuple(round(v, 7) for v in box)
        for box in boxes
    )

    signature = hashlib.sha256(
        json.dumps(
            canonical,
            separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()

    status = (
        "INVALID_LABEL" if errors
        else "VALID_POSITIVE" if boxes
        else "VALID_NEGATIVE"
    )

    return {
        "status": status,
        "bbox_count": len(boxes),
        "bbox_signature": signature,
        "boxes": boxes,
        "error": "; ".join(errors)
    }


print("=" * 80)
print("DETECTOR MIX - DATASET MEMBERSHIP AUDIT")
print("=" * 80)

# ==================================================
# Complete the MAIN Faster R-CNN dataset link.
# ==================================================

main_manifest = (
    MAIN
    / "data/splits/fracture_yolo_v3/all_samples.csv"
)

assert main_manifest.is_file()
assert allowed(main_manifest)

source = (
    links[
        links.dataset_name == "fracture_yolo_v3"
    ].iloc[0]
)

pending = links[
    links.candidate_id == "DET_092"
]

assert len(pending) == 1

index = pending.index[0]

for column in [
    "dataset_name",
    "dataset_yaml",
    "dataset_yaml_sha256",
    "train_path",
    "valid_path",
    "train_images",
    "valid_images",
    "train_labels",
    "valid_labels"
]:

    links.loc[index, column] = source[column]

links.loc[index, "evidence"] = (
    "ORIGINAL_TRAINING_MANIFEST_REFERENCE"
)

links.loc[index, "status"] = (
    "DATASET_LINK_ESTABLISHED"
)

assert (
    links.status == "DATASET_LINK_ESTABLISHED"
).all()

assert links.dataset_name.nunique() == 8

links.to_csv(
    OUT / "complete_detector_dataset_links.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Detector dataset links: 47/47")
print("Unique datasets: 8")


# ==================================================
# Original manifest mapping.
# ==================================================

manifest_map = {}

for name in links.dataset_name.unique():

    row = links[
        links.dataset_name == name
    ].iloc[0]

    dataset_dir = Path(
        row.dataset_yaml
    ).parent

    if name in {
        "fracture_yolo_v1",
        "fracture_yolo_v2_no_implant"
    }:

        directory = (
            MAIN / "data/splits" / name
        )

        manifest_map[name] = [
            (directory / "train.csv", "TRAIN"),
            (directory / "valid.csv", "VALID")
        ]

    elif name == "fracture_yolo_v3":

        manifest_map[name] = [
            (main_manifest, None)
        ]

    elif name == "detection_dataset_v1":

        manifest_map[name] = [
            (
                dataset_dir / "split_manifest.csv",
                None
            )
        ]

    else:

        manifest_map[name] = [
            (
                dataset_dir / "source_manifest.csv",
                None
            )
        ]


# ==================================================
# Audit actual image and annotation membership.
# ==================================================

records = []
manifest_records = []
dataset_summaries = []
manifest_issues = []

for dataset_name in sorted(
    manifest_map
):

    link = links[
        links.dataset_name == dataset_name
    ].iloc[0]

    frames = []

    for path, forced_split in manifest_map[
        dataset_name
    ]:

        frame = read_train_valid_manifest(
            path,
            forced_split
        )

        frames.append(frame)

        manifest_records.append({
            "dataset_name": dataset_name,
            "manifest_path": str(path),
            "manifest_sha256": sha256_file(path),
            "train_valid_rows": len(frame)
        })

    manifest = pd.concat(
        frames,
        ignore_index=True
    ).fillna("")

    print(f"\nDATASET: {dataset_name}")

    for split, path_column in [
        ("TRAIN", "train_path"),
        ("VALID", "valid_path")
    ]:

        image_dir = Path(
            link[path_column]
        ).resolve()

        assert allowed(image_dir)
        assert image_dir.is_dir()

        parts = list(image_dir.parts)

        positions = [
            i for i, part in enumerate(parts)
            if part.lower() == "images"
        ]

        assert positions, image_dir

        parts[positions[-1]] = "labels"

        label_dir = Path(*parts)

        assert allowed(label_dir)
        assert label_dir.is_dir()

        split_manifest = manifest[
            manifest._audit_split == split
        ].copy()

        by_sha = defaultdict(list)

        for item in split_manifest.to_dict(
            "records"
        ):

            digest = str(
                item.get("sha256", "")
            ).strip().lower()

            if digest:

                by_sha[digest].append(item)

        images = sorted([
            p for p in image_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower()
            in IMAGE_EXTENSIONS
            and allowed(p)
        ])

        current = []
        used_labels = set()

        for image_path in images:

            digest = sha256_file(image_path)

            label_path = (
                label_dir
                / image_path.relative_to(
                    image_dir
                ).with_suffix(".txt")
            )

            assert allowed(label_path)

            annotation = parse_label(
                label_path
            )

            used_labels.add(
                label_path.resolve()
            )

            candidates = by_sha.get(
                digest, []
            )

            item = (
                candidates[0]
                if len(candidates) == 1
                else {}
            )

            patient = get_patient(item)

            source = first_value(
                item,
                [
                    "source",
                    "canonical_source",
                    "origin_group"
                ]
            )

            manifest_bbox_count = first_value(
                item,
                ["bbox_count"]
            )

            bbox_count_matches = None

            if manifest_bbox_count:

                try:

                    bbox_count_matches = (
                        int(float(manifest_bbox_count))
                        == annotation["bbox_count"]
                    )

                except ValueError:

                    bbox_count_matches = False

            expected_class = first_value(
                item,
                [
                    "class_id",
                    "fracture_label",
                    "class",
                    "target",
                    "sample_type"
                ]
            )

            record = {
                "dataset_name": dataset_name,
                "split": split,

                "sha256": digest,

                "image_path": str(image_path),
                "label_path": str(label_path),

                "label_sha256": (
                    sha256_file(label_path)
                    if label_path.is_file()
                    else ""
                ),

                "bbox_signature":
                    annotation["bbox_signature"],

                "bbox_count":
                    annotation["bbox_count"],

                "boxes_json": json.dumps(
                    annotation["boxes"]
                ),

                "annotation_status":
                    annotation["status"],

                "annotation_error":
                    annotation["error"],

                "class_id": (
                    int(annotation["bbox_count"] > 0)
                    if annotation["bbox_count"] is not None
                    and annotation["status"].startswith(
                        "VALID_"
                    )
                    else None
                ),

                "manifest_expected_class":
                    expected_class,

                "manifest_match_count":
                    len(candidates),

                "manifest_bbox_count":
                    manifest_bbox_count,

                "manifest_bbox_count_matches":
                    bbox_count_matches,

                "patient_id": patient,
                "patient_known": bool(patient),

                "source": source,

                "original_image_reference":
                    first_value(
                        item,
                        [
                            "original_image_path",
                            "source_image",
                            "canonical_source_ref",
                            "raw_image_path"
                        ]
                    ),

                "annotation_origin":
                    first_value(
                        item,
                        [
                            "annotation_origin",
                            "label_origin",
                            "bbox_label_source"
                        ]
                    )
            }

            current.append(record)
            records.append(record)

        current_df = pd.DataFrame(
            current
        )

        actual_hashes = set(
            current_df.sha256
        )

        manifest_hashes = set(by_sha)

        actual_only = (
            actual_hashes - manifest_hashes
        )

        manifest_only = (
            manifest_hashes - actual_hashes
        )

        for digest in sorted(actual_only):

            manifest_issues.append({
                "dataset_name": dataset_name,
                "split": split,
                "sha256": digest,
                "reason": "ACTUAL_NOT_IN_MANIFEST"
            })

        for digest in sorted(manifest_only):

            manifest_issues.append({
                "dataset_name": dataset_name,
                "split": split,
                "sha256": digest,
                "reason": "MANIFEST_NOT_IN_ACTUAL"
            })

        actual_labels = {
            p.resolve()
            for p in label_dir.rglob("*.txt")
            if allowed(p)
        }

        orphan_labels = (
            actual_labels - used_labels
        )

        summary = {
            "dataset_name": dataset_name,
            "split": split,

            "images": len(current_df),

            "positive": int(
                (
                    current_df.annotation_status
                    == "VALID_POSITIVE"
                ).sum()
            ),

            "negative": int(
                (
                    current_df.annotation_status
                    == "VALID_NEGATIVE"
                ).sum()
            ),

            "invalid_labels": int(
                (
                    current_df.annotation_status
                    == "INVALID_LABEL"
                ).sum()
            ),

            "missing_labels": int(
                (
                    current_df.annotation_status
                    == "MISSING_LABEL"
                ).sum()
            ),

            "orphan_labels": len(orphan_labels),

            "bbox_count": int(
                current_df.bbox_count
                .fillna(0).sum()
            ),

            "manifest_rows": len(
                split_manifest
            ),

            "actual_not_in_manifest":
                len(actual_only),

            "manifest_not_in_actual":
                len(manifest_only),

            "duplicate_sha256": (
                len(current_df)
                - current_df.sha256.nunique()
            ),

            "known_patient_images": int(
                current_df.patient_known.sum()
            ),

            "bbox_count_mismatches": int(
                (
                    current_df.manifest_bbox_count_matches
                    == False
                ).sum()
            )
        }

        dataset_summaries.append(
            summary
        )

        print(
            f"  {split}: "
            f"{summary['images']} images | "
            f"positive={summary['positive']} | "
            f"negative={summary['negative']} | "
            f"invalid={summary['invalid_labels']} | "
            f"missing={summary['missing_labels']} | "
            f"manifest differences="
            f"{len(actual_only) + len(manifest_only)}",
            flush=True
        )


membership = pd.DataFrame(records)

summary = pd.DataFrame(
    dataset_summaries
)

membership.to_csv(
    OUT / "all_detector_dataset_membership.csv",
    index=False,
    encoding="utf-8-sig"
)

summary.to_csv(
    OUT / "dataset_membership_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    manifest_records
).to_csv(
    OUT / "source_manifest_registry.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    manifest_issues,
    columns=[
        "dataset_name", "split",
        "sha256", "reason"
    ]
).to_csv(
    OUT / "manifest_membership_issues.csv",
    index=False,
    encoding="utf-8-sig"
)

annotation_issues = membership[
    ~membership.annotation_status.str.startswith(
        "VALID_"
    )
]

annotation_issues.to_csv(
    OUT / "annotation_issues.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Within-dataset TRAIN/VALID exact overlap.
# ==================================================

overlap_records = []

for dataset_name, frame in membership.groupby(
    "dataset_name"
):

    train = set(
        frame[
            frame.split == "TRAIN"
        ].sha256
    )

    valid = set(
        frame[
            frame.split == "VALID"
        ].sha256
    )

    overlap_records.append({
        "dataset_name": dataset_name,
        "train_unique": len(train),
        "valid_unique": len(valid),
        "exact_train_valid_overlap":
            len(train & valid)
    })


overlap = pd.DataFrame(
    overlap_records
)

overlap.to_csv(
    OUT / "within_dataset_exact_overlap.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Compare BBox annotations across datasets.
# ==================================================

valid_annotations = membership[
    membership.annotation_status.str.startswith(
        "VALID_"
    )
].copy()

bbox_conflicts = []
class_conflicts = []

for digest, frame in valid_annotations.groupby(
    "sha256"
):

    if frame.dataset_name.nunique() < 2:
        continue

    if frame.bbox_signature.nunique() > 1:

        bbox_conflicts.append({
            "sha256": digest,
            "dataset_count":
                frame.dataset_name.nunique(),
            "annotation_variants":
                frame.bbox_signature.nunique(),
            "datasets": ";".join(
                sorted(set(frame.dataset_name))
            ),
            "bbox_counts": ";".join(
                map(
                    str,
                    sorted(
                        set(frame.bbox_count)
                    )
                )
            )
        })

    if frame.class_id.nunique() > 1:

        class_conflicts.append({
            "sha256": digest,
            "datasets": ";".join(
                sorted(set(frame.dataset_name))
            )
        })


pd.DataFrame(
    bbox_conflicts,
    columns=[
        "sha256", "dataset_count",
        "annotation_variants",
        "datasets", "bbox_counts"
    ]
).to_csv(
    OUT / "cross_dataset_bbox_differences.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    class_conflicts,
    columns=["sha256", "datasets"]
).to_csv(
    OUT / "cross_dataset_class_conflicts.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# V4/V5 classification vs detection membership.
# ==================================================

comparison = []
difference_records = []

for version in ["v4", "v5"]:

    dataset_name = (
        f"detection_{version}_mixed_v1"
    )

    class_dir = (
        EXP
        / f"results/classification_{version}_mixed"
        / f"{version}_training_input"
    )

    for split, filename in [
        ("TRAIN", "train.csv"),
        ("VALID", "val.csv")
    ]:

        class_path = (
            class_dir / filename
        )

        assert class_path.is_file()
        assert allowed(class_path)

        classification = pd.read_csv(
            class_path
        )

        assert "sha256" in classification

        cls_hashes = set(
            classification.sha256
            .astype(str).str.lower()
        )

        detection = membership[
            (
                membership.dataset_name
                == dataset_name
            )
            & (membership.split == split)
        ]

        det_hashes = set(
            detection.sha256
        )

        cls_only = cls_hashes - det_hashes
        det_only = det_hashes - cls_hashes

        comparison.append({
            "version": version.upper(),
            "split": split,

            "classification_images":
                len(classification),

            "detection_images":
                len(detection),

            "shared_sha256":
                len(cls_hashes & det_hashes),

            "classification_only":
                len(cls_only),

            "detection_only":
                len(det_only)
        })

        for digest in sorted(cls_only):

            item = classification[
                classification.sha256
                .astype(str).str.lower()
                == digest
            ].iloc[0]

            difference_records.append({
                "version": version.upper(),
                "split": split,
                "sha256": digest,
                "difference": "CLASSIFICATION_ONLY",
                "image_path": item.get(
                    "image_path", ""
                ),
                "class_id": item.get(
                    "class_id", ""
                )
            })

        for digest in sorted(det_only):

            item = detection[
                detection.sha256 == digest
            ].iloc[0]

            difference_records.append({
                "version": version.upper(),
                "split": split,
                "sha256": digest,
                "difference": "DETECTION_ONLY",
                "image_path": item.image_path,
                "class_id": item.class_id
            })


comparison = pd.DataFrame(comparison)

differences = pd.DataFrame(
    difference_records,
    columns=[
        "version", "split",
        "sha256", "difference",
        "image_path", "class_id"
    ]
)

comparison.to_csv(
    OUT / "classification_detection_overlap.csv",
    index=False,
    encoding="utf-8-sig"
)

differences.to_csv(
    OUT / "classification_detection_differences.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Terminal summary.
# ==================================================

print("\nDATASET MEMBERSHIP SUMMARY")

print(
    summary.to_string(index=False)
)

print("\nWITHIN DATASET EXACT OVERLAP")

print(
    overlap.to_string(index=False)
)

print("\nANNOTATION ISSUES")

if len(annotation_issues):

    print(
        annotation_issues[[
            "dataset_name",
            "split",
            "image_path",
            "annotation_status",
            "annotation_error"
        ]].head(30).to_string(index=False)
    )

else:

    print("None")

print("\nCROSS DATASET ANNOTATION DIFFERENCES")

print("BBox annotation differences:", len(bbox_conflicts))
print("Class conflicts:", len(class_conflicts))

print("\nCLASSIFICATION VS DETECTION")

print(
    comparison.to_string(index=False)
)

print("\nCLASSIFICATION DETECTION DIFFERENCES")

if len(differences):

    print(
        differences.to_string(index=False)
    )

else:

    print("None")

report = {
    "status": "DATASET_MEMBERSHIP_AUDIT_COMPLETED",
    "detector_models": len(links),
    "linked_datasets": links.dataset_name.nunique(),

    "dataset_image_memberships":
        len(membership),

    "unique_image_sha256":
        membership.sha256.nunique(),

    "train_memberships": int(
        (membership.split == "TRAIN").sum()
    ),

    "valid_memberships": int(
        (membership.split == "VALID").sum()
    ),

    "valid_positive_memberships": int(
        (
            membership.annotation_status
            == "VALID_POSITIVE"
        ).sum()
    ),

    "valid_negative_memberships": int(
        (
            membership.annotation_status
            == "VALID_NEGATIVE"
        ).sum()
    ),

    "annotation_issues":
        len(annotation_issues),

    "manifest_membership_issues":
        len(manifest_issues),

    "within_dataset_exact_train_valid_overlap":
        int(
            overlap.exact_train_valid_overlap.sum()
        ),

    "cross_dataset_bbox_differences":
        len(bbox_conflicts),

    "cross_dataset_class_conflicts":
        len(class_conflicts),

    "classification_detection_differences":
        len(differences),

    "known_patient_memberships":
        int(membership.patient_known.sum()),

    "unknown_patient_memberships":
        int((~membership.patient_known).sum()),

    "visual_duplicate_audit_completed": False,
    "patient_independence_verified": False,
    "protected_test_identity_audit_completed": False,

    "protected_test_images_opened": False,
    "protected_test_rows_retained": False,

    "new_inference_performed": False,
    "new_training_performed": False,
    "classifier_mix_modified": False,
    "anatomy_mix_modified": False
}

(OUT / "membership_audit_summary.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

