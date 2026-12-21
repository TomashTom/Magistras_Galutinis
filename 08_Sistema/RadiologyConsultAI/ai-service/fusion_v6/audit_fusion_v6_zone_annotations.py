import json
import hashlib
import time
from pathlib import Path

import pandas as pd
import numpy as np

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"
FUSION = RESULTS / "fusion_v6"

OUT = FUSION / "zone_annotation_audit"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

print("=" * 90)
print("FUSION V6 - ANATOMICAL ZONE ANNOTATION AUDIT")
print("=" * 90)


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def sha256_file(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def entry(path):
    return {
        "path": str(Path(path).resolve()),
        "sha256": sha256_file(path)
    }


def verify(item):
    path = Path(item["path"])

    assert sha256_file(path) == item["sha256"], path

    return path


def load_csv(item):
    return pd.read_csv(
        verify(item),
        dtype={"sha256": str}
    )


# ==================================================
# Verify frozen components and previous stages.
# ==================================================

prep_path = (
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

image_path = (
    FUSION / "image_features"
    / "image_features_report.json"
)

diagnosis_path = (
    FUSION / "diagnosis_nested"
    / "diagnosis_nested_report.json"
)

prep = read_json(prep_path)
image_report = read_json(image_path)
diagnosis = read_json(diagnosis_path)

assert prep["status"] == (
    "FUSION_V6_VALIDATION_PREPARED"
)

assert image_report["status"] == (
    "FUSION_V6_IMAGE_FEATURES_COMPLETE"
)

assert diagnosis["status"] == (
    "FUSION_V6_DIAGNOSIS_NESTED_COMPLETE"
)

for report in [prep, image_report, diagnosis]:
    assert report["test_images_used"] is False

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")

print("Research integrity: PASS")


# ==================================================
# Primary validation cohort.
# ==================================================

valid = load_csv(prep["validation_manifest"])

image_features = load_csv(
    image_report["image_features"]
)

localization = load_csv(
    image_report["baseline_localization"]
)

assert len(valid) == 154
assert valid.sha256.is_unique

assert len(image_features) == 154
assert len(localization) == 154

assert set(valid.sha256) == set(image_features.sha256)
assert set(valid.sha256) == set(localization.sha256)

positive = valid[
    valid.label.eq(1)
].copy()

assert len(positive) == 46

positive_sha = set(positive.sha256)

print("\nPRIMARY VALIDATION")
print("Images:", len(valid))
print("Positive images:", len(positive))
print("Negative images:", int(valid.label.eq(0).sum()))

print("\nVALIDATION MANIFEST COLUMNS")
print(list(valid.columns))


# ==================================================
# Discover existing anatomical zone columns.
# ==================================================

ZONE_TERMS = [
    "zone",
    "region",
    "anatomical_location",
    "fracture_location"
]


def zone_columns(columns):

    return [
        col for col in columns

        if any(
            term in col.lower()
            for term in ZONE_TERMS
        )
    ]


primary_zone_columns = zone_columns(
    valid.columns
)

print("\nPRIMARY MANIFEST ZONE COLUMNS")
print(primary_zone_columns)

for column in primary_zone_columns:

    print("\nCOLUMN:", column)

    print(
        positive[column]
        .value_counts(dropna=False)
        .to_string()
    )


# ==================================================
# Predicted anatomical support.
#
# These values are NOT ground truth.
# ==================================================

zone_features = [
    "loc_zone_proximal",
    "loc_zone_shaft",
    "loc_zone_distal"
]

assert set(zone_features) <= set(
    image_features.columns
)

positive_features = positive[[
    "sha256",
    "source"
]].merge(

    image_features[[
        "sha256",
        "loc_available",
        "loc_anatomy_available",
        "loc_anatomy_bbox_fraction",
        *zone_features
    ]],

    on="sha256",

    validate="one_to_one"
)

print("\nPREDICTED ANATOMY AVAILABILITY")

print(
    positive_features.groupby("source").agg(

        images=("sha256", "size"),

        localization_available=(
            "loc_available", "sum"
        ),

        anatomy_available=(
            "loc_anatomy_available", "sum"
        )

    ).to_string()
)

positive_features["predicted_zone_max_support"] = (

    positive_features[zone_features].max(axis=1)
)

positive_features["predicted_zone_argmax"] = (

    positive_features[zone_features]

    .idxmax(axis=1)

    .str.replace("loc_zone_", "", regex=False)
)

unavailable = (

    positive_features.loc_anatomy_available.eq(0)

    | positive_features.loc_available.eq(0)

    | positive_features.predicted_zone_max_support.le(0)
)

positive_features.loc[
    unavailable,
    "predicted_zone_argmax"
] = "uncertain"

print("\nPREDICTED ZONE DISTRIBUTION - NOT GT")

print(
    positive_features.predicted_zone_argmax
    .value_counts()
    .to_string()
)

predicted_path = OUT / "predicted_zone_diagnostics.csv"

positive_features.to_csv(
    predicted_path,
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Discover existing annotation artifacts.
#
# Restrict search to project annotation and
# validation directories.
# Protected TEST manifests are excluded.
# ==================================================

SEARCH_ROOTS = [

    RESULTS / "detector_mix_v1" / "annotation_registry",

    RESULTS / "detector_mix_v1" / "dataset_membership",

    RESULTS / "detector_mix_v1" / "dataset_provenance",

    RESULTS / "detector_mix_v1" / "validation_final",

    EXP / "data",

    RESULTS / "anatomy_mix_v1" / "validation_final",

    RESULTS / "gradcam_mix_v1" / "validation_final"
]

FILE_TERMS = [

    "zone",

    "anatom",

    "annotation",

    "manifest",

    "inventory",

    "provenance",

    "membership",

    "label",

    "valid",

    "source",

    "registry",

    "master",

    "metadata"
]

BLOCKED_TERMS = [

    "test",

    "holdout",

    "locked_test",

    "evaluation_212",

    "evaluation_515",

    "evaluation_50",

    "evaluation_400"
]


def is_allowed(path):

    relative = str(
        path.relative_to(EXP)
    ).lower()

    if any(
        term in relative
        for term in BLOCKED_TERMS
    ):
        return False

    return any(
        term in path.stem.lower()
        for term in FILE_TERMS
    )


candidate_paths = set()

for root in SEARCH_ROOTS:

    if not root.exists():

        print(
            "SEARCH ROOT MISSING:",
            root.relative_to(EXP)
        )

        continue

    for path in root.rglob("*.csv"):

        if is_allowed(path):

            candidate_paths.add(
                path.resolve()
            )

candidate_paths = sorted(candidate_paths)

print("\nANNOTATION FILE DISCOVERY")

print("Candidate CSV files:", len(candidate_paths))


# ==================================================
# Normalize recognized anatomical zone strings.
#
# Numeric labels are NOT guessed.
# Unknown encodings require explicit verification.
# ==================================================

def normalize_zone(value):

    if pd.isna(value):
        return None

    text = str(value).strip().lower()

    text = text.replace("-", "_").replace(" ", "_")

    aliases = {

        "proximal": "Proximal",

        "proximal_humerus": "Proximal",

        "humerus_proximal": "Proximal",

        "shaft": "Shaft",

        "diaphysis": "Shaft",

        "diaphyseal": "Shaft",

        "humeral_shaft": "Shaft",

        "humerus_shaft": "Shaft",

        "distal": "Distal",

        "distal_humerus": "Distal",

        "humerus_distal": "Distal",

        "uncertain": "Uncertain",

        "unknown": "Uncertain",

        "ambiguous": "Uncertain"
    }

    return aliases.get(text)


def identify_sha_column(columns):

    preferred = [

        "sha256",

        "image_sha256",

        "file_sha256",

        "original_sha256"
    ]

    lookup = {

        col.lower(): col

        for col in columns
    }

    for name in preferred:

        if name in lookup:
            return lookup[name]

    return None


# ==================================================
# Audit annotation sources.
#
# Match only exact SHA256 identities.
#
# Matching a zone value does not establish
# that it is an independently verified GT label.
# ==================================================

file_audit = []
evidence = []
read_errors = []


def inspect_frame(frame, origin, sha_column, zones):

    frame = frame.copy()

    frame["_digest"] = (

        frame[sha_column]

        .astype(str)

        .str.strip()

        .str.lower()
    )

    matched = frame[
        frame["_digest"].isin(positive_sha)
    ]

    for column in zones:

        for _, row in matched.iterrows():

            raw = row[column]

            if pd.isna(raw):
                continue

            normalized = normalize_zone(raw)

            evidence.append({

                "sha256": row["_digest"],

                "annotation_file": str(origin),

                "annotation_column": column,

                "raw_zone_value": str(raw),

                "normalized_zone": normalized,

                "ground_truth_verified": False
            })

    return matched


if primary_zone_columns:

    inspect_frame(

        positive,

        prep["validation_manifest"]["path"],

        "sha256",

        primary_zone_columns
    )


for path in candidate_paths:

    try:

        header = pd.read_csv(
            path,
            nrows=0,
            encoding="utf-8-sig"
        )

        zones = zone_columns(
            header.columns
        )

        if not zones:
            continue

        sha_column = identify_sha_column(
            header.columns
        )

        record = {

            "path": str(path),

            "zone_columns": ";".join(zones),

            "sha_column": sha_column or "",

            "matched_positive_images": 0,

            "matched_rows": 0,

            "status": "NO_SHA256_COLUMN"
        }

        if sha_column is None:

            file_audit.append(record)
            continue

        frame = pd.read_csv(

            path,

            usecols=list(dict.fromkeys(
                [sha_column] + zones
            )),

            dtype=str,

            encoding="utf-8-sig"
        )

        matched = inspect_frame(

            frame,

            path,

            sha_column,

            zones
        )

        record["matched_positive_images"] = int(

            matched["_digest"].nunique()
        )

        record["matched_rows"] = len(matched)

        record["status"] = (

            "MATCH_FOUND"

            if len(matched)

            else "NO_PRIMARY_POSITIVE_MATCH"
        )

        file_audit.append(record)

    except Exception as exc:

        read_errors.append({

            "path": str(path),

            "error": str(exc)
        })


audit_frame = pd.DataFrame(

    file_audit,

    columns=[

        "path",

        "zone_columns",

        "sha_column",

        "matched_positive_images",

        "matched_rows",

        "status"
    ]
)

audit_path = OUT / "annotation_file_audit.csv"

audit_frame.to_csv(
    audit_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nANNOTATION SOURCE MATCHES")

if len(audit_frame):

    matched_sources = audit_frame[

        audit_frame.matched_positive_images.gt(0)
    ].sort_values(

        "matched_positive_images",

        ascending=False
    ).copy()

    if len(matched_sources):

        matched_sources["file"] = (

            matched_sources.path.map(
                lambda x: str(
                    Path(x).relative_to(EXP)
                )
            )
        )

        print(

            matched_sources[[

                "file",

                "zone_columns",

                "matched_positive_images",

                "matched_rows"

            ]].to_string(index=False)
        )

    else:

        print("No exact SHA256 annotation matches found.")

else:

    print("No matching zone annotation CSV files found.")


# ==================================================
# Save all annotation evidence.
# ==================================================

evidence_frame = pd.DataFrame(

    evidence,

    columns=[

        "sha256",

        "annotation_file",

        "annotation_column",

        "raw_zone_value",

        "normalized_zone",

        "ground_truth_verified"
    ]
).drop_duplicates()

evidence_path = OUT / "zone_annotation_evidence.csv"

evidence_frame.to_csv(
    evidence_path,
    index=False,
    encoding="utf-8-sig"
)

recognized = evidence_frame[

    evidence_frame.normalized_zone.notna()
].copy()

print("\nRECOGNIZED ZONE EVIDENCE")

if len(recognized):

    print(

        recognized.groupby([

            "annotation_column",

            "normalized_zone"

        ]).size().to_string()
    )

else:

    print("No recognized textual zone annotations.")


# ==================================================
# Build preliminary per-image zone audit.
#
# Never silently resolve conflicting annotations.
# ==================================================

zone_records = []

for image in positive.itertuples(index=False):

    rows = recognized[

        recognized.sha256.eq(image.sha256)
    ]

    available_zones = sorted(

        set(rows.normalized_zone)
    )

    definite_zones = [

        zone for zone in available_zones

        if zone in [
            "Proximal",
            "Shaft",
            "Distal"
        ]
    ]

    if len(definite_zones) > 1:

        candidate_zone = ""

        status = "CONFLICTING_ZONE_EVIDENCE"

    elif len(definite_zones) == 1:

        candidate_zone = definite_zones[0]

        status = "PROVENANCE_REVIEW_REQUIRED"

    elif "Uncertain" in available_zones:

        candidate_zone = "Uncertain"

        status = "UNCERTAIN_ZONE"

    else:

        candidate_zone = ""

        status = "MISSING_ZONE_ANNOTATION"

    zone_records.append({

        "sha256": image.sha256,

        "source": image.source,

        "image_path": image.image_path,

        "global_patient_group":

            image.global_patient_group,

        "cam_fold": image.cam_fold,

        "evaluation_boxes_json":

            image.evaluation_boxes_json,

        "candidate_zone": candidate_zone,

        "available_zone_values":

            ";".join(available_zones),

        "annotation_evidence_count":

            len(rows),

        "annotation_status": status,

        "verified_gt_zone": "",

        "ground_truth_verified": False
    })


zone_manifest = pd.DataFrame(zone_records)

assert len(zone_manifest) == 46

assert zone_manifest.sha256.is_unique

zone_manifest_path = OUT / "preliminary_zone_manifest.csv"

zone_manifest.to_csv(
    zone_manifest_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nZONE ANNOTATION STATUS")

print(

    zone_manifest.annotation_status

    .value_counts()

    .to_string()
)

print("\nPRELIMINARY ZONE DISTRIBUTION")

print(

    zone_manifest.candidate_zone

    .replace("", "Missing / conflicting")

    .value_counts()

    .to_string()
)

print("\nSOURCE SPECIFIC ZONE COVERAGE")

source_summary = zone_manifest.groupby([

    "source",

    "annotation_status"

]).size().reset_index(name="images")

print(source_summary.to_string(index=False))

source_path = OUT / "source_zone_coverage.csv"

source_summary.to_csv(
    source_path,
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Count fracture bounding box annotations.
#
# A single image may contain multiple fractures.
# ==================================================

box_counts = []

for image in positive.itertuples(index=False):

    boxes = json.loads(
        image.evaluation_boxes_json
    )

    assert isinstance(boxes, list)

    box_counts.append({

        "sha256": image.sha256,

        "source": image.source,

        "gt_box_count": len(boxes)
    })

box_counts = pd.DataFrame(box_counts)

print("\nFRACTURE ANNOTATION COUNTS")

print("Positive images:", len(box_counts))

print(
    "Total GT fracture boxes:",
    int(box_counts.gt_box_count.sum())
)

print(
    "Images with multiple fracture boxes:",
    int(box_counts.gt_box_count.gt(1).sum())
)

box_path = OUT / "fracture_annotation_counts.csv"

box_counts.to_csv(
    box_path,
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Annotation read errors.
# ==================================================

errors_path = OUT / "annotation_read_errors.csv"

pd.DataFrame(

    read_errors,

    columns=["path", "error"]

).to_csv(

    errors_path,

    index=False,

    encoding="utf-8-sig"
)

print("\nANNOTATION READ ERRORS")

print("Files with read errors:", len(read_errors))

for row in read_errors[:5]:

    print(
        Path(row["path"]).name,
        "|",
        row["error"][:150]
    )


# ==================================================
# Final report.
# ==================================================

report = {

    "status":

        "FUSION_V6_ZONE_ANNOTATION_AUDIT_COMPLETE",

    "validation_images": len(valid),

    "positive_images": len(positive),

    "negative_images": int(
        valid.label.eq(0).sum()
    ),

    "primary_zone_columns":

        primary_zone_columns,

    "candidate_annotation_files":

        len(candidate_paths),

    "zone_column_files":

        len(audit_frame),

    "annotation_files_with_matches":

        int(
            audit_frame.matched_positive_images.gt(0).sum()
        ),

    "annotation_read_errors":

        len(read_errors),

    "zone_evidence_records":

        len(evidence_frame),

    "recognized_zone_evidence_records":

        len(recognized),

    "images_with_recognized_zone_evidence":

        int(recognized.sha256.nunique()),

    "images_with_preliminary_definite_zone":

        int(

            zone_manifest.candidate_zone.isin([

                "Proximal",

                "Shaft",

                "Distal"

            ]).sum()
        ),

    "images_with_conflicting_zone_evidence":

        int(

            zone_manifest.annotation_status.eq(

                "CONFLICTING_ZONE_EVIDENCE"

            ).sum()
        ),

    "images_with_missing_zone":

        int(

            zone_manifest.annotation_status.eq(

                "MISSING_ZONE_ANNOTATION"

            ).sum()
        ),

    "verified_ground_truth_zone_images": 0,

    "total_gt_fracture_boxes":

        int(box_counts.gt_box_count.sum()),

    "multiple_fracture_images":

        int(box_counts.gt_box_count.gt(1).sum()),

    "positive_images_with_localization":

        int(positive_features.loc_available.sum()),

    "positive_images_with_anatomy":

        int(positive_features.loc_anatomy_available.sum()),

    "predicted_anatomy_used_as_ground_truth": False,

    "numeric_zone_labels_guessed": False,

    "conflicting_annotations_silently_resolved": False,

    "ground_truth_provenance_verified": False,

    "zone_algorithm_optimized": False,

    "new_gpu_inference": False,

    "model_weights_modified": False,

    "test_images_used": False,

    "fusion_algorithm_selected": False,

    "fusion_component_frozen": False,

    "annotation_file_audit":

        entry(audit_path),

    "annotation_evidence":

        entry(evidence_path),

    "preliminary_zone_manifest":

        entry(zone_manifest_path),

    "predicted_zone_diagnostics":

        entry(predicted_path),

    "source_zone_coverage":

        entry(source_path),

    "fracture_annotation_counts":

        entry(box_path),

    "annotation_read_errors_file":

        entry(errors_path),

    "preparation_report":

        entry(prep_path),

    "image_features_report":

        entry(image_path),

    "diagnosis_report":

        entry(diagnosis_path),

    "runtime_seconds":

        time.perf_counter() - START
}

report_path = OUT / "zone_annotation_audit_report.json"

report_path.write_text(

    json.dumps(

        report,

        indent=2,

        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in report.items()

    if not isinstance(value, dict)

}, indent=2))

print("\nRESULTS:", OUT)

