import json
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd
from PIL import Image

EXP = Path(__file__).resolve().parent
R = EXP / "results"

TEST = (
    R / "fusion_v6/final_test_evaluation"
    / "TEST_EXTENSION"
)

AUDIT = TEST / "candidate_audit"

OUT = TEST / "anatomical_selection"
OUT.mkdir(parents=True, exist_ok=True)

ATLAS = (
    EXP / "data/external/FracAtlas"
    / "extracted/FracAtlas"
)

FINAL = R / "fusion_v6/final_component"

print("=" * 70)
print("TEST EXTENSION - TARGETED ANATOMICAL SELECTION")
print("=" * 70)


def read(path):

    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        low_memory=False
    )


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


def truth(value):

    return str(value).strip().lower() in {
        "true", "1", "yes", "1.0"
    }


def image_key(value):

    return Path(str(value)).stem.upper()


def save(frame, name):

    path = OUT / f"{name}.csv"

    frame.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    return entry(path)


# ==================================================
# 1. Verify frozen configuration.
# ==================================================

lock_path = FINAL / "fusion_v6_FROZEN.json"

lock = json.loads(
    lock_path.read_text(encoding="utf-8-sig")
)

assert lock["status"] == "FULL_FUSION_V6_FROZEN"


def verify(item):

    path = Path(item["path"])

    assert path.is_file(), path
    assert sha(path) == item["sha256"], path


def verify_frozen():

    assert sha(lock_path) == (
        FINAL / "fusion_v6_FROZEN.sha256"
    ).read_text(
        encoding="utf-8-sig"
    ).split()[0]

    verify(lock["configuration"])
    verify(lock["source_code"])
    verify(lock["protected_test_registry"])

    for component in lock["frozen_components"].values():

        for item in component.values():

            verify(item)

    for item in lock["algorithm_dependencies"].values():

        verify(item)

    for item in lock["model_artifacts"].values():

        verify(item)


verify_frozen()

print("FROZEN integrity: PASS")


# ==================================================
# 2. Read completed preliminary audit.
# ==================================================

audit_path = (
    AUDIT / "complete_source_candidate_audit.csv"
)

audit = read(audit_path)

assert len(audit) == 9312

audit["excluded_exact"] = (
    audit.excluded_exact_usage.map(truth)
)

remaining = audit[
    ~audit.excluded_exact
].copy()

assert len(remaining) == 7769

outputs = {}

print("Remaining exact-audit candidates:", len(remaining))


# ==================================================
# 3. FracAtlas original metadata.
# ==================================================

atlas_meta_path = ATLAS / "dataset.csv"

atlas_meta = read(atlas_meta_path)

atlas_meta["image_key"] = (
    atlas_meta.image_id.map(image_key)
)

assert atlas_meta.image_key.is_unique

atlas = remaining[
    remaining.source.eq("FracAtlas")
].copy()

atlas["image_key"] = atlas.image_id.map(image_key)

atlas = atlas.merge(

    atlas_meta.drop(columns=["image_id"]),

    on="image_key",

    how="left",

    validate="many_to_one",

    indicator="metadata_match"
)

metadata_errors = atlas[
    atlas.metadata_match.ne("both")
].copy()

outputs["atlas_metadata_errors"] = save(
    metadata_errors,
    "atlas_metadata_errors"
)

atlas = atlas[
    atlas.metadata_match.eq("both")
].copy()

atlas["source_positive"] = atlas.fractured.map(truth)

atlas["shoulder_flag"] = atlas.shoulder.map(truth)

atlas["mixed_flag"] = atlas.mixed.map(truth)


# ==================================================
# 4. Recover prior anatomical review decisions.
# ==================================================

review_path = (

    R / "fracatlas_humerus_visual_review"
    / "fracatlas_humerus_review_completed.csv"
)

review = read(review_path)

review["image_key"] = review.image_id.map(image_key)

assert review.image_key.is_unique

review_map = dict(zip(

    review.image_key,

    review.review_decision
))

atlas["previous_anatomical_decision"] = (
    atlas.image_key.map(review_map).fillna("")
)

zone_map = {

    "PROXIMAL_CANDIDATE": "Proximal",

    "SHAFT_CANDIDATE": "Shaft",

    "DISTAL_CANDIDATE": "Distal"
}

atlas["provisional_zone"] = (

    atlas.previous_anatomical_decision

    .map(zone_map)

    .fillna("")
)

atlas["previous_non_humerus"] = (

    atlas.previous_anatomical_decision

    .eq("EXCLUDE_NON_HUMERUS")
)


# ==================================================
# 5. Recover earlier near-duplicate decisions.
# ==================================================

near_path = (

    R / "fracatlas_47_neardup_audit"
    / "fracatlas_47_neardup.csv"
)

near = read(near_path)

assert near.sha256.is_unique

near_map = dict(zip(

    near.sha256,

    near.status
))

atlas["previous_neardup_status"] = (

    atlas.sha256.map(near_map).fillna("")
)

atlas["previous_duplicate_or_blocked"] = (

    atlas.previous_neardup_status.isin([

        "BLOCKED_LOCKED_212",

        "REVIEW_NEARDUP"
    ])
)


# ==================================================
# 6. Original positive annotation index.
# ==================================================

xml_index = {}

for path in ATLAS.rglob("*.xml"):

    key = image_key(path.stem)

    xml_index.setdefault(key, []).append(path)

txt_index = {}

for path in ATLAS.rglob("*.txt"):

    if not path.stem.upper().startswith("IMG"):

        continue

    key = image_key(path.stem)

    txt_index.setdefault(key, []).append(path)


def inspect_annotation(row):

    path = Path(row.image_path)

    assert sha(path) == row.sha256

    with Image.open(path) as image:

        width, height = image.size

        image.verify()

    xml_paths = xml_index.get(row.image_key, [])
    txt_paths = txt_index.get(row.image_key, [])

    boxes = []
    issues = []

    xml_path = ""

    if len(xml_paths) != 1:

        issues.append("XML_COUNT_" + str(len(xml_paths)))

    else:

        xml_path = str(xml_paths[0])

        try:

            root = ET.parse(xml_paths[0]).getroot()

            xml_w = root.findtext("size/width")
            xml_h = root.findtext("size/height")

            if xml_w is None or xml_h is None:

                issues.append("XML_SIZE_MISSING")

            elif (

                int(xml_w) != width

                or int(xml_h) != height

            ):

                issues.append("XML_SIZE_MISMATCH")

            for obj in root.findall("object"):

                bbox = obj.find("bndbox")

                if bbox is None:

                    issues.append("MISSING_BBOX")
                    continue

                x1 = float(bbox.findtext("xmin"))
                y1 = float(bbox.findtext("ymin"))
                x2 = float(bbox.findtext("xmax"))
                y2 = float(bbox.findtext("ymax"))

                if not (

                    0 <= x1 < x2 <= width

                    and 0 <= y1 < y2 <= height
                ):

                    issues.append("INVALID_BBOX")
                    continue

                boxes.append({

                    "class": obj.findtext("name"),

                    "xyxy_normalized": [

                        x1 / width,

                        y1 / height,

                        x2 / width,

                        y2 / height
                    ]
                })

        except Exception as exc:

            issues.append("XML_ERROR:" + repr(exc))

    if row.source_positive and not boxes:

        issues.append("POSITIVE_WITHOUT_VALID_BBOX")

    if not row.source_positive and boxes:

        issues.append("NEGATIVE_WITH_BBOX")

    return {

        "sha256": row.sha256,

        "width": width,

        "height": height,

        "xml_path": xml_path,

        "yolo_paths": json.dumps(
            [str(p) for p in txt_paths]
        ),

        "bbox_count": len(boxes),

        "bbox_json": json.dumps(boxes),

        "annotation_issues": "|".join(issues),

        "annotation_technical_pass": not issues
    }


# ==================================================
# 7. Targeted FracAtlas positive selection.
#
# Previously identified humerus candidates +
# shoulder candidates requiring manual verification.
# ==================================================

atlas_positive = atlas[

    atlas.source_positive

    & (

        atlas.provisional_zone.ne("")

        | atlas.shoulder_flag

    )

    & ~atlas.previous_non_humerus

    & ~atlas.previous_duplicate_or_blocked

].copy()

atlas_positive["selection_basis"] = (

    "SHOULDER_METADATA_REVIEW"
)

atlas_positive.loc[

    atlas_positive.provisional_zone.ne(""),

    "selection_basis"

] = "PREVIOUS_ANATOMICAL_REVIEW"

annotation_records = []

for row in atlas_positive.itertuples(index=False):

    try:

        annotation_records.append(
            inspect_annotation(row)
        )

    except Exception as exc:

        annotation_records.append({

            "sha256": row.sha256,

            "annotation_technical_pass": False,

            "annotation_issues": repr(exc)
        })

if len(annotation_records):

    atlas_positive = atlas_positive.merge(

        pd.DataFrame(annotation_records),

        on="sha256",

        validate="one_to_one"
    )

atlas_positive["approved_for_test_extension"] = False

atlas_positive["visual_duplicate_review_required"] = True

atlas_positive["patient_independence_verified"] = False

outputs["atlas_positive"] = save(

    atlas_positive,

    "fracatlas_positive_targeted_candidates"
)


# ==================================================
# 8. FracAtlas negative selection.
#
# Shoulder metadata is not proof of humerus
# visibility. Manual review remains mandatory.
# ==================================================

atlas_negative = atlas[

    ~atlas.source_positive

    & atlas.shoulder_flag

    & ~atlas.previous_duplicate_or_blocked

].copy()

negative_review_path = (

    R / "dataset_audit"
    / "fracatlas337_negative_review_v1"
    / "FracAtlas_negative_280_review.csv"
)

negative_review = read(negative_review_path)

atlas_negative["previous_negative_candidate"] = (

    atlas_negative.sha256.isin(
        negative_review.sha256
    )
)

atlas_negative["provisional_zone"] = "No fracture"

atlas_negative["approved_for_test_extension"] = False

atlas_negative["visual_duplicate_review_required"] = True

atlas_negative["patient_independence_verified"] = False

outputs["atlas_negative"] = save(

    atlas_negative,

    "fracatlas_negative_targeted_candidates"
)


# ==================================================
# 9. BoneFract previously reviewed candidates.
# ==================================================

bone = remaining[

    remaining.source.eq("BoneFract")

].copy()

bone_review_path = (

    R / "bonefract_manual_review"
    / "bonefract_v5_review_decisions.csv"
)

bone_review = read(bone_review_path)

assert bone_review.sha256.is_unique

bone = bone.merge(

    bone_review[[

        "sha256",

        "original_label",

        "manual_decision",

        "label_conflict"
    ]],

    on="sha256",

    how="left",

    validate="one_to_one"
)

bone_reviewed = bone[

    bone.manual_decision.isin([

        "fracture",

        "no_fracture"
    ])

    & ~bone.label_conflict.map(truth)

].copy()

bone_reviewed["label_agreement"] = (

    (

        bone_reviewed.manual_decision.eq("fracture")

        & bone_reviewed.original_label.eq("positive")

    )

    | (

        bone_reviewed.manual_decision.eq("no_fracture")

        & bone_reviewed.original_label.eq("negative")
    )
)

bone_reviewed = bone_reviewed[

    bone_reviewed.label_agreement

].copy()


# ==================================================
# 10. BoneFract patient and duplicate provenance.
# ==================================================

bone_unique_path = (

    R / "bonefract_manual_review"
    / "bonefract_v5_unique_candidates.csv"
)

bone_unique = read(bone_unique_path)

assert bone_unique.sha256.is_unique

bone_reviewed = bone_reviewed.merge(

    bone_unique[[

        "sha256",

        "patient_ids",

        "source_splits",

        "cross_split_duplicate",

        "patient_id_conflict"
    ]],

    on="sha256",

    how="left",

    validate="one_to_one"
)

duplicate_path = (

    R / "bonefract_manual_review"
    / "bonefract_v5_duplicate_decisions.csv"
)

duplicates = read(duplicate_path)

same = duplicates[

    duplicates.manual_duplicate_decision.eq("SAME")
]

known_duplicate_hashes = (

    set(same.candidate_sha256)

    | set(same.reference_sha256)
)

bone_reviewed["known_visual_duplicate"] = (

    bone_reviewed.sha256.isin(
        known_duplicate_hashes
    )
)

bone_reviewed = bone_reviewed[

    ~bone_reviewed.known_visual_duplicate

    & ~bone_reviewed.patient_id_conflict.map(truth)

    & ~bone_reviewed.cross_split_duplicate.map(truth)

].copy()

bone_reviewed["approved_for_test_extension"] = False

bone_reviewed["visual_duplicate_review_required"] = True

bone_reviewed["patient_independence_verified"] = False

outputs["bone_reviewed"] = save(

    bone_reviewed,

    "bonefract_previously_reviewed_unused_candidates"
)


# ==================================================
# 11. Compact terminal summary.
# ==================================================

print("\nFRACATLAS POSITIVE CANDIDATES")

print("Total:", len(atlas_positive))

if len(atlas_positive):

    print(

        atlas_positive.groupby([

            "provisional_zone",

            "annotation_technical_pass"

        ], dropna=False).size().to_string()
    )

    print("\nCANDIDATE DETAILS")

    print(

        atlas_positive[[

            "image_id",

            "provisional_zone",

            "selection_basis",

            "previous_neardup_status",

            "bbox_count",

            "annotation_technical_pass"

        ]].fillna("").to_string(index=False)
    )

print("\nFRACATLAS NEGATIVE CANDIDATES")

print("Total:", len(atlas_negative))

print(

    "From previous negative review:",

    int(atlas_negative.previous_negative_candidate.sum())
)

print("\nBONEFRACT REVIEWED UNUSED CANDIDATES")

print("Total:", len(bone_reviewed))

print(

    bone_reviewed.manual_decision

    .value_counts().to_string()
)


# ==================================================
# 12. Final report.
# ==================================================

verify_frozen()

report = {

    "status":

        "TEST_EXTENSION_TARGETED_SELECTION_COMPLETE",

    "fracatlas_positive_candidates":

        len(atlas_positive),

    "fracatlas_positive_technical_pass":

        int(

            atlas_positive[
                "annotation_technical_pass"
            ].eq(True).sum()

        ) if len(atlas_positive) else 0,

    "fracatlas_proximal_candidates":

        int(atlas_positive.provisional_zone.eq(
            "Proximal"
        ).sum()),

    "fracatlas_shaft_candidates":

        int(atlas_positive.provisional_zone.eq(
            "Shaft"
        ).sum()),

    "fracatlas_distal_candidates":

        int(atlas_positive.provisional_zone.eq(
            "Distal"
        ).sum()),

    "fracatlas_unassigned_zone_candidates":

        int(atlas_positive.provisional_zone.eq(
            ""
        ).sum()),

    "fracatlas_negative_candidates":

        len(atlas_negative),

    "fracatlas_metadata_errors":

        len(metadata_errors),

    "bonefract_positive_candidates":

        int(bone_reviewed.manual_decision.eq(
            "fracture"
        ).sum()),

    "bonefract_negative_candidates":

        int(bone_reviewed.manual_decision.eq(
            "no_fracture"
        ).sum()),

    "approved_final_test_images": 0,

    "patient_overlap_audit_completed": False,

    "complete_visual_duplicate_audit_completed": False,

    "manual_annotation_review_completed": False,

    "new_model_inference": False,

    "test212_modified": False,

    "frozen_integrity_verified": True,

    "outputs": outputs
}

(OUT / "targeted_selection_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nPOST-AUDIT FROZEN INTEGRITY: PASS")

print("\nFINAL SUMMARY")

print(json.dumps({

    key:value

    for key,value in report.items()

    if key != "outputs"

}, indent=2))

print("\nRESULTS:", OUT)

