import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

FUSION = EXP / "results/fusion_v6"

OUT = FUSION / "final_zone_validation"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261216

ZONES = ["Proximal", "Shaft", "Distal"]

print("=" * 90)
print("FUSION V6 - FINAL ANATOMICAL ZONE VALIDATION COHORTS")
print("=" * 90)


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1048576), b""
        ):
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


def read_csv(path):

    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )


# ==================================================
# Verify frozen components.
# ==================================================

prep_path = (
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

prep = read_json(prep_path)

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")


# ==================================================
# Original and extended manual annotations.
# ==================================================

frames = []

annotation_reports = {}

for cohort, folder, expected in [

    ("PRIMARY", "manual_zone_annotations", 49),

    ("EXTENDED", "extended_manual_zone_annotations", 186)

]:

    report_path = (
        FUSION / folder
        / "manual_zone_annotation_report.json"
    )

    report = read_json(report_path)

    assert report["status"] == (
        "MANUAL_ANNOTATION_COMPLETE"
    )

    assert report["completed_tasks"] == expected

    assert report["test_images_used"] is False

    frame = read_csv(
        verify(report["annotation_file"])
    )

    assert len(frame) == expected

    frame["cohort"] = cohort

    frame["annotation_provenance"] = (
        "EXISTING_BBOX_MANUAL_ZONE"
    )

    frames.append(frame)

    annotation_reports[cohort] = entry(
        report_path
    )

    print(
        cohort,
        "| images:", frame.sha256.nunique(),
        "| annotations:", len(frame)
    )


# ==================================================
# New manually annotated fractures.
# ==================================================

quality_path = (
    FUSION / "unused_zone_annotation_quality"
    / "annotation_quality_report.json"
)

quality = read_json(quality_path)

assert quality["status"] == (
    "NEW_ZONE_ANNOTATION_QUALITY_AUDIT_COMPLETE"
)

new = read_csv(
    verify(quality["quality_audit"])
)

pairs = read_csv(
    verify(quality["suspicious_pairs"])
)

decision_path = (
    FUSION / "unused_zone_duplicate_review"
    / "duplicate_review_decisions.json"
)

decisions = read_json(decision_path)

assert len(new) == 117

assert len(pairs) == len(decisions) == 2

excluded = set()
corrections = set()

for i, pair in pairs.iterrows():

    record = decisions[str(i)]

    assert record["sha256_a"] == pair.sha256_a
    assert record["sha256_b"] == pair.sha256_b

    decision = record["decision"]

    if decision == "DUPLICATE_KEEP_LEFT":

        excluded.add(pair.sha256_b)

    elif decision == "DUPLICATE_KEEP_RIGHT":

        excluded.add(pair.sha256_a)

    elif decision == "EXCLUDE_BOTH":

        excluded.update([
            pair.sha256_a,
            pair.sha256_b
        ])

    elif decision == "ANNOTATION_CORRECTION_REQUIRED":

        corrections.update([
            pair.sha256_a,
            pair.sha256_b
        ])

    elif decision == "DIFFERENT_BOTH_VALID":

        pass

    else:

        raise ValueError(decision)

    print(
        f"Duplicate pair {i+1}: {decision}"
    )

new = new[
    ~new.sha256.isin(excluded | corrections)
].copy()

assert len(new) == 116

assert new.sha256.is_unique

new["cohort"] = "NEW_UNUSED"

new["source"] = new.source.replace({

    "MURA_HUMERUS": "MURA"
})

new["annotation_provenance"] = (
    "NEW_MANUAL_BBOX_AND_ZONE"
)

# Normalize patient groups using source namespace.

new["patient_group"] = (

    "MURA:"
    + new.patient_normalized.str.lower()
)

new["fold"] = "-1"

frames.append(new)

print(
    "NEW_UNUSED",
    "| images:", new.sha256.nunique(),
    "| annotations:", len(new)
)


# ==================================================
# Unified annotation schema.
# ==================================================

columns = [

    "task_id",
    "sha256",
    "image_path",
    "source",
    "patient_group",
    "cohort",
    "manual_zone",
    "box_index",
    "x1", "y1", "x2", "y2",
    "annotation_provenance"
]

normalized = []

for frame in frames:

    assert set(columns) <= set(frame.columns)

    normalized.append(
        frame[columns].copy()
    )

annotations = pd.concat(
    normalized,
    ignore_index=True
)

assert len(annotations) == 351

assert annotations.task_id.is_unique

assert annotations.sha256.nunique() == 348

assert annotations.manual_zone.isin(ZONES).all()

assert annotations.groupby(
    "sha256"
).manual_zone.nunique().eq(1).all()

assert annotations.groupby(
    "sha256"
).cohort.nunique().eq(1).all()

coords = ["x1", "y1", "x2", "y2"]

annotations[coords] = annotations[coords].astype(
    float
)

assert np.isfinite(
    annotations[coords].to_numpy()
).all()

assert annotations[coords].ge(0).all().all()
assert annotations[coords].le(1).all().all()

assert annotations.x2.gt(annotations.x1).all()
assert annotations.y2.gt(annotations.y1).all()

print("Unified annotation integrity: PASS")


# ==================================================
# Verify protected exact image separation.
# ==================================================

protected = read_csv(
    verify(prep["protected_test_registry"])
)

assert not (

    set(annotations.sha256)

    & set(protected.sha256)
)

print("Protected TEST exact separation: PASS")


# ==================================================
# Image-level manifest.
#
# Preserve all lesion boxes in JSON.
# ==================================================

records = []

for digest, frame in annotations.groupby("sha256"):

    row = frame.iloc[0]

    path = Path(row.image_path)

    assert path.is_file(), path

    assert sha256_file(path) == digest, path

    boxes = []

    for lesion in frame.itertuples(index=False):

        x1 = float(lesion.x1)
        y1 = float(lesion.y1)
        x2 = float(lesion.x2)
        y2 = float(lesion.y2)

        boxes.append([

            (x1+x2)/2,

            (y1+y2)/2,

            x2-x1,

            y2-y1
        ])

    records.append({

        "sha256": digest,

        "image_path": str(path.resolve()),

        "source": row.source,

        "patient_group": row.patient_group,

        "cohort": row.cohort,

        "label": 1,

        "gt_zone": row.manual_zone,

        "gt_bbox_count": len(boxes),

        "evaluation_boxes_json":
            json.dumps(boxes),

        "coordinate_frame":
            "NORMALIZED_CENTER_XYWH",

        "annotation_provenance":
            row.annotation_provenance,

        "medical_expert_verified": False
    })

images = pd.DataFrame(records)

assert len(images) == 348

assert images.sha256.is_unique

assert images.gt_bbox_count.sum() == 351

expected = {

    "Proximal": 79,
    "Shaft": 76,
    "Distal": 193
}

assert images.gt_zone.value_counts().to_dict() == (
    expected
)

print("Original image hashes: PASS")


# ==================================================
# Balanced sampling.
#
# Select by annotation class, patient group,
# and source only.
#
# No prediction or metric is loaded.
# ==================================================

N = int(images.gt_zone.value_counts().min())

assert N == 76


def sample_zone(frame, target, seed):

    frame = frame.sort_values(
        "sha256"
    ).sample(

        frac=1,

        random_state=seed
    )

    # Include underrepresented sources first.

    counts = frame.source.value_counts()

    source_order = sorted(

        counts.index,

        key=lambda source: (
            counts[source],
            source
        )
    )

    queues = {

        source:

            frame[
                frame.source.eq(source)
            ].index.tolist()

        for source in source_order
    }

    chosen = []
    used_groups = set()

    for source in source_order:

        # Ensure source representation.

        if len(chosen) >= target:
            break

        idx = queues[source][0]

        chosen.append(idx)

        used_groups.add(
            frame.loc[idx, "patient_group"]
        )

    # Prioritize different patient groups.

    for idx, row in frame.iterrows():

        if len(chosen) >= target:
            break

        if idx in chosen:
            continue

        group = row.patient_group

        if group and group not in used_groups:

            chosen.append(idx)

            used_groups.add(group)

    # Fill remaining places without duplicating
    # images when distinct groups are exhausted.

    for idx in frame.index:

        if len(chosen) >= target:
            break

        if idx not in chosen:

            chosen.append(idx)

    assert len(chosen) == target

    return frame.loc[chosen].copy()


balanced_frames = []

for i, zone in enumerate(ZONES):

    subset = images[
        images.gt_zone.eq(zone)
    ]

    balanced_frames.append(

        sample_zone(
            subset,
            N,
            SEED+i
        )
    )

balanced = pd.concat(
    balanced_frames,
    ignore_index=True
)

assert len(balanced) == 228

assert balanced.sha256.is_unique

assert balanced.gt_zone.value_counts().eq(
    N
).all()

images["selected_balanced"] = (

    images.sha256.isin(
        balanced.sha256
    )
)

annotations["selected_balanced"] = (

    annotations.sha256.isin(
        balanced.sha256
    )
)


# ==================================================
# Check known cross-cohort patient IDs.
#
# Existing groups may have different namespaces.
# Extract MURA patient tokens conservatively.
# ==================================================

import re


def mura_patient(row):

    if row.source != "MURA":
        return ""

    text = (

        str(row.patient_group)
        + " "
        + str(row.image_path)
    ).lower()

    tokens = set(
        re.findall(r"patient\d+", text)
    )

    if len(tokens) == 1:

        return next(iter(tokens))

    return ""


images["mura_patient_token"] = images.apply(
    mura_patient,
    axis=1
)

known = images[
    images.mura_patient_token.ne("")
]

patient_cohorts = known.groupby(

    "mura_patient_token"

).cohort.nunique()

cross_cohort_patients = patient_cohorts[
    patient_cohorts.gt(1)
]

print("\nKNOWN MURA PATIENT AUDIT")

print(
    "Resolved images:",
    len(known)
)

print(
    "Unique MURA patients:",
    known.mura_patient_token.nunique()
)

print(
    "Cross-cohort patient IDs:",
    len(cross_cohort_patients)
)

# Use unified group where a known MURA patient
# token is available.

images["evaluation_group"] = images.patient_group

mask = images.mura_patient_token.ne("")

images.loc[mask, "evaluation_group"] = (

    "MURA:"
    + images.loc[mask, "mura_patient_token"]
)

balanced = images[
    images.selected_balanced
].copy()

assert len(balanced) == 228


# ==================================================
# Save final manifests.
# ==================================================

datasets = {

    "PRIMARY_VALID_46":

        images[images.cohort.eq("PRIMARY")],

    "EXTENDED_VALID_186":

        images[images.cohort.eq("EXTENDED")],

    "NEW_UNUSED_VALID_116":

        images[images.cohort.eq("NEW_UNUSED")],

    "FULL_ZONE_VALID_348":

        images,

    "BALANCED_ZONE_VALID_228":

        balanced
}

files = {}

for name, frame in datasets.items():

    path = OUT / f"{name}.csv"

    frame.to_csv(

        path,
        index=False,
        encoding="utf-8-sig"
    )

    files[name] = entry(path)

    print("\n" + name)

    print(
        frame.gt_zone.value_counts()
        .reindex(ZONES, fill_value=0)
        .to_string()
    )

    print("Images:", len(frame))

    print(
        "Evaluation groups:",
        frame.evaluation_group.nunique()
    )

annotations_path = OUT / "ALL_FRACTURE_ANNOTATIONS_351.csv"

annotations.to_csv(

    annotations_path,
    index=False,
    encoding="utf-8-sig"
)

files["ALL_FRACTURE_ANNOTATIONS"] = entry(
    annotations_path
)

balanced_annotations_path = (
    OUT / "BALANCED_FRACTURE_ANNOTATIONS.csv"
)

annotations[
    annotations.selected_balanced
].to_csv(

    balanced_annotations_path,
    index=False,
    encoding="utf-8-sig"
)

files["BALANCED_FRACTURE_ANNOTATIONS"] = entry(
    balanced_annotations_path
)

print("\nBALANCED DISTRIBUTION BY SOURCE")

print(pd.crosstab(

    balanced.source,

    balanced.gt_zone

).to_string())

print("\nBALANCED DISTRIBUTION BY COHORT")

print(pd.crosstab(

    balanced.cohort,

    balanced.gt_zone

).to_string())

print("\nFULL DISTRIBUTION BY SOURCE")

print(pd.crosstab(

    images.source,

    images.gt_zone

).to_string())


# ==================================================
# Final cohort report.
# ==================================================

report = {

    "status":

        "FUSION_V6_FINAL_ZONE_COHORTS_PREPARED",

    "primary_images": 46,

    "extended_images": 186,

    "new_unused_images": 116,

    "full_zone_images": 348,

    "full_fracture_annotations": 351,

    "balanced_zone_images": 228,

    "balanced_images_per_zone": 76,

    "full_zone_distribution":

        expected,

    "balanced_zone_distribution": {

        zone: int(count)

        for zone, count in
        balanced.gt_zone.value_counts().items()
    },

    "full_evaluation_groups":

        int(images.evaluation_group.nunique()),

    "balanced_evaluation_groups":

        int(balanced.evaluation_group.nunique()),

    "known_cross_cohort_mura_patients":

        len(cross_cohort_patients),

    "duplicate_images_excluded":

        len(excluded),

    "annotation_correction_images":

        len(corrections),

    "random_seed": SEED,

    "model_predictions_used_for_sampling": False,

    "model_performance_used_for_sampling": False,

    "artificial_duplicates_added": False,

    "medical_expert_verification_confirmed": False,

    "complete_patient_independence_confirmed": False,

    "complete_visual_independence_confirmed": False,

    "balanced_cohort_is_full_subset": True,

    "full_fusion_eligibility_verified": False,

    "model_weights_modified": False,

    "test_images_used_for_evaluation": False,

    "zone_algorithm_optimized": False,

    "annotation_reports":

        annotation_reports,

    "new_quality_report":

        entry(quality_path),

    "duplicate_review_decisions":

        entry(decision_path),

    "datasets": files
}

(OUT / "final_zone_validation_report.json").write_text(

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

    if key not in [

        "annotation_reports",
        "new_quality_report",
        "duplicate_review_decisions",
        "datasets"
    ]

}, indent=2))

print("\nRESULTS:", OUT)

