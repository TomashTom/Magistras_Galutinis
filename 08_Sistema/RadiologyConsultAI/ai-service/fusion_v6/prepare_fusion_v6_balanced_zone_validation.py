import json
import hashlib
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"

OUT = FUSION / "balanced_zone_validation"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261216
ZONES = ["Proximal", "Shaft", "Distal"]

print("=" * 80)
print("FUSION V6 - BALANCED ANATOMICAL ZONE VALIDATION")
print("=" * 80)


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


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def read_annotations(folder, cohort, expected):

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
    assert report["model_predictions_shown"] is False
    assert report["previous_zone_labels_shown"] is False

    path = verify(report["annotation_file"])

    frame = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )

    assert len(frame) == expected
    assert frame.task_id.is_unique
    assert frame.manual_zone.isin(ZONES).all()

    frame["cohort"] = cohort

    print(
        f"{cohort} annotations: PASS | "
        f"{len(frame)} fracture boxes"
    )

    return frame, entry(report_path)


# ==================================================
# Verify frozen models.
# ==================================================

prep = read_json(
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")


# ==================================================
# Load manual annotations.
# ==================================================

primary, primary_report = read_annotations(
    "manual_zone_annotations",
    "PRIMARY",
    49
)

extended, extended_report = read_annotations(
    "extended_manual_zone_annotations",
    "EXTENDED",
    186
)

assert not (
    set(primary.sha256)
    & set(extended.sha256)
)

assert not (
    set(primary.patient_group)
    & set(extended.patient_group)
)

annotations = pd.concat(
    [primary, extended],
    ignore_index=True
)

assert len(annotations) == 235
assert annotations.task_id.is_unique

assert annotations.groupby(
    "sha256"
).manual_zone.nunique().eq(1).all()

images = annotations.drop_duplicates(
    "sha256"
).copy()

assert len(images) == 232

counts = images.manual_zone.value_counts()

assert counts["Proximal"] == 20
assert counts["Shaft"] == 20
assert counts["Distal"] == 192

print("\nFULL MANUAL ZONE DISTRIBUTION")
print(counts.to_string())


# ==================================================
# Balanced sampling.
#
# All rare-zone images are retained.
# All non-PediaSHF Distal images are retained.
# Remaining Distal images are sampled with a
# fixed seed, prioritizing new patient groups.
#
# No model predictions or performance metrics
# are loaded during sampling.
# ==================================================

rare = images[
    images.manual_zone.isin([
        "Proximal",
        "Shaft"
    ])
].copy()

distal = images[
    images.manual_zone.eq("Distal")
].copy()

distal_other = distal[
    distal.source.ne("PediaSHF")
].copy()

distal_pedia = distal[
    distal.source.eq("PediaSHF")
].copy()

assert len(rare) == 40
assert len(distal_other) == 5

required = 20 - len(distal_other)

pool = distal_pedia.sort_values(
    "sha256"
).sample(
    frac=1,
    random_state=SEED
)

used_groups = set(rare.patient_group)
used_groups.update(distal_other.patient_group)

selected_indices = []

for index, row in pool.iterrows():

    group = row.patient_group

    if not group or group in used_groups:
        continue

    selected_indices.append(index)
    used_groups.add(group)

    if len(selected_indices) == required:
        break

unique_group_selection_count = len(selected_indices)

# Fallback only if there are insufficient
# distinct patient groups.

if len(selected_indices) < required:

    for index in pool.index:

        if index in selected_indices:
            continue

        selected_indices.append(index)

        if len(selected_indices) == required:
            break

distal_sample = pool.loc[
    selected_indices
].copy()

assert len(distal_sample) == required

balanced = pd.concat(
    [rare, distal_other, distal_sample],
    ignore_index=True
)

assert len(balanced) == 60
assert balanced.sha256.is_unique

assert balanced.manual_zone.value_counts().eq(
    20
).all()

balanced = balanced.sort_values([
    "manual_zone",
    "source",
    "sha256"
]).reset_index(drop=True)

balanced_digests = set(balanced.sha256)

images["selected_balanced"] = (
    images.sha256.isin(balanced_digests)
)

annotations["selected_balanced"] = (
    annotations.sha256.isin(balanced_digests)
)

balanced_boxes = annotations[
    annotations.selected_balanced
].copy()


# ==================================================
# Save separate evaluation manifests.
# ==================================================

datasets = {

    "PRIMARY_VALID_46":

        images[images.cohort.eq("PRIMARY")],

    "EXTENDED_VALID_186":

        images[images.cohort.eq("EXTENDED")],

    "FULL_ZONE_VALID_232":

        images,

    "BALANCED_ZONE_VALID_60":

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
        frame.manual_zone.value_counts()
        .reindex(ZONES, fill_value=0)
        .to_string()
    )

    print("Images:", len(frame))
    print("Groups:", frame.patient_group.nunique())


all_boxes_path = OUT / "ALL_FRACTURE_ANNOTATIONS_235.csv"

annotations.to_csv(
    all_boxes_path,
    index=False,
    encoding="utf-8-sig"
)

balanced_boxes_path = OUT / "BALANCED_FRACTURE_ANNOTATIONS.csv"

balanced_boxes.to_csv(
    balanced_boxes_path,
    index=False,
    encoding="utf-8-sig"
)

files["ALL_FRACTURE_ANNOTATIONS"] = entry(
    all_boxes_path
)

files["BALANCED_FRACTURE_ANNOTATIONS"] = entry(
    balanced_boxes_path
)


# ==================================================
# Source and cohort distribution.
# ==================================================

print("\nBALANCED DISTRIBUTION BY SOURCE")

print(pd.crosstab(
    balanced.source,
    balanced.manual_zone
).to_string())

print("\nBALANCED DISTRIBUTION BY COHORT")

print(pd.crosstab(
    balanced.cohort,
    balanced.manual_zone
).to_string())

print("\nPATIENT GROUP SAMPLING")

print(
    "Unique groups:",
    balanced.patient_group.nunique()
)

print(
    "PediaSHF selected with new group:",
    unique_group_selection_count
)

print(
    "PediaSHF fallback selections:",
    required - unique_group_selection_count
)


# ==================================================
# Final report.
# ==================================================

report = {

    "status":
        "FUSION_V6_BALANCED_ZONE_VALIDATION_PREPARED",

    "primary_images": 46,

    "extended_images": 186,

    "full_zone_images": 232,

    "full_fracture_annotations": 235,

    "balanced_zone_images": 60,

    "balanced_fracture_annotations":
        len(balanced_boxes),

    "balanced_zone_distribution": {

        zone: int(count)

        for zone, count in
        balanced.manual_zone.value_counts().items()
    },

    "balanced_patient_groups":
        int(balanced.patient_group.nunique()),

    "all_proximal_images_retained": True,

    "all_shaft_images_retained": True,

    "non_pediashf_distal_retained": True,

    "pediashf_distal_sampled": required,

    "random_seed": SEED,

    "artificial_duplicates_added": False,

    "model_predictions_used_for_sampling": False,

    "model_performance_used_for_sampling": False,

    "original_annotations_modified": False,

    "all_manual_annotations_preserved": True,

    "medical_expert_verification_confirmed": False,

    "complete_patient_independence_confirmed": False,

    "balanced_clinical_prevalence_representative": False,

    "test_images_used": False,

    "zone_algorithm_optimized": False,

    "model_weights_modified": False,

    "primary_annotation_report": primary_report,

    "extended_annotation_report": extended_report,

    "datasets": files
}

(OUT / "balanced_zone_validation_report.json").write_text(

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

        "datasets",

        "primary_annotation_report",

        "extended_annotation_report"
    ]

}, indent=2))

print("\nRESULTS:", OUT)

