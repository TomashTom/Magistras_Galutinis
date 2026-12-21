import json
import hashlib
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"

IDENTITY = FUSION / "extended_anatomy_identity"

OUT = FUSION / "extended_manual_zone_annotations"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("FUSION V6 - EXTENDED ANNOTATION TOOL PREPARATION")
print("=" * 80)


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


def verify(item):

    path = Path(item["path"])

    assert sha256_file(path) == item["sha256"], path

    return path


# Verify extension audit.

report_path = (
    IDENTITY / "extended_anatomy_identity_report.json"
)

report = read_json(report_path)

assert report["status"] == (
    "FUSION_V6_EXTENDED_ANATOMY_IDENTITY_AUDIT_COMPLETE"
)

assert report["eligible_manual_annotation_images"] == 186
assert report["test_images_used"] is False
assert report["suspicious_visual_pairs"] == 0
assert report["known_patient_train_overlap"] == 0

candidates_path = verify(
    report["manual_annotation_candidates"]
)

candidates = pd.read_csv(
    candidates_path,
    dtype={"sha256": str}
)

assert len(candidates) == 186
assert candidates.sha256.is_unique

print("Additional annotation candidates: PASS")


# Verify original annotations remain unchanged.

original_report_path = (

    FUSION / "manual_zone_annotations"

    / "manual_zone_annotation_report.json"
)

original_report = read_json(
    original_report_path
)

assert original_report["status"] == (
    "MANUAL_ANNOTATION_COMPLETE"
)

assert original_report["completed_tasks"] == 49

original_annotations_path = verify(
    original_report["annotation_file"]
)

original = pd.read_csv(
    original_annotations_path
)

assert len(original) == 49
assert original.sha256.nunique() == 46

assert not (

    set(original.sha256)

    & set(candidates.sha256)
)

assert sha256_file(original_annotations_path) == (
    "fd959528cff9872d88e4a90e3121920e3006c3e93c7989d1826108207862184d"
)

print("Original 49 annotations preserved: PASS")
print("Primary / additional image separation: PASS")


# Verify required input columns.

required = [

    "sha256",

    "image_path",

    "source",

    "global_patient_group",

    "evaluation_boxes_json"
]

assert set(required) <= set(candidates.columns)

# The extended cohort has no confirmed shared
# primary CAM fold assignment.
# Do not invent a CV fold.

clean = candidates[required].copy()

clean["label"] = 1

clean["cam_fold"] = -1

for row in clean.itertuples(index=False):

    boxes = json.loads(
        row.evaluation_boxes_json
    )

    assert isinstance(boxes, list)
    assert len(boxes) == 1

    assert len(boxes[0]) == 4

    path = Path(row.image_path)

    if not path.is_absolute():
        path = EXP / path

    assert path.exists(), path
    assert sha256_file(path) == row.sha256, path

    clean.loc[
        clean.sha256.eq(row.sha256),
        "image_path"
    ] = str(path.resolve())

# No previous zone values or predictions
# are included in this annotation manifest.

manifest_path = OUT / "blinded_annotation_manifest.csv"

clean.to_csv(
    manifest_path,
    index=False,
    encoding="utf-8-sig"
)

print("Additional image hashes: PASS")
print("Fracture boxes: 186")
print("Previous zones removed from annotation manifest: PASS")


# Reuse original working annotation application.

source_path = (
    EXP / "annotate_fusion_v6_manual_zones.py"
)

assert source_path.exists(), source_path

source = source_path.read_text(
    encoding="utf-8-sig"
)


def replace_checked(text, old, new):

    assert old in text, (

        "Original script structure differs: "
        + old[:160]
    )

    return text.replace(old, new)


source = replace_checked(

    source,

    'OUT = FUSION / "manual_zone_annotations"',

    'OUT = FUSION / "extended_manual_zone_annotations"'
)

source = replace_checked(

    source,

    'assert len(valid) == 154',

    'assert len(valid) == 186'
)

source = replace_checked(

    source,

    'assert len(positive) == 46',

    'assert len(positive) == 186'
)

source = replace_checked(

    source,

    'assert len(tasks) == 49',

    'assert len(tasks) == 186'
)

source = replace_checked(

    source,

    'assert tasks.sha256.nunique() == 46',

    'assert tasks.sha256.nunique() == 186'
)

old_input = '''valid = pd.read_csv(
    verify(prep["validation_manifest"]),
    dtype={"sha256": str}
)'''

new_input = '''identity_report = read_json(
    FUSION / "extended_anatomy_identity"
    / "extended_anatomy_identity_report.json"
)

assert identity_report["status"] == (
    "FUSION_V6_EXTENDED_ANATOMY_IDENTITY_AUDIT_COMPLETE"
)

assert identity_report["test_images_used"] is False

verify(identity_report["manual_annotation_candidates"])

valid_path = OUT / "blinded_annotation_manifest.csv"

assert sha256_file(valid_path) == "MANIFEST_HASH_PLACEHOLDER"

valid = pd.read_csv(
    valid_path,
    dtype={"sha256": str}
)'''

new_input = new_input.replace(

    "MANIFEST_HASH_PLACEHOLDER",

    sha256_file(manifest_path)
)

source = replace_checked(

    source,

    old_input,

    new_input
)

source = source.replace(

    "Fusion V6 - Manual Zone Annotation",

    "Fusion V6 - Extended Manual Zone Annotation"
)

source = source.replace(

    "FUSION V6 - BLINDED MANUAL ZONE ANNOTATION",

    "FUSION V6 - EXTENDED BLINDED ZONE ANNOTATION"
)


# Validate generated Python syntax.

generated_path = (

    EXP / "annotate_fusion_v6_extended_zones.py"
)

compile(

    source,

    str(generated_path),

    "exec"
)

generated_path.write_text(

    source,

    encoding="utf-8"
)

assert sha256_file(original_annotations_path) == (
    original_report["annotation_file"]["sha256"]
)

print("\nGENERATED ANNOTATION TOOL: PASS")

print("\nFINAL SUMMARY")

print(json.dumps({

    "status":
        "EXTENDED_ZONE_ANNOTATION_TOOL_PREPARED",

    "original_annotated_images": 46,

    "original_fracture_annotations": 49,

    "additional_annotation_images": 186,

    "additional_fracture_tasks": 186,

    "combined_potential_images": 232,

    "combined_potential_fracture_annotations": 235,

    "original_annotations_modified": False,

    "previous_zones_shown": False,

    "model_predictions_shown": False,

    "test_images_used": False,

    "generated_script": str(generated_path)

}, indent=2))

