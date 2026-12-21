import json
import hashlib
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"
FUSION = RESULTS / "fusion_v6"

OUT = FUSION / "extended_zone_audit"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("FUSION V6 - EXTENDED V5 ZONE VALIDATION AUDIT")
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
# Verify previous research stages.
# ==================================================

extended_path = (
    FUSION / "extended_model_eligibility"
    / "extended_model_eligibility_report.json"
)

zone_path = (
    FUSION / "zone_nested"
    / "zone_nested_report.json"
)

prep_path = (
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

extended = read_json(extended_path)
zone_report = read_json(zone_path)
prep = read_json(prep_path)

assert extended["status"] == (
    "FUSION_V6_EXTENDED_MODEL_ELIGIBILITY_COMPLETE"
)

assert zone_report["status"] == (
    "FUSION_V6_ZONE_NESTED_COMPLETE"
)

for report in [extended, zone_report, prep]:
    assert report["test_images_used"] is False

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")


# ==================================================
# Select additional positive V5 images.
# ==================================================

manifest = load_csv(
    extended["eligibility_manifest"]
)

primary = load_csv(
    prep["validation_manifest"]
)

assert len(manifest) == 762
assert len(primary) == 154

additional = manifest[
    manifest.label.eq(1)
    & manifest.CAM_A_eligible.eq(True)
    & manifest.CAM_B_eligible.eq(True)
    & manifest.CAM_F_eligible.eq(True)
    & manifest.CAM_G_eligible.eq(True)
].copy()

assert len(additional) == 186
assert additional.sha256.is_unique

assert not (
    set(additional.sha256)
    & set(primary.sha256)
)

assert not (
    set(additional.global_patient_group)
    & set(primary.global_patient_group)
)

print("\nADDITIONAL V5 POSITIVE IMAGES")

print("Images:", len(additional))

print(
    "Patient groups:",
    additional.global_patient_group.nunique()
)

print("\nSOURCE DISTRIBUTION")
print(additional.source.value_counts().to_string())


# ==================================================
# Existing GT fracture boxes.
# ==================================================

def count_boxes(value):

    if pd.isna(value):
        return 0

    boxes = json.loads(value)

    assert isinstance(boxes, list)

    return len(boxes)


additional["gt_box_count"] = (
    additional.evaluation_boxes_json.map(count_boxes)
)

print("\nFRACTURE BBOX COVERAGE")

print(
    "Images with GT boxes:",
    int(additional.gt_box_count.gt(0).sum())
)

print(
    "Total GT fracture boxes:",
    int(additional.gt_box_count.sum())
)

print(
    "Multiple BBox images:",
    int(additional.gt_box_count.gt(1).sum())
)


# ==================================================
# Existing anatomical zone annotations.
# ==================================================

registry_path = (
    EXP / "data/registry_v3"
    / "fracture_detection_candidates_with_zones_v3.csv"
)

registry = pd.read_csv(
    registry_path,
    dtype=str,
    keep_default_na=False
)

assert registry.sha256.is_unique

columns = [
    "sha256",
    "zone",
    "zone_method",
    "annotation_source"
]

assert set(columns) <= set(registry.columns)

additional = additional.merge(

    registry[columns].rename(columns={

        "zone": "existing_zone",

        "zone_method": "existing_zone_method",

        "annotation_source": "existing_annotation_source"
    }),

    on="sha256",

    how="left",

    validate="one_to_one"
)

for column in [

    "existing_zone",

    "existing_zone_method",

    "existing_annotation_source"
]:

    additional[column] = (
        additional[column].fillna("")
    )

print("\nEXISTING ZONE DISTRIBUTION")

print(

    additional.existing_zone.replace(
        "", "MISSING"
    ).value_counts().to_string()
)

print("\nZONE ANNOTATION PROVENANCE")

print(

    additional.existing_zone_method.replace(
        "", "MISSING"
    ).value_counts().to_string()
)

print("\nZONE DISTRIBUTION BY SOURCE")

print(

    pd.crosstab(

        additional.source,

        additional.existing_zone.replace(
            "", "MISSING"
        )

    ).to_string()
)

print("\nZONE AND ANNOTATION METHOD")

print(

    additional.groupby([

        "existing_zone",

        "existing_zone_method"

    ]).size().to_string()
)


# ==================================================
# CAM inference job eligibility and cached maps.
# ==================================================

cam_lock_path = verify(
    prep["cam_validation_lock"]
)

cam_lock = read_json(cam_lock_path)

assert cam_lock["status"] == "FROZEN"

jobs = load_csv(
    cam_lock["positive_jobs"]
)

cam_root = RESULTS / "gradcam_mix_v1" / "inference"

required_models = [

    "V5_DenseNet_D",

    "V5_DenseNet_B"
]

print("\nCAM CACHE COVERAGE")

for model in required_models:

    model_jobs = jobs[

        jobs.model_id.eq(model)

        & jobs.sha256.isin(additional.sha256)

    ].copy()

    eligible_sha = set(model_jobs.sha256)

    maps_dir = cam_root / "maps" / model

    available_sha = {

        digest

        for digest in eligible_sha

        if (maps_dir / f"{digest}.npz").exists()
    }

    additional[model+"_eligible"] = (
        additional.sha256.isin(eligible_sha)
    )

    additional[model+"_map_cached"] = (
        additional.sha256.isin(available_sha)
    )

    print(

        model,

        "| eligible:", len(eligible_sha),

        "| cached:", len(available_sha)
    )


# ==================================================
# Existing Anatomy MIX cache.
#
# Cache availability is NOT proof of
# independent model training eligibility.
# ==================================================

anatomy_dir = (

    RESULTS / "detector_mix_v1"

    / "anatomy_integration"

    / "inference"

    / "masks"
)

diagnostics_dir = anatomy_dir.parent / "diagnostics"

anatomy_available = []
anatomy_cached = []

for digest in additional.sha256:

    mask_path = anatomy_dir / f"{digest}.npz"

    diag_path = diagnostics_dir / f"{digest}.json"

    cached = mask_path.exists() and diag_path.exists()

    anatomy_cached.append(cached)

    if cached:

        diagnostics = read_json(diag_path)

        anatomy_available.append(

            bool(diagnostics.get(
                "anatomy_available", False
            ))
        )

    else:

        anatomy_available.append(False)

additional["anatomy_cached"] = anatomy_cached
additional["anatomy_available"] = anatomy_available

print("\nANATOMY CACHE COVERAGE")

print(

    "Cached images:",

    int(additional.anatomy_cached.sum())
)

print(

    "Nonempty anatomy predictions:",

    int(additional.anatomy_available.sum())
)


# ==================================================
# Historical detector prediction cache.
#
# Check only the existing four selected detectors.
# Do not read protected TEST manifests.
# ==================================================

DETECTORS = [

    "YOLO11s_V5_C",

    "YOLO26s_V5_C",

    "YOLOv8s_V5_C",

    "FasterRCNN_V5_A"
]

detector_cache = (

    RESULTS / "detector_mix_v1"

    / "inference"

    / "model_predictions"
)

print("\nHISTORICAL DETECTOR CACHE COVERAGE")

for model in DETECTORS:

    path = detector_cache / f"{model}.jsonl"

    available = set()

    if path.exists():

        with path.open(
            "r", encoding="utf-8-sig"
        ) as f:

            for line in f:

                if line.strip():

                    row = json.loads(line)

                    digest = row.get("sha256")

                    if digest in set(additional.sha256):

                        available.add(digest)

    additional["det_"+model+"_cached"] = (

        additional.sha256.isin(available)
    )

    print(

        model,

        "| cached:", len(available),

        "| file exists:", path.exists()
    )


# ==================================================
# Discover specific training-membership artifacts.
#
# Inspect filenames and CSV headers only.
# No broad data inventory.
# ==================================================

print("\nTRAINING EXPOSURE AUDIT SOURCES")

roots = [

    RESULTS / "detector_mix_v1" / "dataset_membership",

    RESULTS / "detector_mix_v1" / "dataset_provenance",

    RESULTS / "detector_mix_v1" / "validation_final",

    RESULTS / "detector_mix_v1" / "inventory",

    RESULTS / "anatomy_mix_v1" / "inventory",

    RESULTS / "anatomy_mix_v1" / "dataset_membership",

    RESULTS / "anatomy_mix_v1" / "validation_final"
]

discovered = []

for root in roots:

    if not root.exists():
        continue

    for path in sorted(root.rglob("*.csv")):

        relative = str(
            path.relative_to(EXP)
        )

        lower = relative.lower()

        if "test" in lower or "holdout" in lower:
            continue

        try:

            columns = list(

                pd.read_csv(
                    path, nrows=0
                ).columns
            )

        except Exception:
            continue

        relevant = any(

            term in column.lower()

            for column in columns

            for term in [

                "train",

                "split",

                "membership",

                "dataset",

                "model_id",

                "weights"
            ]
        )

        if relevant:

            discovered.append({

                "path": str(path),

                "relative_path": relative,

                "columns": ";".join(columns)
            })

            print(relative)
            print("  Columns:", columns)


# ==================================================
# Save preliminary manifest.
#
# No image is declared fully eligible until
# detector/anatomy training exposure is verified.
# ==================================================

additional["detector_training_exposure_verified"] = False

additional["anatomy_training_exposure_verified"] = False

additional["manual_zone_verified"] = False

additional["eligible_for_extended_zone_evaluation"] = False

manifest_path = OUT / "extended_zone_candidates.csv"

additional.to_csv(

    manifest_path,

    index=False,

    encoding="utf-8-sig"
)

discovery_path = OUT / "training_exposure_sources.csv"

pd.DataFrame(

    discovered,

    columns=[
        "path",
        "relative_path",
        "columns"
    ]

).to_csv(

    discovery_path,

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# Final summary.
# ==================================================

report = {

    "status":
        "FUSION_V6_EXTENDED_ZONE_AUDIT_COMPLETE",

    "primary_positive_images": 46,

    "additional_positive_images":
        len(additional),

    "potential_combined_positive_images":
        46 + len(additional),

    "additional_patient_groups":
        int(additional.global_patient_group.nunique()),

    "additional_gt_boxes":
        int(additional.gt_box_count.sum()),

    "additional_images_with_gt_boxes":
        int(additional.gt_box_count.gt(0).sum()),

    "existing_zone_annotations":

        int(additional.existing_zone.ne("").sum()),

    "missing_zone_annotations":

        int(additional.existing_zone.eq("").sum()),

    "cached_cam_a_base_maps":

        int(additional.V5_DenseNet_D_map_cached.sum()),

    "cached_cam_b_base_maps":

        int(additional.V5_DenseNet_B_map_cached.sum()),

    "cached_anatomy_images":

        int(additional.anatomy_cached.sum()),

    "nonempty_anatomy_images":

        int(additional.anatomy_available.sum()),

    "training_exposure_source_files":
        len(discovered),

    "primary_exact_overlap": 0,

    "primary_group_overlap": 0,

    "detector_training_exposure_verified": False,

    "anatomy_training_exposure_verified": False,

    "independent_zone_annotations_verified": False,

    "extended_evaluation_eligible_images": 0,

    "new_gpu_inference": False,

    "model_weights_modified": False,

    "test_images_used": False,

    "zone_algorithm_optimized": False,

    "candidate_manifest": entry(manifest_path),

    "training_exposure_sources": entry(discovery_path),

    "previous_zone_report": entry(zone_path),

    "extended_eligibility_report": entry(extended_path)
}

(OUT / "extended_zone_audit_report.json").write_text(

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

