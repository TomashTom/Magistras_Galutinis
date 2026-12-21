import json
import hashlib
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"
FUSION = RESULTS / "fusion_v6"

DET = RESULTS / "detector_mix_v1"
ANAT = RESULTS / "anatomy_mix_v1"

OUT = FUSION / "extended_zone_exposure"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("FUSION V6 - EXTENDED ZONE TRAINING EXPOSURE AUDIT")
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


def read_csv(path):

    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig"
    )


# ==================================================
# Verify previous research stages.
# ==================================================

audit_path = (
    FUSION / "extended_zone_audit"
    / "extended_zone_audit_report.json"
)

audit = read_json(audit_path)

assert audit["status"] == (
    "FUSION_V6_EXTENDED_ZONE_AUDIT_COMPLETE"
)

assert audit["test_images_used"] is False

prep = read_json(
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")

additional = read_csv(
    verify(audit["candidate_manifest"])
)

assert len(additional) == 186
assert additional.sha256.is_unique

digests = set(additional.sha256)

print("Additional positive candidates: PASS")


# ==================================================
# Selected detector models.
# ==================================================

DETECTORS = [

    "YOLO11s_V5_C",

    "YOLO26s_V5_C",

    "YOLOv8s_V5_C",

    "FasterRCNN_V5_A"
]

links_path = (
    DET / "dataset_membership"
    / "complete_detector_dataset_links.csv"
)

membership_path = (
    DET / "dataset_membership"
    / "all_detector_dataset_membership.csv"
)

links = read_csv(links_path)
membership = read_csv(membership_path)

assert set(DETECTORS) <= set(links.model_id)

selected_links = links[
    links.model_id.isin(DETECTORS)
].copy()

print("\nSELECTED DETECTOR DATASET LINKS")

print(

    selected_links[[

        "model_id",

        "dataset_name",

        "train_images",

        "valid_images",

        "status"

    ]].to_string(index=False)
)

print("\nDETECTOR MEMBERSHIP SPLIT VALUES")

print(membership.split.value_counts().to_string())

assert selected_links.groupby(
    "model_id"
).dataset_name.nunique().eq(1).all()

assert selected_links.dataset_name.ne("").all()

membership["split_normalized"] = (
    membership.split.str.strip().str.lower()
)

membership["sha256"] = (
    membership.sha256.str.strip().str.lower()
)


# ==================================================
# Exact detector training membership.
# ==================================================

detector_records = []

all_detector_train = set()
all_detector_valid = set(digests)

for model in DETECTORS:

    datasets = selected_links.loc[
        selected_links.model_id.eq(model),
        "dataset_name"
    ].unique()

    subset = membership[
        membership.dataset_name.isin(datasets)
    ]

    train = subset[
        subset.split_normalized.eq("train")
    ]

    valid = subset[
        subset.split_normalized.isin([
            "valid", "val", "validation"
        ])
    ]

    assert len(train) > 0, model
    assert len(valid) > 0, model

    train_sha = set(train.sha256)
    valid_sha = set(valid.sha256)

    train_overlap = digests & train_sha
    valid_overlap = digests & valid_sha

    all_detector_train |= train_overlap
    all_detector_valid &= valid_sha

    additional[
        model+"_train_exact"
    ] = additional.sha256.isin(train_sha)

    additional[
        model+"_own_valid"
    ] = additional.sha256.isin(valid_sha)

    detector_records.append({

        "model": model,

        "dataset": ";".join(datasets),

        "train_images": len(train),

        "valid_images": len(valid),

        "additional_train_exact":
            len(train_overlap),

        "additional_own_valid":
            len(valid_overlap)
    })

detector_summary = pd.DataFrame(
    detector_records
)

print("\nDETECTOR EXACT TRAIN EXPOSURE")

print(detector_summary.to_string(index=False))


# ==================================================
# Existing detector group validation audit.
#
# V5_12 is more restrictive than the four
# selected V5 detectors.
# ==================================================

det_valid_path = (
    DET / "validation_final"
    / "V5_12_validation.csv"
)

det_valid = read_csv(det_valid_path)

assert det_valid.sha256.is_unique

det_approved = set(det_valid.sha256)

additional["detector_v5_group_valid"] = (
    additional.sha256.isin(det_approved)
)

print("\nDETECTOR GROUP VALIDATION")

print(

    "Additional images in audited V5_12 VALID:",

    int(additional.detector_v5_group_valid.sum())
)

print("\nV5_12 VALID STATUS DISTRIBUTION")

print(

    det_valid.status.value_counts().to_string()
)


# ==================================================
# Anatomy model training registry.
# ==================================================

anatomy_inventory_path = (
    ANAT / "inventory"
    / "model_inventory.csv"
)

anatomy_dataset_path = (
    ANAT / "inventory"
    / "dataset_inventory.csv"
)

anatomy_inventory = read_csv(
    anatomy_inventory_path
)

anatomy_membership = read_csv(
    anatomy_dataset_path
)

print("\nANATOMY MODEL REGISTRY")

print(

    anatomy_inventory[[

        "model",

        "train_images",

        "valid_images",

        "status"

    ]].to_string(index=False)
)

print("\nANATOMY MEMBERSHIP MODELS")

print(

    anatomy_membership.model

    .value_counts().to_string()
)

print("\nANATOMY MEMBERSHIP SPLITS")

print(

    anatomy_membership.split

    .value_counts().to_string()
)


# ==================================================
# Resolve A5/A6/A7 names conservatively.
# ==================================================

available_models = sorted(
    anatomy_membership.model.unique()
)

selected_anatomy = {}

for code in ["A5", "A6", "A7"]:

    matches = [

        model

        for model in available_models

        if (

            model.upper() == code

            or model.upper().startswith(code+"_")

            or model.upper().startswith(code+" ")

            or model.upper().startswith(code+"-")
        )
    ]

    selected_anatomy[code] = matches

print("\nANATOMY MIX E MODEL RESOLUTION")

print(json.dumps(
    selected_anatomy,
    indent=2
))

resolution_complete = all(

    len(matches) == 1

    for matches in selected_anatomy.values()
)

anatomy_membership["split_normalized"] = (

    anatomy_membership.split.str.strip().str.lower()
)

anatomy_membership["image_sha256"] = (

    anatomy_membership.image_sha256

    .str.strip().str.lower()
)

anatomy_records = []
all_anatomy_train = set()

if resolution_complete:

    for code, matches in selected_anatomy.items():

        model = matches[0]

        subset = anatomy_membership[
            anatomy_membership.model.eq(model)
        ]

        train = subset[
            subset.split_normalized.eq("train")
        ]

        valid = subset[
            subset.split_normalized.isin([
                "val", "valid", "validation"
            ])
        ]

        assert len(train) > 0, model

        train_sha = set(train.image_sha256)
        valid_sha = set(valid.image_sha256)

        train_overlap = digests & train_sha
        valid_overlap = digests & valid_sha

        all_anatomy_train |= train_overlap

        additional[code+"_train_exact"] = (
            additional.sha256.isin(train_sha)
        )

        additional[code+"_own_valid"] = (
            additional.sha256.isin(valid_sha)
        )

        anatomy_records.append({

            "model_code": code,

            "model": model,

            "train_images": len(train),

            "valid_images": len(valid),

            "additional_train_exact":
                len(train_overlap),

            "additional_own_valid":
                len(valid_overlap)
        })

    print("\nANATOMY EXACT TRAIN EXPOSURE")

    print(

        pd.DataFrame(anatomy_records)

        .to_string(index=False)
    )

else:

    print(

        "\nANATOMY MODEL MAPPING UNRESOLVED."

        "\nNo assumptions made about model identity."
    )


# ==================================================
# Existing identity metadata for patient and
# transformed-image overlap verification.
# ==================================================

master_path = (
    EXP / "data/registry_v3"
    / "unified_master_registry_v3.csv"
)

master = read_csv(master_path)

print("\nMASTER IDENTITY REGISTRY")

print("Rows:", len(master))

print("Columns:", list(master.columns))

print("\nADDITIONAL PATIENT METADATA")

for column in [

    "patient_group",

    "global_patient_group",

    "patient_tokens",

    "patient_metadata_available",

    "image_identity"
]:

    if column in additional.columns:

        print(

            column,

            "| nonempty:",

            int(additional[column].ne("").sum())
        )


# ==================================================
# Preliminary exact-hash eligibility.
#
# Does not yet establish absence of transformed
# duplicates or known patient training overlap.
# ==================================================

additional["any_detector_train_exact"] = (

    additional.sha256.isin(all_detector_train)
)

additional["all_selected_detector_own_valid"] = (

    additional.sha256.isin(all_detector_valid)
)

additional["any_anatomy_train_exact"] = (

    additional.sha256.isin(all_anatomy_train)

    if resolution_complete else "UNVERIFIED"
)

additional["exact_hash_audit_pass"] = False

if resolution_complete:

    additional["exact_hash_audit_pass"] = (

        ~additional.any_detector_train_exact

        & ~additional.any_anatomy_train_exact

        & additional.detector_v5_group_valid
    )

additional["full_training_exposure_verified"] = False

additional["eligible_for_extended_zone_evaluation"] = False

print("\nEXACT HASH AUDIT SUMMARY")

print(

    "Any detector TRAIN overlap:",

    len(all_detector_train)
)

print(

    "All four detector own VALID:",

    len(all_detector_valid)
)

print(

    "Any anatomy TRAIN overlap:",

    len(all_anatomy_train)

    if resolution_complete else "UNVERIFIED"
)

print(

    "Preliminary exact-hash eligible:",

    int(additional.exact_hash_audit_pass.sum())
)

print("\nZONE DISTRIBUTION AFTER EXACT AUDIT")

eligible = additional[
    additional.exact_hash_audit_pass
]

if len(eligible):

    print(

        eligible.existing_zone.replace(
            "", "MISSING"
        ).value_counts().to_string()
    )

else:

    print("No confirmed candidates at this stage.")


# ==================================================
# Save audit artifacts.
# ==================================================

manifest_path = OUT / "extended_zone_exposure_manifest.csv"

additional.to_csv(

    manifest_path,

    index=False,

    encoding="utf-8-sig"
)

det_summary_path = OUT / "detector_exposure_summary.csv"

detector_summary.to_csv(

    det_summary_path,

    index=False,

    encoding="utf-8-sig"
)

anat_summary_path = OUT / "anatomy_exposure_summary.csv"

pd.DataFrame(

    anatomy_records,

    columns=[

        "model_code",

        "model",

        "train_images",

        "valid_images",

        "additional_train_exact",

        "additional_own_valid"
    ]

).to_csv(

    anat_summary_path,

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# Final summary.
# ==================================================

report = {

    "status":

        "FUSION_V6_EXTENDED_ZONE_EXACT_EXPOSURE_AUDIT_COMPLETE",

    "additional_positive_images": len(additional),

    "selected_detector_models": len(DETECTORS),

    "selected_anatomy_models_resolved":

        resolution_complete,

    "detector_exact_train_overlap":

        len(all_detector_train),

    "detector_group_valid_images":

        int(additional.detector_v5_group_valid.sum()),

    "all_selected_detector_own_valid":

        len(all_detector_valid),

    "anatomy_exact_train_overlap":

        len(all_anatomy_train)

        if resolution_complete else None,

    "preliminary_exact_hash_eligible":

        int(additional.exact_hash_audit_pass.sum()),

    "detector_identity_audit_inherited":

        True,

    "anatomy_patient_overlap_verified": False,

    "anatomy_transformed_duplicates_verified": False,

    "full_training_exposure_verified": False,

    "eligible_for_extended_zone_evaluation": 0,

    "independent_zone_annotations_verified": False,

    "new_gpu_inference": False,

    "model_weights_modified": False,

    "test_images_used": False,

    "zone_algorithm_optimized": False,

    "candidate_manifest": entry(manifest_path),

    "detector_summary": entry(det_summary_path),

    "anatomy_summary": entry(anat_summary_path),

    "previous_audit": entry(audit_path),

    "source_registries": {

        "detector_links": entry(links_path),

        "detector_membership": entry(membership_path),

        "detector_group_validation": entry(det_valid_path),

        "anatomy_inventory": entry(anatomy_inventory_path),

        "anatomy_membership": entry(anatomy_dataset_path),

        "master_identity_registry": entry(master_path)
    }
}

(OUT / "extended_zone_exposure_report.json").write_text(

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

