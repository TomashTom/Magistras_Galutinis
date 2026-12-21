import json
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent

ROOT = EXP / "results/detector_mix_v1"
CLS = EXP / "results/classifier_mix_v1"

OUT = ROOT / "image_identities"

OLD_SHA = (
    "f87c58c3a508048da4dc3b75fa56fa91731752d26c426bd312347b1f60cfdcf2"
)

NEW_SHA = (
    "e057aed72cdec6da159361728a2529c9f4ea577b489410a7c34108e675845e32"
)

protected = pd.read_csv(
    CLS / "optimization_validation/protected_test_identities.csv"
).fillna("")

membership = pd.read_csv(
    ROOT / "annotation_registry/detector_membership_with_reviewed_annotations.csv"
).fillna("")

links = pd.read_csv(
    ROOT / "dataset_membership/complete_detector_dataset_links.csv"
).fillna("")

fingerprints = pd.read_csv(
    OUT / "detector_image_fingerprints.csv"
).fillna("")

discrepancy = json.loads(
    (
        ROOT / "annotation_registry/v3_manifest_discrepancy.json"
    ).read_text(encoding="utf-8")
)

assert len(fingerprints) == 6379
assert fingerprints.sha256.is_unique

print("=" * 75)
print("DETECTOR MIX - PROTECTED V3 IDENTITY AUDIT")
print("=" * 75)

hashes = {OLD_SHA, NEW_SHA}

protected_matches = protected[
    protected.sha256.isin(hashes)
].copy()

print("\nPROTECTED TEST MEMBERSHIP")

print(
    protected_matches[[
        "test_set",
        "sha256",
        "patient_known"
    ]].to_string(index=False)
)

print("\nDETECTOR DATASET MEMBERSHIP")

matches = membership[
    membership.sha256.isin(hashes)
].copy()

print(
    matches[[
        "dataset_name",
        "split",
        "sha256",
        "class_id"
    ]].to_string(index=False)
)

train_datasets = set(
    matches[
        matches.split == "TRAIN"
    ].dataset_name
)

valid_datasets = set(
    matches[
        matches.split == "VALID"
    ].dataset_name
)

affected_train = links[
    links.dataset_name.isin(train_datasets)
].copy()

affected_valid = links[
    links.dataset_name.isin(valid_datasets)
].copy()

print("\nAFFECTED DETECTORS - TRAIN")

print(
    affected_train[[
        "model_id",
        "architecture_family",
        "dataset_name"
    ]].to_string(index=False)
)

print("\nAFFECTED DETECTORS - VALID")

print(
    affected_valid[[
        "model_id",
        "architecture_family",
        "dataset_name"
    ]].to_string(index=False)
)

# Conservative alias for leakage prevention.
# This does not claim cryptographic equality.

assert discrepancy["same_dimensions"]
assert discrepancy["original_matches_manifest"]
assert discrepancy["actual_dataset_sha256"] == NEW_SHA

alias = pd.DataFrame([{
    "sha256_a": OLD_SHA,
    "sha256_b": NEW_SHA,
    "identity_relation": "CONSERVATIVE_SAME_IMAGE",
    "evidence": "SOURCE_PROVENANCE_AND_PRIOR_PIXEL_COMPARISON",
    "pixel_mae": discrepancy["pixel_mae"],
    "pixel_rmse": discrepancy["pixel_rmse"],
    "changed_pixels_percent":
        discrepancy["changed_pixels_percent"],
    "exact_file_match": False,
    "exclude_both_from_optimization": True,
    "protected_test_sets": ";".join(
        sorted(set(protected_matches.test_set))
    )
}])

alias.to_csv(
    OUT / "v3_protected_identity_alias.csv",
    index=False,
    encoding="utf-8-sig"
)

affected_train.to_csv(
    OUT / "v3_protected_train_exposure.csv",
    index=False,
    encoding="utf-8-sig"
)

affected_valid.to_csv(
    OUT / "v3_protected_valid_exposure.csv",
    index=False,
    encoding="utf-8-sig"
)

protected_matches.to_csv(
    OUT / "v3_protected_test_membership.csv",
    index=False,
    encoding="utf-8-sig"
)

matches.to_csv(
    OUT / "v3_identity_dataset_membership.csv",
    index=False,
    encoding="utf-8-sig"
)

report = {
    "status": "PROTECTED_IDENTITY_ALIAS_REGISTERED",

    "protected_test_sets": sorted(
        set(protected_matches.test_set)
    ),

    "original_sha_is_protected":
        OLD_SHA in set(protected.sha256),

    "modified_sha_is_protected":
        NEW_SHA in set(protected.sha256),

    "both_hashes_excluded_from_optimization": True,

    "affected_train_datasets":
        sorted(train_datasets),

    "affected_valid_datasets":
        sorted(valid_datasets),

    "affected_train_models":
        int(affected_train.model_id.nunique()),

    "affected_valid_models":
        int(affected_valid.model_id.nunique()),

    "existing_fingerprints_preserved":
        len(fingerprints),

    "fingerprint_recalculation_required": False,

    "test_images_opened_by_this_script": False,

    "original_files_modified": False,
    "manifest_modified": False,
    "model_weights_modified": False
}

(
    OUT / "v3_protected_identity_report.json"
).write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

