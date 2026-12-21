import json
from pathlib import Path
from collections import defaultdict

import pandas as pd

EXP = Path(__file__).resolve().parent

ROOT = EXP / "results/detector_mix_v1"
CLS = EXP / "results/classifier_mix_v1"

IDENT = ROOT / "image_identities"
OUT = ROOT / "patient_conflict_audit"

OUT.mkdir(parents=True, exist_ok=True)

membership = pd.read_csv(
    ROOT / "annotation_registry/detector_membership_with_reviewed_annotations.csv",
    dtype=str
).fillna("")

identities = pd.read_csv(
    IDENT / "detector_image_identity_registry.csv",
    dtype=str
).fillna("")

protected = pd.read_csv(
    CLS / "optimization_validation/protected_test_identities.csv",
    dtype=str
).fillna("")

classifier = pd.read_csv(
    CLS / "validation_final/final_image_identity_map.csv",
    dtype=str
).fillna("")

def tokens(value):
    return {
        x.strip().lower()
        for x in str(value).split(";")
        if x.strip()
    }

def shortened(value, size=75):

    value = str(value).replace("\\", "/")

    if len(value) <= size:
        return value

    return "..." + value[-size:]

print("=" * 80)
print("DETECTOR MIX - TARGETED PATIENT CONFLICT AUDIT")
print("=" * 80)

# ==================================================
# Patient identity evidence.
# ==================================================

patient_map = defaultdict(set)

for row in identities.itertuples(index=False):

    for patient in tokens(row.patients):

        patient_map[patient].add(row.sha256)

protected_patient_map = defaultdict(list)

for row in protected.itertuples(index=False):

    for patient in tokens(row.patients):

        protected_patient_map[patient].append({
            "test_set": row.test_set,
            "sha256": row.sha256,
            "image_identity": row.image_identity,
            "original_patient_tokens": row.patients
        })

# ==================================================
# V4/V5 patient-only overlaps.
# ==================================================

joined = membership.merge(
    identities[[
        "sha256",
        "image_identity",
        "patients",
        "protected_identity_tests",
        "protected_patient_tests",
        "multiple_patient_tokens"
    ]],
    on="sha256",
    how="left",
    validate="many_to_one"
).fillna("")

modern = joined[
    joined.dataset_name.isin([
        "detection_v4_mixed_v1",
        "detection_v5_mixed_v1"
    ])
]

records = []

for row in modern.itertuples(index=False):

    for test_set in ["TEST212", "TEST515"]:

        if test_set not in tokens(
            row.protected_patient_tests
        ) and test_set.lower() not in tokens(
            row.protected_patient_tests
        ):
            continue

        for patient in tokens(row.patients):

            for test in protected_patient_map[patient]:

                if test["test_set"] != test_set:
                    continue

                records.append({
                    "dataset_name": row.dataset_name,
                    "split": row.split,
                    "test_set": test_set,
                    "matched_patient": patient,

                    "detector_sha256": row.sha256,
                    "test_sha256": test["sha256"],

                    "exact_image_match":
                        row.sha256 == test["sha256"],

                    "same_known_image_identity":
                        row.image_identity
                        == test["image_identity"],

                    "detector_source": row.source,

                    "detector_original_patient":
                        row.patient_id,

                    "detector_normalized_patients":
                        row.patients,

                    "test_patient_tokens":
                        test["original_patient_tokens"],

                    "detector_original_reference":
                        row.original_image_reference,

                    "multiple_patient_tokens":
                        row.multiple_patient_tokens,

                    "detector_image_path":
                        row.image_path
                })

columns = [
    "dataset_name", "split", "test_set",
    "matched_patient", "detector_sha256",
    "test_sha256", "exact_image_match",
    "same_known_image_identity", "detector_source",
    "detector_original_patient",
    "detector_normalized_patients",
    "test_patient_tokens",
    "detector_original_reference",
    "multiple_patient_tokens",
    "detector_image_path"
]

overlaps = pd.DataFrame(
    records,
    columns=columns
).drop_duplicates()

overlaps.to_csv(
    OUT / "modern_detector_patient_overlaps.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nV4/V5 PATIENT OVERLAPS")

if not overlaps.empty:

    summary = overlaps.groupby([
        "dataset_name",
        "split",
        "test_set"
    ]).agg(
        detector_images=(
            "detector_sha256", "nunique"
        ),
        protected_test_images=(
            "test_sha256", "nunique"
        ),
        patients=(
            "matched_patient", "nunique"
        )
    ).reset_index()

    print(summary.to_string(index=False))

    print("\nMATCHED PATIENT IDENTIFIERS")

    detail = overlaps[[
        "dataset_name",
        "split",
        "test_set",
        "matched_patient",
        "detector_source",
        "detector_original_patient",
        "detector_original_reference"
    ]].drop_duplicates().copy()

    detail["detector_original_reference"] = (
        detail.detector_original_reference.apply(
            shortened
        )
    )

    print(detail.to_string(index=False))

else:

    print("None")

# ==================================================
# Images with multiple patient tokens.
# ==================================================

multiple = identities[
    identities.multiple_patient_tokens.str.lower()
    == "true"
].copy()

multiple.to_csv(
    OUT / "multiple_patient_identity_tokens.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nIMAGES WITH MULTIPLE PATIENT TOKENS")

print(
    multiple[[
        "sha256",
        "patients",
        "protected_test_sets"
    ]].to_string(index=False)
)

evidence = membership[
    membership.sha256.isin(multiple.sha256)
][[
    "sha256",
    "dataset_name",
    "split",
    "source",
    "patient_id",
    "original_image_reference"
]].copy()

evidence.to_csv(
    OUT / "multiple_patient_membership_evidence.csv",
    index=False,
    encoding="utf-8-sig"
)

classifier[
    classifier.sha256.isin(multiple.sha256)
].to_csv(
    OUT / "multiple_patient_classifier_evidence.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Identify protected fingerprint availability.
# No image files are opened.
# ==================================================

cache = pd.read_csv(
    CLS / "image_fingerprints/image_fingerprints.csv",
    dtype=str
).fillna("")

available = cache[
    (cache.status == "VERIFIED")
    & (cache.expected_sha256 == cache.actual_sha256)
    & (cache.phash != "")
    & (cache.dhash != "")
]

available_hashes = set(
    available.expected_sha256
)

print("\nPROTECTED TEST FINGERPRINT COVERAGE")

coverage = []

for test_set, frame in protected.groupby(
    "test_set"
):

    hashes = set(frame.sha256)

    coverage.append({
        "test_set": test_set,
        "protected_images": len(hashes),
        "cached_fingerprints": len(
            hashes & available_hashes
        ),
        "missing_fingerprints": len(
            hashes - available_hashes
        )
    })

coverage = pd.DataFrame(coverage)

print(coverage.to_string(index=False))

coverage.to_csv(
    OUT / "protected_fingerprint_coverage.csv",
    index=False,
    encoding="utf-8-sig"
)

report = {
    "status": "TARGETED_PATIENT_AUDIT_COMPLETED",
    "modern_patient_overlap_records": len(overlaps),
    "modern_affected_detector_images":
        int(overlaps.detector_sha256.nunique()),
    "modern_affected_test_images":
        int(overlaps.test_sha256.nunique()),
    "matched_patient_identifiers":
        int(overlaps.matched_patient.nunique()),
    "multiple_patient_token_images": len(multiple),
    "patient_conflicts_resolved": False,
    "protected_visual_duplicate_audit_completed": False,
    "new_image_files_opened": False,
    "original_files_modified": False,
    "new_inference_performed": False,
    "new_training_performed": False
}

(OUT / "patient_conflict_audit_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

