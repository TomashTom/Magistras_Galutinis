import json
import re
from pathlib import Path
from collections import defaultdict

import pandas as pd

EXP = Path(__file__).resolve().parent

ROOT = EXP / "results/detector_mix_v1"
CLS = EXP / "results/classifier_mix_v1"
OUT = ROOT / "image_identities"

membership = pd.read_csv(
    ROOT / "annotation_registry/detector_membership_with_reviewed_annotations.csv"
).fillna("")

fingerprints = pd.read_csv(
    OUT / "detector_image_fingerprints.csv",
    dtype=str
).fillna("")

classifier = pd.read_csv(
    CLS / "validation_final/final_image_identity_map.csv"
).fillna("")

protected = pd.read_csv(
    CLS / "optimization_validation/protected_test_identities.csv"
).fillna("")

alias = pd.read_csv(
    OUT / "v3_protected_identity_alias.csv"
).fillna("")

assert len(membership) == 18113
assert len(fingerprints) == 6379
assert fingerprints.sha256.is_unique

print("=" * 75)
print("DETECTOR MIX - IMAGE AND PATIENT IDENTITY REGISTRY")
print("=" * 75)

# ==================================================
# Union-find identity registry.
# ==================================================

parent = {}

def find(x):

    if x not in parent:
        parent[x] = x

    if parent[x] != x:
        parent[x] = find(parent[x])

    return parent[x]

def union(a, b):

    a = find(a)
    b = find(b)

    if a != b:

        parent[max(a, b)] = min(a, b)

def normalize_source(source):

    s = str(source).strip().lower()

    if "mura" in s:
        return "mura"

    if "pedia" in s:
        return "pediashf"

    if "bonefract" in s:
        return "bonefract"

    if "mendeley" in s:
        return "mendeley"

    if "fracatlas" in s:
        return "fracatlas"

    return ""

def patient_tokens(value, source=""):

    result = set()

    for item in str(value).split(";"):

        item = item.strip().lower()

        if not item:
            continue

        if any(
            x in item for x in [
                "unknown", "nan", "null", "none"
            ]
        ):
            continue

        match = re.search(
            r"patient\d+", item
        )

        if match:

            result.add(
                "mura:" + match.group(0)
            )

            continue

        if re.fullmatch(
            r"[a-f0-9]{64}", item
        ):
            continue

        if ":" in item:

            prefix, token = item.split(":", 1)

            normalized = normalize_source(prefix)

            if normalized and token:

                if not re.fullmatch(
                    r"[a-f0-9]{64}", token
                ):
                    result.add(
                        normalized + ":" + token
                    )

            continue

        src = normalize_source(source)

        if src and re.fullmatch(
            r"(?:patient|subject|pid)[_-]?\d+",
            item
        ):

            result.add(
                src + ":" + item
            )

    return result

# ==================================================
# Register all image identities.
# ==================================================

for digest in membership.sha256.unique():
    find(digest)

for row in classifier.itertuples(index=False):

    find(row.sha256)

    if row.image_identity:

        union(
            row.sha256,
            str(row.image_identity)
        )

for row in protected.itertuples(index=False):

    find(row.sha256)

    if row.image_identity:

        union(
            row.sha256,
            str(row.image_identity)
        )

for row in alias.itertuples(index=False):

    union(
        row.sha256_a,
        row.sha256_b
    )

# ==================================================
# Exact pixel matches within detector fingerprints.
# ==================================================

verified = fingerprints[
    fingerprints.status == "VERIFIED"
].copy()

pixel_groups = verified[
    verified.pixel_sha256 != ""
].groupby([
    "pixel_sha256",
    "width",
    "height"
])

pixel_duplicate_groups = 0

for _, frame in pixel_groups:

    if len(frame) < 2:
        continue

    pixel_duplicate_groups += 1

    digests = frame.sha256.tolist()

    for digest in digests[1:]:

        union(digests[0], digest)

# ==================================================
# Patient evidence and protected TEST membership.
# ==================================================

patient_evidence = defaultdict(set)
protected_sets = defaultdict(set)

for row in classifier.itertuples(index=False):

    identity = find(row.sha256)

    patient_evidence[identity].update(
        patient_tokens(row.patients)
    )

for row in protected.itertuples(index=False):

    identity = find(row.sha256)

    protected_sets[identity].add(
        row.test_set
    )

    patient_evidence[identity].update(
        patient_tokens(row.patients)
    )

for row in membership.itertuples(index=False):

    identity = find(row.sha256)

    patient_evidence[identity].update(
        patient_tokens(
            row.patient_id,
            row.source
        )
    )

    for reference in [
        row.original_image_reference,
        row.image_path
    ]:

        match = re.search(
            r"(?i)patient\d+",
            str(reference)
        )

        if match:

            patient_evidence[identity].add(
                "mura:" + match.group(0).lower()
            )

protected_patients = defaultdict(set)

for identity, test_sets in protected_sets.items():

    for patient in patient_evidence[identity]:

        protected_patients[patient].update(
            test_sets
        )

# ==================================================
# Final identity table for detector images.
# ==================================================

records = []

exact_protected = set(protected.sha256)

for digest, frame in membership.groupby("sha256"):

    identity = find(digest)

    patients = patient_evidence[identity]

    identity_tests = protected_sets[identity]

    patient_tests = set()

    for patient in patients:

        patient_tests.update(
            protected_patients[patient]
        )

    blocked = bool(
        identity_tests or patient_tests
    )

    reasons = []

    if digest in exact_protected:
        reasons.append("EXACT_TEST_SHA256")

    if identity_tests and digest not in exact_protected:
        reasons.append("PROTECTED_IMAGE_IDENTITY")

    if patient_tests:
        reasons.append("PROTECTED_PATIENT")

    records.append({
        "sha256": digest,

        "image_identity": identity,

        "patients": ";".join(
            sorted(patients)
        ),

        "patient_known": bool(patients),

        "multiple_patient_tokens":
            len(patients) > 1,

        "dataset_memberships": len(frame),

        "dataset_count":
            frame.dataset_name.nunique(),

        "appears_in_train": bool(
            (frame.split == "TRAIN").any()
        ),

        "appears_in_valid": bool(
            (frame.split == "VALID").any()
        ),

        "exact_protected_test":
            digest in exact_protected,

        "protected_identity_tests":
            ";".join(sorted(identity_tests)),

        "protected_patient_tests":
            ";".join(sorted(patient_tests)),

        "protected_test_sets":
            ";".join(
                sorted(
                    identity_tests | patient_tests
                )
            ),

        "blocked_from_optimization": blocked,

        "exclusion_reasons":
            ";".join(reasons)
    })

identities = pd.DataFrame(records)

assert len(identities) == 6379

identities.to_csv(
    OUT / "detector_image_identity_registry.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nPATIENT IDENTITY COVERAGE")

print(
    identities.groupby([
        "patient_known",
        "multiple_patient_tokens"
    ]).size().rename("images")
    .reset_index()
    .to_string(index=False)
)

print("\nPROTECTED IDENTITY EXCLUSIONS")

blocked = identities[
    identities.blocked_from_optimization
]

print(
    blocked.groupby("exclusion_reasons")
    .size().rename("images")
    .to_string()
)

blocked.to_csv(
    OUT / "protected_detector_exclusions.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Dataset-level protected TEST exposure.
# ==================================================

joined = membership.merge(
    identities,
    on="sha256",
    how="left",
    validate="many_to_one",
    suffixes=("", "_identity")
)

exposure = []

for (dataset, split), frame in joined.groupby([
    "dataset_name", "split"
]):

    for test_set in sorted(
        protected.test_set.unique()
    ):

        exact = frame.sha256.isin(
            protected[
                protected.test_set == test_set
            ].sha256
        )

        identity_match = frame[
            "protected_identity_tests"
        ].apply(
            lambda x: test_set in x.split(";")
        )

        patient_match = frame[
            "protected_patient_tests"
        ].apply(
            lambda x: test_set in x.split(";")
        )

        exposure.append({
            "dataset_name": dataset,
            "split": split,
            "test_set": test_set,
            "images": len(frame),
            "exact_overlap": int(exact.sum()),
            "identity_overlap": int(
                identity_match.sum()
            ),
            "patient_overlap": int(
                patient_match.sum()
            ),
            "total_related_images": int(
                (
                    exact
                    | identity_match
                    | patient_match
                ).sum()
            )
        })

exposure = pd.DataFrame(exposure)

exposure.to_csv(
    OUT / "detector_dataset_test_exposure.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nDATASET TEST EXPOSURE")

print(
    exposure[
        exposure.total_related_images > 0
    ].to_string(index=False)
)

# ==================================================
# Check that the V3 protected alias is retained.
# ==================================================

for row in alias.itertuples(index=False):

    assert find(row.sha256_a) == find(row.sha256_b)

    assert protected_sets[
        find(row.sha256_a)
    ]

    actual = identities[
        identities.sha256 == row.sha256_b
    ]

    assert len(actual) == 1

    assert bool(
        actual.iloc[0].blocked_from_optimization
    )

report = {
    "status": "DETECTOR_IDENTITY_REGISTRY_PREPARED",

    "detector_unique_sha256": len(identities),

    "unique_detector_image_identities": int(
        identities.image_identity.nunique()
    ),

    "exact_pixel_duplicate_groups":
        pixel_duplicate_groups,

    "known_patient_images": int(
        identities.patient_known.sum()
    ),

    "unknown_patient_images": int(
        (~identities.patient_known).sum()
    ),

    "multiple_patient_token_images": int(
        identities.multiple_patient_tokens.sum()
    ),

    "exact_protected_test_images": int(
        identities.exact_protected_test.sum()
    ),

    "protected_identity_or_patient_images": int(
        identities.blocked_from_optimization.sum()
    ),

    "protected_valid_candidates_excluded": int(
        (
            identities.blocked_from_optimization
            & identities.appears_in_valid
        ).sum()
    ),

    "v3_protected_alias_verified": True,

    "classifier_confirmed_identities_reused": True,

    "existing_fingerprints_preserved": len(fingerprints),

    "new_image_files_opened": False,

    "protected_visual_duplicate_search_completed": False,

    "patient_independence_fully_verified": False,

    "original_files_modified": False,

    "new_training_performed": False,

    "new_inference_performed": False
}

(OUT / "detector_identity_registry_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

