import json
from pathlib import Path
from collections import defaultdict

import pandas as pd
import numpy as np

EXP = Path(__file__).resolve().parent

ROOT = EXP / "results/detector_mix_v1"
CLS = EXP / "results/classifier_mix_v1"

IDENT = ROOT / "image_identities"
OUT = ROOT / "visual_duplicate_audit"

OUT.mkdir(parents=True, exist_ok=True)

membership = pd.read_csv(
    ROOT / "annotation_registry/detector_membership_with_reviewed_annotations.csv",
    dtype=str
).fillna("")

identities = pd.read_csv(
    IDENT / "detector_image_identity_registry.csv",
    dtype=str
).fillna("")

detector_fp = pd.read_csv(
    IDENT / "detector_image_fingerprints.csv",
    dtype=str
).fillna("")

classifier_fp = pd.read_csv(
    CLS / "image_fingerprints/image_fingerprints.csv",
    dtype=str
).fillna("")

protected = pd.read_csv(
    CLS / "optimization_validation/protected_test_identities.csv",
    dtype=str
).fillna("")

manual_queue = pd.read_csv(
    CLS / "visual_duplicate_audit/visual_duplicate_review_queue.csv",
    dtype=str
).fillna("")

manual_decisions = pd.read_csv(
    CLS / "duplicate_review/duplicate_decisions.csv",
    dtype=str
).fillna("")

PHASH_THRESHOLD = 8
DHASH_THRESHOLD = 8

print("=" * 80)
print("DETECTOR MIX - VISUAL DUPLICATE AUDIT")
print("=" * 80)

def is_true(value):

    return str(value).strip().lower() in {
        "true", "1", "yes"
    }

def pair_key(a, b):

    return tuple(sorted([a, b]))

def hex_to_int(value):

    value = str(value).strip().lower()

    if value.startswith("0x"):
        value = value[2:]

    return int(value, 16)

def hamming(a, b):

    return (a ^ b).bit_count()

# ==================================================
# Existing classifier duplicate review decisions.
# ==================================================

manual = {}

if {
    "sha256_a", "sha256_b", "decision"
}.issubset(manual_decisions.columns):

    decision_rows = manual_decisions

elif {
    "pair_id", "decision"
}.issubset(manual_decisions.columns):

    decision_rows = manual_queue[[
        "pair_id", "sha256_a", "sha256_b"
    ]].merge(
        manual_decisions[[
            "pair_id", "decision"
        ]],
        on="pair_id",
        how="inner"
    )

else:

    decision_rows = pd.DataFrame(
        columns=[
            "sha256_a",
            "sha256_b",
            "decision"
        ]
    )

for row in decision_rows.itertuples(index=False):

    decision = str(row.decision).strip().upper()

    if decision in {
        "DUPLICATE", "DIFFERENT", "UNCERTAIN"
    }:

        manual[
            pair_key(row.sha256_a, row.sha256_b)
        ] = decision

print(
    "Previous manual decisions:",
    len(manual)
)

# ==================================================
# Merge existing perceptual fingerprints.
# Do not open any image files.
# ==================================================

fp = {}

for row in classifier_fp.itertuples(index=False):

    if row.status != "VERIFIED":
        continue

    if row.expected_sha256 != row.actual_sha256:
        continue

    if not row.phash or not row.dhash:
        continue

    fp[row.expected_sha256] = {
        "phash": hex_to_int(row.phash),
        "dhash": hex_to_int(row.dhash),
        "source": "CLASSIFIER_CACHE",
        "image_path": row.image_path
    }

for row in detector_fp.itertuples(index=False):

    if row.status != "VERIFIED":
        continue

    if not row.phash or not row.dhash:
        continue

    fp[row.sha256] = {
        "phash": hex_to_int(row.phash),
        "dhash": hex_to_int(row.dhash),
        "source": "DETECTOR_CACHE",
        "image_path": row.image_path
    }

protected_sets = defaultdict(set)

for row in protected.itertuples(index=False):

    protected_sets[row.sha256].add(
        row.test_set
    )

protected_hashes = set(protected_sets)

protected_available = (
    protected_hashes & set(fp)
)

protected_missing = (
    protected_hashes - set(fp)
)

print(
    "Available protected fingerprints:",
    len(protected_available)
)

print(
    "Missing protected fingerprints:",
    len(protected_missing)
)

# ==================================================
# Image identity and membership registry.
# ==================================================

id_map = identities.set_index(
    "sha256"
).to_dict("index")

train_sets = defaultdict(set)
valid_sets = defaultdict(set)
labels = defaultdict(set)

for row in membership.itertuples(index=False):

    if row.split == "TRAIN":

        train_sets[row.sha256].add(
            row.dataset_name
        )

    elif row.split == "VALID":

        valid_sets[row.sha256].add(
            row.dataset_name
        )

    labels[row.sha256].add(
        row.class_id
    )

detector_hashes = set(
    membership.sha256
)

detector_available = (
    detector_hashes & set(fp)
)

valid_available = (
    set(valid_sets) & set(fp)
)

comparison_hashes = sorted(
    detector_available
    | protected_available
)

print(
    "Detector fingerprints available:",
    len(detector_available)
)

print(
    "VALID fingerprints available:",
    len(valid_available)
)

print(
    "Total comparison fingerprints:",
    len(comparison_hashes)
)

# ==================================================
# Compare relevant pairs.
# ==================================================

records = []
seen = set()

for i, a in enumerate(
    comparison_hashes, 1
):

    for b in comparison_hashes[i:]:

        if a == b:
            continue

        # Relevant comparisons:
        # VALID against TRAIN
        # VALID against VALID
        # Detector against protected TEST.

        train_valid = bool(
            (valid_sets[a] and train_sets[b])
            or
            (valid_sets[b] and train_sets[a])
        )

        valid_valid = bool(
            valid_sets[a] and valid_sets[b]
        )

        detector_test = bool(
            (
                a in detector_hashes
                and b in protected_hashes
            )
            or
            (
                b in detector_hashes
                and a in protected_hashes
            )
        )

        if not (
            train_valid
            or valid_valid
            or detector_test
        ):
            continue

        # Pure TEST-to-TEST pairs are not relevant.

        if (
            a in protected_hashes
            and b in protected_hashes
        ):
            continue

        pa = fp[a]
        pb = fp[b]

        pdist = hamming(
            pa["phash"],
            pb["phash"]
        )

        if pdist > PHASH_THRESHOLD:
            continue

        ddist = hamming(
            pa["dhash"],
            pb["dhash"]
        )

        if ddist > DHASH_THRESHOLD:
            continue

        key = pair_key(a, b)

        if key in seen:
            continue

        seen.add(key)

        previous = manual.get(
            key, ""
        )

        ia = id_map.get(a, {})
        ib = id_map.get(b, {})

        identity_a = ia.get(
            "image_identity", a
        )

        identity_b = ib.get(
            "image_identity", b
        )

        same_identity = (
            identity_a == identity_b
        )

        test_related = (
            detector_test
            or is_true(
                ia.get(
                    "blocked_from_optimization",
                    False
                )
            )
            or is_true(
                ib.get(
                    "blocked_from_optimization",
                    False
                )
            )
        )

        if same_identity:

            status = "KNOWN_SAME_IDENTITY"

        elif previous == "DUPLICATE":

            status = "PREVIOUS_CONFIRMED_DUPLICATE"

        elif previous == "DIFFERENT":

            status = "PREVIOUS_CONFIRMED_DIFFERENT"

        elif test_related:

            status = "PROTECTED_SUSPECTED_DUPLICATE"

        else:

            status = "MANUAL_REVIEW_REQUIRED"

        records.append({
            "sha256_a": a,
            "sha256_b": b,

            "image_a": pa["image_path"],
            "image_b": pb["image_path"],

            "phash_distance": pdist,
            "dhash_distance": ddist,

            "train_valid": train_valid,
            "valid_valid": valid_valid,
            "detector_test": detector_test,

            "same_known_identity": same_identity,

            "train_datasets_a": ";".join(
                sorted(train_sets[a])
            ),

            "train_datasets_b": ";".join(
                sorted(train_sets[b])
            ),

            "valid_datasets_a": ";".join(
                sorted(valid_sets[a])
            ),

            "valid_datasets_b": ";".join(
                sorted(valid_sets[b])
            ),

            "protected_test_sets_a": ";".join(
                sorted(protected_sets[a])
            ),

            "protected_test_sets_b": ";".join(
                sorted(protected_sets[b])
            ),

            "protected_related": test_related,

            "previous_decision": previous,
            "status": status
        })

    if i % 1000 == 0:

        print(
            f"Compared: {i}/{len(comparison_hashes)}",
            flush=True
        )

columns = [
    "sha256_a", "sha256_b",
    "image_a", "image_b",
    "phash_distance", "dhash_distance",
    "train_valid", "valid_valid",
    "detector_test", "same_known_identity",
    "train_datasets_a", "train_datasets_b",
    "valid_datasets_a", "valid_datasets_b",
    "protected_test_sets_a",
    "protected_test_sets_b",
    "protected_related",
    "previous_decision", "status"
]

pairs = pd.DataFrame(
    records,
    columns=columns
)

pairs.insert(
    0,
    "pair_id",
    [
        f"DET_DUP_{i:04d}"
        for i in range(1, len(pairs) + 1)
    ]
)

pairs.to_csv(
    OUT / "all_visual_duplicate_candidates.csv",
    index=False,
    encoding="utf-8-sig"
)

review = pairs[
    pairs.status == "MANUAL_REVIEW_REQUIRED"
].copy()

protected_pairs = pairs[
    pairs.status == "PROTECTED_SUSPECTED_DUPLICATE"
].copy()

review.to_csv(
    OUT / "manual_review_queue.csv",
    index=False,
    encoding="utf-8-sig"
)

protected_pairs.to_csv(
    OUT / "protected_suspected_duplicates.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Protected fingerprint coverage.
# ==================================================

coverage = []

for test_set, frame in protected.groupby("test_set"):

    hashes = set(frame.sha256)

    coverage.append({
        "test_set": test_set,
        "images": len(hashes),
        "available": len(hashes & set(fp)),
        "missing": len(hashes - set(fp))
    })

coverage = pd.DataFrame(coverage)

coverage.to_csv(
    OUT / "protected_fingerprint_coverage.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nVISUAL DUPLICATE SUMMARY")

if len(pairs):

    print(
        pairs.groupby("status")
        .size()
        .rename("pairs")
        .to_string()
    )

else:

    print("No candidate pairs.")

print("\nPROTECTED FINGERPRINT COVERAGE")

print(coverage.to_string(index=False))

report = {
    "status": "VISUAL_DUPLICATE_SEARCH_COMPLETED",

    "detector_unique_images":
        len(detector_hashes),

    "detector_fingerprints_available":
        len(detector_available),

    "comparison_fingerprints":
        len(comparison_hashes),

    "phash_threshold": PHASH_THRESHOLD,
    "dhash_threshold": DHASH_THRESHOLD,

    "candidate_pairs": len(pairs),

    "previous_manual_decisions_loaded":
        len(manual),

    "known_identity_pairs": int(
        (
            pairs.status
            == "KNOWN_SAME_IDENTITY"
        ).sum()
    ),

    "previous_confirmed_duplicates": int(
        (
            pairs.status
            == "PREVIOUS_CONFIRMED_DUPLICATE"
        ).sum()
    ),

    "previous_confirmed_different": int(
        (
            pairs.status
            == "PREVIOUS_CONFIRMED_DIFFERENT"
        ).sum()
    ),

    "new_manual_review_pairs":
        len(review),

    "protected_suspected_pairs":
        len(protected_pairs),

    "protected_unique_images":
        len(protected_hashes),

    "protected_fingerprints_available":
        len(protected_available),

    "protected_fingerprints_missing":
        len(protected_missing),

    "full_protected_visual_audit_completed":
        len(protected_missing) == 0,

    "new_image_files_opened": False,

    "original_files_modified": False,

    "test_datasets_modified": False,

    "new_training_performed": False,

    "new_inference_performed": False
}

(OUT / "visual_duplicate_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

