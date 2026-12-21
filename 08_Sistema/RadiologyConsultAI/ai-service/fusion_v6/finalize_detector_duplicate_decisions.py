import json
from pathlib import Path
from collections import defaultdict

import pandas as pd

EXP = Path(__file__).resolve().parent

ROOT = EXP / "results/detector_mix_v1"
CLS = EXP / "results/classifier_mix_v1"

VIS = ROOT / "protected_visual_audit_final"
IDENT = ROOT / "image_identities"

OUT = ROOT / "duplicate_decisions_final"
OUT.mkdir(parents=True, exist_ok=True)

pairs = pd.read_csv(
    VIS / "final_protected_visual_pairs.csv",
    dtype=str
).fillna("")

decisions = pd.read_csv(
    VIS / "protected_manual_duplicate_decisions.csv",
    dtype=str
).fillna("")

identities = pd.read_csv(
    IDENT / "detector_image_identity_registry.csv",
    dtype=str
).fillna("")

membership = pd.read_csv(
    ROOT / "annotation_registry/detector_membership_with_reviewed_annotations.csv",
    dtype=str
).fillna("")

protected = pd.read_csv(
    CLS / "optimization_validation/protected_test_identities.csv",
    dtype=str
).fillna("")

classifier_links = pd.read_csv(
    CLS / "dataset_links_final/final_model_dataset_links.csv",
    dtype=str
).fillna("")

detector_links = pd.read_csv(
    ROOT / "dataset_membership/complete_detector_dataset_links.csv",
    dtype=str
).fillna("")

assert len(decisions) == 28
assert decisions.final_pair_id.is_unique
assert (decisions.decision == "DUPLICATE").sum() == 1
assert (decisions.decision == "DIFFERENT").sum() == 27

print("=" * 80)
print("DETECTOR MIX - FINAL DUPLICATE DECISIONS")
print("=" * 80)

# ==================================================
# Attach all manual decisions.
# ==================================================

decision_map = decisions.set_index(
    "final_pair_id"
).decision.to_dict()

pairs["final_decision"] = pairs.apply(
    lambda r: decision_map.get(
        r.final_pair_id,
        (
            "DUPLICATE"
            if r.status in {
                "KNOWN_SAME_IDENTITY",
                "PREVIOUS_CONFIRMED_DUPLICATE"
            }
            else "DIFFERENT"
            if r.status == "PREVIOUS_CONFIRMED_DIFFERENT"
            else "UNRESOLVED"
        )
    ),
    axis=1
)

assert not (
    pairs.final_decision == "UNRESOLVED"
).any()

pairs.to_csv(
    OUT / "final_protected_duplicate_decisions.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nFINAL PAIR DECISIONS")

print(
    pairs.groupby("final_decision")
    .size().rename("pairs").to_string()
)

confirmed = decisions[
    decisions.decision == "DUPLICATE"
].copy()

assert len(confirmed) == 1

row = confirmed.iloc[0]

a = row.sha256_a
b = row.sha256_b

print("\nNEW CONFIRMED DUPLICATE")
print("Pair:", row.final_pair_id)
print("Previous pair:", row.previous_pair_id)
print("SHA256 A:", a)
print("SHA256 B:", b)
print("SSIM:", row.ssim_512)

# ==================================================
# Locate protected TEST membership.
# ==================================================

test_matches = protected[
    protected.sha256.isin([a, b])
].copy()

assert not test_matches.empty

print("\nPROTECTED TEST MEMBERSHIP")

print(
    test_matches[[
        "test_set",
        "sha256",
        "patient_known"
    ]].to_string(index=False)
)

test_matches.to_csv(
    OUT / "confirmed_duplicate_test_membership.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Detector training exposure.
# ==================================================

det_matches = membership[
    membership.sha256.isin([a, b])
].copy()

print("\nDETECTOR DATASET EXPOSURE")

print(
    det_matches[[
        "dataset_name",
        "split",
        "sha256",
        "source"
    ]].to_string(index=False)
)

det_matches.to_csv(
    OUT / "confirmed_duplicate_detector_membership.csv",
    index=False,
    encoding="utf-8-sig"
)

det_train_datasets = set(
    det_matches[
        det_matches.split == "TRAIN"
    ].dataset_name
)

det_train_models = detector_links[
    detector_links.dataset_name.isin(
        det_train_datasets
    )
].copy()

print("\nAFFECTED DETECTORS - TRAIN")

print(
    det_train_models[[
        "model_id",
        "dataset_name"
    ]].to_string(index=False)
)

det_train_models.to_csv(
    OUT / "confirmed_duplicate_detector_models.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Classifier TRAIN/VALID exposure.
# Read identity columns only.
# ==================================================

manifest_cache = {}
classifier_matches = []

for link in classifier_links.itertuples(
    index=False
):

    path = Path(link.csv_path)

    if not path.is_absolute():
        candidates = [
            EXP.parent / path,
            EXP / path
        ]

        path = next(
            (
                p for p in candidates
                if p.is_file()
            ),
            path
        )

    path = path.resolve()

    assert path.is_file(), path

    if path not in manifest_cache:

        frame = pd.read_csv(
            path,
            usecols=["sha256"],
            dtype=str
        ).fillna("")

        manifest_cache[path] = set(
            frame.sha256
        )

    overlap = (
        manifest_cache[path] & {a, b}
    )

    for digest in sorted(overlap):

        classifier_matches.append({
            "model_id": link.model_id,
            "group": link.group,
            "architecture": link.architecture,
            "split": link.split,
            "sha256": digest,
            "manifest": str(path)
        })

classifier_matches = pd.DataFrame(
    classifier_matches,
    columns=[
        "model_id",
        "group",
        "architecture",
        "split",
        "sha256",
        "manifest"
    ]
)

classifier_matches.to_csv(
    OUT / "confirmed_duplicate_classifier_exposure.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nCLASSIFIER EXPOSURE")

if len(classifier_matches):

    print(
        classifier_matches[[
            "model_id",
            "group",
            "split",
            "sha256"
        ]].to_string(index=False)
    )

    print("\nCLASSIFIER EXPOSURE SUMMARY")

    print(
        classifier_matches.groupby([
            "group",
            "split"
        ]).model_id.nunique()
        .rename("models")
        .to_string()
    )

else:

    print("None")

# ==================================================
# Build updated image identity registry.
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


def tokens(value):

    return {
        x for x in str(value).split(";")
        if x
    }


for r in identities.itertuples(index=False):

    union(
        r.sha256,
        r.image_identity
    )

for r in protected.itertuples(index=False):

    union(
        r.sha256,
        r.image_identity or r.sha256
    )

for r in pairs[
    pairs.final_decision == "DUPLICATE"
].itertuples(index=False):

    union(
        r.sha256_a,
        r.sha256_b
    )

# Collect evidence after all identity unions.

identity_tests = defaultdict(set)
identity_patients = defaultdict(set)
identity_patient_tests = defaultdict(set)

for r in protected.itertuples(index=False):

    identity_tests[find(r.sha256)].add(
        r.test_set
    )

    identity_patients[find(r.sha256)].update(
        tokens(r.patients)
    )

for r in identities.itertuples(index=False):

    key = find(r.sha256)

    identity_tests[key].update(
        tokens(r.protected_identity_tests)
    )

    identity_patients[key].update(
        tokens(r.patients)
    )

    identity_patient_tests[key].update(
        tokens(r.protected_patient_tests)
    )

patient_test_map = defaultdict(set)

for key in identity_tests:

    for patient in identity_patients[key]:

        patient_test_map[patient].update(
            identity_tests[key]
        )

updated = identities.copy()

for idx, r in updated.iterrows():

    key = find(r.sha256)

    tests = identity_tests[key]
    patients = identity_patients[key]

    patient_tests = set(
        identity_patient_tests[key]
    )

    for patient in patients:

        patient_tests.update(
            patient_test_map[patient]
        )

    combined = tests | patient_tests

    old_block = (
        str(r.blocked_from_optimization)
        .lower() == "true"
    )

    updated.at[idx, "image_identity"] = key

    updated.at[idx, "patients"] = (
        ";".join(sorted(patients))
    )

    updated.at[idx, "patient_known"] = str(
        bool(patients)
    )

    updated.at[idx, "multiple_patient_tokens"] = str(
        len(patients) > 1
    )

    updated.at[idx, "protected_identity_tests"] = (
        ";".join(sorted(tests))
    )

    updated.at[idx, "protected_patient_tests"] = (
        ";".join(sorted(patient_tests))
    )

    updated.at[idx, "protected_test_sets"] = (
        ";".join(sorted(combined))
    )

    updated.at[idx, "blocked_from_optimization"] = (
        str(old_block or bool(combined))
    )

    reasons = tokens(r.exclusion_reasons)

    if r.sha256 in {a, b} or tests:

        if r.sha256 not in set(protected.sha256):

            reasons.add(
                "PROTECTED_IMAGE_IDENTITY"
            )

    if patient_tests:

        reasons.add("PROTECTED_PATIENT")

    updated.at[idx, "exclusion_reasons"] = (
        ";".join(sorted(reasons))
    )

updated.to_csv(
    OUT / "final_detector_identity_registry.csv",
    index=False,
    encoding="utf-8-sig"
)

assert find(a) == find(b)

assert updated.loc[
    updated.sha256.isin([a, b]),
    "blocked_from_optimization"
].str.lower().eq("true").all()

# ==================================================
# Reusable identity alias.
# ==================================================

pd.DataFrame([{
    "sha256_a": a,
    "sha256_b": b,
    "image_identity": find(a),
    "relation": "HUMAN_CONFIRMED_DUPLICATE",
    "evidence": "SSIM_AND_MANUAL_IDENTITY_REVIEW",
    "ssim_512": row.ssim_512,
    "protected_test_sets": ";".join(
        sorted(test_matches.test_set.unique())
    )
}]).to_csv(
    OUT / "confirmed_visual_identity_alias.csv",
    index=False,
    encoding="utf-8-sig"
)

blocked = updated[
    updated.blocked_from_optimization
    .str.lower().eq("true")
]

blocked.to_csv(
    OUT / "final_protected_detector_exclusions.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Summary.
# ==================================================

report = {
    "status": "FINAL_DUPLICATE_DECISIONS_REGISTERED",

    "protected_pairs_resolved": len(pairs),

    "new_confirmed_duplicate_pairs": 1,

    "new_confirmed_different_pairs": 27,

    "unresolved_pairs": 0,

    "affected_test_sets": sorted(
        test_matches.test_set.unique()
    ),

    "affected_detector_train_models":
        int(det_train_models.model_id.nunique()),

    "affected_classifier_train_models":
        int(classifier_matches.loc[
            classifier_matches.split == "TRAIN",
            "model_id"
        ].nunique()),

    "affected_classifier_valid_models":
        int(classifier_matches.loc[
            classifier_matches.split == "VALID",
            "model_id"
        ].nunique()),

    "detector_unique_sha256": len(updated),

    "detector_unique_image_identities":
        int(updated.image_identity.nunique()),

    "protected_excluded_images": len(blocked),

    "protected_excluded_valid_images": int(
        blocked.appears_in_valid
        .str.lower().eq("true").sum()
    ),

    "test515_modified": False,
    "test212_modified": False,

    "classifier_mix_modified": False,
    "anatomy_mix_modified": False,

    "patient_independence_fully_verified": False,

    "new_images_opened": False,
    "original_files_modified": False,
    "new_training_performed": False,
    "new_inference_performed": False
}

(OUT / "final_duplicate_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

