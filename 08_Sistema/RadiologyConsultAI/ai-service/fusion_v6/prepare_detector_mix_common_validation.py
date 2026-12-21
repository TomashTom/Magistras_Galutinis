import json
from pathlib import Path
from collections import defaultdict, Counter

import pandas as pd

EXP = Path(__file__).resolve().parent

ROOT = EXP / "results/detector_mix_v1"
OUT = ROOT / "common_validation_candidates"

OUT.mkdir(parents=True, exist_ok=True)

membership = pd.read_csv(
    ROOT / "annotation_registry/detector_membership_with_reviewed_annotations.csv",
    dtype=str
).fillna("")

identities = pd.read_csv(
    ROOT / "duplicate_decisions_final/final_detector_identity_registry.csv",
    dtype=str
).fillna("")

links = pd.read_csv(
    ROOT / "dataset_membership/complete_detector_dataset_links.csv",
    dtype=str
).fillna("")

assert len(membership) == 18113
assert len(identities) == 6379
assert len(links) == 47
assert identities.sha256.is_unique
assert links.model_id.is_unique

print("=" * 90)
print("DETECTOR MIX - COMMON VALIDATION PREPARATION")
print("=" * 90)


def is_true(value):

    return str(value).strip().lower() in {
        "true", "1", "yes"
    }


def tokens(value):

    return {
        x.strip()
        for x in str(value).split(";")
        if x.strip()
    }


# ==================================================
# Model comparison groups.
# ==================================================

v4 = links[
    links.dataset_name == "detection_v4_mixed_v1"
]

v5 = links[
    links.dataset_name == "detection_v5_mixed_v1"
]

independent = links[
    links.dataset_name.isin([
        "detection_dataset_v1",
        "fracture_detection_A_v1",
        "fracture_detection_B_500pedia_v1"
    ])
]

main = links[
    links.dataset_name.isin([
        "fracture_yolo_v1",
        "fracture_yolo_v2_no_implant",
        "fracture_yolo_v3"
    ])
]

groups = {
    "ALL_47": links,

    "MODERN_24": pd.concat([
        v4, v5
    ]),

    "V4_12": v4,

    "V5_12": v5,

    "INDEPENDENT_15": independent,

    "MAIN_8": main,

    "LEGACY_23": pd.concat([
        independent, main
    ])
}

expected = {
    "ALL_47": 47,
    "MODERN_24": 24,
    "V4_12": 12,
    "V5_12": 12,
    "INDEPENDENT_15": 15,
    "MAIN_8": 8,
    "LEGACY_23": 23
}

for name, frame in groups.items():

    assert len(frame) == expected[name]

group_registry = {
    name: {
        "models": sorted(frame.model_id.tolist()),
        "datasets": sorted(frame.dataset_name.unique())
    }

    for name, frame in groups.items()
}

(OUT / "detector_comparison_groups.json").write_text(
    json.dumps(group_registry, indent=2),
    encoding="utf-8"
)

# ==================================================
# Attach final identity information.
# ==================================================

identity_columns = [
    "sha256",
    "image_identity",
    "patients",
    "patient_known",
    "multiple_patient_tokens",
    "blocked_from_optimization",
    "protected_test_sets",
    "exclusion_reasons"
]

data = membership.merge(
    identities[identity_columns],
    on="sha256",
    how="left",
    validate="many_to_one",
    suffixes=("", "_identity")
)

assert len(data) == len(membership)

# Membership already has a patient_known column.
# Prefer the final identity registry.

if "patient_known_identity" in data.columns:

    data["patient_known"] = (
        data["patient_known_identity"]
    )

assert data.image_identity.notna().all()

train = data[data.split == "TRAIN"].copy()

valid = data[data.split == "VALID"].copy()

print("\nGLOBAL VALIDATION POOL")

print("TRAIN memberships:", len(train))
print("VALID memberships:", len(valid))
print("Unique VALID SHA256:", valid.sha256.nunique())

print(
    "Unique VALID identities:",
    valid.image_identity.nunique()
)

# ==================================================
# Build identity-wide label and patient evidence.
# ==================================================

identity_labels = defaultdict(set)
identity_patients = defaultdict(set)
identity_blocked = defaultdict(bool)

for row in data.itertuples(index=False):

    key = row.image_identity

    identity_labels[key].add(
        str(row.class_id)
    )

    identity_patients[key].update(
        tokens(row.patients)
    )

    if is_true(row.blocked_from_optimization):

        identity_blocked[key] = True

# ==================================================
# Prepare common VALID candidates.
# Each group excludes every TRAIN identity used
# by any model in that group.
# ==================================================

summary = []
all_exclusions = []
all_candidates = []
selection_records = []

for group, models in groups.items():

    print("\n" + "=" * 90)
    print("GROUP:", group)
    print("=" * 90)

    datasets = set(models.dataset_name)

    group_train = train[
        train.dataset_name.isin(datasets)
    ]

    train_hashes = set(group_train.sha256)

    train_identities = set(
        group_train.image_identity
    )

    train_patients = set()

    for identity in train_identities:

        train_patients.update(
            identity_patients[identity]
        )

    records = []
    exclusions = []

    for digest, frame in valid.groupby("sha256"):

        row = frame.iloc[0]

        identity = row.image_identity

        patients = identity_patients[identity]

        reasons = []

        if identity_blocked[identity]:

            reasons.append(
                "PROTECTED_TEST_RELATED"
            )

        if digest in train_hashes:

            reasons.append(
                "GROUP_TRAIN_EXACT_OVERLAP"
            )

        if identity in train_identities:

            reasons.append(
                "GROUP_TRAIN_IDENTITY_OVERLAP"
            )

        if patients & train_patients:

            reasons.append(
                "GROUP_TRAIN_PATIENT_OVERLAP"
            )

        if identity_labels[identity] not in (
            {"0"}, {"1"}
        ):

            reasons.append(
                "IDENTITY_CLASS_CONFLICT"
            )

        signatures = set(
            frame.evaluation_boxes_json
        )

        # Human-selected annotations should be
        # consistent across all memberships.
        # Remaining disagreement is not resolved
        # automatically.

        if len(signatures) != 1:

            reasons.append(
                "EVALUATION_BBOX_CONFLICT"
            )

        if len(patients) > 1:

            reasons.append(
                "MULTIPLE_PATIENT_TOKENS"
            )

        own_valid = frame[
            frame.dataset_name.isin(datasets)
        ]

        if not own_valid.empty:

            row = own_valid.iloc[0]

        else:

            row = frame.iloc[0]

        record = {
            "group": group,

            "sha256": digest,

            "image_identity": identity,

            "image_path": row.image_path,

            "class_id": row.class_id,

            "source": row.source,

            "patients": ";".join(
                sorted(patients)
            ),

            "patient_known": bool(patients),

            "own_group_valid":
                not own_valid.empty,

            "valid_source_datasets": ";".join(
                sorted(frame.dataset_name.unique())
            ),

            "evaluation_label_path":
                row.evaluation_label_path,

            "evaluation_label_sha256":
                row.evaluation_label_sha256,

            "evaluation_boxes_json":
                row.evaluation_boxes_json,

            "evaluation_bbox_count":
                row.evaluation_bbox_count,

            "human_reviewed":
                is_true(row.human_reviewed),

            "evaluation_annotation_origin":
                row.evaluation_annotation_origin,

            "status": (
                "EXCLUDED"
                if reasons else "ELIGIBLE"
            ),

            "exclusion_reasons":
                ";".join(reasons)
        }

        if reasons:

            exclusions.append(record)

        else:

            records.append(record)

    candidates = pd.DataFrame(records)

    excluded = pd.DataFrame(exclusions)

    eligible_before_identity_dedup = len(
        candidates
    )

    # Keep one representative for each confirmed
    # image identity.

    if not candidates.empty:

        candidates = candidates.sort_values(
            [
                "own_group_valid",
                "patient_known",
                "human_reviewed",
                "sha256"
            ],

            ascending=[
                False,
                False,
                False,
                True
            ]
        )

        representatives = []

        for identity, frame in candidates.groupby(
            "image_identity",
            sort=False
        ):

            # Different hashes belonging to the same
            # identity may have different coordinate
            # frames. Do not copy boxes across files.

            selected = frame.iloc[0].copy()

            representatives.append(
                selected.to_dict()
            )

            for _, other in frame.iloc[1:].iterrows():

                item = other.to_dict()

                item["status"] = "EXCLUDED"

                item["exclusion_reasons"] = (
                    "DUPLICATE_IDENTITY_REPRESENTATIVE"
                )

                exclusions.append(item)

                selection_records.append({
                    "group": group,
                    "image_identity": identity,
                    "selected_sha256":
                        selected.sha256,
                    "excluded_sha256":
                        other.sha256
                })

        candidates = pd.DataFrame(
            representatives
        )

        candidates = candidates.sort_values(
            ["class_id", "sha256"]
        ).reset_index(drop=True)

    excluded = pd.DataFrame(exclusions)

    if not candidates.empty:

        candidates.insert(
            0,
            "case_id",
            [
                f"{group}-{i:04d}"

                for i in range(
                    1, len(candidates) + 1
                )
            ]
        )

    # ==================================================
    # Final metadata-level leakage checks.
    # ==================================================

    if not candidates.empty:

        assert candidates.sha256.is_unique
        assert candidates.image_identity.is_unique

        assert not (
            set(candidates.sha256)
            & train_hashes
        )

        assert not (
            set(candidates.image_identity)
            & train_identities
        )

        for row in candidates.itertuples(index=False):

            assert not (
                tokens(row.patients)
                & train_patients
            )

            assert not identity_blocked[
                row.image_identity
            ]

    candidates.to_csv(
        OUT / f"{group}_candidates.csv",
        index=False,
        encoding="utf-8-sig"
    )

    excluded.to_csv(
        OUT / f"{group}_excluded.csv",
        index=False,
        encoding="utf-8-sig"
    )

    all_candidates.extend(
        candidates.to_dict("records")
    )

    all_exclusions.extend(
        excluded.to_dict("records")
    )

    if len(candidates):

        positive = int(
            candidates.class_id.eq("1").sum()
        )

        negative = int(
            candidates.class_id.eq("0").sum()
        )

        known = int(
            candidates.patient_known.sum()
        )

        own_valid_count = int(
            candidates.own_group_valid.sum()
        )

        human_reviewed = int(
            candidates.human_reviewed.sum()
        )

        known_patients = set()

        for value in candidates.patients:

            known_patients.update(
                tokens(value)
            )

    else:

        positive = 0
        negative = 0
        known = 0
        own_valid_count = 0
        human_reviewed = 0
        known_patients = set()

    row = {
        "group": group,

        "models": len(models),

        "training_datasets": len(datasets),

        "unique_train_sha256":
            len(train_hashes),

        "unique_train_identities":
            len(train_identities),

        "train_patient_tokens":
            len(train_patients),

        "eligible_before_dedup":
            eligible_before_identity_dedup,

        "valid_images": len(candidates),

        "positive": positive,

        "negative": negative,

        "known_patient_images": known,

        "unknown_patient_images":
            len(candidates) - known,

        "unique_known_patient_tokens":
            len(known_patients),

        "own_group_valid_images":
            own_valid_count,

        "external_valid_images":
            len(candidates) - own_valid_count,

        "human_reviewed_images":
            human_reviewed,

        "both_classes_present":
            positive > 0 and negative > 0,

        "exact_train_overlap": 0,

        "known_identity_train_overlap": 0,

        "known_patient_train_overlap": 0,

        "protected_overlap": 0
    }

    summary.append(row)

    print(
        json.dumps(
            row,
            indent=2
        )
    )

    print("\nEXCLUSION REASONS")

    reason_counts = Counter()

    if not excluded.empty:

        for value in excluded.exclusion_reasons:

            reason_counts.update(
                tokens(value)
            )

    for reason, count in reason_counts.most_common():

        print(f"{reason}: {count}")

# ==================================================
# Global reports.
# ==================================================

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "common_validation_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(all_candidates).to_csv(
    OUT / "all_group_candidates.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(all_exclusions).to_csv(
    OUT / "all_group_exclusions.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    selection_records,
    columns=[
        "group",
        "image_identity",
        "selected_sha256",
        "excluded_sha256"
    ]
).to_csv(
    OUT / "identity_representative_decisions.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 90)
print("COMMON VALIDATION SUMMARY")
print("=" * 90)

print(
    summary[[
        "group",
        "models",
        "valid_images",
        "positive",
        "negative",
        "known_patient_images",
        "unknown_patient_images",
        "own_group_valid_images",
        "external_valid_images",
        "human_reviewed_images"
    ]].to_string(index=False)
)

print("\nLEAKAGE CHECKS")

print(
    summary[[
        "group",
        "exact_train_overlap",
        "known_identity_train_overlap",
        "known_patient_train_overlap",
        "protected_overlap"
    ]].to_string(index=False)
)

report = {
    "status": "COMMON_VALIDATION_CANDIDATES_PREPARED",

    "detector_models": len(links),

    "comparison_groups": len(groups),

    "unique_original_valid_images":
        int(valid.sha256.nunique()),

    "groups_with_both_classes":
        int(summary.both_classes_present.sum()),

    "unique_selected_valid_images":
        len({
            x["sha256"]
            for x in all_candidates
        }),

    "total_group_candidate_memberships":
        len(all_candidates),

    "total_group_exclusions":
        len(all_exclusions),

    "exact_train_overlap": 0,

    "known_identity_train_overlap": 0,

    "known_patient_train_overlap": 0,

    "registered_protected_overlap": 0,

    "unknown_patient_images_allowed": True,

    "multiple_patient_token_images_excluded": True,

    "human_reviewed_annotations_used": True,

    "patient_independence_fully_verified": False,

    "validation_groups_frozen": False,

    "original_datasets_modified": False,

    "test_datasets_modified": False,

    "new_training_performed": False,

    "new_inference_performed": False,

    "classifier_mix_modified": False,

    "anatomy_mix_modified": False
}

(OUT / "common_validation_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

