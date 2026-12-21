import json
import hashlib
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"

FUSION = RESULTS / "fusion_v6"
CAM = RESULTS / "gradcam_mix_v1"

OUT = FUSION / "extended_validation_audit"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("FUSION V6 - EXTENDED VALIDATION ELIGIBILITY AUDIT")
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


prep_path = (
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

math_path = (
    FUSION / "mathematical_nested"
    / "mathematical_nested_report.json"
)

prep = read_json(prep_path)
math_report = read_json(math_path)

assert prep["status"] == (
    "FUSION_V6_VALIDATION_PREPARED"
)

assert math_report["status"] == (
    "FUSION_V6_MATHEMATICAL_NESTED_COMPLETE"
)

assert prep["test_images_used"] is False
assert math_report["test_images_used"] is False

for name, item in prep["frozen_components"].items():

    lock = read_json(verify(item))

    assert lock["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")


# ==================================================
# Verify frozen CAM cohort definitions.
# ==================================================

cam_lock_path = verify(
    prep["cam_validation_lock"]
)

cam_lock = read_json(cam_lock_path)

assert cam_lock["status"] == "FROZEN"

cohorts = cam_lock["cohorts"]

required = [
    "MODERN_COMMON",
    "V4_EXTENDED",
    "V5_EXTENDED"
]

assert set(required) <= set(cohorts)

frames = {}

for name in required:

    item = cohorts[name]

    path = verify(item)

    frame = pd.read_csv(
        path,
        dtype={"sha256": str}
    )

    assert frame.sha256.is_unique

    assert {
        "sha256",
        "label",
        "source",
        "global_patient_group"
    } <= set(frame.columns)

    assert frame.global_patient_group.notna().all()

    frames[name] = frame

    print(
        f"{name:20s}"
        f" | images={len(frame)}"
        f" | positive={frame.label.eq(1).sum()}"
        f" | negative={frame.label.eq(0).sum()}"
    )


# ==================================================
# Primary optimization cohort.
# ==================================================

primary = frames["MODERN_COMMON"]

assert len(primary) == 154

primary_sha = set(primary.sha256)

primary_groups = set(
    primary.global_patient_group
)

print("\nPRIMARY FUSION COHORT")

print("Images:", len(primary))

print("Patient / identity groups:", len(primary_groups))

print("Positive images:", primary.label.eq(1).sum())

print("Negative images:", primary.label.eq(0).sum())


# ==================================================
# Protected TEST identities.
#
# Metadata only. No TEST image inference.
# ==================================================

protected_path = verify(
    prep["protected_test_registry"]
)

protected = pd.read_csv(
    protected_path,
    dtype={"sha256": str}
)

protected_sha = set(
    protected.sha256.dropna()
)


# ==================================================
# Cross-cohort overlap audit.
# ==================================================

overlap_records = []

for left in required:

    for right in required:

        a = frames[left]
        b = frames[right]

        overlap_records.append({

            "cohort_a": left,

            "cohort_b": right,

            "exact_image_overlap": len(
                set(a.sha256) & set(b.sha256)
            ),

            "group_overlap": len(
                set(a.global_patient_group)
                & set(b.global_patient_group)
            )
        })

overlap = pd.DataFrame(overlap_records)

print("\nCROSS COHORT OVERLAP")

print(
    overlap[
        overlap.cohort_a.ne(overlap.cohort_b)
    ].to_string(index=False)
)

overlap_path = OUT / "cohort_overlap.csv"

overlap.to_csv(
    overlap_path,
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Identify additional groups.
#
# Exclude every primary patient / identity group,
# not only exact image duplicates.
# ==================================================

audit_records = []
additional_frames = []

for name in [
    "V4_EXTENDED",
    "V5_EXTENDED"
]:

    frame = frames[name].copy()

    frame["primary_exact_overlap"] = (
        frame.sha256.isin(primary_sha)
    )

    frame["primary_group_overlap"] = (
        frame.global_patient_group.isin(primary_groups)
    )

    frame["protected_test_exact_overlap"] = (
        frame.sha256.isin(protected_sha)
    )

    eligible = frame[

        ~frame.primary_exact_overlap

        & ~frame.primary_group_overlap

        & ~frame.protected_test_exact_overlap

    ].copy()

    eligible["extended_cohort"] = name

    additional_frames.append(eligible)

    audit_records.append({

        "cohort": name,

        "original_images": len(frame),

        "primary_exact_overlap": int(
            frame.primary_exact_overlap.sum()
        ),

        "primary_group_overlap": int(
            frame.primary_group_overlap.sum()
        ),

        "protected_exact_overlap": int(
            frame.protected_test_exact_overlap.sum()
        ),

        "additional_images": len(eligible),

        "additional_positive": int(
            eligible.label.eq(1).sum()
        ),

        "additional_negative": int(
            eligible.label.eq(0).sum()
        ),

        "additional_groups": int(
            eligible.global_patient_group.nunique()
        )
    })

    frame.to_csv(

        OUT / f"{name.lower()}_eligibility.csv",

        index=False,

        encoding="utf-8-sig"
    )

audit = pd.DataFrame(audit_records)

print("\nADDITIONAL VALIDATION AVAILABILITY")

print(audit.to_string(index=False))


# ==================================================
# Union without duplicate images.
#
# Preserve cohort memberships.
# These are only preliminary candidates.
# ==================================================

combined = pd.concat(
    additional_frames,
    ignore_index=True
)

if len(combined):

    for column in [
        "label",
        "source",
        "global_patient_group"
    ]:

        assert combined.groupby(
            "sha256"
        )[column].nunique().le(1).all()

    membership = combined.groupby(
        "sha256"
    ).extended_cohort.agg(
        lambda x: ";".join(sorted(set(x)))
    )

    unique = combined.drop_duplicates(
        "sha256"
    ).copy()

    unique["eligible_cohorts"] = (
        unique.sha256.map(membership)
    )

else:

    unique = combined.copy()

    unique["eligible_cohorts"] = ""


assert unique.sha256.is_unique

assert not (
    set(unique.sha256) & primary_sha
)

assert not (
    set(unique.global_patient_group) & primary_groups
)

assert not (
    set(unique.sha256) & protected_sha
)

print("\nADDITIONAL UNIQUE IMAGE DISTRIBUTION")

print(
    unique.groupby([
        "source",
        "label"
    ]).size().to_string()
)


# ==================================================
# Discover existing exposure audit columns.
#
# Do not assume the extended cohorts are safe
# for all four frozen components.
# ==================================================

print("\nEXISTING EXPOSURE METADATA")

for name in required:

    frame = frames[name]

    columns = [

        c for c in frame.columns

        if any(

            term in c.lower()

            for term in [
                "train",
                "protected",
                "patient",
                "eligible",
                "model",
                "overlap"
            ]
        )
    ]

    print("\nCOHORT:", name)
    print("COLUMNS:", columns)

    for column in columns:

        if pd.api.types.is_bool_dtype(frame[column]):

            print(
                column,
                "| true=",
                int(frame[column].sum())
            )


# ==================================================
# Cohort model eligibility definitions.
# ==================================================

print("\nFROZEN COHORT MODEL ELIGIBILITY")

for name in required:

    item = cohorts[name]

    print("\nCOHORT:", name)

    print(
        json.dumps(
            item.get("models"),
            indent=2
        )
    )


# ==================================================
# Save preliminary additional validation registry.
# ==================================================

unique["full_fusion_training_exposure_verified"] = False

unique["eligible_for_full_fusion_inference"] = False

unique["independent_validation_confirmed"] = False

unique_path = OUT / "additional_validation_candidates.csv"

unique.to_csv(

    unique_path,

    index=False,

    encoding="utf-8-sig"
)

audit_path = OUT / "extended_validation_summary.csv"

audit.to_csv(

    audit_path,

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# Final report.
# ==================================================

report = {

    "status":
        "FUSION_V6_EXTENDED_VALIDATION_AUDIT_COMPLETE",

    "primary_images": len(primary),

    "primary_groups": len(primary_groups),

    "extended_cohorts": 2,

    "additional_unique_images": len(unique),

    "additional_positive_images": int(
        unique.label.eq(1).sum()
    ),

    "additional_negative_images": int(
        unique.label.eq(0).sum()
    ),

    "additional_patient_identity_groups": int(
        unique.global_patient_group.nunique()
    ),

    "primary_exact_overlap": 0,

    "primary_group_overlap": 0,

    "protected_test_exact_overlap": 0,

    "all_component_training_exposure_verified": False,

    "historical_model_selection_exposure_excluded": False,

    "independent_validation_confirmed": False,

    "new_gpu_inference": False,

    "test_image_inference": False,

    "test_identity_metadata_used": True,

    "model_weights_modified": False,

    "fusion_algorithm_selected": False,

    "preparation_report": entry(prep_path),

    "mathematical_nested_report": entry(math_path),

    "cam_validation_lock": entry(cam_lock_path),

    "additional_candidates": entry(unique_path),

    "audit_summary": entry(audit_path),

    "cohort_overlap": entry(overlap_path)
}

(OUT / "extended_validation_audit_report.json").write_text(

    json.dumps(report, indent=2, allow_nan=False),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in report.items()

    if not isinstance(value, dict)

}, indent=2))

print("\nRESULTS:", OUT)

