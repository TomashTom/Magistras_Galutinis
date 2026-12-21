from pathlib import Path
import pandas as pd
import json

EXP = Path(__file__).resolve().parent
R = EXP / "results"

TEST = (
    R / "fusion_v6/final_test_evaluation"
    / "TEST_EXTENSION"
)

AUDIT = TEST / "candidate_audit"

OUT = TEST / "exclusion_diagnostics"
OUT.mkdir(parents=True, exist_ok=True)

def read(path):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        low_memory=False
    )

def truth(value):
    return str(value).strip().lower() in {
        "true", "1", "yes", "1.0"
    }

def key(value):
    return Path(str(value)).stem.upper()

def save(frame, name):
    frame.to_csv(
        OUT / f"{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

print("=" * 70)
print("TEST EXTENSION - EXCLUSION DIAGNOSTICS")
print("=" * 70)

audit = read(
    AUDIT / "complete_source_candidate_audit.csv"
)

usage = read(
    AUDIT / "historical_usage_evidence.csv"
)

derived = read(
    AUDIT / "derived_dataset_usage_evidence.csv"
)

audit["excluded"] = (
    audit.excluded_exact_usage.map(truth)
)

# ==================================================
# 1. FRACATLAS anatomical distribution
# ==================================================

meta = read(
    EXP / "data/external/FracAtlas"
    / "extracted/FracAtlas/dataset.csv"
)

meta["image_key"] = meta.image_id.map(key)

atlas = audit[
    audit.source.eq("FracAtlas")
].copy()

atlas["image_key"] = atlas.image_id.map(key)

atlas = atlas.merge(
    meta.drop(columns=["image_id"]),
    on="image_key",
    validate="many_to_one"
)

review = read(
    R / "fracatlas_humerus_visual_review"
    / "fracatlas_humerus_review_completed.csv"
)

review["image_key"] = review.image_id.map(key)

atlas = atlas.merge(
    review[["image_key", "review_decision"]],
    on="image_key",
    how="left",
    validate="many_to_one"
)

atlas["review_decision"] = (
    atlas.review_decision.fillna("")
)

atlas["positive"] = atlas.fractured.map(truth)
atlas["shoulder_flag"] = atlas.shoulder.map(truth)
atlas["mixed_flag"] = atlas.mixed.map(truth)

atlas["previous_humerus_candidate"] = (
    atlas.review_decision.isin([
        "PROXIMAL_CANDIDATE",
        "SHAFT_CANDIDATE",
        "DISTAL_CANDIDATE"
    ])
)

atlas_positive = atlas[atlas.positive].copy()

print("\nFRACATLAS POSITIVE ANATOMICAL GROUPS")

for name, frame in {

    "ALL_POSITIVE": atlas_positive,

    "SHOULDER": atlas_positive[
        atlas_positive.shoulder_flag
    ],

    "MIXED": atlas_positive[
        atlas_positive.mixed_flag
    ],

    "PREVIOUS_HUMERUS": atlas_positive[
        atlas_positive.previous_humerus_candidate
    ],

    "NON_SHOULDER_NON_REVIEWED": atlas_positive[
        ~atlas_positive.shoulder_flag
        & atlas_positive.review_decision.eq("")
    ]

}.items():

    print(
        name,
        "| total:", len(frame),
        "| excluded:", int(frame.excluded.sum()),
        "| remaining:", int((~frame.excluded).sum())
    )

# ==================================================
# 2. Previously unused 20 shoulder fractures
# ==================================================

old = read(
    R / "fusion_v6/unused_targeted_fracture_candidates"
    / "fracatlas_unused_shoulder_fractures.csv"
)

check = old[["sha256", "image_id"]].merge(
    atlas[[
        "sha256",
        "excluded",
        "review_decision",
        "protected_test",
        "historical_usage_found",
        "derived_usage_found"
    ]],
    on="sha256",
    how="left",
    validate="many_to_one",
    indicator="current_match"
)

print("\nPREVIOUS 20 SHOULDER CANDIDATES")

print(
    check[[
        "image_id",
        "excluded",
        "review_decision",
        "protected_test",
        "historical_usage_found",
        "derived_usage_found",
        "current_match"
    ]].to_string(index=False)
)

save(check, "previous_20_shoulder_diagnostics")

# ==================================================
# 3. Exact usage evidence for targeted positives
# ==================================================

target = atlas_positive[
    atlas_positive.shoulder_flag
    | atlas_positive.previous_humerus_candidate
].copy()

target_hashes = set(target.sha256)

target_usage = usage[
    usage.sha256.isin(target_hashes)
].copy()

target_derived = derived[
    derived.sha256.isin(target_hashes)
].copy()

save(
    target_usage,
    "fracatlas_targeted_usage_evidence"
)

save(
    target_derived,
    "fracatlas_targeted_derived_evidence"
)

print("\nFRACATLAS TARGETED USAGE")

print(
    target_usage.groupby(
        "usage_category"
    ).sha256.nunique().to_string()
)

print("\nActual derived dataset matches:")

print(
    target_derived.groupby(
        ["split", "match_type"]
    ).sha256.nunique().to_string()
)

# ==================================================
# 4. Potentially incorrect usage interpretation
#
# Do not automatically restore any image.
# ==================================================

suspect = target[
    target.excluded
    & ~target.derived_usage_found.map(truth)
    & ~target.protected_test.map(truth)
].copy()

suspect_usage = usage[
    usage.sha256.isin(suspect.sha256)
].copy()

save(
    suspect,
    "fracatlas_excluded_without_derived_match"
)

save(
    suspect_usage,
    "fracatlas_usage_requiring_interpretation"
)

print(
    "\nExcluded without derived or protected match:",
    len(suspect)
)

if len(suspect_usage):

    suspect_usage["file"] = (
        suspect_usage.manifest.map(
            lambda x: Path(x).name
        )
    )

    print(
        suspect_usage.groupby(
            ["usage_category", "file"]
        ).sha256.nunique()
        .sort_values(ascending=False)
        .head(15)
        .to_string()
    )

# ==================================================
# 5. Remaining FracAtlas positives not yet reviewed
# ==================================================

unreviewed_atlas = atlas_positive[
    ~atlas_positive.excluded
    & atlas_positive.review_decision.eq("")
].copy()

save(
    unreviewed_atlas,
    "fracatlas_remaining_unreviewed_positives"
)

print("\nFRACATLAS UNREVIEWED POSITIVE METADATA")

for column in [
    "hand",
    "leg",
    "hip",
    "shoulder",
    "mixed"
]:

    print(
        column,
        int(
            unreviewed_atlas[column].map(truth).sum()
        )
    )

# ==================================================
# 6. BoneFract review decisions
# ==================================================

bone = audit[
    audit.source.eq("BoneFract")
].copy()

bone_review = read(
    R / "bonefract_manual_review"
    / "bonefract_v5_review_decisions.csv"
)

bone = bone.merge(
    bone_review[[
        "sha256",
        "original_label",
        "manual_decision",
        "label_conflict"
    ]],
    on="sha256",
    how="left",
    validate="one_to_one"
)

bone["manual_decision"] = (
    bone.manual_decision.fillna("NO_REVIEW_RECORD")
)

print("\nBONEFRACT REVIEW ATTRITION")

summary = pd.crosstab(
    bone.manual_decision,
    bone.excluded
).reindex(
    columns=[False, True],
    fill_value=0
)

summary.columns = [
    "remaining",
    "excluded"
]

print(summary.to_string())

save(
    summary.reset_index(),
    "bonefract_review_attrition"
)

bone_pending = bone[
    ~bone.excluded
    & bone.manual_decision.isin([
        "pending",
        "NO_REVIEW_RECORD"
    ])
    & ~bone.label_conflict.map(truth)
].copy()

save(
    bone_pending,
    "bonefract_unused_pending_candidates"
)

print("\nBONEFRACT UNUSED PENDING CANDIDATES")

print(
    bone_pending.preliminary_label_hint
    .value_counts().to_string()
)

# ==================================================
# 7. Summary
# ==================================================

report = {

    "status": "EXCLUSION_DIAGNOSTICS_COMPLETE",

    "fracatlas_remaining_positives":
        int((~atlas_positive.excluded).sum()),

    "fracatlas_remaining_shoulder_positives":
        int((
            ~atlas_positive.excluded
            & atlas_positive.shoulder_flag
        ).sum()),

    "fracatlas_remaining_mixed_positives":
        int((
            ~atlas_positive.excluded
            & atlas_positive.mixed_flag
        ).sum()),

    "fracatlas_remaining_previous_humerus":
        int((
            ~atlas_positive.excluded
            & atlas_positive.previous_humerus_candidate
        ).sum()),

    "fracatlas_unreviewed_positive":
        len(unreviewed_atlas),

    "fracatlas_excluded_requiring_usage_review":
        len(suspect),

    "bonefract_pending_unused_positive":
        int(bone_pending.preliminary_label_hint.eq(
            "FRACTURE"
        ).sum()),

    "bonefract_pending_unused_negative":
        int(bone_pending.preliminary_label_hint.eq(
            "NO_FRACTURE"
        ).sum()),

    "approved_final_test_images": 0,

    "existing_exclusions_removed": False,

    "new_model_inference": False,

    "test212_modified": False

}

(OUT / "exclusion_diagnostics_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

