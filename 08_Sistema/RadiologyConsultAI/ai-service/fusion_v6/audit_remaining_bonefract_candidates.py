import json
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent
R = EXP / "results"

TEST = (
    R / "fusion_v6/final_test_evaluation"
    / "TEST_EXTENSION"
)

AUDIT = TEST / "candidate_audit"

OUT = TEST / "bonefract_detailed_audit"
OUT.mkdir(parents=True, exist_ok=True)

BONE = R / "bonefract_manual_review"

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

def save(frame, name):
    frame.to_csv(
        OUT / f"{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

print("=" * 70)
print("BONEFRACT - REMAINING REVIEWED CANDIDATES")
print("=" * 70)

# ==================================================
# 1. Previously reviewed unused candidates.
# ==================================================

audit = read(
    AUDIT / "complete_source_candidate_audit.csv"
)

bone = audit[
    audit.source.eq("BoneFract")
    & ~audit.excluded_exact_usage.map(truth)
].copy()

review = read(
    BONE / "bonefract_v5_review_decisions.csv"
)

assert review.sha256.is_unique

bone = bone.merge(
    review[[
        "sha256",
        "original_label",
        "manual_decision",
        "label_conflict"
    ]],
    on="sha256",
    how="left",
    validate="one_to_one"
)

reviewed = bone[
    bone.manual_decision.isin([
        "fracture",
        "no_fracture"
    ])
].copy()

assert len(reviewed) == 115

print("\nREMAINING MANUALLY REVIEWED")

print(
    reviewed.manual_decision
    .value_counts().to_string()
)

# ==================================================
# 2. Original versus manual labels.
# ==================================================

print("\nORIGINAL VS MANUAL LABELS")

print(
    pd.crosstab(
        reviewed.manual_decision,
        reviewed.original_label
    ).to_string()
)

reviewed["label_agreement"] = (
    (
        reviewed.manual_decision.eq("fracture")
        & reviewed.original_label.eq("positive")
    )
    |
    (
        reviewed.manual_decision.eq("no_fracture")
        & reviewed.original_label.eq("negative")
    )
)

# ==================================================
# 3. Patient and duplicate flags.
# ==================================================

unique = read(
    BONE / "bonefract_v5_unique_candidates.csv"
)

assert unique.sha256.is_unique

reviewed = reviewed.merge(
    unique[[
        "sha256",
        "patient_ids",
        "source_splits",
        "cross_split_duplicate",
        "patient_id_conflict",
        "copies"
    ]],
    on="sha256",
    how="left",
    validate="one_to_one",
    indicator="provenance_match"
)

duplicates = read(
    BONE / "bonefract_v5_duplicate_decisions.csv"
)

same = duplicates[
    duplicates.manual_duplicate_decision.eq("SAME")
]

known_same = (
    set(same.candidate_sha256)
    | set(same.reference_sha256)
)

reviewed["known_visual_duplicate"] = (
    reviewed.sha256.isin(known_same)
)

reviewed["label_conflict_flag"] = (
    reviewed.label_conflict.map(truth)
)

reviewed["patient_conflict_flag"] = (
    reviewed.patient_id_conflict.map(truth)
)

reviewed["cross_split_flag"] = (
    reviewed.cross_split_duplicate.map(truth)
)

reviewed["missing_provenance"] = (
    reviewed.provenance_match.ne("both")
)

reviewed["label_disagreement_flag"] = (
    ~reviewed.label_agreement
)

# ==================================================
# 4. Each exclusion criterion independently.
# ==================================================

criteria = [
    "label_conflict_flag",
    "label_disagreement_flag",
    "known_visual_duplicate",
    "patient_conflict_flag",
    "cross_split_flag",
    "missing_provenance"
]

print("\nINDEPENDENT EXCLUSION FLAGS")

for criterion in criteria:

    subset = reviewed[reviewed[criterion]]

    print(
        criterion,
        "| positive:",
        int(subset.manual_decision.eq("fracture").sum()),
        "| negative:",
        int(subset.manual_decision.eq("no_fracture").sum())
    )

# ==================================================
# 5. Sequential attrition.
# ==================================================

current = reviewed.copy()

records = []

print("\nSEQUENTIAL ATTRITION")

for criterion in criteria:

    before = len(current)

    current = current[
        ~current[criterion]
    ].copy()

    record = {
        "criterion": criterion,
        "before": before,
        "removed": before-len(current),
        "remaining": len(current),
        "remaining_positive": int(
            current.manual_decision.eq("fracture").sum()
        ),
        "remaining_negative": int(
            current.manual_decision.eq("no_fracture").sum()
        )
    }

    records.append(record)

    print(
        criterion,
        "| removed:", record["removed"],
        "| remaining:", record["remaining"],
        "| positive:", record["remaining_positive"],
        "| negative:", record["remaining_negative"]
    )

# ==================================================
# 6. Preserve explicit exclusion reasons.
# ==================================================

reviewed["exclusion_reasons"] = reviewed.apply(
    lambda row: "|".join(
        criterion
        for criterion in criteria
        if row[criterion]
    ),
    axis=1
)

reviewed["approved_for_test_extension"] = False

save(
    reviewed,
    "all_115_reviewed_unused_candidates"
)

save(
    pd.DataFrame(records),
    "sequential_attrition"
)

save(
    current,
    "strict_remaining_candidates"
)

label_review = reviewed[
    reviewed.label_disagreement_flag
    & ~reviewed.known_visual_duplicate
    & ~reviewed.patient_conflict_flag
    & ~reviewed.cross_split_flag
    & ~reviewed.missing_provenance
].copy()

save(
    label_review,
    "label_disagreement_requires_review"
)

print("\nLABEL DISAGREEMENT CASES FOR REVIEW")

print(
    label_review.manual_decision
    .value_counts().to_string()
)

# ==================================================
# 7. Final summary.
# ==================================================

report = {
    "status": "BONEFRACT_DETAILED_AUDIT_COMPLETE",

    "reviewed_unused_total": len(reviewed),

    "reviewed_unused_positive": int(
        reviewed.manual_decision.eq("fracture").sum()
    ),

    "reviewed_unused_negative": int(
        reviewed.manual_decision.eq("no_fracture").sum()
    ),

    "strict_remaining_positive": int(
        current.manual_decision.eq("fracture").sum()
    ),

    "strict_remaining_negative": int(
        current.manual_decision.eq("no_fracture").sum()
    ),

    "label_disagreement_review_positive": int(
        label_review.manual_decision.eq("fracture").sum()
    ),

    "label_disagreement_review_negative": int(
        label_review.manual_decision.eq("no_fracture").sum()
    ),

    "approved_final_test_images": 0,

    "exclusions_removed": False,

    "new_model_inference": False,

    "test212_modified": False
}

(OUT / "bonefract_detailed_audit_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

