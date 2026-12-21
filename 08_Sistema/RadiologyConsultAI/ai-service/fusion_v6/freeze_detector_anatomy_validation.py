import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/detector_mix_v1"
ANA = EXP / "results/anatomy_mix_v1"

AUDIT = ROOT / "anatomy_integration"
OUT = AUDIT / "validation_final"

OUT.mkdir(parents=True, exist_ok=True)

GROUPS = {
    "MODERN_24": (154, 46, 108),
    "V4_12": (552, 243, 309),
    "V5_12": (518, 232, 286)
}

print("=" * 90)
print("DETECTOR + ANATOMY - FREEZE VALIDATION")
print("=" * 90)


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(block)

    return h.hexdigest()


def read_csv(path):

    return pd.read_csv(
        path, dtype=str
    ).fillna("")


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


det_lock_path = (
    ROOT / "validation_final/_FROZEN.json"
)

ana_lock_path = (
    ANA / "final_component/_FROZEN.json"
)

det_lock = read_json(det_lock_path)

assert det_lock["status"] == "FROZEN"

assert ana_lock_path.is_file()

report_path = (
    AUDIT / "anatomy_overlap_report.json"
)

report = read_json(report_path)

assert (
    report["status"]
    == "ANATOMY_OVERLAP_AUDIT_COMPLETE"
)

assert not report[
    "unresolved_anatomy_image_paths"
]

audit_path = (
    AUDIT / "detector_anatomy_overlap_audit.csv"
)

audit = read_csv(audit_path)

fold_path = (
    ROOT / "individual_threshold_optimization"
    / "validation_fold_assignments.csv"
)

folds = read_csv(fold_path)

protected = read_csv(
    EXP / "results/classifier_mix_v1"
    / "optimization_validation"
    / "protected_test_identities.csv"
)

protected_sha = set(
    protected.sha256.str.lower()
)

for name in [
    "anatomy_segmentation_v5_final",
    "anatomy_segmentation_v5_refined",
    "anatomy_segmentation_v5_refined_v2"
]:

    manifest = read_csv(
        EXP / "data" / name
        / "source_manifest.csv"
    )

    rows = manifest[
        manifest.split.str.lower()
        .eq("protected_test")
    ]

    assert len(rows) == 14

    for column in [
        "actual_sha256",
        "original_sha256"
    ]:

        protected_sha.update(
            rows[column].str.lower()
        )

summary = []

lock = {
    "status": "FROZEN",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "primary_group":
        "MODERN_24_ANATOMY_CLEAN_154",

    "detector_validation_lock_sha256":
        sha256_file(det_lock_path),

    "anatomy_component_lock_sha256":
        sha256_file(ana_lock_path),

    "overlap_audit_sha256":
        sha256_file(audit_path),

    "overlap_report_sha256":
        sha256_file(report_path),

    "fold_assignment_sha256":
        sha256_file(fold_path),

    "full_patient_independence_established":
        False,

    "full_visual_independence_established":
        False,

    "test_pixels_opened": False,

    "groups": {}
}

for group, expected in GROUPS.items():

    expected_n, expected_pos, expected_neg = expected

    config = det_lock[
        "comparison_groups"
    ][group]

    original_path = Path(config["path"])

    assert sha256_file(original_path) == (
        config["sha256"]
    )

    original = read_csv(original_path)

    group_audit = audit[
        audit.group == group
    ].copy()

    assert len(group_audit) == len(original)

    assert group_audit.sha256.is_unique

    eligible_sha = set(
        group_audit.loc[
            group_audit.exclude_conservative
            .str.lower().eq("false"),
            "sha256"
        ]
    )

    candidate_path = (
        AUDIT
        / f"{group}_anatomy_eligible_candidates.csv"
    )

    candidate = read_csv(candidate_path)

    assert set(candidate.sha256) == eligible_sha

    selected = original[
        original.sha256.isin(eligible_sha)
    ].copy()

    assert len(selected) == expected_n

    assert not set(
        selected.sha256.str.lower()
    ) & protected_sha

    assert selected.sha256.is_unique
    assert selected.image_identity.is_unique

    group_folds = folds[
        folds.group == group
    ][[
        "sha256",
        "fold",
        "patient_group",
        "label"
    ]].copy()

    selected = selected.merge(
        group_folds,
        on="sha256",
        validate="one_to_one"
    )

    assert len(selected) == expected_n

    assert np.array_equal(
        selected.class_id.astype(int),
        selected.label.astype(int)
    )

    assert (
        selected.groupby("patient_group")
        .fold.nunique().max() == 1
    )

    assert selected.fold.nunique() == 5

    positives = int(
        selected.class_id.astype(int).eq(1).sum()
    )

    negatives = int(
        selected.class_id.astype(int).eq(0).sum()
    )

    assert positives == expected_pos
    assert negatives == expected_neg

    for row in selected.itertuples(index=False):

        image_path = Path(row.image_path)

        label_path = Path(
            row.evaluation_label_path
        )

        assert image_path.is_file()
        assert label_path.is_file()

        assert sha256_file(image_path) == row.sha256

        assert sha256_file(label_path) == (
            row.evaluation_label_sha256
        )

    name = f"{group}_ANATOMY_CLEAN_{len(selected)}"

    selected["anatomy_validation_group"] = name

    output_path = OUT / f"{name}.csv"

    selected.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    fold_summary = (
        selected.assign(
            label=selected.label.astype(int)
        )
        .groupby("fold")
        .label.agg(["size", "sum"])
        .reset_index()
        .rename(columns={
            "size": "images",
            "sum": "positive"
        })
    )

    fold_summary["negative"] = (
        fold_summary.images
        - fold_summary.positive
    )

    assert (fold_summary.positive > 0).all()
    assert (fold_summary.negative > 0).all()

    fold_summary.to_csv(
        OUT / f"{name}_fold_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    lock["groups"][name] = {
        "original_group": group,
        "path": str(output_path),
        "sha256": sha256_file(output_path),
        "images": len(selected),
        "positive": positives,
        "negative": negatives,
        "models": config["models"],
        "cv_folds": 5
    }

    summary.append({
        "group": name,
        "images": len(selected),
        "positive": positives,
        "negative": negatives,
        "cv_folds": 5,
        "integrity": "PASS"
    })

    print("\n" + name)

    print(
        fold_summary.to_string(index=False)
    )

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "frozen_validation_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

lock_path = OUT / "_FROZEN.json"

lock_path.write_text(
    json.dumps(lock, indent=2),
    encoding="utf-8"
)

print("\nFROZEN VALIDATION SUMMARY")

print(summary.to_string(index=False))

print("\nFINAL SUMMARY")

print(json.dumps({
    "status": "ANATOMY_VALIDATION_FROZEN",
    "groups": len(lock["groups"]),
    "primary_group": lock["primary_group"],
    "primary_images": 154,
    "primary_positive": 46,
    "primary_negative": 108,
    "manifest_integrity": "PASS",
    "patient_group_fold_integrity": "PASS",
    "protected_exact_overlap": 0,
    "full_patient_independence": False,
    "full_visual_independence": False,
    "new_gpu_inference": False,
    "test_pixels_opened": False,
    "lock_sha256": sha256_file(lock_path)
}, indent=2))

print("\nRESULTS:", OUT)

