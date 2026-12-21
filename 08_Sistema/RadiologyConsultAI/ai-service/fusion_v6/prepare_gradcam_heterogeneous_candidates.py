import json
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent

GRAD = EXP / "results/gradcam_mix_v1"
VAL = GRAD / "validation_final"
INF = GRAD / "inference"
IND = GRAD / "individual_analysis"
MULTI = GRAD / "multilayer_analysis"
PAIR = GRAD / "v4_v5_mix_analysis"

OUT = GRAD / "heterogeneous_analysis"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("HETEROGENEOUS GRAD-CAM MIX - CANDIDATE PREPARATION")
print("=" * 90)


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(block)

    return h.hexdigest()


# ==================================================
# Verify frozen dependencies.
# ==================================================

lock_path = VAL / "_FROZEN.json"

lock = read_json(lock_path)
lock_hash = sha256_file(lock_path)

assert lock["status"] == "FROZEN"

inference = read_json(
    INF / "inference_report_positive.json"
)

individual = read_json(
    IND / "individual_analysis_report.json"
)

multi_report = read_json(
    MULTI / "multilayer_analysis_report.json"
)

pair_report = read_json(
    PAIR / "v4_v5_mix_analysis_report.json"
)

assert inference["status"] == (
    "GRADCAM_INFERENCE_COMPLETE"
)

assert individual["status"] == (
    "GRADCAM_INDIVIDUAL_ANALYSIS_COMPLETE"
)

assert multi_report["status"] == (
    "GRADCAM_MULTILAYER_ANALYSIS_COMPLETE"
)

assert pair_report["status"] == (
    "GRADCAM_V4_V5_MIX_ANALYSIS_COMPLETE"
)

for report in [
    inference,
    individual,
    multi_report,
    pair_report
]:

    assert report["validation_lock_sha256"] == lock_hash
    assert report["test_images_used"] is False

base_path = INF / "cam_metrics_positive.csv"

multi_path = MULTI / "all_multilayer_case_metrics.csv"

pair_path = PAIR / "v4_v5_case_metrics.csv"

assert sha256_file(base_path) == (
    individual["input_metrics_sha256"]
)

assert sha256_file(multi_path) == (
    multi_report["case_metrics_sha256"]
)

assert sha256_file(pair_path) == (
    pair_report["case_metrics_sha256"]
)

print("Frozen dependencies: PASS")


# ==================================================
# Primary validation cohort.
# ==================================================

entry = lock["cohorts"]["MODERN_COMMON"]

manifest = Path(entry["path"])

assert sha256_file(manifest) == entry["sha256"]

valid = pd.read_csv(
    manifest,
    dtype={"sha256": str}
)

valid = valid[valid.label.eq(1)].copy()

assert len(valid) == 46
assert valid.sha256.is_unique

MODELS = entry["models"]

assert len(MODELS) == 20

folds = sorted(valid.cam_fold.unique())

assert len(folds) == 5

for fold in folds:

    train = valid[valid.cam_fold.ne(fold)]
    heldout = valid[valid.cam_fold.eq(fold)]

    assert not (
        set(train.global_patient_group)
        & set(heldout.global_patient_group)
    )

print("Primary validation: PASS")


# ==================================================
# Individual CAM candidate records.
# ==================================================

base = pd.read_csv(
    base_path,
    dtype={"sha256": str}
)

base = base[

    base.sha256.isin(valid.sha256)

    & base.model_id.isin(MODELS)

].copy()

assert len(base) == 13800

base["configuration"] = (
    base.layer + "__" + base.method
)

base["family"] = "INDIVIDUAL"

base["candidate_type"] = "SINGLE_MODEL"

base["candidate_model"] = base.model_id

base = base.merge(

    valid[[
        "sha256",
        "cam_fold",
        "global_patient_group"
    ]],

    on="sha256",

    validate="many_to_one"
)

base["fold"] = base.cam_fold

base["patient_group"] = (
    base.global_patient_group
)


# ==================================================
# Multi-Layer and Multi-Method candidates.
# ==================================================

multi = pd.read_csv(
    multi_path,
    dtype={"sha256": str}
)

assert len(multi) == 85560

multi["candidate_type"] = "SINGLE_MODEL"

multi["candidate_model"] = multi.model_id


# ==================================================
# Fixed V4/V5 pair candidates.
#
# Exclude adaptive cross-fold predictions.
# ==================================================

pair = pd.read_csv(
    pair_path,
    dtype={"sha256": str}
)

assert len(pair) == 41400

pair = pair[
    pair.family.eq("MATCHED_CONFIGURATION")
].copy()

assert len(pair) == 34500

pair["candidate_type"] = "MODEL_PAIR"

pair["candidate_model"] = pair["pair"]

pair["family"] = "CROSS_VERSION"

architecture_mapping = (
    base[["model_id", "architecture"]]
    .drop_duplicates()
    .set_index("model_id")
    .architecture
    .to_dict()
)

pair["architecture"] = pair["pair"].map(

    lambda name:

        architecture_mapping[
            name.split("__")[0]
        ]
)


# ==================================================
# Unified candidate registry.
# ==================================================

columns = [

    "candidate_model",
    "candidate_type",
    "architecture",
    "configuration",
    "family",
    "sha256",
    "fold",
    "patient_group",
    "top1_hit",
    "top3_hit",
    "top5_hit",
    "pixel_ap",
    "energy_inside_gt",
    "empty_map"
]

cases = pd.concat(

    [
        base[columns],
        multi[columns],
        pair[columns]
    ],

    ignore_index=True
)

assert len(cases) == 133860

cases["candidate_id"] = (

    cases.candidate_model

    + "|||"

    + cases.configuration
)

assert not cases.duplicated([
    "candidate_id",
    "sha256"
]).any()

assert cases.groupby(
    "candidate_id"
).size().eq(46).all()

assert cases.candidate_id.nunique() == 2910

# Check fold and patient group consistency.

fold_lookup = valid.set_index(
    "sha256"
).cam_fold.to_dict()

group_lookup = valid.set_index(
    "sha256"
).global_patient_group.to_dict()

assert cases.fold.eq(

    cases.sha256.map(fold_lookup)

).all()

assert cases.patient_group.eq(

    cases.sha256.map(group_lookup)

).all()

case_path = OUT / "heterogeneous_candidate_case_metrics.csv"

cases.to_csv(
    case_path,
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Candidate summaries.
# ==================================================

def aggregate(frame):

    result = frame.groupby([

        "candidate_id",
        "candidate_model",
        "candidate_type",
        "architecture",
        "configuration",
        "family"

    ]).agg(

        images=("sha256", "size"),

        top1=("top1_hit", "mean"),

        top3=("top3_hit", "mean"),

        top5=("top5_hit", "mean"),

        pixel_ap=("pixel_ap", "mean"),

        energy_inside=("energy_inside_gt", "mean"),

        empty_rate=("empty_map", "mean")

    ).reset_index()

    result["BALANCED"] = (

        0.40 * result.top1

        + 0.30 * result.top3

        + 0.20 * result.top5

        + 0.10 * result.pixel_ap
    )

    result["TOP1"] = result.top1
    result["TOP3"] = result.top3
    result["TOP5"] = result.top5
    result["PIXEL_AP"] = result.pixel_ap

    return result


summary = aggregate(cases)

assert len(summary) == 2910

summary.to_csv(

    OUT / "full_candidate_registry.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nCANDIDATE REGISTRY")

print(

    summary.groupby([

        "candidate_type",
        "family"

    ]).size().to_string()
)


# ==================================================
# Fold-specific candidate selection.
# ==================================================

OBJECTIVES = [

    "TOP1",
    "TOP3",
    "TOP5",
    "PIXEL_AP",
    "BALANCED"
]

ARCHITECTURES = sorted(
    cases.architecture.unique()
)

assert len(ARCHITECTURES) == 5


def rank(frame, objective):

    columns = [
        objective,
        "top1",
        "top3",
        "pixel_ap",
        "top5"
    ]

    columns = list(dict.fromkeys(columns))

    return frame.sort_values(

        columns + ["candidate_id"],

        ascending=[False] * len(columns) + [True]
    )


selections = []

for fold in folds:

    train = cases[cases.fold.ne(fold)]

    heldout = cases[cases.fold.eq(fold)]

    assert not (

        set(train.patient_group)

        & set(heldout.patient_group)
    )

    scores = aggregate(train)

    assert len(scores) == 2910

    for architecture in ARCHITECTURES:

        frame = scores[

            scores.architecture.eq(architecture)
        ]

        for objective in OBJECTIVES:

            ranked = rank(
                frame,
                objective
            )

            # Preserve up to three configurations
            # from distinct candidate models.

            chosen = ranked.drop_duplicates(

                "candidate_model"

            ).head(3)

            assert len(chosen) == 3

            for priority, row in enumerate(

                chosen.itertuples(index=False),

                start=1
            ):

                selections.append({

                    "fold": int(fold),

                    "architecture": architecture,

                    "objective": objective,

                    "priority": priority,

                    "candidate_id":
                        row.candidate_id,

                    "candidate_model":
                        row.candidate_model,

                    "candidate_type":
                        row.candidate_type,

                    "configuration":
                        row.configuration,

                    "family":
                        row.family,

                    "training_images":
                        int(row.images),

                    "heldout_images":
                        heldout.sha256.nunique(),

                    "training_top1":
                        row.top1,

                    "training_top3":
                        row.top3,

                    "training_top5":
                        row.top5,

                    "training_pixel_ap":
                        row.pixel_ap,

                    "training_balanced":
                        row.BALANCED
                })


selected = pd.DataFrame(selections)

assert len(selected) == 5 * 5 * 5 * 3

assert not selected.duplicated([

    "fold",
    "architecture",
    "objective",
    "priority"

]).any()

selection_path = OUT / "fold_selected_candidates.csv"

selected.to_csv(

    selection_path,

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# Candidate selection stability.
# ==================================================

stability = selected[

    selected.priority.eq(1)

].groupby([

    "architecture",
    "objective",
    "candidate_id"

]).size().reset_index(

    name="selected_folds"
)

stability = stability.sort_values(

    ["architecture", "objective", "selected_folds"],

    ascending=[True, True, False]
)

stability.to_csv(

    OUT / "candidate_selection_stability.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nTOP1 AND BALANCED CANDIDATE STABILITY")

print(

    stability[

        stability.objective.isin([
            "TOP1",
            "BALANCED"
        ])

    ].groupby([

        "architecture",
        "objective"

    ]).head(1).to_string(index=False)
)


# ==================================================
# OOF evaluation of individual selected candidates.
# ==================================================

oof = selected.merge(

    cases[[
        "candidate_id",
        "sha256",
        "fold",
        "top1_hit",
        "top3_hit",
        "top5_hit",
        "pixel_ap"
    ]],

    on=["candidate_id", "fold"],

    validate="many_to_many"
)

assert len(oof) == 46 * 5 * 5 * 3

assert not oof.duplicated([

    "architecture",
    "objective",
    "priority",
    "sha256"

]).any()

oof.to_csv(

    OUT / "selected_candidate_oof_cases.csv",

    index=False,

    encoding="utf-8-sig"
)

oof_summary = oof.groupby([

    "architecture",
    "objective",
    "priority"

]).agg(

    images=("sha256", "size"),

    top1=("top1_hit", "mean"),

    top3=("top3_hit", "mean"),

    top5=("top5_hit", "mean"),

    pixel_ap=("pixel_ap", "mean")

).reset_index()

assert oof_summary.images.eq(46).all()

oof_summary.to_csv(

    OUT / "selected_candidate_oof_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nOOF ARCHITECTURE CANDIDATES - PRIORITY 1")

print(

    oof_summary[

        oof_summary.priority.eq(1)

        & oof_summary.objective.isin([
            "TOP1",
            "BALANCED",
            "TOP5"
        ])

    ].round(6).to_string(index=False)
)


# ==================================================
# Oracle complementarity of selected candidates.
# ==================================================

oracle = oof[

    oof.priority.eq(1)

].groupby([

    "objective",
    "sha256"

]).agg(

    top1=("top1_hit", "max"),

    top3=("top3_hit", "max"),

    top5=("top5_hit", "max")

).reset_index()

oracle_summary = oracle.groupby(

    "objective"

)[["top1", "top3", "top5"]].mean()

oracle_summary.to_csv(

    OUT / "selected_architecture_oracle.csv"
)

print("\nSELECTED ARCHITECTURE ORACLE")

print(
    oracle_summary.round(6).to_string()
)


# ==================================================
# Final summary.
# ==================================================

report = {

    "status":

        "GRADCAM_HETEROGENEOUS_CANDIDATES_PREPARED",

    "primary_cohort": "MODERN_COMMON",

    "positive_images": 46,

    "architectures": 5,

    "individual_configurations": 300,

    "multilayer_multimethod_configurations": 1860,

    "fixed_cross_version_configurations": 750,

    "total_candidate_configurations": 2910,

    "candidate_case_metrics": len(cases),

    "selection_objectives": OBJECTIVES,

    "folds": 5,

    "candidates_per_architecture_objective_fold": 3,

    "fold_specific_selections": len(selected),

    "selected_candidate_oof_records": len(oof),

    "heldout_patient_groups_excluded_from_selection":
        True,

    "adaptive_pair_predictions_excluded":
        True,

    "new_gpu_inference": False,

    "anatomy_used_for_selection": False,

    "oracle_uses_ground_truth": True,

    "independent_evaluation": False,

    "test_images_used": False,

    "gradcam_component_frozen": False,

    "validation_lock_sha256": lock_hash,

    "candidate_case_metrics_sha256":

        sha256_file(case_path),

    "candidate_selection_sha256":

        sha256_file(selection_path)
}

(OUT / "candidate_preparation_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

