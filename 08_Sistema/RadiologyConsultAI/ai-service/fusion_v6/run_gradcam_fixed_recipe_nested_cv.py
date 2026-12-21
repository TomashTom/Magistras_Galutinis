import json
import hashlib
import time

from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent

GRAD = EXP / "results/gradcam_mix_v1"
VAL = GRAD / "validation_final"
ANA = GRAD / "anatomy_integration"

MIX = ANA / "cam_distance_mix"
HIST = GRAD / "historical_comparison"

OUT = GRAD / "nested_cv" / "fixed_recipes"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

print("=" * 90)
print("GRAD-CAM FIXED RECIPE NESTED CV")
print("=" * 90)


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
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
# Frozen dependencies.
# ==================================================

lock_path = VAL / "_FROZEN.json"

lock = read_json(lock_path)
lock_hash = sha256_file(lock_path)

assert lock["status"] == "FROZEN"

for name, dependency in lock["dependencies"].items():

    assert sha256_file(
        Path(dependency["path"])
    ) == dependency["sha256"]

mix_report = read_json(
    MIX / "cam_anatomy_mix_report.json"
)

historical_report = read_json(
    HIST / "historical_comparison_report.json"
)

anatomy_report = read_json(
    ANA / "anatomy_preparation_report.json"
)

assert mix_report["status"] == (
    "GRADCAM_ANATOMY_MIX_ANALYSIS_COMPLETE"
)

assert historical_report["status"] == (
    "GRADCAM_HISTORICAL_CONTROLLED_COMPARISON_COMPLETE"
)

for report in [

    mix_report,
    historical_report,
    anatomy_report

]:

    assert report["validation_lock_sha256"] == lock_hash
    assert report["test_images_used"] is False

print("Frozen dependencies: PASS")


# ==================================================
# Common validation cohort.
# ==================================================

entry = lock["cohorts"]["MODERN_COMMON"]

manifest = Path(entry["path"])

assert sha256_file(manifest) == entry["sha256"]

valid = pd.read_csv(
    manifest,
    dtype={"sha256": str}
)

valid = valid[
    valid.label.eq(1)
].copy()

assert len(valid) == 46
assert valid.sha256.is_unique

valid = valid.sort_values(
    "sha256"
).reset_index(drop=True)

folds = sorted(
    valid.cam_fold.unique()
)

assert len(folds) == 5

DIGESTS = valid.sha256.tolist()

digest_index = {

    digest: i

    for i, digest in enumerate(DIGESTS)
}

fold_array = valid.cam_fold.to_numpy()

group_array = (
    valid.global_patient_group.astype(str).to_numpy()
)

print("Positive validation images:", len(valid))

print(
    "Patient / identity groups:",
    len(np.unique(group_array))
)


# ==================================================
# Load verified results.
# ==================================================

def verified_csv(path, expected):

    assert sha256_file(path) == expected

    return pd.read_csv(
        path,
        dtype={"sha256": str}
    )


modern = verified_csv(

    MIX / "cam_anatomy_case_metrics.csv",

    mix_report["case_metrics_sha256"]
)

historical = verified_csv(

    HIST / "historical_case_metrics.csv",

    historical_report["case_metrics_sha256"]
)

anatomy = verified_csv(

    ANA / "anatomy_only_case_metrics.csv",

    anatomy_report["baseline_case_metrics_sha256"]
)


# ==================================================
# Fixed candidate families.
#
# Adaptive fold-selected CAM recipes are excluded.
# ==================================================

FIXED_CAM = [

    "IND_CONVNEXT_V4",

    "IND_DENSENET_V5_B",

    "IND_DENSENET_V5_D",

    "IND_SWIN_V5",

    "MULTI_CONVNEXT_V4",

    "MULTI_DENSENET_V5_D",

    "PAIR_CONVNEXT",

    "PAIR_SWIN"
]

modern = modern[
    modern.base_cam.isin(FIXED_CAM)
].copy()

assert len(modern) == 46 * 8 * 48

modern["candidate_id"] = (

    "MODERN|||"

    + modern.configuration
)

modern["family"] = np.where(

    modern.base_cam.str.startswith("IND_"),

    "MODERN_INDIVIDUAL",

    np.where(

        modern.base_cam.str.startswith("MULTI_"),

        "MODERN_MULTILAYER",

        "MODERN_CROSS_VERSION"
    )
)


# ==================================================
# Historical fixed configurations.
# ==================================================

historical = historical[

    historical.evaluation.eq(
        "LEGACY_CONTROLLED"
    )

].copy()

assert len(historical) == 46 * 2 * 68

historical["candidate_id"] = (

    "LEGACY|||"

    + historical.model_id

    + "|||"

    + historical.method
)

historical["family"] = np.where(

    historical.model_id.eq("V4_DenseNet_F"),

    "LEGACY_V4",

    "LEGACY_V5"
)


# ==================================================
# Anatomy-only controls.
# ==================================================

anatomy = anatomy[

    anatomy.method.isin([

        "ANATOMY_BINARY",

        "ANATOMY_SOFT",

        "ANATOMY_DISTANCE_INSIDE",

        "ANATOMY_ZONE_DISTANCE_MAX",

        "ANATOMY_OUTSIDE_DECAY_0.010",

        "ANATOMY_OUTSIDE_DECAY_0.025",

        "ANATOMY_OUTSIDE_DECAY_0.050"
    ])

].copy()

assert len(anatomy) == 46 * 7

anatomy["candidate_id"] = (

    "ANATOMY|||"

    + anatomy.method
)

anatomy["family"] = "ANATOMY_ONLY"


# ==================================================
# Unified candidate registry.
# ==================================================

columns = [

    "candidate_id",

    "family",

    "sha256",

    "fold",

    "patient_group",

    "top1_hit",

    "top3_hit",

    "top5_hit",

    "pixel_ap"
]

cases = pd.concat(

    [

        modern[columns],

        historical[columns],

        anatomy[columns]
    ],

    ignore_index=True
)

assert len(cases) == 46 * 527

assert not cases.duplicated([

    "candidate_id",

    "sha256"

]).any()

assert cases.groupby(

    "candidate_id"

).size().eq(46).all()

fold_lookup = valid.set_index(
    "sha256"
).cam_fold.to_dict()

group_lookup = valid.set_index(
    "sha256"
).global_patient_group.astype(str).to_dict()

assert cases.fold.eq(

    cases.sha256.map(fold_lookup)

).all()

assert cases.patient_group.astype(str).eq(

    cases.sha256.map(group_lookup)

).all()

assert cases.pixel_ap.notna().all()

registry = cases[

    ["candidate_id", "family"]

].drop_duplicates().sort_values(

    "candidate_id"

).reset_index(drop=True)

assert len(registry) == 527

CANDIDATES = registry.candidate_id.tolist()

FAMILIES = sorted(
    registry.family.unique()
)

print("\nCANDIDATE FAMILIES")

print(

    registry.groupby(
        "family"
    ).size().to_string()
)


# ==================================================
# Cached candidate metric matrices.
#
# Shape: candidate configurations x images.
# ==================================================

METRICS = [

    "top1_hit",

    "top3_hit",

    "top5_hit",

    "pixel_ap"
]

matrix = {}

for metric in METRICS:

    values = cases.pivot(

        index="candidate_id",

        columns="sha256",

        values=metric

    ).loc[CANDIDATES, DIGESTS].to_numpy(

        dtype=np.float64
    )

    assert values.shape == (527, 46)
    assert np.isfinite(values).all()

    matrix[metric] = values

family_indices = {

    family:

        np.flatnonzero(

            registry.family.to_numpy()
            == family
        )

    for family in FAMILIES
}


# ==================================================
# Objective functions.
# ==================================================

OBJECTIVES = [

    "TOP1",

    "BALANCED",

    "TOP5"
]


def objective_scores(top1, top3, top5, ap, objective):

    if objective == "TOP1":

        return top1

    if objective == "TOP5":

        return top5

    if objective == "BALANCED":

        return (

            0.40 * top1

            + 0.30 * top3

            + 0.20 * top5

            + 0.10 * ap
        )

    raise ValueError(objective)


def choose_candidate(
    candidate_indices,
    image_indices,
    objective
):

    scores = {

        metric:

            matrix[metric][

                np.ix_(
                    candidate_indices,
                    image_indices
                )

            ].mean(axis=1)

        for metric in METRICS
    }

    primary = objective_scores(

        scores["top1_hit"],

        scores["top3_hit"],

        scores["top5_hit"],

        scores["pixel_ap"],

        objective
    )

    ranking = sorted(

        range(len(candidate_indices)),

        key=lambda j: (

            -primary[j],

            -scores["top1_hit"][j],

            -scores["top3_hit"][j],

            -scores["pixel_ap"][j],

            -scores["top5_hit"][j],

            CANDIDATES[candidate_indices[j]]
        )
    )

    return int(
        candidate_indices[ranking[0]]
    )


def verify_split(train, heldout):

    assert len(train) > 0
    assert len(heldout) > 0

    assert not (

        set(train)

        & set(heldout)
    )

    assert not (

        set(group_array[train])

        & set(group_array[heldout])
    )


def prediction_rows(
    candidate,
    image_indices,
    objective,
    outer_fold,
    strategy,
    family
):

    records = []

    for index in image_indices:

        records.append({

            "sha256":
                DIGESTS[index],

            "source":
                valid.iloc[index].source,

            "patient_group":
                group_array[index],

            "outer_fold":
                int(outer_fold),

            "objective":
                objective,

            "strategy":
                strategy,

            "family":
                family,

            "candidate_id":
                CANDIDATES[candidate],

            **{

                metric:

                    float(matrix[metric][candidate, index])

                for metric in METRICS
            }
        })

    return records


# ==================================================
# Nested candidate-family selection.
# ==================================================

outer_records = []
inner_records = []
choice_records = []

all_indices = np.arange(
    len(CANDIDATES)
)

for outer_fold in folds:

    outer_train = np.flatnonzero(

        fold_array != outer_fold
    )

    outer_test = np.flatnonzero(

        fold_array == outer_fold
    )

    verify_split(
        outer_train,
        outer_test
    )

    inner_folds = [

        fold

        for fold in folds

        if fold != outer_fold
    ]

    assert len(inner_folds) == 4

    print(

        f"\nOUTER FOLD {outer_fold}"

        f" | train={len(outer_train)}"

        f" | heldout={len(outer_test)}",

        flush=True
    )

    for objective in OBJECTIVES:

        family_scores = []

        for family in FAMILIES:

            candidate_indices = (
                family_indices[family]
            )

            inner_predictions = []

            for inner_fold in inner_folds:

                inner_train = np.flatnonzero(

                    (fold_array != outer_fold)

                    &

                    (fold_array != inner_fold)
                )

                inner_test = np.flatnonzero(

                    fold_array == inner_fold
                )

                verify_split(

                    inner_train,

                    inner_test
                )

                verify_split(

                    inner_train,

                    outer_test
                )

                verify_split(

                    inner_test,

                    outer_test
                )

                chosen = choose_candidate(

                    candidate_indices,

                    inner_train,

                    objective
                )

                for index in inner_test:

                    record = {

                        "outer_fold":
                            int(outer_fold),

                        "inner_fold":
                            int(inner_fold),

                        "objective":
                            objective,

                        "family":
                            family,

                        "sha256":
                            DIGESTS[index],

                        "candidate_id":
                            CANDIDATES[chosen],

                        **{

                            metric:

                                float(
                                    matrix[metric][chosen, index]
                                )

                            for metric in METRICS
                        }
                    }

                    inner_predictions.append(record)
                    inner_records.append(record)

            frame = pd.DataFrame(
                inner_predictions
            )

            assert len(frame) == len(outer_train)

            assert frame.sha256.is_unique

            averages = frame[
                METRICS
            ].mean()

            score = objective_scores(

                averages["top1_hit"],

                averages["top3_hit"],

                averages["top5_hit"],

                averages["pixel_ap"],

                objective
            )

            family_scores.append({

                "family":
                    family,

                "score":
                    float(score),

                "top1":
                    float(averages["top1_hit"]),

                "top3":
                    float(averages["top3_hit"]),

                "top5":
                    float(averages["top5_hit"]),

                "pixel_ap":
                    float(averages["pixel_ap"])
            })

            # Family-specific outer-fold performance.

            refitted = choose_candidate(

                candidate_indices,

                outer_train,

                objective
            )

            outer_records.extend(

                prediction_rows(

                    refitted,

                    outer_test,

                    objective,

                    outer_fold,

                    "FAMILY_SPECIFIC",

                    family
                )
            )

        # Choose the family using inner-fold predictions.

        ranked = sorted(

            family_scores,

            key=lambda row: (

                -row["score"],

                -row["top1"],

                -row["top3"],

                -row["pixel_ap"],

                row["family"]
            )
        )

        best_family = ranked[0]["family"]

        chosen = choose_candidate(

            family_indices[best_family],

            outer_train,

            objective
        )

        outer_records.extend(

            prediction_rows(

                chosen,

                outer_test,

                objective,

                outer_fold,

                "NESTED_FAMILY_SELECTION",

                best_family
            )
        )

        # Comparator: direct outer-training recipe selection.

        direct = choose_candidate(

            all_indices,

            outer_train,

            objective
        )

        outer_records.extend(

            prediction_rows(

                direct,

                outer_test,

                objective,

                outer_fold,

                "DIRECT_RECIPE_SELECTION",

                registry.iloc[direct].family
            )
        )

        choice_records.append({

            "outer_fold":
                int(outer_fold),

            "objective":
                objective,

            "selected_family":
                best_family,

            "nested_candidate":
                CANDIDATES[chosen],

            "direct_candidate":
                CANDIDATES[direct],

            "inner_selection_score":
                ranked[0]["score"]
        })

        print(

            f"  {objective:8s}"

            f" | family={best_family}"

            f" | inner_score={ranked[0]['score']:.4f}",

            flush=True
        )


# ==================================================
# Save predictions and selections.
# ==================================================

outer = pd.DataFrame(
    outer_records
)

inner = pd.DataFrame(
    inner_records
)

choices = pd.DataFrame(
    choice_records
)

expected_outer = (

    46 * len(OBJECTIVES)

    * (len(FAMILIES) + 2)
)

assert len(outer) == expected_outer

assert len(choices) == 15

assert not outer[

    outer.strategy.eq(
        "NESTED_FAMILY_SELECTION"
    )

].duplicated([

    "objective",

    "sha256"

]).any()

outer_path = OUT / "outer_oof_case_metrics.csv"

outer.to_csv(

    outer_path,

    index=False,

    encoding="utf-8-sig"
)

inner.to_csv(

    OUT / "inner_oof_case_metrics.csv",

    index=False,

    encoding="utf-8-sig"
)

choices.to_csv(

    OUT / "nested_fold_selections.csv",

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# Main OOF summary.
# ==================================================

main = outer[

    outer.strategy.ne("FAMILY_SPECIFIC")

].groupby([

    "strategy",

    "objective"

]).agg(

    images=("sha256", "size"),

    top1=("top1_hit", "mean"),

    top3=("top3_hit", "mean"),

    top5=("top5_hit", "mean"),

    pixel_ap=("pixel_ap", "mean")

).reset_index()

assert len(main) == 6

assert main.images.eq(46).all()

main.to_csv(

    OUT / "nested_selection_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nNESTED VS DIRECT RECIPE SELECTION")

print(

    main.round(6).to_string(index=False)
)


# ==================================================
# Family-specific OOF summary.
# ==================================================

family_summary = outer[

    outer.strategy.eq("FAMILY_SPECIFIC")

].groupby([

    "family",

    "objective"

]).agg(

    images=("sha256", "size"),

    top1=("top1_hit", "mean"),

    top3=("top3_hit", "mean"),

    top5=("top5_hit", "mean"),

    pixel_ap=("pixel_ap", "mean")

).reset_index()

assert family_summary.images.eq(46).all()

family_summary.to_csv(

    OUT / "family_specific_oof_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nFAMILY-SPECIFIC OOF - TOP1 OBJECTIVE")

print(

    family_summary[

        family_summary.objective.eq("TOP1")

    ].sort_values(

        ["top1", "top3", "pixel_ap"],

        ascending=False

    ).round(6).to_string(index=False)
)

print("\nFAMILY-SPECIFIC OOF - BALANCED OBJECTIVE")

print(

    family_summary[

        family_summary.objective.eq("BALANCED")

    ].sort_values(

        ["top1", "top3", "pixel_ap"],

        ascending=False

    ).round(6).to_string(index=False)
)


# ==================================================
# Selection stability.
# ==================================================

stability = choices.groupby([

    "objective",

    "selected_family"

]).size().reset_index(

    name="selected_folds"
)

stability.to_csv(

    OUT / "family_selection_stability.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nFAMILY SELECTION STABILITY")

print(

    stability.to_string(index=False)
)


# ==================================================
# Full VALID refit recommendations.
#
# These are configuration recommendations,
# not independent evaluation results.
# ==================================================

refit_records = []

all_images = np.arange(
    len(DIGESTS)
)

for family in FAMILIES:

    for objective in OBJECTIVES:

        chosen = choose_candidate(

            family_indices[family],

            all_images,

            objective
        )

        refit_records.append({

            "family":
                family,

            "objective":
                objective,

            "candidate_id":
                CANDIDATES[chosen],

            **{

                metric:

                    float(
                        matrix[metric][chosen].mean()
                    )

                for metric in METRICS
            }
        })

pd.DataFrame(refit_records).to_csv(

    OUT / "full_valid_refit_recommendations.csv",

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# Final report.
# ==================================================

report = {

    "status":

        "GRADCAM_FIXED_RECIPE_NESTED_CV_COMPLETE",

    "primary_cohort": "MODERN_COMMON",

    "positive_images": 46,

    "patient_identity_groups":

        len(np.unique(group_array)),

    "modern_fixed_candidates": 384,

    "historical_fixed_candidates": 136,

    "anatomy_only_candidates": 7,

    "total_fixed_candidates": len(CANDIDATES),

    "candidate_families": FAMILIES,

    "outer_folds": 5,

    "inner_folds_per_outer_fold": 4,

    "selection_objectives": OBJECTIVES,

    "outer_oof_records": len(outer),

    "inner_oof_records": len(inner),

    "outer_fold_selections": len(choices),

    "adaptive_heterogeneous_recipes_excluded": True,

    "adaptive_candidate_pool_recipes_excluded": True,

    "patient_group_split_integrity": True,

    "fixed_candidate_shortlist_previously_valid_selected":
        True,

    "complete_end_to_end_selection_nested":
        False,

    "independent_evaluation": False,

    "test_images_used": False,

    "new_gpu_inference": False,

    "model_weights_modified": False,

    "gradcam_component_frozen": False,

    "validation_lock_sha256": lock_hash,

    "outer_oof_sha256":
        sha256_file(outer_path),

    "runtime_seconds":
        time.perf_counter() - START
}

(OUT / "fixed_recipe_nested_cv_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

