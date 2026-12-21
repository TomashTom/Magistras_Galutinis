import json
import hashlib
import time

from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent

FUSION = EXP / "results/fusion_v6"

PREP = FUSION / "validation_preparation"
REG = FUSION / "bbox_candidate_registry"
FEAT = FUSION / "candidate_features"

OUT = FUSION / "fixed_reranking"

OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

EPS = 1e-12

print("=" * 90)
print("FUSION V6 - FIXED MATHEMATICAL BBOX RERANKING")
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
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()


def file_entry(path):

    return {

        "path": str(Path(path).resolve()),

        "sha256": sha256_file(path)
    }


def verified_csv(entry):

    assert sha256_file(entry["path"]) == (
        entry["sha256"]
    )

    return pd.read_csv(
        entry["path"],
        dtype={"sha256": str}
    )


# ==================================================
# Verify frozen components and previous artifacts.
# ==================================================

prep_path = (
    PREP / "fusion_validation_preparation_report.json"
)

registry_path = (
    REG / "bbox_candidate_registry_report.json"
)

features_path = (
    FEAT / "candidate_features_report.json"
)

prep = read_json(prep_path)
registry = read_json(registry_path)
feature_report = read_json(features_path)

assert prep["status"] == (
    "FUSION_V6_VALIDATION_PREPARED"
)

assert registry["status"] == (
    "FUSION_V6_BBOX_CANDIDATE_REGISTRY_COMPLETE"
)

assert feature_report["status"] == (
    "FUSION_V6_CANDIDATE_FEATURES_COMPLETE"
)

for report in [prep, registry, feature_report]:

    assert report["test_images_used"] is False

for name, entry in prep["frozen_components"].items():

    assert sha256_file(entry["path"]) == (
        entry["sha256"]
    )

    assert read_json(entry["path"])["status"] == "FROZEN"

assert sha256_file(registry_path) == (

    feature_report["candidate_registry_report"]["sha256"]
)

assert sha256_file(prep_path) == (

    registry["preparation_report"]["sha256"]
)

print("Frozen components: PASS")
print("Research dependencies: PASS")


# ==================================================
# Load GT-independent inputs.
# ==================================================

valid = verified_csv(
    prep["validation_manifest"]
)

features = verified_csv(
    feature_report["candidate_features"]
)

members = verified_csv(
    registry["pool_membership"]
)

assert len(valid) == 154
assert len(features) == 17039

assert features.candidate_id.is_unique

assert valid.sha256.is_unique

assert not features.isna().any().any()

FORBIDDEN = {

    "label",

    "max_gt_iou",

    "target_iou50",

    "target_iou75",

    "evaluation_boxes_json",

    "fold",

    "cam_fold",

    "patient_group",

    "global_patient_group",

    "source"
}

assert not (
    FORBIDDEN & set(features.columns)
)

print("Candidate features: PASS")


# ==================================================
# Predefined candidate pools.
#
# Pool selection is not optimized here.
# ==================================================

POOLS = [

    "P01_HYBRID_TOP1",

    "P02_HYBRID_TOP3",

    "P04_HYBRID_TOP10",

    "P06_INDIVIDUAL_TOP3",

    "P07_INDIVIDUAL_TOP5",

    "P08_HYBRID5_IND3",

    "P09_HYBRID10_IND5",

    "P10_HYBRID10_IND10"
]

assert set(POOLS) <= set(members.pool)

features = features.set_index(
    "candidate_id",
    drop=False
)

CAM_METHODS = [

    "CAM_A",

    "CAM_B",

    "CAM_C",

    "CAM_D",

    "CAM_E",

    "CAM_F",

    "CAM_G"
]


# ==================================================
# Universal bounded scoring functions.
#
# No fitted preprocessing or GT-dependent
# parameters are used.
# ==================================================

def values(frame, column):

    result = frame[column].to_numpy(
        dtype=np.float64
    )

    assert np.isfinite(result).all()

    return result


def bounded(array):

    return np.clip(
        array,
        0.0,
        1.0
    )


def geometric_mean(components):

    stack = np.stack(
        components
    )

    return np.prod(
        bounded(stack),
        axis=0
    ) ** (1.0 / len(components))


def detector_score(frame, mode):

    if mode == "RAW":

        return bounded(

            values(frame, "detector_score")
        )

    if mode == "RANK":

        return bounded(

            values(frame, "source_reciprocal_rank")
        )

    if mode == "RAW_RANK":

        return bounded(

            0.5 * values(frame, "detector_score")

            + 0.5 * values(
                frame,
                "source_reciprocal_rank"
            )
        )

    raise ValueError(mode)


def consensus_score(frame):

    return bounded(

        0.5 * values(
            frame,
            "detector_consensus_mean_iou"
        )

        + 0.5 * values(
            frame,
            "detector_consensus50_fraction"
        )
    )


def anatomy_score(frame):

    available = values(
        frame,
        "anatomy_available"
    ).astype(bool)

    overlap = values(
        frame,
        "anatomy_bbox_fraction"
    )

    distance = values(
        frame,
        "anatomy_center_distance"
    )

    proximity = np.exp(
        -distance / 0.05
    )

    score = bounded(

        0.5 * overlap

        + 0.5 * proximity
    )

    # Missing anatomy is neutral rather than
    # a hard rejection.

    return np.where(
        available,
        score,
        0.5
    )


# ==================================================
# CAM scoring.
#
# Energy enrichment is bounded to prevent
# extreme small-box scores dominating.
# ==================================================

def cam_score(frame, method, mode):

    prefix = method.lower() + "_"

    point_available = values(
        frame,
        prefix + "points_available"
    ).astype(bool)

    rank_support = values(
        frame,
        prefix + "rank_support"
    )

    proximity = np.exp(

        -values(
            frame,
            prefix + "top1_distance"
        ) / 0.05
    )

    point_score = bounded(

        0.5 * rank_support

        + 0.5 * proximity
    )

    point_score = np.where(

        point_available,

        point_score,

        0.5
    )

    if method == "CAM_D":

        return point_score

    map_available = values(
        frame,
        prefix + "map_available"
    ).astype(bool)

    energy = values(
        frame,
        prefix + "energy"
    )

    enrichment = values(
        frame,
        prefix + "enrichment"
    )

    enrichment = (

        enrichment

        / (1.0 + enrichment)
    )

    peak = values(
        frame,
        prefix + "peak_relative"
    )

    if mode == "ENERGY":

        map_score = energy

    elif mode == "ENRICHMENT":

        map_score = enrichment

    elif mode == "PEAK":

        map_score = peak

    elif mode == "POINTS":

        return point_score

    elif mode == "BALANCED":

        map_score = (

            energy

            + enrichment

            + peak

        ) / 3.0

    else:

        raise ValueError(mode)

    map_score = np.where(

        map_available,

        bounded(map_score),

        0.5
    )

    if mode == "BALANCED":

        return bounded(

            0.5 * map_score

            + 0.5 * point_score
        )

    return map_score


def combined_cam_score(frame, mode):

    individual = {

        method: cam_score(
            frame,
            method,
            mode
        )

        for method in CAM_METHODS
    }

    # Group strongly related methods.
    #
    # These groups are not assumed independent.

    dense_family = np.mean(

        [

            individual["CAM_A"],

            individual["CAM_F"],

            individual["CAM_G"]

        ],

        axis=0
    )

    heterogeneous_family = np.mean(

        [

            individual["CAM_C"],

            individual["CAM_D"]

        ],

        axis=0
    )

    explainability_family = individual["CAM_B"]

    classifier_family = individual["CAM_E"]

    return np.mean(

        [

            dense_family,

            heterogeneous_family,

            explainability_family,

            classifier_family

        ],

        axis=0
    )


# ==================================================
# Fixed recipe construction.
#
# All component weights are equal.
# ==================================================

recipes = []

for detector_mode in [

    "RAW",

    "RANK",

    "RAW_RANK"
]:

    for formula in [

        "D",

        "D_S",

        "D_A",

        "D_S_A"
    ]:

        recipes.append({

            "detector": detector_mode,

            "formula": formula,

            "cam_method": "NONE",

            "cam_mode": "NONE",

            "aggregation": "ADDITIVE"
        })

recipes.append({

    "detector": "NONE",

    "formula": "S",

    "cam_method": "NONE",

    "cam_mode": "NONE",

    "aggregation": "ADDITIVE"
})

for detector_mode in [

    "RAW",

    "RANK",

    "RAW_RANK"
]:

    for method in CAM_METHODS + ["GROUPED_CAM"]:

        for formula in [

            "D_C",

            "D_S_C",

            "D_A_C",

            "D_S_A_C"
        ]:

            recipes.append({

                "detector": detector_mode,

                "formula": formula,

                "cam_method": method,

                "cam_mode": "BALANCED",

                "aggregation": "ADDITIVE"
            })

        recipes.append({

            "detector": detector_mode,

            "formula": "D_S_A_C",

            "cam_method": method,

            "cam_mode": "BALANCED",

            "aggregation": "GEOMETRIC"
        })

for index, recipe in enumerate(
    recipes,
    1
):

    recipe["recipe_id"] = (
        f"R{index:03d}"
    )

assert len(recipes) == 133

recipe_path = OUT / "fixed_recipe_registry.json"

recipe_path.write_text(

    json.dumps(
        recipes,
        indent=2
    ),

    encoding="utf-8"
)

print("Fixed recipes:", len(recipes))
print("Candidate pools:", len(POOLS))
print("Optimized weights: NO")
print("GT loaded for scoring: NO")


# ==================================================
# Prediction generation.
#
# Candidate selection occurs before targets
# are loaded.
# ==================================================

predictions = []

pool_members = {

    (digest, pool): frame

    for (digest, pool), frame

    in members[
        members.pool.isin(POOLS)
    ].groupby(
        ["sha256", "pool"]
    )
}

for index, image in enumerate(

    valid[["sha256"]].itertuples(index=False),

    1
):

    digest = image.sha256

    for pool in POOLS:

        membership = pool_members.get(
            (digest, pool)
        )

        if membership is None:

            for recipe in recipes:

                predictions.append({

                    "sha256": digest,

                    "pool": pool,

                    "recipe_id":
                        recipe["recipe_id"],

                    "candidate_id": "",

                    "fusion_score": 0.0,

                    "candidate_count": 0
                })

            continue

        membership = membership.sort_values(
            "pool_position"
        )

        frame = features.loc[

            membership.candidate_id.tolist()

        ].copy()

        assert frame.sha256.eq(digest).all()

        D = {

            mode: detector_score(
                frame,
                mode
            )

            for mode in [
                "RAW",
                "RANK",
                "RAW_RANK"
            ]
        }

        S = consensus_score(frame)

        A = anatomy_score(frame)

        C = {

            method: cam_score(
                frame,
                method,
                "BALANCED"
            )

            for method in CAM_METHODS
        }

        C["GROUPED_CAM"] = combined_cam_score(
            frame,
            "BALANCED"
        )

        for recipe in recipes:

            components = []

            for key in recipe["formula"].split("_"):

                if key == "D":

                    components.append(
                        D[recipe["detector"]]
                    )

                elif key == "S":

                    components.append(S)

                elif key == "A":

                    components.append(A)

                elif key == "C":

                    components.append(

                        C[recipe["cam_method"]]
                    )

                else:

                    raise ValueError(key)

            if recipe["aggregation"] == "ADDITIVE":

                scores = np.mean(
                    components,
                    axis=0
                )

            elif recipe["aggregation"] == "GEOMETRIC":

                scores = geometric_mean(
                    components
                )

            else:

                raise ValueError(
                    recipe["aggregation"]
                )

            assert np.isfinite(scores).all()

            # Stable tie-breaking follows
            # original candidate pool order.

            winner = int(
                np.argmax(scores)
            )

            candidate = frame.iloc[winner]

            predictions.append({

                "sha256": digest,

                "pool": pool,

                "recipe_id":
                    recipe["recipe_id"],

                "candidate_id":
                    candidate.candidate_id,

                "fusion_score":
                    float(scores[winner]),

                "candidate_count":
                    len(frame)
            })

    if (

        index == 1

        or index % 20 == 0

        or index == len(valid)
    ):

        print(

            f"IMAGE {index:03d}/{len(valid)}"

            f" | predictions={len(predictions)}",

            flush=True
        )

predictions = pd.DataFrame(
    predictions
)

assert len(predictions) == (

    len(valid)

    * len(POOLS)

    * len(recipes)
)

assert not predictions.duplicated([

    "sha256",

    "pool",

    "recipe_id"

]).any()

prediction_path = OUT / "fixed_reranking_predictions.csv"

predictions.to_csv(

    prediction_path,

    index=False,

    encoding="utf-8-sig"
)

prediction_hash = sha256_file(
    prediction_path
)

print("\nGT-independent predictions: COMPLETE")

print("Predictions:", len(predictions))


# ==================================================
# Load evaluation targets only after scoring.
# ==================================================

targets = verified_csv(
    registry["evaluation_targets"]
)

targets = targets[[

    "candidate_id",

    "max_gt_iou"
]]

assert targets.candidate_id.is_unique

evaluation = predictions.merge(

    targets,

    on="candidate_id",

    how="left",

    validate="many_to_one"
)

assert evaluation.loc[

    evaluation.candidate_id.ne(""),

    "max_gt_iou"

].notna().all()

evaluation["max_gt_iou"] = (

    evaluation.max_gt_iou.fillna(0.0)
)

evaluation = evaluation.merge(

    valid[[

        "sha256",

        "label",

        "source",

        "cam_fold",

        "global_patient_group"

    ]],

    on="sha256",

    validate="many_to_one"
)

evaluation["hit50"] = (

    evaluation.max_gt_iou >= 0.50

).astype(int)

evaluation["hit75"] = (

    evaluation.max_gt_iou >= 0.75

).astype(int)


# ==================================================
# Baseline comparison.
# ==================================================

baseline_recipe = next(

    recipe["recipe_id"]

    for recipe in recipes

    if recipe["formula"] == "D"

    and recipe["detector"] == "RAW"
)

baseline = evaluation[

    evaluation.pool.eq(
        "P01_HYBRID_TOP1"
    )

    & evaluation.recipe_id.eq(
        baseline_recipe
    )

][[

    "sha256",

    "max_gt_iou",

    "hit50",

    "hit75"

]].rename(columns={

    "max_gt_iou": "baseline_iou",

    "hit50": "baseline_hit50",

    "hit75": "baseline_hit75"
})

assert len(baseline) == 154

evaluation = evaluation.merge(

    baseline,

    on="sha256",

    validate="many_to_one"
)

positive = evaluation[
    evaluation.label.eq(1)
].copy()

positive["rescued50"] = (

    positive.baseline_hit50.eq(0)

    & positive.hit50.eq(1)

).astype(int)

positive["regressed50"] = (

    positive.baseline_hit50.eq(1)

    & positive.hit50.eq(0)

).astype(int)

positive["rescued75"] = (

    positive.baseline_hit75.eq(0)

    & positive.hit75.eq(1)

).astype(int)

positive["regressed75"] = (

    positive.baseline_hit75.eq(1)

    & positive.hit75.eq(0)

).astype(int)

positive["iou_gain"] = (

    positive.max_gt_iou

    - positive.baseline_iou
)

assert positive[

    positive.pool.eq(
        "P01_HYBRID_TOP1"
    )

    & positive.recipe_id.eq(
        baseline_recipe
    )

].hit50.sum() == 39


# ==================================================
# Full VALID descriptive results.
# Not independent performance estimates.
# ==================================================

summary = positive.groupby([

    "pool",

    "recipe_id"

]).agg(

    images=("sha256", "size"),

    mean_iou=("max_gt_iou", "mean"),

    median_iou=("max_gt_iou", "median"),

    hits50=("hit50", "sum"),

    hits75=("hit75", "sum"),

    mean_iou_gain=("iou_gain", "mean"),

    rescued50=("rescued50", "sum"),

    regressed50=("regressed50", "sum"),

    rescued75=("rescued75", "sum"),

    regressed75=("regressed75", "sum"),

    mean_candidates=("candidate_count", "mean")

).reset_index()

assert summary.images.eq(46).all()

summary = summary.merge(

    pd.DataFrame(recipes),

    on="recipe_id",

    validate="many_to_one"
)

summary["net_rescued50"] = (

    summary.rescued50

    - summary.regressed50
)

summary["net_rescued75"] = (

    summary.rescued75

    - summary.regressed75
)


# ==================================================
# Fold and source-specific diagnostics.
# No selection or parameter fitting.
# ==================================================

fold_summary = positive.groupby([

    "pool",

    "recipe_id",

    "cam_fold"

]).agg(

    images=("sha256", "size"),

    mean_iou=("max_gt_iou", "mean"),

    hit50_rate=("hit50", "mean"),

    hit75_rate=("hit75", "mean")

).reset_index()

stability = fold_summary.groupby([

    "pool",

    "recipe_id"

]).agg(

    worst_fold_iou=("mean_iou", "min"),

    fold_iou_std=("mean_iou", "std"),

    worst_fold_hit50=("hit50_rate", "min")

).reset_index()

summary = summary.merge(

    stability,

    on=["pool", "recipe_id"],

    validate="one_to_one"
)

source_summary = positive.groupby([

    "pool",

    "recipe_id",

    "source"

]).agg(

    images=("sha256", "size"),

    mean_iou=("max_gt_iou", "mean"),

    hits50=("hit50", "sum"),

    hits75=("hit75", "sum"),

    rescued50=("rescued50", "sum"),

    regressed50=("regressed50", "sum")

).reset_index()


# ==================================================
# Negative image diagnostics.
#
# A selected box is not a fracture diagnosis.
# ==================================================

negative = evaluation[
    evaluation.label.eq(0)
]

negative_summary = negative.groupby([

    "pool",

    "recipe_id"

]).agg(

    images=("sha256", "size"),

    nonempty_images=(

        "candidate_count",

        lambda x: int(x.gt(0).sum())
    ),

    mean_selected_score=("fusion_score", "mean"),

    median_selected_score=("fusion_score", "median"),

    p95_selected_score=(

        "fusion_score",

        lambda x: x.quantile(0.95)
    )

).reset_index()

assert negative_summary.images.eq(108).all()


# ==================================================
# Save evaluation artifacts.
# ==================================================

summary = summary.sort_values(

    [

        "mean_iou",

        "hits50",

        "hits75",

        "recipe_id",

        "pool"
    ],

    ascending=[
        False,
        False,
        False,
        True,
        True
    ]
)

summary_path = OUT / "fixed_reranking_summary.csv"

positive_path = OUT / "positive_case_metrics.csv"

fold_path = OUT / "fold_specific_metrics.csv"

source_path = OUT / "source_specific_metrics.csv"

negative_path = OUT / "negative_score_diagnostics.csv"

for frame, path in [

    (summary, summary_path),

    (positive, positive_path),

    (fold_summary, fold_path),

    (source_summary, source_path),

    (negative_summary, negative_path)
]:

    frame.to_csv(

        path,

        index=False,

        encoding="utf-8-sig"
    )

assert sha256_file(prediction_path) == prediction_hash


# ==================================================
# Compact terminal summaries.
# ==================================================

display_columns = [

    "pool",

    "recipe_id",

    "detector",

    "formula",

    "cam_method",

    "aggregation",

    "mean_iou",

    "hits50",

    "hits75",

    "rescued50",

    "regressed50"
]

print("\nBASELINE")

print(

    summary[

        summary.pool.eq(
            "P01_HYBRID_TOP1"
        )

        & summary.recipe_id.eq(
            baseline_recipe
        )

    ][display_columns].round(5).to_string(index=False)
)

print("\nTOP 15 EXPLORATORY FIXED RECIPES")

print(

    summary.head(15)[

        display_columns

    ].round(5).to_string(index=False)
)

print("\nP09 BEST FIXED RECIPES")

print(

    summary[

        summary.pool.eq(
            "P09_HYBRID10_IND5"
        )

    ].head(12)[

        display_columns

    ].round(5).to_string(index=False)
)

print("\nBEST DESCRIPTIVE RESULT BY CAM METHOD")

by_cam = summary[

    summary.cam_method.ne("NONE")

].drop_duplicates(
    "cam_method"
)

print(

    by_cam[

        display_columns

    ].round(5).to_string(index=False)
)

print("\nBEST DESCRIPTIVE RESULT BY POOL")

print(

    summary.drop_duplicates("pool")[

        display_columns

    ].round(5).to_string(index=False)
)


# ==================================================
# Final report.
# ==================================================

report = {

    "status":

        "FUSION_V6_FIXED_RERANKING_COMPLETE",

    "validation_images": 154,

    "positive_images": 46,

    "negative_images": 108,

    "fixed_recipes": len(recipes),

    "candidate_pools": len(POOLS),

    "recipe_pool_combinations":
        len(summary),

    "prediction_records":
        len(predictions),

    "positive_evaluation_records":
        len(positive),

    "negative_evaluation_records":
        len(negative),

    "equal_component_weights": True,

    "ground_truth_loaded_after_scoring": True,

    "candidate_features_gt_independent": True,

    "patient_identity_used_for_scoring": False,

    "source_dataset_used_for_scoring": False,

    "fold_used_for_scoring": False,

    "calibrated_confidence_used": False,

    "cross_model_raw_score_baseline_included": True,

    "model_parameters_fitted": False,

    "fusion_weights_optimized": False,

    "feature_selection_optimized": False,

    "candidate_boxes_modified": False,

    "classifier_hard_gate_applied": False,

    "anatomy_hard_gate_applied": False,

    "new_gpu_inference": False,

    "model_weights_modified": False,

    "test_images_used": False,

    "independent_evaluation": False,

    "full_valid_results_exploratory": True,

    "best_recipe_selection_final": False,

    "fusion_component_frozen": False,

    "recipe_registry":
        file_entry(recipe_path),

    "predictions":
        file_entry(prediction_path),

    "summary":
        file_entry(summary_path),

    "positive_case_metrics":
        file_entry(positive_path),

    "fold_metrics":
        file_entry(fold_path),

    "source_metrics":
        file_entry(source_path),

    "negative_diagnostics":
        file_entry(negative_path),

    "runtime_seconds":
        time.perf_counter()-START
}

(OUT / "fixed_reranking_report.json").write_text(

    json.dumps(
        report,
        indent=2,
        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

