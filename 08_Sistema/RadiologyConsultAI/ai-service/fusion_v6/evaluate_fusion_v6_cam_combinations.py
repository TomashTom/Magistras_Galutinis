import ast
import json
import hashlib
import time

from pathlib import Path

import numpy as np
import pandas as pd

from fusion_v6_calibration import fit_for_split

EXP = Path(__file__).resolve().parent

FUSION = EXP / "results/fusion_v6"

PREP = FUSION / "validation_preparation"
REG = FUSION / "bbox_candidate_registry"
FEAT = FUSION / "candidate_features"
CAL = FUSION / "calibrated_reranking"
FIXED = FUSION / "fixed_reranking"

OUT = FUSION / "cam_combinations"

OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

print("=" * 90)
print("FUSION V6 - CAM COMPLEMENTARITY AND COMBINATIONS")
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


def file_entry(path):

    return {
        "path": str(Path(path).resolve()),
        "sha256": sha256_file(path)
    }


def verify_entry(entry):

    path = Path(entry["path"])

    assert sha256_file(path) == entry["sha256"], path

    return path


def verified_csv(entry):

    return pd.read_csv(
        verify_entry(entry),
        dtype={"sha256": str}
    )


# ==================================================
# Verify previous research stages.
# ==================================================

prep_path = PREP / "fusion_validation_preparation_report.json"
reg_path = REG / "bbox_candidate_registry_report.json"
feat_path = FEAT / "candidate_features_report.json"
cal_path = CAL / "calibrated_reranking_report.json"
fixed_path = FIXED / "fixed_reranking_report.json"

prep = read_json(prep_path)
reg = read_json(reg_path)
feat = read_json(feat_path)
cal = read_json(cal_path)
fixed = read_json(fixed_path)

assert prep["status"] == (
    "FUSION_V6_VALIDATION_PREPARED"
)

assert reg["status"] == (
    "FUSION_V6_BBOX_CANDIDATE_REGISTRY_COMPLETE"
)

assert feat["status"] == (
    "FUSION_V6_CANDIDATE_FEATURES_COMPLETE"
)

assert cal["status"] == (
    "FUSION_V6_CALIBRATED_RERANKING_COMPLETE"
)

assert fixed["status"] == (
    "FUSION_V6_FIXED_RERANKING_COMPLETE"
)

for report in [prep, reg, feat, cal, fixed]:

    assert report["test_images_used"] is False

for name, entry in prep["frozen_components"].items():

    assert read_json(
        verify_entry(entry)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")

assert sha256_file(prep_path) == (
    reg["preparation_report"]["sha256"]
)

assert sha256_file(reg_path) == (
    feat["candidate_registry_report"]["sha256"]
)

assert sha256_file(feat_path) == (
    cal["candidate_features_report"]["sha256"]
)

verify_entry(cal["calibration_module"])
verify_entry(cal["predictions"])
verify_entry(fixed["predictions"])

print("Research integrity: PASS")


# ==================================================
# Load validated inputs.
# ==================================================

valid = verified_csv(
    prep["validation_manifest"]
)

features = verified_csv(
    feat["candidate_features"]
)

members = verified_csv(
    reg["pool_membership"]
)

targets = verified_csv(
    reg["evaluation_targets"]
)

assert len(valid) == 154
assert len(features) == 17039
assert len(targets) == 17039

assert valid.sha256.is_unique
assert features.candidate_id.is_unique
assert targets.candidate_id.is_unique

assert set(features.candidate_id) == (
    set(targets.candidate_id)
)

assert valid.groupby(
    "global_patient_group"
).cam_fold.nunique().eq(1).all()

assert "label" not in features.columns
assert "max_gt_iou" not in features.columns

feature_index = features.set_index(
    "candidate_id",
    drop=False
)

target_lookup = targets.set_index(
    "candidate_id"
)

data = features[[
    "candidate_id",
    "sha256",
    "source_model",
    "detector_score"
]].merge(

    targets[[
        "candidate_id",
        "max_gt_iou",
        "target_iou50",
        "target_iou75"
    ]],

    on="candidate_id",
    validate="one_to_one"

).merge(

    valid[[
        "sha256",
        "global_patient_group",
        "cam_fold"
    ]],

    on="sha256",
    validate="many_to_one"

).rename(columns={
    "global_patient_group": "patient_group",
    "cam_fold": "fold"
})

assert data.source_model.nunique() == 9

print("Candidate features: PASS")


# ==================================================
# Experimental design.
#
# Restricted number of pools and scoring families.
# ==================================================

POOLS = [
    "P02_HYBRID_TOP3",
    "P04_HYBRID_TOP10",
    "P06_INDIVIDUAL_TOP3",
    "P08_HYBRID5_IND3",
    "P09_HYBRID10_IND5"
]

DETECTORS = [
    "RANK",
    "BETA50",
    "RAW_BETA50",
    "EXPECTED_IOU"
]

CAM_METHODS = [
    "CAM_A", "CAM_B", "CAM_C",
    "CAM_D", "CAM_E", "CAM_F", "CAM_G"
]

CAM_MIXES = {

    "CM01_A_B":
        ["CAM_A", "CAM_B"],

    "CM02_B_D":
        ["CAM_B", "CAM_D"],

    "CM03_C_D":
        ["CAM_C", "CAM_D"],

    "CM04_B_G":
        ["CAM_B", "CAM_G"],

    "CM05_E_F":
        ["CAM_E", "CAM_F"],

    "CM06_D_E":
        ["CAM_D", "CAM_E"],

    "CM07_F_G":
        ["CAM_F", "CAM_G"],

    "CM08_B_D_G":
        ["CAM_B", "CAM_D", "CAM_G"],

    "CM09_C_D_E":
        ["CAM_C", "CAM_D", "CAM_E"],

    "CM10_ALL":
        CAM_METHODS,

    "CM11_GROUPED":
        CAM_METHODS
}

# Preserve all individual CAM controls.

for method in CAM_METHODS:

    CAM_MIXES[method] = [method]

CAM_MODES = [
    "ENERGY",
    "ENRICHMENT",
    "POINTS",
    "BALANCED"
]

AGGREGATIONS = [
    "MEAN",
    "MAX",
    "GEOMETRIC",
    "CONSENSUS"
]

FORMULAS = [
    "D_S_C",
    "D_S_A_C"
]

assert set(POOLS) <= set(members.pool)

pool_members = {

    (digest, pool): frame.sort_values("pool_position")

    for (digest, pool), frame

    in members[
        members.pool.isin(POOLS)
    ].groupby(["sha256", "pool"])
}


# ==================================================
# Universal feature scores.
# ==================================================

def values(frame, column):

    result = frame[column].to_numpy(
        dtype=np.float64
    )

    assert np.isfinite(result).all()

    return result


def bounded(array):

    return np.clip(array, 0.0, 1.0)


def consensus_score(frame):

    return bounded(

        0.5 * values(
            frame, "detector_consensus_mean_iou"
        )

        + 0.5 * values(
            frame, "detector_consensus50_fraction"
        )
    )


def anatomy_score(frame):

    available = values(
        frame, "anatomy_available"
    ).astype(bool)

    score = (

        0.5 * values(
            frame, "anatomy_bbox_fraction"
        )

        + 0.5 * np.exp(

            -values(
                frame, "anatomy_center_distance"
            ) / 0.05
        )
    )

    return np.where(
        available, bounded(score), 0.5
    )


def individual_cam_score(frame, method, mode):

    prefix = method.lower() + "_"

    point_available = values(
        frame, prefix+"points_available"
    ).astype(bool)

    point_score = (

        0.5 * values(
            frame, prefix+"rank_support"
        )

        + 0.5 * np.exp(

            -values(
                frame, prefix+"top1_distance"
            ) / 0.05
        )
    )

    point_score = np.where(

        point_available,

        bounded(point_score),

        0.5
    )

    if mode == "POINTS" or method == "CAM_D":

        return point_score

    map_available = values(
        frame, prefix+"map_available"
    ).astype(bool)

    energy = values(
        frame, prefix+"energy"
    )

    enrichment = values(
        frame, prefix+"enrichment"
    )

    enrichment = enrichment / (1 + enrichment)

    peak = values(
        frame, prefix+"peak_relative"
    )

    if mode == "ENERGY":

        score = energy

    elif mode == "ENRICHMENT":

        score = enrichment

    elif mode == "BALANCED":

        score = (energy + enrichment + peak) / 3

    else:

        raise ValueError(mode)

    score = np.where(
        map_available, bounded(score), 0.5
    )

    if mode == "BALANCED":

        return 0.5 * score + 0.5 * point_score

    return score


def aggregate_cam(scores, mode):

    scores = bounded(np.asarray(scores))

    if mode == "MEAN":

        return scores.mean(axis=0)

    if mode == "MAX":

        return scores.max(axis=0)

    if mode == "GEOMETRIC":

        return np.prod(
            scores, axis=0
        ) ** (1.0 / len(scores))

    if mode == "CONSENSUS":

        mean = scores.mean(axis=0)

        support = (
            scores >= 0.5
        ).mean(axis=0)

        return mean * (
            0.5 + 0.5 * support
        )

    raise ValueError(mode)


def combined_cam_scores(frame):

    result = {}

    for mode in CAM_MODES:

        individual = {

            method: individual_cam_score(
                frame, method, mode
            )

            for method in CAM_METHODS
        }

        for mix, methods in CAM_MIXES.items():

            if mix == "CM11_GROUPED":

                components = [

                    np.mean([
                        individual["CAM_A"],
                        individual["CAM_F"],
                        individual["CAM_G"]
                    ], axis=0),

                    np.mean([
                        individual["CAM_C"],
                        individual["CAM_D"]
                    ], axis=0),

                    individual["CAM_B"],

                    individual["CAM_E"]
                ]

            else:

                components = [
                    individual[m] for m in methods
                ]

            aggregations = (

                ["MEAN"]

                if len(methods) == 1

                else AGGREGATIONS
            )

            for aggregation in aggregations:

                key = (
                    mix,
                    mode,
                    aggregation
                )

                result[key] = aggregate_cam(

                    components,

                    aggregation
                )

    return result


# ==================================================
# Fixed recipe construction.
# ==================================================

recipes = []

for mix, methods in CAM_MIXES.items():

    # Avoid duplicating CAM-D point-only results.

    modes = (

        ["POINTS", "BALANCED"]

        if mix == "CAM_D"

        else CAM_MODES
    )

    aggregations = (

        ["MEAN"]

        if len(methods) == 1

        else AGGREGATIONS
    )

    for mode in modes:

        for aggregation in aggregations:

            for detector in DETECTORS:

                for formula in FORMULAS:

                    recipes.append({

                        "cam_mix": mix,

                        "cam_mode": mode,

                        "cam_aggregation": aggregation,

                        "detector": detector,

                        "formula": formula
                    })

for i, recipe in enumerate(recipes, 1):

    recipe["recipe_id"] = f"M{i:04d}"

recipe_path = OUT / "cam_recipe_registry.json"

recipe_path.write_text(

    json.dumps(recipes, indent=2),

    encoding="utf-8"
)

recipe_frame = pd.DataFrame(recipes)

print("\nEXPERIMENT DESIGN")
print("CAM configurations:", len(CAM_MIXES))
print("Fixed recipes:", len(recipes))
print("Candidate pools:", len(POOLS))
print("Optimized Fusion weights: NO")


# ==================================================
# Grouped OOF inference.
#
# Vectorized candidate scoring.
# ==================================================

prediction_parts = []
fit_audit = []
fold_calibrators = {}

folds = sorted(valid.cam_fold.unique())

recipe_ids = recipe_frame.recipe_id.to_numpy()

for fold in folds:

    train = valid[valid.cam_fold.ne(fold)]
    heldout = valid[valid.cam_fold.eq(fold)]

    train_sha = set(train.sha256)
    heldout_sha = set(heldout.sha256)

    train_groups = set(train.global_patient_group)
    heldout_groups = set(heldout.global_patient_group)

    assert not (train_sha & heldout_sha)
    assert not (train_groups & heldout_groups)

    calibrators, calibrated = fit_for_split(

        data,

        train_sha,

        heldout_sha
    )

    assert len(calibrators) == 9

    fold_calibrators[str(fold)] = calibrators

    calibration_index = calibrated.set_index(
        "candidate_id"
    )

    fit_audit.append({

        "fold": int(fold),

        "training_images": len(train),

        "heldout_images": len(heldout),

        "training_groups": len(train_groups),

        "heldout_groups": len(heldout_groups),

        "heldout_candidates": len(calibrated),

        "patient_group_overlap": 0
    })

    fold_records = 0

    for digest in heldout.sha256:

        for pool in POOLS:

            membership = pool_members.get(
                (digest, pool)
            )

            if membership is None:

                prediction_parts.append(
                    pd.DataFrame({

                        "sha256": digest,

                        "fold": int(fold),

                        "pool": pool,

                        "recipe_id": recipe_ids,

                        "candidate_id": "",

                        "fusion_score": 0.0,

                        "candidate_count": 0
                    })
                )

                fold_records += len(recipes)

                continue

            ids = membership.candidate_id.tolist()

            frame = feature_index.loc[ids]

            assert frame.sha256.eq(digest).all()

            cframe = calibration_index.loc[ids]

            D = {

                "RANK":
                    values(
                        frame,
                        "source_reciprocal_rank"
                    ),

                "BETA50":
                    values(cframe, "beta50"),

                "RAW_BETA50":
                    values(cframe, "raw_beta50"),

                "EXPECTED_IOU":
                    values(cframe, "expected_iou")
            }

            S = consensus_score(frame)
            A = anatomy_score(frame)
            C = combined_cam_scores(frame)

            score_rows = []

            for recipe in recipes:

                cam_key = (

                    recipe["cam_mix"],

                    recipe["cam_mode"],

                    recipe["cam_aggregation"]
                )

                detector = D[recipe["detector"]]

                cam = C[cam_key]

                if recipe["formula"] == "D_S_C":

                    score = (

                        detector + S + cam

                    ) / 3.0

                else:

                    score = (

                        detector + S + A + cam

                    ) / 4.0

                score_rows.append(score)

            scores = np.stack(score_rows)

            assert np.isfinite(scores).all()

            winner = scores.argmax(axis=1)

            best_scores = scores[

                np.arange(len(recipes)),

                winner
            ]

            candidate_ids = np.asarray(ids)

            prediction_parts.append(
                pd.DataFrame({

                    "sha256": digest,

                    "fold": int(fold),

                    "pool": pool,

                    "recipe_id": recipe_ids,

                    "candidate_id":

                        candidate_ids[winner],

                    "fusion_score": best_scores,

                    "candidate_count": len(ids)
                })
            )

            fold_records += len(recipes)

    print(

        f"FOLD {fold}"

        f" | train={len(train)}"

        f" | heldout={len(heldout)}"

        f" | predictions={fold_records}"

        " | group_overlap=0",

        flush=True
    )

predictions = pd.concat(

    prediction_parts,

    ignore_index=True
)

del prediction_parts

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

prediction_path = OUT / "cam_mix_oof_predictions.csv"

predictions.to_csv(

    prediction_path,

    index=False,

    encoding="utf-8-sig"
)

prediction_hash = sha256_file(
    prediction_path
)

fit_audit_path = OUT / "calibration_fit_audit.csv"

pd.DataFrame(fit_audit).to_csv(

    fit_audit_path,

    index=False,

    encoding="utf-8-sig"
)

fold_calibrator_path = OUT / "fold_calibrators.json"

fold_calibrator_path.write_text(

    json.dumps(

        fold_calibrators,

        indent=2,

        allow_nan=False
    ),

    encoding="utf-8"
)


# ==================================================
# Baseline evaluation.
# ==================================================

fixed_predictions = verified_csv(
    fixed["predictions"]
)

baseline = fixed_predictions[

    fixed_predictions.pool.eq(
        "P01_HYBRID_TOP1"
    )

    & fixed_predictions.recipe_id.eq("R001")

][["sha256", "candidate_id"]].copy()

assert len(baseline) == 154

baseline["baseline_iou"] = (

    baseline.candidate_id.map(

        target_lookup.max_gt_iou

    ).fillna(0.0)
)

baseline = baseline[[
    "sha256", "baseline_iou"
]]


# ==================================================
# Positive localization evaluation.
# ==================================================

positive_digests = set(

    valid.loc[
        valid.label.eq(1),
        "sha256"
    ]
)

positive = predictions[

    predictions.sha256.isin(positive_digests)

].copy()

positive["max_gt_iou"] = (

    positive.candidate_id.map(

        target_lookup.max_gt_iou
    )
)

assert positive.loc[

    positive.candidate_id.ne(""),

    "max_gt_iou"

].notna().all()

positive["max_gt_iou"] = (

    positive.max_gt_iou.fillna(0.0)
)

positive = positive.merge(

    baseline,

    on="sha256",

    validate="many_to_one"
)

positive = positive.merge(

    valid[[

        "sha256",

        "source",

        "global_patient_group"

    ]],

    on="sha256",

    validate="many_to_one"
)

positive["iou_gain"] = (

    positive.max_gt_iou

    - positive.baseline_iou
)

for threshold, fraction in [

    (50, 0.50),

    (75, 0.75)
]:

    positive[f"hit{threshold}"] = (

        positive.max_gt_iou >= fraction

    ).astype(int)

    baseline_hit = (

        positive.baseline_iou >= fraction
    )

    current_hit = (

        positive.max_gt_iou >= fraction
    )

    positive[f"rescued{threshold}"] = (

        ~baseline_hit & current_hit

    ).astype(int)

    positive[f"regressed{threshold}"] = (

        baseline_hit & ~current_hit

    ).astype(int)


# ==================================================
# Overall OOF performance.
# ==================================================

summary = positive.groupby([

    "pool",

    "recipe_id"

]).agg(

    images=("sha256", "size"),

    mean_iou=("max_gt_iou", "mean"),

    hits50=("hit50", "sum"),

    hits75=("hit75", "sum"),

    rescued50=("rescued50", "sum"),

    regressed50=("regressed50", "sum"),

    rescued75=("rescued75", "sum"),

    regressed75=("regressed75", "sum"),

    mean_iou_gain=("iou_gain", "mean"),

    mean_candidates=("candidate_count", "mean")

).reset_index()

assert summary.images.eq(46).all()

summary = summary.merge(

    recipe_frame,

    on="recipe_id",

    validate="many_to_one"
)

fold_summary = positive.groupby([

    "pool",

    "recipe_id",

    "fold"

]).agg(

    images=("sha256", "size"),

    mean_iou=("max_gt_iou", "mean"),

    hit50_rate=("hit50", "mean"),

    mean_iou_gain=("iou_gain", "mean")

).reset_index()

stability = fold_summary.groupby([

    "pool",

    "recipe_id"

]).agg(

    worst_fold_iou=("mean_iou", "min"),

    fold_iou_std=("mean_iou", "std"),

    improved_folds=(

        "mean_iou_gain",

        lambda x: int(x.gt(0).sum())
    )

).reset_index()

summary = summary.merge(

    stability,

    on=["pool", "recipe_id"],

    validate="one_to_one"
)


# ==================================================
# Reproduce corresponding previous controls.
# ==================================================

previous = verified_csv(

    cal["results"]["calibrated_reranking_summary"]
)

control_keys = [

    "pool",

    "detector",

    "formula",

    "cam_method"
]

control = summary[

    summary.cam_mix.isin(CAM_METHODS)

    & summary.cam_mode.eq("BALANCED")

    & summary.cam_aggregation.eq("MEAN")

].copy()

control = control.rename(columns={

    "cam_mix": "cam_method"
})

control = control.merge(

    previous[

        previous.aggregation.eq("ADDITIVE")

    ][control_keys + [

        "mean_iou",

        "hits50",

        "hits75"

    ]],

    on=control_keys,

    suffixes=("_new", "_previous"),

    validate="one_to_one"
)

assert len(control) == (

    len(POOLS)

    * len(DETECTORS)

    * len(FORMULAS)

    * len(CAM_METHODS)
)

control["iou_difference"] = (

    control.mean_iou_new

    - control.mean_iou_previous
)

max_control_difference = float(

    control.iou_difference.abs().max()
)

assert max_control_difference <= 1e-10

assert control.hits50_new.eq(
    control.hits50_previous
).all()

assert control.hits75_new.eq(
    control.hits75_previous
).all()

print("\nPREVIOUS CONTROL REPRODUCTION")
print("Controls:", len(control))
print("Maximum IoU difference:", max_control_difference)


# ==================================================
# Compare each CAM mix with constituent methods.
#
# Descriptive comparison, not independent
# model-selection evaluation.
# ==================================================

individual_summary = summary[

    summary.cam_mix.isin(CAM_METHODS)

    & summary.cam_aggregation.eq("MEAN")
]

single_lookup = {

    (

        row.pool,

        row.detector,

        row.formula,

        row.cam_mode,

        row.cam_mix

    ): row.mean_iou

    for row in individual_summary.itertuples(
        index=False
    )
}

mix_comparisons = []

for row in summary.itertuples(index=False):

    if row.cam_mix in CAM_METHODS:

        continue

    constituent_scores = []

    for method in CAM_MIXES[row.cam_mix]:

        key = (

            row.pool,

            row.detector,

            row.formula,

            row.cam_mode,

            method
        )

        # CAM-D is a point-only method.

        if method == "CAM_D" and key not in single_lookup:

            key = (

                row.pool,

                row.detector,

                row.formula,

                "POINTS",

                method
            )

        if key in single_lookup:

            constituent_scores.append(
                single_lookup[key]
            )

    if not constituent_scores:

        continue

    best_single = max(constituent_scores)

    mean_single = float(
        np.mean(constituent_scores)
    )

    mix_comparisons.append({

        "pool": row.pool,

        "recipe_id": row.recipe_id,

        "cam_mix": row.cam_mix,

        "cam_mode": row.cam_mode,

        "cam_aggregation": row.cam_aggregation,

        "detector": row.detector,

        "formula": row.formula,

        "mix_iou": row.mean_iou,

        "best_constituent_iou": best_single,

        "mean_constituent_iou": mean_single,

        "delta_vs_best_constituent":

            row.mean_iou-best_single,

        "delta_vs_mean_constituent":

            row.mean_iou-mean_single
    })

comparisons = pd.DataFrame(
    mix_comparisons
)


# ==================================================
# Negative diagnostics.
# ==================================================

negative = predictions[

    ~predictions.sha256.isin(positive_digests)
]

negative_summary = negative.groupby([

    "pool",

    "recipe_id"

]).agg(

    images=("sha256", "size"),

    mean_selected_score=("fusion_score", "mean"),

    p95_selected_score=(

        "fusion_score",

        lambda x: x.quantile(0.95)
    ),

    nonempty_images=(

        "candidate_count",

        lambda x: int(x.gt(0).sum())
    )

).reset_index()

assert negative_summary.images.eq(108).all()


# ==================================================
# Save artifacts.
# ==================================================

summary = summary.sort_values(

    ["mean_iou", "hits50", "hits75", "recipe_id", "pool"],

    ascending=[False, False, False, True, True]
)

files = {}

for name, frame in [

    ("cam_combination_summary", summary),

    ("positive_case_metrics", positive),

    ("fold_specific_metrics", fold_summary),

    ("negative_score_diagnostics", negative_summary),

    ("previous_control_reproduction", control),

    ("mix_vs_constituent_comparisons", comparisons)
]:

    path = OUT / f"{name}.csv"

    frame.to_csv(

        path,

        index=False,

        encoding="utf-8-sig"
    )

    files[name] = file_entry(path)

assert sha256_file(prediction_path) == prediction_hash


# ==================================================
# Compact terminal summaries.
# ==================================================

columns = [

    "pool",

    "detector",

    "formula",

    "cam_mix",

    "cam_mode",

    "cam_aggregation",

    "mean_iou",

    "hits50",

    "hits75",

    "rescued50",

    "regressed50",

    "improved_folds"
]

print("\nTOP 15 CAM RECIPES")

print(

    summary.head(15)[columns]

    .round(5)

    .to_string(index=False)
)

print("\nBEST RESULT BY CAM COMBINATION")

print(

    summary.drop_duplicates("cam_mix")[columns]

    .round(5)

    .to_string(index=False)
)

print("\nBEST RESULT BY CAM FEATURE MODE")

print(

    summary.drop_duplicates("cam_mode")[columns]

    .round(5)

    .to_string(index=False)
)

print("\nMIX VS CONSTITUENT METHODS")

comparison_summary = comparisons.groupby(
    "cam_mix"
).agg(

    configurations=("recipe_id", "size"),

    mean_gain_vs_best=(

        "delta_vs_best_constituent",

        "mean"
    ),

    maximum_gain_vs_best=(

        "delta_vs_best_constituent",

        "max"
    ),

    better_than_best_constituent=(

        "delta_vs_best_constituent",

        lambda x: int(x.gt(1e-10).sum())
    )

).reset_index()

print(

    comparison_summary

    .round(6)

    .to_string(index=False)
)


# ==================================================
# Final report.
# ==================================================

report = {

    "status":

        "FUSION_V6_CAM_COMBINATIONS_COMPLETE",

    "validation_images": len(valid),

    "positive_images": 46,

    "negative_images": 108,

    "folds": len(folds),

    "cam_configurations": len(CAM_MIXES),

    "individual_cam_controls": 7,

    "combined_cam_configurations": 11,

    "fixed_recipes": len(recipes),

    "candidate_pools": len(POOLS),

    "recipe_pool_combinations": len(summary),

    "prediction_records": len(predictions),

    "positive_evaluation_records": len(positive),

    "negative_evaluation_records": len(negative),

    "previous_control_checks": len(control),

    "maximum_control_difference":

        max_control_difference,

    "calibrators_refitted_per_fold": True,

    "patient_group_overlap": 0,

    "cam_methods_assumed_independent": False,

    "equal_fusion_component_weights": True,

    "fusion_weights_optimized": False,

    "adaptive_model_trained": False,

    "upstream_historical_valid_exposure": True,

    "nested_recipe_selection_performed": False,

    "candidate_boxes_modified": False,

    "classifier_hard_gate_applied": False,

    "new_gpu_inference": False,

    "model_weights_modified": False,

    "test_images_used": False,

    "independent_evaluation": False,

    "fusion_algorithm_selected": False,

    "fusion_component_frozen": False,

    "previous_calibrated_report":

        file_entry(cal_path),

    "recipe_registry":

        file_entry(recipe_path),

    "predictions":

        file_entry(prediction_path),

    "fit_audit":

        file_entry(fit_audit_path),

    "fold_calibrators":

        file_entry(fold_calibrator_path),

    "results": files,

    "runtime_seconds":

        time.perf_counter()-START
}

(OUT / "cam_combination_report.json").write_text(

    json.dumps(

        report,

        indent=2,

        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(

    json.dumps({

        key: value

        for key, value in report.items()

        if not isinstance(value, dict)

    }, indent=2)
)

print("\nRESULTS:", OUT)

