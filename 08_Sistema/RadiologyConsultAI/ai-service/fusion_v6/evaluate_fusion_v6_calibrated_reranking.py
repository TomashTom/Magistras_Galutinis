import json
import hashlib
import time

from pathlib import Path

import numpy as np
import pandas as pd

from fusion_v6_calibration import (
    fit_for_split,
    fit_detector_calibrators,
    transform_detector_candidates
)

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"

PREP = FUSION / "validation_preparation"
REG = FUSION / "bbox_candidate_registry"
FEAT = FUSION / "candidate_features"
CAL = FUSION / "detector_calibration"
FIXED = FUSION / "fixed_reranking"

OUT = FUSION / "calibrated_reranking"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

print("=" * 90)
print("FUSION V6 - GROUPED CALIBRATED BBOX RERANKING")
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
# Verify frozen components and previous stages.
# ==================================================

prep_path = PREP / "fusion_validation_preparation_report.json"
reg_path = REG / "bbox_candidate_registry_report.json"
feat_path = FEAT / "candidate_features_report.json"
cal_path = CAL / "detector_calibration_report.json"
fixed_path = FIXED / "fixed_reranking_report.json"

prep = read_json(prep_path)
reg = read_json(reg_path)
feat = read_json(feat_path)
cal = read_json(cal_path)
fixed = read_json(fixed_path)

assert prep["status"] == "FUSION_V6_VALIDATION_PREPARED"

assert reg["status"] == (
    "FUSION_V6_BBOX_CANDIDATE_REGISTRY_COMPLETE"
)

assert feat["status"] == (
    "FUSION_V6_CANDIDATE_FEATURES_COMPLETE"
)

assert cal["status"] == (
    "FUSION_V6_GROUPED_OOF_CALIBRATION_COMPLETE"
)

assert fixed["status"] == (
    "FUSION_V6_FIXED_RERANKING_COMPLETE"
)

for report in [prep, reg, feat, cal, fixed]:
    assert report["test_images_used"] is False

for name, entry in prep["frozen_components"].items():

    lock = read_json(verify_entry(entry))

    assert lock["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")

assert sha256_file(prep_path) == (
    reg["preparation_report"]["sha256"]
)

assert sha256_file(reg_path) == (
    feat["candidate_registry_report"]["sha256"]
)

assert sha256_file(reg_path) == (
    cal["candidate_registry_report"]["sha256"]
)

assert sha256_file(feat_path) == (
    cal["candidate_features_report"]["sha256"]
)

verify_entry(cal["calibration_module"])
verify_entry(fixed["predictions"])

print("Research dependencies: PASS")


# ==================================================
# Load candidate features and evaluation targets.
# ==================================================

valid = verified_csv(prep["validation_manifest"])

features = verified_csv(feat["candidate_features"])

targets = verified_csv(reg["evaluation_targets"])

members = verified_csv(reg["pool_membership"])

assert len(valid) == 154
assert len(features) == 17039
assert len(targets) == 17039

assert valid.sha256.is_unique
assert features.candidate_id.is_unique
assert targets.candidate_id.is_unique

assert valid.label.eq(1).sum() == 46
assert valid.label.eq(0).sum() == 108

assert valid.groupby(
    "global_patient_group"
).cam_fold.nunique().eq(1).all()

assert "max_gt_iou" not in features.columns
assert "label" not in features.columns

target_lookup = targets.set_index("candidate_id")

assert set(features.candidate_id) == (
    set(targets.candidate_id)
)

print("Candidate features: PASS")
print("Patient group separation: PASS")


# ==================================================
# Calibration data.
#
# Individual and fused candidates have separate
# score distributions.
#
# Fused calibrators are exploratory because fused
# predictions already contain prior VALID exposure.
# ==================================================

data = features[[
    "candidate_id",
    "sha256",
    "source_model",
    "prediction_type",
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
)

data = data.rename(columns={
    "global_patient_group": "patient_group",
    "cam_fold": "fold"
})

assert len(data) == 17039
assert data.source_model.nunique() == 9

assert data.detector_score.between(0, 1).all()
assert data.max_gt_iou.between(0, 1).all()


# ==================================================
# Candidate pools.
# ==================================================

POOLS = [
    "P02_HYBRID_TOP3",
    "P04_HYBRID_TOP10",
    "P06_INDIVIDUAL_TOP3",
    "P07_INDIVIDUAL_TOP5",
    "P08_HYBRID5_IND3",
    "P09_HYBRID10_IND5",
    "P10_HYBRID10_IND10"
]

assert set(POOLS) <= set(members.pool)

CAM_METHODS = [
    "CAM_A",
    "CAM_B",
    "CAM_C",
    "CAM_D",
    "CAM_E",
    "CAM_F",
    "CAM_G"
]

DETECTOR_MODES = [
    "RAW",
    "RANK",
    "RAW_RANK",
    "BETA50",
    "PLATT75",
    "EXPECTED_IOU",
    "RAW_BETA50"
]

feature_index = features.set_index(
    "candidate_id",
    drop=False
)

pool_members = {

    (digest, pool): frame.sort_values("pool_position")

    for (digest, pool), frame

    in members[
        members.pool.isin(POOLS)
    ].groupby(["sha256", "pool"])
}


# ==================================================
# Reusable bounded feature scores.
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

    proximity = np.exp(

        -values(
            frame,
            "anatomy_center_distance"
        ) / 0.05
    )

    score = bounded(
        0.5 * overlap + 0.5 * proximity
    )

    return np.where(
        available,
        score,
        0.5
    )


def cam_score(frame, method):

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

    enrichment = enrichment / (1.0 + enrichment)

    peak = values(
        frame,
        prefix + "peak_relative"
    )

    map_score = (
        energy + enrichment + peak
    ) / 3.0

    map_score = np.where(
        map_available,
        bounded(map_score),
        0.5
    )

    return bounded(
        0.5 * map_score
        + 0.5 * point_score
    )


def get_cam_scores(frame):

    result = {
        method: cam_score(frame, method)
        for method in CAM_METHODS
    }

    dense = np.mean([
        result["CAM_A"],
        result["CAM_F"],
        result["CAM_G"]
    ], axis=0)

    heterogeneous = np.mean([
        result["CAM_C"],
        result["CAM_D"]
    ], axis=0)

    result["GROUPED_CAM"] = np.mean([
        dense,
        heterogeneous,
        result["CAM_B"],
        result["CAM_E"]
    ], axis=0)

    return result


def detector_scores(frame):

    raw = values(
        frame,
        "detector_score"
    )

    rank = values(
        frame,
        "source_reciprocal_rank"
    )

    return {

        "RAW": bounded(raw),

        "RANK": bounded(rank),

        "RAW_RANK": bounded(
            0.5 * raw + 0.5 * rank
        ),

        "BETA50": bounded(
            values(frame, "beta50")
        ),

        "PLATT75": bounded(
            values(frame, "platt75")
        ),

        "EXPECTED_IOU": bounded(
            values(frame, "expected_iou")
        ),

        "RAW_BETA50": bounded(
            values(frame, "raw_beta50")
        )
    }


# ==================================================
# Fixed recipe registry.
#
# Equal component weights.
# No optimization or recipe selection here.
# ==================================================

recipes = []

for detector in DETECTOR_MODES:

    for formula in [
        "D",
        "D_S",
        "D_A",
        "D_S_A"
    ]:

        recipes.append({
            "detector": detector,
            "formula": formula,
            "cam_method": "NONE",
            "aggregation": "ADDITIVE"
        })

    for method in CAM_METHODS + ["GROUPED_CAM"]:

        for formula in [
            "D_C",
            "D_S_C",
            "D_A_C",
            "D_S_A_C"
        ]:

            recipes.append({
                "detector": detector,
                "formula": formula,
                "cam_method": method,
                "aggregation": "ADDITIVE"
            })

        recipes.append({
            "detector": detector,
            "formula": "D_S_A_C",
            "cam_method": method,
            "aggregation": "GEOMETRIC"
        })

for index, recipe in enumerate(recipes, 1):

    recipe["recipe_id"] = f"C{index:03d}"

assert len(recipes) == 308

recipe_path = OUT / "calibrated_recipe_registry.json"

recipe_path.write_text(
    json.dumps(recipes, indent=2),
    encoding="utf-8"
)

print("\nEXPERIMENT DESIGN")
print("Detector scoring alternatives:", len(DETECTOR_MODES))
print("Fixed recipes:", len(recipes))
print("Candidate pools:", len(POOLS))
print("Fusion weights optimized: NO")


# ==================================================
# Grouped OOF calibration and prediction.
#
# Calibration is refitted separately per fold.
# ==================================================

predictions = []
fit_audit = []
fold_calibrators = {}

folds = sorted(valid.cam_fold.unique())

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

    assert calibration_index.index.is_unique

    fit_audit.append({

        "fold": int(fold),

        "training_images": len(train),

        "heldout_images": len(heldout),

        "training_groups": len(train_groups),

        "heldout_groups": len(heldout_groups),

        "training_boxes": int(
            data.sha256.isin(train_sha).sum()
        ),

        "heldout_boxes": len(calibrated),

        "calibrators": len(calibrators) * 3,

        "patient_group_overlap": 0
    })

    for digest in heldout.sha256:

        for pool in POOLS:

            membership = pool_members.get(
                (digest, pool)
            )

            if membership is None:

                for recipe in recipes:

                    predictions.append({
                        "sha256": digest,
                        "fold": int(fold),
                        "pool": pool,
                        "recipe_id": recipe["recipe_id"],
                        "candidate_id": "",
                        "fusion_score": 0.0,
                        "candidate_count": 0
                    })

                continue

            ids = membership.candidate_id.tolist()

            frame = feature_index.loc[ids].copy()

            assert frame.sha256.eq(digest).all()

            for column in [
                "beta50",
                "platt75",
                "expected_iou",
                "raw_beta50"
            ]:

                frame[column] = (
                    calibration_index.loc[
                        ids, column
                    ].to_numpy()
                )

            D = detector_scores(frame)
            S = consensus_score(frame)
            A = anatomy_score(frame)
            C = get_cam_scores(frame)

            candidate_ids = frame.candidate_id.to_numpy()

            for recipe in recipes:

                components = []

                for component in recipe["formula"].split("_"):

                    if component == "D":

                        components.append(
                            D[recipe["detector"]]
                        )

                    elif component == "S":

                        components.append(S)

                    elif component == "A":

                        components.append(A)

                    elif component == "C":

                        components.append(
                            C[recipe["cam_method"]]
                        )

                    else:
                        raise ValueError(component)

                stack = np.stack(components)

                if recipe["aggregation"] == "ADDITIVE":

                    scores = stack.mean(axis=0)

                else:

                    scores = np.prod(
                        bounded(stack),
                        axis=0
                    ) ** (1.0 / len(components))

                assert np.isfinite(scores).all()

                winner = int(np.argmax(scores))

                predictions.append({

                    "sha256": digest,

                    "fold": int(fold),

                    "pool": pool,

                    "recipe_id": recipe["recipe_id"],

                    "candidate_id": candidate_ids[winner],

                    "fusion_score": float(scores[winner]),

                    "candidate_count": len(frame)
                })

    print(
        f"FOLD {fold}"
        f" | train={len(train)}"
        f" | heldout={len(heldout)}"
        f" | calibrators={len(calibrators)*3}"
        f" | predictions={len(predictions)}"
        " | group_overlap=0",
        flush=True
    )


# ==================================================
# Save OOF predictions.
# ==================================================

predictions = pd.DataFrame(predictions)

expected = len(valid) * len(POOLS) * len(recipes)

assert len(predictions) == expected

assert not predictions.duplicated([
    "sha256",
    "pool",
    "recipe_id"
]).any()

assert predictions.groupby([
    "pool",
    "recipe_id"
]).size().eq(154).all()

prediction_path = OUT / "calibrated_oof_predictions.csv"

predictions.to_csv(
    prediction_path,
    index=False,
    encoding="utf-8-sig"
)

prediction_hash = sha256_file(prediction_path)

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

print("\nOOF candidate predictions:", len(predictions))


# ==================================================
# Baseline evaluation.
# ==================================================

fixed_predictions = verified_csv(
    fixed["predictions"]
)

baseline = fixed_predictions[
    fixed_predictions.pool.eq("P01_HYBRID_TOP1")
    & fixed_predictions.recipe_id.eq("R001")
][[
    "sha256",
    "candidate_id"
]].copy()

assert len(baseline) == 154

baseline["baseline_iou"] = (
    baseline.candidate_id.map(
        target_lookup.max_gt_iou
    ).fillna(0.0)
)

baseline = baseline[[
    "sha256",
    "baseline_iou"
]]

assert baseline.sha256.is_unique


# ==================================================
# Evaluate heldout predictions.
# ==================================================

evaluation = predictions.copy()

evaluation["max_gt_iou"] = (
    evaluation.candidate_id.map(
        target_lookup.max_gt_iou
    )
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
        "global_patient_group"
    ]],

    on="sha256",
    validate="many_to_one"
)

evaluation = evaluation.merge(
    baseline,
    on="sha256",
    validate="many_to_one"
)

evaluation["hit50"] = (
    evaluation.max_gt_iou >= 0.50
).astype(int)

evaluation["hit75"] = (
    evaluation.max_gt_iou >= 0.75
).astype(int)

evaluation["baseline_hit50"] = (
    evaluation.baseline_iou >= 0.50
).astype(int)

evaluation["baseline_hit75"] = (
    evaluation.baseline_iou >= 0.75
).astype(int)

positive = evaluation[
    evaluation.label.eq(1)
].copy()

negative = evaluation[
    evaluation.label.eq(0)
].copy()

for threshold in [50, 75]:

    positive[f"rescued{threshold}"] = (

        positive[f"baseline_hit{threshold}"].eq(0)

        & positive[f"hit{threshold}"].eq(1)

    ).astype(int)

    positive[f"regressed{threshold}"] = (

        positive[f"baseline_hit{threshold}"].eq(1)

        & positive[f"hit{threshold}"].eq(0)

    ).astype(int)

positive["iou_gain"] = (
    positive.max_gt_iou - positive.baseline_iou
)

assert len(positive) == 46 * len(POOLS) * len(recipes)

assert len(negative) == 108 * len(POOLS) * len(recipes)


# ==================================================
# Overall OOF localization summary.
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


# ==================================================
# Fold-specific stability.
# ==================================================

fold_metrics = positive.groupby([
    "pool",
    "recipe_id",
    "fold"
]).agg(

    images=("sha256", "size"),

    mean_iou=("max_gt_iou", "mean"),

    hit50_rate=("hit50", "mean"),

    hit75_rate=("hit75", "mean"),

    mean_iou_gain=("iou_gain", "mean")

).reset_index()

stability = fold_metrics.groupby([
    "pool",
    "recipe_id"
]).agg(

    worst_fold_iou=("mean_iou", "min"),

    fold_iou_std=("mean_iou", "std"),

    worst_fold_hit50=("hit50_rate", "min"),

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
# Source diagnostics.
# ==================================================

source_metrics = positive.groupby([
    "pool",
    "recipe_id",
    "source"
]).agg(

    images=("sha256", "size"),

    mean_iou=("max_gt_iou", "mean"),

    hits50=("hit50", "sum"),

    hits75=("hit75", "sum"),

    mean_iou_gain=("iou_gain", "mean")

).reset_index()


# ==================================================
# Negative image diagnostics.
# No fracture diagnosis is made here.
# ==================================================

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

    p95_selected_score=(
        "fusion_score",
        lambda x: x.quantile(0.95)
    )

).reset_index()


# ==================================================
# Reproduce RAW and RANK control recipes from
# Stage 12.4A.
# ==================================================

fixed_summary = verified_csv(
    fixed["summary"]
)

control_keys = [
    "pool",
    "detector",
    "formula",
    "cam_method",
    "aggregation"
]

controls = summary[
    summary.detector.isin([
        "RAW",
        "RANK",
        "RAW_RANK"
    ])
].merge(

    fixed_summary[
        fixed_summary.pool.isin(POOLS)
    ][control_keys + [
        "mean_iou",
        "hits50",
        "hits75"
    ]],

    on=control_keys,

    suffixes=("_new", "_previous"),

    validate="one_to_one"
)

assert len(controls) == 3 * 44 * len(POOLS)

controls["iou_difference"] = (
    controls.mean_iou_new
    - controls.mean_iou_previous
)

controls["hit50_difference"] = (
    controls.hits50_new
    - controls.hits50_previous
)

controls["hit75_difference"] = (
    controls.hits75_new
    - controls.hits75_previous
)

max_control_delta = float(
    controls.iou_difference.abs().max()
)

assert max_control_delta <= 1e-10

assert controls.hit50_difference.eq(0).all()
assert controls.hit75_difference.eq(0).all()

control_path = OUT / "fixed_control_reproduction.csv"

controls.to_csv(
    control_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nFIXED CONTROL REPRODUCTION")
print("Verified configurations:", len(controls))
print("Maximum mean IoU difference:", max_control_delta)
print("Changed IoU50 results:", 0)
print("Changed IoU75 results:", 0)


# ==================================================
# Compare each calibrated recipe with its
# corresponding RAW recipe.
# ==================================================

comparison_keys = [
    "pool",
    "formula",
    "cam_method",
    "aggregation"
]

raw_reference = summary[
    summary.detector.eq("RAW")
][comparison_keys + [
    "mean_iou",
    "hits50",
    "hits75"
]]

comparisons = summary[
    summary.detector.isin([
        "BETA50",
        "PLATT75",
        "EXPECTED_IOU",
        "RAW_BETA50"
    ])
].merge(

    raw_reference,

    on=comparison_keys,

    suffixes=("", "_raw"),

    validate="many_to_one"
)

comparisons["iou_delta_vs_raw"] = (
    comparisons.mean_iou
    - comparisons.mean_iou_raw
)

comparisons["hits50_delta_vs_raw"] = (
    comparisons.hits50
    - comparisons.hits50_raw
)

comparisons["hits75_delta_vs_raw"] = (
    comparisons.hits75
    - comparisons.hits75_raw
)

comparison_summary = comparisons.groupby(
    "detector"
).agg(

    configurations=("recipe_id", "size"),

    mean_delta_iou=("iou_delta_vs_raw", "mean"),

    improved_configurations=(
        "iou_delta_vs_raw",
        lambda x: int(x.gt(1e-10).sum())
    ),

    worsened_configurations=(
        "iou_delta_vs_raw",
        lambda x: int(x.lt(-1e-10).sum())
    ),

    mean_delta_hits50=("hits50_delta_vs_raw", "mean"),

    mean_delta_hits75=("hits75_delta_vs_raw", "mean")

).reset_index()


# ==================================================
# Save results.
# ==================================================

summary = summary.sort_values(

    ["mean_iou", "hits50", "hits75", "recipe_id", "pool"],

    ascending=[
        False,
        False,
        False,
        True,
        True
    ]
)

files = {}

for name, frame in [

    ("calibrated_reranking_summary", summary),

    ("positive_case_metrics", positive),

    ("fold_specific_metrics", fold_metrics),

    ("source_specific_metrics", source_metrics),

    ("negative_score_diagnostics", negative_summary),

    ("calibration_vs_raw_comparisons", comparisons),

    ("calibration_vs_raw_summary", comparison_summary)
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
# Terminal results.
# ==================================================

columns = [
    "pool",
    "detector",
    "formula",
    "cam_method",
    "aggregation",
    "mean_iou",
    "hits50",
    "hits75",
    "rescued50",
    "regressed50",
    "improved_folds"
]

print("\nTOP 15 GROUPED OOF RECIPES")

print(
    summary.head(15)[columns]
    .round(5)
    .to_string(index=False)
)

print("\nBEST RESULT BY DETECTOR SCORE")

print(
    summary.drop_duplicates("detector")[columns]
    .round(5)
    .to_string(index=False)
)

print("\nP09 BEST CALIBRATED RECIPES")

print(

    summary[
        summary.pool.eq("P09_HYBRID10_IND5")

        & summary.detector.isin([
            "BETA50",
            "PLATT75",
            "EXPECTED_IOU",
            "RAW_BETA50"
        ])
    ].head(10)[columns]
    .round(5)
    .to_string(index=False)
)

print("\nCALIBRATION VS MATCHED RAW RECIPES")

print(
    comparison_summary.round(6)
    .to_string(index=False)
)


# ==================================================
# Final report.
# ==================================================

report = {

    "status":
        "FUSION_V6_CALIBRATED_RERANKING_COMPLETE",

    "validation_images": 154,

    "positive_images": 46,

    "negative_images": 108,

    "patient_identity_groups":
        int(valid.global_patient_group.nunique()),

    "folds": len(folds),

    "detector_sources": 9,

    "individual_detector_sources": 4,

    "fused_detector_sources": 5,

    "calibrators_per_fold": 27,

    "total_oof_calibrators": 135,

    "fixed_recipes": len(recipes),

    "candidate_pools": len(POOLS),

    "recipe_pool_combinations": len(summary),

    "prediction_records": len(predictions),

    "positive_evaluation_records": len(positive),

    "negative_evaluation_records": len(negative),

    "fixed_control_checks": len(controls),

    "fixed_control_maximum_iou_difference":
        max_control_delta,

    "patient_group_overlap": 0,

    "calibrators_refitted_per_fold": True,

    "fused_candidate_calibration_exploratory": True,

    "upstream_historical_valid_exposure": True,

    "calibration_full_valid_refit_used": False,

    "previous_global_oof_features_used": False,

    "equal_component_weights": True,

    "fusion_weights_optimized": False,

    "nested_recipe_selection_performed": False,

    "recipe_selection_performance_independent": False,

    "classifier_hard_gate_applied": False,

    "anatomy_hard_gate_applied": False,

    "candidate_boxes_modified": False,

    "new_gpu_inference": False,

    "model_weights_modified": False,

    "test_images_used": False,

    "independent_evaluation": False,

    "fusion_algorithm_selected": False,

    "fusion_component_frozen": False,

    "calibration_module":
        file_entry(EXP / "fusion_v6_calibration.py"),

    "candidate_features_report":
        file_entry(feat_path),

    "previous_calibration_report":
        file_entry(cal_path),

    "fixed_reranking_report":
        file_entry(fixed_path),

    "recipes": file_entry(recipe_path),

    "predictions": file_entry(prediction_path),

    "fit_audit": file_entry(fit_audit_path),

    "fold_calibrators":
        file_entry(fold_calibrator_path),

    "control_reproduction":
        file_entry(control_path),

    "results": files,

    "runtime_seconds": time.perf_counter() - START
}

report_path = OUT / "calibrated_reranking_report.json"

report_path.write_text(

    json.dumps(
        report,
        indent=2,
        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

compact = {
    key: value
    for key, value in report.items()
    if not isinstance(value, dict)
}

print(json.dumps(compact, indent=2))

print("\nRESULTS:", OUT)

