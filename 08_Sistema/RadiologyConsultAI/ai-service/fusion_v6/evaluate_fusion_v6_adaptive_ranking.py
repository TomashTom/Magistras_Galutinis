import json
import hashlib
import time
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression

from fusion_v6_calibration import (
    fit_detector_calibrators,
    transform_detector_candidates
)

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"

OUT = FUSION / "adaptive_ranking"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()
SEED = 20261216

print("=" * 90)
print("FUSION V6 - ADAPTIVE GROUPED NESTED RANKING")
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


def load_csv(item):
    return pd.read_csv(
        verify(item),
        dtype={"sha256": str}
    )


# ==================================================
# Verify previous research.
# ==================================================

prep_path = (
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

reg_path = (
    FUSION / "bbox_candidate_registry"
    / "bbox_candidate_registry_report.json"
)

feat_path = (
    FUSION / "candidate_features"
    / "candidate_features_report.json"
)

cal_path = (
    FUSION / "detector_calibration"
    / "detector_calibration_report.json"
)

cam_path = (
    FUSION / "cam_combinations"
    / "cam_combination_report.json"
)

fixed_path = (
    FUSION / "fixed_reranking"
    / "fixed_reranking_report.json"
)

prep = read_json(prep_path)
reg = read_json(reg_path)
feat = read_json(feat_path)
cal = read_json(cal_path)
cam = read_json(cam_path)
fixed = read_json(fixed_path)

assert prep["status"] == "FUSION_V6_VALIDATION_PREPARED"
assert reg["status"] == "FUSION_V6_BBOX_CANDIDATE_REGISTRY_COMPLETE"
assert feat["status"] == "FUSION_V6_CANDIDATE_FEATURES_COMPLETE"
assert cal["status"] == "FUSION_V6_GROUPED_OOF_CALIBRATION_COMPLETE"
assert cam["status"] == "FUSION_V6_CAM_COMBINATIONS_COMPLETE"
assert fixed["status"] == "FUSION_V6_FIXED_RERANKING_COMPLETE"

for report in [prep, reg, feat, cal, cam, fixed]:
    assert report["test_images_used"] is False

for name, item in prep["frozen_components"].items():
    assert read_json(verify(item))["status"] == "FROZEN"
    print(name.upper(), "FROZEN: PASS")

assert sha256_file(prep_path) == reg["preparation_report"]["sha256"]
assert sha256_file(reg_path) == feat["candidate_registry_report"]["sha256"]

verify(cal["calibration_module"])
verify(cam["recipe_registry"])
verify(fixed["predictions"])

print("Research integrity: PASS")


# ==================================================
# Load validated candidate records.
# ==================================================

valid = load_csv(prep["validation_manifest"])
features = load_csv(feat["candidate_features"])
targets = load_csv(reg["evaluation_targets"])
members = load_csv(reg["pool_membership"])

assert len(valid) == 154
assert len(features) == 17039
assert len(targets) == 17039

assert valid.sha256.is_unique
assert features.candidate_id.is_unique
assert targets.candidate_id.is_unique

assert valid.groupby(
    "global_patient_group"
).cam_fold.nunique().eq(1).all()

assert "label" not in features
assert "max_gt_iou" not in features

assert set(features.candidate_id) == set(targets.candidate_id)

data = features.merge(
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
        "label",
        "source",
        "cam_fold",
        "global_patient_group"
    ]],
    on="sha256",
    validate="many_to_one"
)

assert len(data) == 17039

data = data.rename(columns={
    "global_patient_group": "patient_group",
    "cam_fold": "fold"
})

folds = sorted(valid.cam_fold.unique())

assert len(folds) == 5


# ==================================================
# Deliberately restricted candidate pools.
# ==================================================

POOLS = [
    "P02_HYBRID_TOP3",
    "P08_HYBRID5_IND3",
    "P09_HYBRID10_IND5"
]

pool_data = {}

for pool in POOLS:

    membership = members[
        members.pool.eq(pool)
    ][[
        "sha256",
        "candidate_id",
        "pool_position"
    ]]

    pool_data[pool] = membership.merge(
        data,
        on=["sha256", "candidate_id"],
        validate="one_to_one"
    ).sort_values([
        "sha256",
        "pool_position"
    ]).reset_index(drop=True)


# ==================================================
# Compact semantic feature construction.
#
# Do not use the full 223-feature registry.
# ==================================================

def cam_score(frame, method):

    p = method.lower() + "_"

    point_score = (
        0.5 * frame[p + "rank_support"].to_numpy()
        + 0.5 * np.exp(
            -frame[p + "top1_distance"].to_numpy() / 0.05
        )
    )

    point_score = np.where(
        frame[p + "points_available"].to_numpy() > 0,
        point_score,
        0.5
    )

    if method == "CAM_D":
        return point_score

    energy = frame[p + "energy"].to_numpy()

    enrichment = frame[p + "enrichment"].to_numpy()
    enrichment = enrichment / (1 + enrichment)

    peak = frame[p + "peak_relative"].to_numpy()

    map_score = (energy + enrichment + peak) / 3

    map_score = np.where(
        frame[p + "map_available"].to_numpy() > 0,
        map_score,
        0.5
    )

    return np.clip(
        0.5 * map_score + 0.5 * point_score,
        0,
        1
    )


def add_semantic_features(frame, calibrators=None):

    frame = frame.copy()

    if calibrators is not None:

        transformed = transform_detector_candidates(
            frame.reset_index(drop=True),
            calibrators
        ).set_index("candidate_id")

        for col in [
            "beta50",
            "expected_iou",
            "raw_beta50"
        ]:

            frame[col] = transformed.loc[
                frame.candidate_id, col
            ].to_numpy()

    frame["D_rank"] = frame.source_reciprocal_rank

    frame["D_raw"] = frame.detector_score

    frame["S_consensus"] = (
        0.5 * frame.detector_consensus_mean_iou
        + 0.5 * frame.detector_consensus50_fraction
    )

    anatomy_score = (
        0.5 * frame.anatomy_bbox_fraction
        + 0.5 * np.exp(
            -frame.anatomy_center_distance / 0.05
        )
    )

    frame["A_support"] = np.where(
        frame.anatomy_available > 0,
        anatomy_score,
        0.5
    )

    for method in [
        "CAM_A", "CAM_B", "CAM_C",
        "CAM_D", "CAM_E", "CAM_F", "CAM_G"
    ]:

        frame["C_" + method[-1]] = cam_score(
            frame, method
        )

    frame["C_BD"] = (
        frame.C_B + frame.C_D
    ) / 2

    frame["C_BDG"] = (
        frame.C_B + frame.C_D + frame.C_G
    ) / 3

    frame["C_EF"] = (
        np.sqrt(frame.C_E * frame.C_F)
    )

    dense_family = (
        frame.C_A + frame.C_F + frame.C_G
    ) / 3

    heterogeneous_family = (
        frame.C_C + frame.C_D
    ) / 2

    frame["C_grouped"] = (
        dense_family
        + heterogeneous_family
        + frame.C_B
        + frame.C_E
    ) / 4

    frame["box_log_area"] = np.log(
        np.maximum(frame.box_area, 1e-8)
    )

    return frame


FEATURE_SETS = {

    "FS1_DETECTOR": [
        "D_rank",
        "D_raw",
        "S_consensus"
    ],

    "FS2_DETECTOR_ANATOMY": [
        "D_rank",
        "D_raw",
        "S_consensus",
        "A_support"
    ],

    "FS3_DETECTOR_CAM": [
        "D_rank",
        "D_raw",
        "S_consensus",
        "C_grouped"
    ],

    "FS4_FULL_COMPACT": [
        "D_rank",
        "D_raw",
        "S_consensus",
        "A_support",
        "C_grouped"
    ],

    "FS5_FULL_COMPLEMENTARY": [
        "D_rank",
        "D_raw",
        "S_consensus",
        "A_support",
        "C_BD",
        "C_EF"
    ],

    "FS6_CALIBRATED": [
        "D_rank",
        "beta50",
        "expected_iou",
        "S_consensus",
        "A_support",
        "C_grouped"
    ],

    "FS7_CALIBRATED_COMPLEMENTARY": [
        "D_rank",
        "raw_beta50",
        "expected_iou",
        "S_consensus",
        "A_support",
        "C_BD",
        "C_EF"
    ],

    "FS8_GEOMETRY": [
        "D_rank",
        "D_raw",
        "S_consensus",
        "A_support",
        "C_grouped",
        "box_log_area"
    ]
}

FORBIDDEN = {
    "label",
    "sha256",
    "candidate_id",
    "patient_group",
    "source",
    "fold",
    "max_gt_iou",
    "target_iou50",
    "target_iou75"
}

for columns in FEATURE_SETS.values():
    assert not (set(columns) & FORBIDDEN)
    assert len(columns) <= 7


# ==================================================
# Model configuration registry.
#
# Strong regularization and small feature sets.
# ==================================================

CONFIGS = []

for pool, feature_set, algorithm, strength in product(
    POOLS,
    FEATURE_SETS,
    ["RIDGE", "LOGISTIC", "PAIRWISE"],
    ["STRONG", "MODERATE"]
):

    CONFIGS.append({

        "pool": pool,

        "feature_set": feature_set,

        "algorithm": algorithm,

        "strength": strength
    })

for index, cfg in enumerate(CONFIGS, 1):
    cfg["config_id"] = f"A{index:03d}"

assert len(CONFIGS) == 144

print("\nEXPERIMENT DESIGN")
print("Adaptive configurations:", len(CONFIGS))
print("Feature sets:", len(FEATURE_SETS))
print("Maximum features:", max(map(len, FEATURE_SETS.values())))
print("Outer folds:", len(folds))
print("Inner folds per outer fold:", len(folds)-1)


# ==================================================
# Equal total weight per training image.
# ==================================================

def image_weights(frame):

    counts = frame.groupby(
        "sha256"
    ).sha256.transform("size").to_numpy()

    weights = 1.0 / counts

    return weights / weights.mean()


# ==================================================
# Pairwise candidate differences.
#
# Only within the same positive training image.
# ==================================================

def make_pairs(frame, X):

    rng = np.random.default_rng(SEED)

    differences = []
    labels = []
    weights = []

    for _, subset in frame.groupby("sha256"):

        positions = subset.index.to_numpy()

        if len(positions) < 2:
            continue

        y = subset.max_gt_iou.to_numpy()

        left, right = np.triu_indices(len(y), k=1)

        delta = y[left] - y[right]

        usable = np.flatnonzero(
            np.abs(delta) >= 0.05
        )

        if len(usable) == 0:
            continue

        if len(usable) > 100:
            usable = rng.choice(
                usable,
                100,
                replace=False
            )

        left = left[usable]
        right = right[usable]
        delta = delta[usable]

        dx = (
            X[positions[left]]
            - X[positions[right]]
        )

        target = (delta > 0).astype(int)

        n = len(target)

        differences.extend([dx, -dx])
        labels.extend([target, 1-target])

        weights.extend([
            np.full(n, 1/(2*n)),
            np.full(n, 1/(2*n))
        ])

    assert differences, "No training pairs"

    Xpair = np.concatenate(differences)
    ypair = np.concatenate(labels)
    wpair = np.concatenate(weights)

    wpair /= wpair.mean()

    return Xpair, ypair, wpair


# ==================================================
# Fit compact ranking model.
#
# Ranking objective uses positive training images.
# Classification of fracture/no fracture is separate.
# ==================================================

def fit_ranker(training, config):

    training = training[
        training.label.eq(1)
    ].reset_index(drop=True)

    columns = FEATURE_SETS[config["feature_set"]]

    X = training[columns].to_numpy(dtype=np.float64)

    assert np.isfinite(X).all()

    weights = image_weights(training)

    scaler = StandardScaler()

    scaler.fit(
        X,
        sample_weight=weights
    )

    X = scaler.transform(X)

    algorithm = config["algorithm"]
    strong = config["strength"] == "STRONG"

    if algorithm == "RIDGE":

        model = Ridge(
            alpha=100.0 if strong else 10.0
        )

        model.fit(
            X,
            training.max_gt_iou.to_numpy(),
            sample_weight=weights
        )

    elif algorithm == "LOGISTIC":

        y = training.target_iou50.to_numpy()

        if np.unique(y).size < 2:

            return {
                "scaler": scaler,
                "columns": columns,
                "model": None,
                "constant": float(y.mean()),
                "algorithm": algorithm
            }

        model = LogisticRegression(
            C=0.01 if strong else 0.1,
            max_iter=1000,
            solver="lbfgs",
            random_state=SEED
        )

        model.fit(
            X,
            y,
            sample_weight=weights
        )

    elif algorithm == "PAIRWISE":

        xp, yp, wp = make_pairs(training, X)

        model = LogisticRegression(
            C=0.001 if strong else 0.01,
            fit_intercept=False,
            max_iter=1000,
            solver="lbfgs",
            random_state=SEED
        )

        model.fit(
            xp,
            yp,
            sample_weight=wp
        )

    else:
        raise ValueError(algorithm)

    return {
        "scaler": scaler,
        "columns": columns,
        "model": model,
        "algorithm": algorithm
    }


# ==================================================
# Candidate selection without GT features.
# ==================================================

def rank_candidates(frame, trained):

    X = frame[trained["columns"]].to_numpy(
        dtype=np.float64
    )

    assert np.isfinite(X).all()

    X = trained["scaler"].transform(X)

    model = trained["model"]

    if model is None:

        scores = np.full(
            len(frame),
            trained["constant"]
        )

    elif trained["algorithm"] == "RIDGE":

        scores = model.predict(X)

    else:

        scores = model.decision_function(X)

    assert np.isfinite(scores).all()

    result = frame[[
        "sha256",
        "candidate_id",
        "pool_position"
    ]].copy()

    result["ranking_score"] = scores

    result = result.sort_values(
        ["sha256", "ranking_score", "pool_position"],
        ascending=[True, False, True]
    )

    return result.drop_duplicates("sha256")


# ==================================================
# Split-specific calibration.
#
# Fit using TRAINING images exclusively.
# No global OOF or full-VALID calibrators.
# ==================================================

split_cache = {}
split_audit = []


def prepare_split(train_folds, heldout_folds):

    train_folds = tuple(sorted(train_folds))
    heldout_folds = tuple(sorted(heldout_folds))

    key = (train_folds, heldout_folds)

    if key in split_cache:
        return split_cache[key]

    train_meta = valid[
        valid.cam_fold.isin(train_folds)
    ]

    test_meta = valid[
        valid.cam_fold.isin(heldout_folds)
    ]

    train_sha = set(train_meta.sha256)
    test_sha = set(test_meta.sha256)

    assert not (train_sha & test_sha)

    assert not (
        set(train_meta.global_patient_group)
        & set(test_meta.global_patient_group)
    )

    calibrators = fit_detector_calibrators(
        data[data.sha256.isin(train_sha)]
    )

    result = {}

    for pool in POOLS:

        frame = pool_data[pool]

        training = frame[
            frame.sha256.isin(train_sha)
        ].copy()

        heldout = frame[
            frame.sha256.isin(test_sha)
        ].copy()

        result[pool] = (

            add_semantic_features(training, calibrators),

            add_semantic_features(heldout, calibrators)
        )

    split_audit.append({
        "training_folds": ";".join(map(str, train_folds)),
        "heldout_folds": ";".join(map(str, heldout_folds)),
        "training_images": len(train_sha),
        "heldout_images": len(test_sha),
        "patient_group_overlap": 0
    })

    split_cache[key] = result

    return result


# ==================================================
# Inner evaluation objective.
#
# Fixed before running this experiment.
# Mean IoU, IoU50 and IoU75.
# ==================================================

target_lookup = targets.set_index("candidate_id").max_gt_iou


def evaluate_positive(predictions, heldout_folds):

    meta = valid[
        valid.cam_fold.isin(heldout_folds)
        & valid.label.eq(1)
    ][["sha256"]]

    result = meta.merge(
        predictions,
        on="sha256",
        how="left",
        validate="one_to_one"
    )

    result["iou"] = result.candidate_id.map(
        target_lookup
    ).fillna(0.0)

    result["hit50"] = (
        result.iou >= 0.50
    ).astype(int)

    result["hit75"] = (
        result.iou >= 0.75
    ).astype(int)

    return result


def selection_objective(frame):

    return float(

        0.50 * frame.iou.mean()

        + 0.30 * frame.hit50.mean()

        + 0.20 * frame.hit75.mean()
    )


# ==================================================
# Strict nested CV.
# ==================================================

inner_records = []
outer_records = []
selected_records = []

# All algorithm families plus adaptive selection.
FAMILIES = [
    "RIDGE",
    "LOGISTIC",
    "PAIRWISE",
    "ALL"
]

for outer_fold in folds:

    remaining = [
        f for f in folds
        if f != outer_fold
    ]

    inner_results = {}

    print("\nOUTER FOLD", outer_fold)

    for cfg in CONFIGS:

        pieces = []

        for inner_fold in remaining:

            train_folds = [
                f for f in remaining
                if f != inner_fold
            ]

            split = prepare_split(
                train_folds,
                [inner_fold]
            )

            training, heldout = split[cfg["pool"]]

            trained = fit_ranker(
                training, cfg
            )

            predicted = rank_candidates(
                heldout, trained
            )

            evaluated = evaluate_positive(
                predicted, [inner_fold]
            )

            pieces.append(evaluated)

        combined = pd.concat(
            pieces,
            ignore_index=True
        )

        assert combined.sha256.is_unique

        result = {

            "outer_fold": int(outer_fold),

            **cfg,

            "inner_images": len(combined),

            "mean_iou": float(combined.iou.mean()),

            "hit50": float(combined.hit50.mean()),

            "hit75": float(combined.hit75.mean()),

            "objective": selection_objective(combined)
        }

        inner_records.append(result)

        inner_results[cfg["config_id"]] = result

    ranking = pd.DataFrame(
        list(inner_results.values())
    )

    ranking["feature_count"] = ranking.feature_set.map(
        lambda name: len(FEATURE_SETS[name])
    )

    ranking["regularization_priority"] = (
        ranking.strength.ne("STRONG").astype(int)
    )

    # Prefer simpler configurations among exact ties.
    ranking = ranking.sort_values(

        [
            "objective",
            "feature_count",
            "regularization_priority",
            "config_id"
        ],

        ascending=[
            False,
            True,
            True,
            True
        ]
    )

    split = prepare_split(
        remaining,
        [outer_fold]
    )

    for family in FAMILIES:

        eligible = ranking

        if family != "ALL":

            eligible = ranking[
                ranking.algorithm.eq(family)
            ]

        best = eligible.iloc[0]

        cfg = next(
            c for c in CONFIGS
            if c["config_id"] == best.config_id
        )

        training, heldout = split[cfg["pool"]]

        trained = fit_ranker(
            training, cfg
        )

        predicted = rank_candidates(
            heldout, trained
        )

        # Include every heldout image, even if
        # no detector candidates were available.
        meta = valid[
            valid.cam_fold.eq(outer_fold)
        ][[
            "sha256",
            "label",
            "source",
            "global_patient_group"
        ]]

        evaluated = meta.merge(
            predicted,
            on="sha256",
            how="left",
            validate="one_to_one"
        )

        evaluated["iou"] = evaluated.candidate_id.map(
            target_lookup
        ).fillna(0.0)

        evaluated["hit50"] = (
            evaluated.iou >= 0.50
        ).astype(int)

        evaluated["hit75"] = (
            evaluated.iou >= 0.75
        ).astype(int)

        evaluated["outer_fold"] = int(outer_fold)
        evaluated["selection_family"] = family
        evaluated["config_id"] = cfg["config_id"]

        outer_records.append(evaluated)

        selected_records.append({
            "outer_fold": int(outer_fold),
            "selection_family": family,
            **cfg,
            "inner_objective": float(best.objective)
        })

        positive = evaluated[
            evaluated.label.eq(1)
        ]

        print(
            f"  {family:9s}"
            f" | {cfg['config_id']}"
            f" | {cfg['pool']}"
            f" | {cfg['feature_set']}"
            f" | IoU={positive.iou.mean():.5f}"
            f" | Hit50={positive.hit50.sum()}/{len(positive)}",
            flush=True
        )


# ==================================================
# Baseline comparison.
# ==================================================

fixed_predictions = load_csv(
    fixed["predictions"]
)

baseline = fixed_predictions[
    fixed_predictions.pool.eq("P01_HYBRID_TOP1")
    & fixed_predictions.recipe_id.eq("R001")
][["sha256", "candidate_id"]].copy()

assert len(baseline) == 154

baseline["baseline_iou"] = baseline.candidate_id.map(
    target_lookup
).fillna(0.0)

outer = pd.concat(
    outer_records,
    ignore_index=True
)

outer = outer.merge(
    baseline[["sha256", "baseline_iou"]],
    on="sha256",
    validate="many_to_one"
)

assert len(outer) == 154 * len(FAMILIES)

assert not outer.duplicated([
    "selection_family", "sha256"
]).any()

positive = outer[
    outer.label.eq(1)
].copy()

positive["iou_gain"] = (
    positive.iou - positive.baseline_iou
)

for threshold, fraction in [
    (50, 0.50),
    (75, 0.75)
]:

    original = positive.baseline_iou >= fraction
    current = positive.iou >= fraction

    positive[f"rescued{threshold}"] = (
        ~original & current
    ).astype(int)

    positive[f"regressed{threshold}"] = (
        original & ~current
    ).astype(int)

summary = positive.groupby(
    "selection_family"
).agg(
    images=("sha256", "size"),
    mean_iou=("iou", "mean"),
    hits50=("hit50", "sum"),
    hits75=("hit75", "sum"),
    mean_iou_gain=("iou_gain", "mean"),
    rescued50=("rescued50", "sum"),
    regressed50=("regressed50", "sum"),
    rescued75=("rescued75", "sum"),
    regressed75=("regressed75", "sum")
).reset_index()

assert summary.images.eq(46).all()

fold_summary = positive.groupby([
    "selection_family",
    "outer_fold"
]).agg(
    images=("sha256", "size"),
    mean_iou=("iou", "mean"),
    mean_iou_gain=("iou_gain", "mean"),
    hits50=("hit50", "sum"),
    hits75=("hit75", "sum")
).reset_index()

source_summary = positive.groupby([
    "selection_family",
    "source"
]).agg(
    images=("sha256", "size"),
    mean_iou=("iou", "mean"),
    mean_iou_gain=("iou_gain", "mean"),
    hits50=("hit50", "sum"),
    hits75=("hit75", "sum")
).reset_index()

stability = fold_summary.groupby(
    "selection_family"
).agg(
    worst_fold_iou=("mean_iou", "min"),
    improved_folds=(
        "mean_iou_gain",
        lambda x: int(x.gt(0).sum())
    )
).reset_index()

summary = summary.merge(
    stability,
    on="selection_family",
    validate="one_to_one"
)


# ==================================================
# Save reproducible research artifacts.
# ==================================================

files = {}

for name, frame in [

    ("inner_configuration_metrics", pd.DataFrame(inner_records)),

    ("outer_predictions", outer),

    ("outer_positive_metrics", positive),

    ("selected_configurations", pd.DataFrame(selected_records)),

    ("adaptive_nested_summary", summary),

    ("fold_specific_metrics", fold_summary),

    ("source_specific_metrics", source_summary),

    ("split_calibration_audit", pd.DataFrame(split_audit))

]:

    path = OUT / f"{name}.csv"

    frame.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    files[name] = entry(path)

registry_path = OUT / "adaptive_configuration_registry.json"

registry_path.write_text(
    json.dumps({
        "configurations": CONFIGS,
        "feature_sets": FEATURE_SETS,
        "selection_objective": {
            "mean_iou": 0.50,
            "hit50": 0.30,
            "hit75": 0.20
        }
    }, indent=2),
    encoding="utf-8"
)


# ==================================================
# Terminal summary.
# ==================================================

print("\nADAPTIVE NESTED CV RESULTS")

print(
    summary.round(6).to_string(index=False)
)

print("\nOUTER CONFIGURATION SELECTION")

print(
    pd.DataFrame(selected_records)[[
        "outer_fold",
        "selection_family",
        "config_id",
        "pool",
        "feature_set",
        "strength"
    ]].to_string(index=False)
)

print("\nSOURCE SPECIFIC RESULTS")

print(
    source_summary.round(6).to_string(index=False)
)

print("\nFINAL SUMMARY")

report = {

    "status": "FUSION_V6_ADAPTIVE_NESTED_RANKING_COMPLETE",

    "validation_images": len(valid),

    "positive_images": 46,

    "negative_images": 108,

    "outer_folds": 5,

    "inner_folds_per_outer": 4,

    "adaptive_configurations": len(CONFIGS),

    "feature_sets": len(FEATURE_SETS),

    "maximum_numeric_features": max(
        map(len, FEATURE_SETS.values())
    ),

    "inner_configuration_evaluations": len(inner_records),

    "inner_model_fits": len(inner_records) * 4,

    "outer_model_fits": len(selected_records),

    "outer_prediction_records": len(outer),

    "unique_calibration_splits": len(split_audit),

    "patient_group_overlap": 0,

    "calibrators_refitted_per_nested_split": True,

    "preprocessing_fitted_on_training_only": True,

    "global_oof_features_used": False,

    "full_valid_calibrators_used": False,

    "positive_images_used_for_ranking_model_fit": True,

    "negative_images_retained_for_outer_predictions": True,

    "candidate_boxes_modified": False,

    "upstream_historical_valid_exposure": True,

    "search_space_informed_by_previous_valid_results": True,

    "test_images_used": False,

    "new_gpu_inference": False,

    "model_weights_modified": False,

    "independent_evaluation": False,

    "fusion_algorithm_selected": False,

    "fusion_component_frozen": False,

    "configuration_registry": entry(registry_path),

    "calibration_module": entry(
        EXP / "fusion_v6_calibration.py"
    ),

    "research_dependencies": {
        "preparation": entry(prep_path),
        "candidate_registry": entry(reg_path),
        "features": entry(feat_path),
        "calibration": entry(cal_path),
        "cam_combinations": entry(cam_path),
        "fixed_reranking": entry(fixed_path)
    },

    "results": files,

    "runtime_seconds": time.perf_counter() - START
}

(OUT / "adaptive_nested_report.json").write_text(

    json.dumps(report, indent=2, allow_nan=False),

    encoding="utf-8"
)

print(json.dumps({
    key: value
    for key, value in report.items()
    if not isinstance(value, dict)
}, indent=2))

print("\nRESULTS:", OUT)

