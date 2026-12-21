import ast
import json
import hashlib
import time

from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from fusion_v6_calibration import (
    fit_detector_calibrators,
    transform_detector_candidates
)

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"

OUT = FUSION / "mathematical_nested"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

print("=" * 90)
print("FUSION V6 - MATHEMATICAL NESTED CV")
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
# Verify previous research stages.
# ==================================================

paths = {

    "prep": FUSION / "validation_preparation"
        / "fusion_validation_preparation_report.json",

    "registry": FUSION / "bbox_candidate_registry"
        / "bbox_candidate_registry_report.json",

    "features": FUSION / "candidate_features"
        / "candidate_features_report.json",

    "calibration": FUSION / "detector_calibration"
        / "detector_calibration_report.json",

    "cam": FUSION / "cam_combinations"
        / "cam_combination_report.json",

    "adaptive": FUSION / "adaptive_ranking"
        / "adaptive_nested_report.json",

    "fixed": FUSION / "fixed_reranking"
        / "fixed_reranking_report.json"
}

reports = {
    name: read_json(path)
    for name, path in paths.items()
}

prep = reports["prep"]
reg = reports["registry"]
feat = reports["features"]
cal = reports["calibration"]
adaptive = reports["adaptive"]
fixed = reports["fixed"]

assert adaptive["status"] == (
    "FUSION_V6_ADAPTIVE_NESTED_RANKING_COMPLETE"
)

for report in reports.values():
    assert report["test_images_used"] is False

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")

assert sha256_file(paths["prep"]) == (
    reg["preparation_report"]["sha256"]
)

assert sha256_file(paths["registry"]) == (
    feat["candidate_registry_report"]["sha256"]
)

verify(cal["calibration_module"])
verify(fixed["predictions"])

print("Research integrity: PASS")


# ==================================================
# Load validated inputs.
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

target_lookup = targets.set_index(
    "candidate_id"
).max_gt_iou

folds = sorted(valid.cam_fold.unique())

assert len(folds) == 5


# ==================================================
# Reuse mathematical scoring functions.
#
# Extract only pure scoring functions.
# Do not execute the old research script.
# ==================================================

source_path = (
    EXP / "evaluate_fusion_v6_cam_combinations.py"
)

source = source_path.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

required_functions = {

    "values",

    "bounded",

    "consensus_score",

    "anatomy_score",

    "individual_cam_score",

    "aggregate_cam"
}

nodes = [

    node

    for node in tree.body

    if isinstance(node, ast.FunctionDef)

    and node.name in required_functions
]

assert {
    node.name for node in nodes
} == required_functions

module = ast.Module(
    body=nodes,
    type_ignores=[]
)

namespace = {
    "np": np
}

exec(
    compile(module, str(source_path), "exec"),
    namespace
)

consensus_score = namespace["consensus_score"]
anatomy_score = namespace["anatomy_score"]
individual_cam_score = namespace["individual_cam_score"]
aggregate_cam = namespace["aggregate_cam"]

print("Existing scoring functions: PASS")


# ==================================================
# Restricted experimental design.
# ==================================================

POOLS = [

    "P02_HYBRID_TOP3",

    "P08_HYBRID5_IND3",

    "P09_HYBRID10_IND5"
]

DETECTORS = [

    "RANK",

    "RAW",

    "BETA50",

    "RAW_BETA50",

    "EXPECTED_IOU"
]

CAM_CONFIGS = {

    "CAM_B": (
        ["CAM_B"], "MEAN"
    ),

    "CAM_D": (
        ["CAM_D"], "MEAN"
    ),

    "CAM_E": (
        ["CAM_E"], "MEAN"
    ),

    "CAM_F": (
        ["CAM_F"], "MEAN"
    ),

    "CAM_G": (
        ["CAM_G"], "MEAN"
    ),

    "CAM_BD": (
        ["CAM_B", "CAM_D"], "MEAN"
    ),

    "CAM_BDG": (
        ["CAM_B", "CAM_D", "CAM_G"], "MEAN"
    ),

    "CAM_EF": (
        ["CAM_E", "CAM_F"], "GEOMETRIC"
    ),

    "CAM_CD": (
        ["CAM_C", "CAM_D"], "CONSENSUS"
    )
}

WEIGHTS = {

    "DETECTOR_ONLY": [

        (1.00, 0.00, 0.00, 0.00),

        (0.50, 0.50, 0.00, 0.00)
    ],

    "DETECTOR_ANATOMY": [

        (0.50, 0.25, 0.25, 0.00),

        (0.70, 0.15, 0.15, 0.00)
    ],

    "DETECTOR_CAM": [

        (1/3, 1/3, 0.00, 1/3),

        (0.50, 0.25, 0.00, 0.25),

        (0.70, 0.15, 0.00, 0.15)
    ],

    "FULL_FUSION": [

        (0.25, 0.25, 0.25, 0.25),

        (0.55, 0.15, 0.15, 0.15),

        (0.40, 0.20, 0.10, 0.30)
    ]
}

# Fixed broad margins; not optimized continuously.
MARGINS = [
    0.00,
    0.05,
    0.10
]

configs = []

for pool, detector in product(
    POOLS,
    DETECTORS
):

    for family, weight_options in WEIGHTS.items():

        cams = (

            ["NONE"]

            if family in [
                "DETECTOR_ONLY",
                "DETECTOR_ANATOMY"
            ]

            else list(CAM_CONFIGS)
        )

        for weights, cam, margin in product(
            weight_options,
            cams,
            MARGINS
        ):

            configs.append({

                "pool": pool,

                "detector": detector,

                "family": family,

                "cam": cam,

                "wd": weights[0],

                "ws": weights[1],

                "wa": weights[2],

                "wc": weights[3],

                "margin": margin
            })

for i, cfg in enumerate(configs, 1):
    cfg["config_id"] = f"N{i:04d}"

config_frame = pd.DataFrame(configs)

assert len(configs) == 2610

assert np.allclose(

    config_frame[[
        "wd", "ws", "wa", "wc"
    ]].sum(axis=1),

    1.0
)

print("\nEXPERIMENT DESIGN")
print("Configurations:", len(configs))
print("Pools:", len(POOLS))
print("Detector modes:", len(DETECTORS))
print("CAM alternatives:", len(CAM_CONFIGS))
print("Outer folds:", len(folds))


# ==================================================
# Load baseline predictions.
# ==================================================

previous = load_csv(
    fixed["predictions"]
)

baseline = previous[

    previous.pool.eq("P01_HYBRID_TOP1")

    & previous.recipe_id.eq("R001")

][["sha256", "candidate_id"]].copy()

assert len(baseline) == 154

baseline = baseline.fillna("")

baseline_ids = baseline.set_index(
    "sha256"
).candidate_id.to_dict()

baseline_iou = baseline.set_index(
    "sha256"
).candidate_id.map(
    target_lookup
).fillna(0.0)

assert int(
    (baseline_iou >= 0.50).sum()
) == 39


# ==================================================
# Candidate pools.
# ==================================================

feature_index = features.set_index(
    "candidate_id",
    drop=False
)

pool_members = {

    (digest, pool): frame.sort_values(
        "pool_position"
    ).candidate_id.tolist()

    for (digest, pool), frame

    in members[
        members.pool.isin(POOLS)
    ].groupby(["sha256", "pool"])
}

# All selected pools include HYBRID Top-1
# whenever it exists.

for (digest, pool), ids in pool_members.items():

    baseline_id = baseline_ids[digest]

    if baseline_id:
        assert baseline_id in ids


# ==================================================
# GT-independent semantic scores.
# ==================================================

static_scores = {}

for key, ids in pool_members.items():

    frame = feature_index.loc[ids]

    S = consensus_score(frame)
    A = anatomy_score(frame)

    individual = {

        method: individual_cam_score(
            frame, method, "BALANCED"
        )

        for method in [

            "CAM_B",
            "CAM_C",
            "CAM_D",
            "CAM_E",
            "CAM_F",
            "CAM_G"
        ]
    }

    C = {"NONE": np.zeros(len(frame))}

    for name, (methods, aggregation) in CAM_CONFIGS.items():

        C[name] = aggregate_cam(

            [individual[m] for m in methods],

            aggregation
        )

    static_scores[key] = {

        "S": S,

        "A": A,

        "C": C,

        "RANK": frame.source_reciprocal_rank.to_numpy(),

        "RAW": frame.detector_score.to_numpy()
    }


# ==================================================
# Vectorized configurations for each pool.
# ==================================================

pool_configs = {}

for pool in POOLS:

    subset = config_frame[
        config_frame.pool.eq(pool)
    ].reset_index(drop=True)

    pool_configs[pool] = subset


# ==================================================
# Nested split-specific calibration and inference.
# ==================================================

split_cache = {}
split_audit = []


def predict_split(train_folds, heldout_fold):

    train_folds = tuple(sorted(train_folds))

    key = (
        train_folds,
        int(heldout_fold)
    )

    if key in split_cache:
        return split_cache[key]

    train = valid[
        valid.cam_fold.isin(train_folds)
    ]

    heldout = valid[
        valid.cam_fold.eq(heldout_fold)
    ]

    train_sha = set(train.sha256)
    heldout_sha = set(heldout.sha256)

    assert not (train_sha & heldout_sha)

    assert not (

        set(train.global_patient_group)

        & set(heldout.global_patient_group)
    )

    calibrators = fit_detector_calibrators(

        data[
            data.sha256.isin(train_sha)
        ]
    )

    calibrated = transform_detector_candidates(

        data[
            data.sha256.isin(heldout_sha)
        ].reset_index(drop=True),

        calibrators

    ).set_index("candidate_id")

    assert len(calibrators) == 9

    result = []

    for digest in heldout.sha256:

        for pool in POOLS:

            cfg = pool_configs[pool]

            ids = pool_members.get(
                (digest, pool),
                []
            )

            if not ids:

                result.append(
                    pd.DataFrame({

                        "sha256": digest,

                        "config_id": cfg.config_id,

                        "candidate_id": "",

                        "score": 0.0,

                        "switched": 0
                    })
                )

                continue

            static = static_scores[(digest, pool)]

            calibrated_frame = calibrated.loc[ids]

            D = {

                "RANK": static["RANK"],

                "RAW": static["RAW"],

                "BETA50":
                    calibrated_frame.beta50.to_numpy(),

                "RAW_BETA50":
                    calibrated_frame.raw_beta50.to_numpy(),

                "EXPECTED_IOU":
                    calibrated_frame.expected_iou.to_numpy()
            }

            d_matrix = np.stack([
                D[name]
                for name in cfg.detector
            ])

            c_matrix = np.stack([
                static["C"][name]
                for name in cfg.cam
            ])

            scores = (

                cfg.wd.to_numpy()[:, None] * d_matrix

                + cfg.ws.to_numpy()[:, None] * static["S"]

                + cfg.wa.to_numpy()[:, None] * static["A"]

                + cfg.wc.to_numpy()[:, None] * c_matrix
            )

            assert np.isfinite(scores).all()

            rows = np.arange(len(cfg))

            winners = scores.argmax(axis=1)

            baseline_id = baseline_ids[digest]

            if baseline_id in ids:

                base_idx = ids.index(baseline_id)

                gain = (

                    scores[rows, winners]

                    - scores[:, base_idx]
                )

                switch = (

                    gain > cfg.margin.to_numpy()
                )

                winners = np.where(

                    switch,

                    winners,

                    base_idx
                )

            selected_ids = np.asarray(ids)[winners]

            result.append(
                pd.DataFrame({

                    "sha256": digest,

                    "config_id": cfg.config_id,

                    "candidate_id": selected_ids,

                    "score": scores[rows, winners],

                    "switched": (
                        selected_ids != baseline_id
                    ).astype(int)
                })
            )

    predictions = pd.concat(
        result,
        ignore_index=True
    )

    assert len(predictions) == (
        len(heldout) * len(configs)
    )

    assert not predictions.duplicated([
        "sha256", "config_id"
    ]).any()

    split_audit.append({

        "training_folds":
            ";".join(map(str, train_folds)),

        "heldout_fold":
            int(heldout_fold),

        "training_images":
            len(train),

        "heldout_images":
            len(heldout),

        "patient_group_overlap": 0
    })

    split_cache[key] = predictions

    return predictions


# ==================================================
# Evaluation and selection objective.
# Same objective as adaptive nested ranking.
# ==================================================

def evaluate(predictions):

    frame = predictions.copy()

    frame["iou"] = frame.candidate_id.map(
        target_lookup
    ).fillna(0.0)

    frame["hit50"] = (
        frame.iou >= 0.50
    ).astype(int)

    frame["hit75"] = (
        frame.iou >= 0.75
    ).astype(int)

    return frame


FAMILIES = [

    "DETECTOR_ONLY",

    "DETECTOR_ANATOMY",

    "DETECTOR_CAM",

    "FULL_FUSION",

    "ALL"
]

inner_records = []
outer_records = []
selections = []

for outer_fold in folds:

    remaining = [
        f for f in folds
        if f != outer_fold
    ]

    inner_parts = []

    for inner_fold in remaining:

        training_folds = [
            f for f in remaining
            if f != inner_fold
        ]

        inner_parts.append(

            predict_split(
                training_folds,
                inner_fold
            )
        )

    inner = pd.concat(
        inner_parts,
        ignore_index=True
    )

    inner_positive = set(

        valid.loc[

            valid.cam_fold.isin(remaining)

            & valid.label.eq(1),

            "sha256"
        ]
    )

    assert not inner.duplicated([
        "sha256", "config_id"
    ]).any()

    metrics = evaluate(

        inner[
            inner.sha256.isin(inner_positive)
        ]
    )

    ranking = metrics.groupby(
        "config_id"
    ).agg(

        images=("sha256", "size"),

        mean_iou=("iou", "mean"),

        hit50=("hit50", "mean"),

        hit75=("hit75", "mean"),

        switch_rate=("switched", "mean")

    ).reset_index()

    assert ranking.images.eq(
        len(inner_positive)
    ).all()

    ranking["objective"] = (

        0.50 * ranking.mean_iou

        + 0.30 * ranking.hit50

        + 0.20 * ranking.hit75
    )

    ranking = ranking.merge(

        config_frame,

        on="config_id",

        validate="one_to_one"
    )

    ranking["outer_fold"] = int(outer_fold)

    ranking["cam_count"] = ranking.cam.map(

        lambda name:

            0 if name == "NONE"

            else len(CAM_CONFIGS[name][0])
    )

    # Prefer fewer switches and fewer CAM methods
    # among exact objective ties.

    ranking = ranking.sort_values(

        [
            "objective",
            "switch_rate",
            "cam_count",
            "config_id"
        ],

        ascending=[
            False,
            True,
            True,
            True
        ]
    )

    inner_records.append(ranking)

    outer_predictions = predict_split(
        remaining,
        outer_fold
    )

    print("\nOUTER FOLD", outer_fold)

    for family in FAMILIES:

        eligible = ranking

        if family != "ALL":

            eligible = ranking[
                ranking.family.eq(family)
            ]

        best = eligible.iloc[0]

        selected = outer_predictions[

            outer_predictions.config_id.eq(
                best.config_id
            )

        ].copy()

        selected = evaluate(selected)

        selected = selected.merge(

            valid[[
                "sha256",
                "label",
                "source",
                "global_patient_group"
            ]],

            on="sha256",
            validate="one_to_one"
        )

        selected["outer_fold"] = int(outer_fold)
        selected["selection_family"] = family

        outer_records.append(selected)

        selection = best.to_dict()

        selection["selection_family"] = family

        selections.append(selection)

        positive = selected[
            selected.label.eq(1)
        ]

        print(

            f"  {family:18s}"

            f" | {best.config_id}"

            f" | {best.detector}"

            f" | {best.cam}"

            f" | margin={best.margin:.2f}"

            f" | IoU={positive.iou.mean():.5f}",

            flush=True
        )


# ==================================================
# Outer heldout evaluation.
# ==================================================

outer = pd.concat(
    outer_records,
    ignore_index=True
)

assert len(outer) == (
    154 * len(FAMILIES)
)

assert not outer.duplicated([
    "selection_family", "sha256"
]).any()

outer["baseline_iou"] = outer.sha256.map(
    baseline_iou
)

outer["iou_gain"] = (

    outer.iou

    - outer.baseline_iou
)

positive = outer[
    outer.label.eq(1)
].copy()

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

    regressed75=("regressed75", "sum"),

    switches=("switched", "sum")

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
# Compare adaptive and mathematical nested CV.
# ==================================================

adaptive_summary = load_csv(

    adaptive["results"]["adaptive_nested_summary"]
)

comparison = pd.concat([

    pd.DataFrame([{

        "method": "DETECTOR_BASELINE",

        "mean_iou":
            float(baseline_iou[
                valid.loc[
                    valid.label.eq(1),
                    "sha256"
                ]
            ].mean()),

        "hits50": 39,

        "hits75": 23
    }]),

    summary.assign(

        method="MATH_" + summary.selection_family

    )[[
        "method",
        "mean_iou",
        "hits50",
        "hits75"
    ]],

    adaptive_summary.assign(

        method="ADAPTIVE_"
            + adaptive_summary.selection_family

    )[[
        "method",
        "mean_iou",
        "hits50",
        "hits75"
    ]]

], ignore_index=True)


# ==================================================
# Parameter sensitivity diagnostics.
#
# Calculated from inner validation results only.
# No outer heldout optimization.
# ==================================================

inner_metrics = pd.concat(
    inner_records,
    ignore_index=True
)

sensitivity = inner_metrics.groupby([

    "family",

    "margin"

]).agg(

    configurations=("config_id", "size"),

    mean_objective=("objective", "mean"),

    mean_iou=("mean_iou", "mean"),

    mean_switch_rate=("switch_rate", "mean")

).reset_index()


# ==================================================
# Save artifacts.
# ==================================================

files = {}

for name, frame in [

    ("inner_configuration_metrics", inner_metrics),

    ("outer_predictions", outer),

    ("outer_positive_metrics", positive),

    ("selected_configurations", pd.DataFrame(selections)),

    ("mathematical_nested_summary", summary),

    ("fold_specific_metrics", fold_summary),

    ("source_specific_metrics", source_summary),

    ("adaptive_vs_mathematical", comparison),

    ("margin_sensitivity", sensitivity),

    ("split_calibration_audit", pd.DataFrame(split_audit))

]:

    path = OUT / f"{name}.csv"

    frame.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    files[name] = entry(path)

config_path = OUT / "mathematical_configuration_registry.json"

config_path.write_text(

    json.dumps({

        "configurations": configs,

        "cam_configurations": CAM_CONFIGS,

        "weight_options": WEIGHTS,

        "margins": MARGINS,

        "selection_objective": {

            "mean_iou": 0.50,

            "hit50": 0.30,

            "hit75": 0.20
        }

    }, indent=2),

    encoding="utf-8"
)


# ==================================================
# Final terminal summaries.
# ==================================================

print("\nMATHEMATICAL NESTED CV RESULTS")

print(
    summary.round(6).to_string(index=False)
)

print("\nADAPTIVE VS MATHEMATICAL")

print(
    comparison.sort_values(
        "mean_iou",
        ascending=False
    ).round(6).to_string(index=False)
)

print("\nSELECTED CONFIGURATIONS")

print(

    pd.DataFrame(selections)[[

        "outer_fold",

        "selection_family",

        "pool",

        "detector",

        "cam",

        "wd",

        "ws",

        "wa",

        "wc",

        "margin"

    ]].round(4).to_string(index=False)
)

print("\nMARGIN SENSITIVITY")

print(
    sensitivity.round(6).to_string(index=False)
)

print("\nSOURCE SPECIFIC RESULTS")

print(
    source_summary.round(6).to_string(index=False)
)


# ==================================================
# Final report.
# ==================================================

report = {

    "status":

        "FUSION_V6_MATHEMATICAL_NESTED_COMPLETE",

    "validation_images": 154,

    "positive_images": 46,

    "negative_images": 108,

    "outer_folds": 5,

    "inner_folds_per_outer": 4,

    "mathematical_configurations": len(configs),

    "selection_families": FAMILIES,

    "inner_configuration_evaluations":
        len(inner_metrics),

    "outer_predictions": len(outer),

    "unique_calibration_splits":
        len(split_audit),

    "patient_group_overlap": 0,

    "calibrators_refitted_per_nested_split": True,

    "global_oof_features_used": False,

    "full_valid_calibrators_used": False,

    "outer_heldout_targets_used_for_selection": False,

    "conservative_reranking_evaluated": True,

    "adaptive_ranking_compared": True,

    "upstream_historical_valid_exposure": True,

    "search_space_informed_by_previous_valid_results": True,

    "test_images_used": False,

    "new_gpu_inference": False,

    "model_weights_modified": False,

    "independent_evaluation": False,

    "fusion_algorithm_selected": False,

    "fusion_component_frozen": False,

    "configuration_registry":
        entry(config_path),

    "scoring_source":
        entry(source_path),

    "research_dependencies": {

        name: entry(path)

        for name, path in paths.items()
    },

    "results": files,

    "runtime_seconds":
        time.perf_counter()-START
}

(OUT / "mathematical_nested_report.json").write_text(

    json.dumps(

        report,

        indent=2,

        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in report.items()

    if not isinstance(value, dict)

}, indent=2))

print("\nRESULTS:", OUT)

