import ast
import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fusion_v6_calibration import (
    transform_detector_candidates
)

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"

BASE = FUSION / "localization_transfer"
OUT = BASE / "fixed_localization_evaluation"

OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

POOLS = [
    "P08_HYBRID5_IND3",
    "P09_HYBRID10_IND5",
    "P10_HYBRID10_IND10",
    "P13_ALL_INDIVIDUAL_HYBRID"
]

CONFIG_IDS = [
    "N0892",
    "N0904",
    "N1586",
    "N1601",
    "N1629",
    "N1719"
]

HYBRID = "MIX_FULL_HYBRID"

print("=" * 80)
print("FUSION V6 - FIXED LOCALIZATION EVALUATION")
print("=" * 80)


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def sha256_file(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(
            lambda: f.read(1048576), b""
        ):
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


# ==================================================
# Verify frozen components.
# ==================================================

prep = read_json(
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")


# ==================================================
# Verify previous research and candidate features.
# ==================================================

transfer_path = (
    BASE / "localization_transfer_report.json"
)

transfer = read_json(transfer_path)

assert transfer["status"] == (
    "FUSION_V6_LOCALIZATION_TRANSFER_PREPARED"
)

feature_report_path = (
    BASE / "full348_candidate_features"
    / "full348_candidate_features_report.json"
)

feature_report = read_json(feature_report_path)

assert feature_report["status"] == (
    "FULL348_LOCALIZATION_CANDIDATE_FEATURES_COMPLETE"
)

features = pd.read_csv(
    verify(feature_report["candidate_features"]),
    keep_default_na=False
)

assert len(features) == 44011
assert len(features.columns) == 227
assert features.candidate_id.is_unique

candidate_report = read_json(
    verify(feature_report["candidate_report"])
)

membership = pd.read_csv(
    verify(
        candidate_report["outputs"]["pool_membership"]
    ),
    keep_default_na=False
)

# Evaluation targets are retained separately.

targets = pd.read_csv(
    verify(
        candidate_report["outputs"][
            "bbox_evaluation_targets"
        ]
    )
)

assert targets.candidate_id.is_unique

metadata_report = read_json(
    FUSION / "final_zone_features"
    / "final_zone_features_report.json"
)

images = pd.read_csv(
    verify(
        metadata_report["files"]["image_level_features"]
    ),
    keep_default_na=False
)

assert len(images) == 348
assert images.sha256.is_unique

protected = pd.read_csv(
    verify(prep["protected_test_registry"]),
    dtype=str
)

assert not (
    set(features.sha256)
    & set(protected.sha256)
)

print("Feature integrity: PASS")
print("Protected TEST separation: PASS")


# ==================================================
# Restore original scoring functions.
# ==================================================

source_path = verify(
    transfer["source_registry"][
        "evaluate_fusion_v6_cam_combinations.py"
    ]
)

source = source_path.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

required = {
    "values",
    "bounded",
    "consensus_score",
    "anatomy_score",
    "individual_cam_score",
    "aggregate_cam"
}

nodes = [
    node for node in tree.body

    if isinstance(node, ast.FunctionDef)
    and node.name in required
]

assert {
    node.name for node in nodes
} == required

namespace = {
    "np": np,
    "pd": pd
}

exec(
    compile(
        ast.Module(
            body=nodes,
            type_ignores=[]
        ),
        str(source_path),
        "exec"
    ),
    namespace
)

for name in required:
    globals()[name] = namespace[name]

print("Original scoring functions: PASS")


# ==================================================
# Load previously selected configurations.
# ==================================================

configs = read_json(
    verify(
        transfer["selected_configurations"]
    )
)

for config_id in CONFIG_IDS:
    assert config_id in configs

# Historical CAM combination comparison.
# Margin zero preserves conservative tie handling.

configs["CAM_COMBINATION_CONTROL"] = {

    "config_id": "CAM_COMBINATION_CONTROL",

    "detector": "RANK",

    "family": "DETECTOR_CAM",

    "cam": "CAM_EF",

    "wd": 1/3,

    "ws": 1/3,

    "wa": 0.0,

    "wc": 1/3,

    "margin": 0.0
}

CONFIG_IDS.append(
    "CAM_COMBINATION_CONTROL"
)


# ==================================================
# Apply previously fitted detector calibrators.
#
# No fitting is performed on FULL348.
# ==================================================

calibration_path = verify(
    transfer["calibration_registry"]
)

calibrators = read_json(calibration_path)

individual_mask = features.source_model.isin(
    calibrators
)

individual = features.loc[
    individual_mask
].copy()

calibrated = transform_detector_candidates(
    individual,
    calibrators
)

assert len(calibrated) == len(individual)

features = features.merge(

    calibrated[[
        "candidate_id",
        "beta50",
        "platt75",
        "expected_iou",
        "raw_beta50"
    ]],

    on="candidate_id",

    how="left",

    validate="one_to_one"
)

# Fused MIX scores do not have individual-model
# calibrators in the historical registry.

for column in [
    "beta50",
    "platt75",
    "expected_iou",
    "raw_beta50"
]:

    features[column] = (
        features[column].fillna(
            features.detector_score
        )
    )

print("\nCALIBRATION")

print("Individual candidates:", len(individual))

print(
    "Fused candidates with raw-score fallback:",
    int((~individual_mask).sum())
)

print("New calibration fitting: NO")


# ==================================================
# Compute original scoring components.
# ==================================================

features["score_consensus"] = (
    consensus_score(features)
)

features["score_anatomy"] = (
    anatomy_score(features)
)

for method in [
    "CAM_C",
    "CAM_D",
    "CAM_E",
    "CAM_F"
]:

    features[f"score_{method}"] = (
        individual_cam_score(
            features,
            method,
            "BALANCED"
        )
    )

features["score_CAM_EF"] = np.sqrt(

    np.clip(
        features.score_CAM_E, 0, 1
    )

    * np.clip(
        features.score_CAM_F, 0, 1
    )
)

features["score_CAM_CD"] = (

    features.score_CAM_C

    + features.score_CAM_D

) / 2

DETECTOR_COLUMNS = {

    "RANK": "source_reciprocal_rank",

    "RAW": "detector_score",

    "EXPECTED_IOU": "expected_iou",

    "BETA50": "beta50",

    "RAW_BETA50": "raw_beta50"
}

score_columns = [

    "score_consensus",

    "score_anatomy",

    "score_CAM_C",

    "score_CAM_D",

    "score_CAM_E",

    "score_CAM_F",

    "score_CAM_EF",

    "score_CAM_CD"
]

assert np.isfinite(
    features[score_columns].to_numpy()
).all()

print("Scoring component integrity: PASS")


# ==================================================
# Base localization.
# ==================================================

baseline = features[

    features.source_model.eq(HYBRID)

    & features.source_rank.eq(1)

].copy()

assert len(baseline) == 348

baseline = baseline.set_index("sha256")

baseline_ids = baseline.candidate_id.to_dict()

feature_index = features.set_index(
    "candidate_id",
    drop=False
)

predictions = []

for digest, row in baseline.iterrows():

    predictions.append({

        "sha256": digest,

        "method": "L01_HYBRID_TOP1",

        "pool": "P01_HYBRID_TOP1",

        "config_id": "BASELINE",

        "candidate_id": row.candidate_id,

        "selected_score": row.detector_score,

        "baseline_score": row.detector_score,

        "switched": 0
    })


# ==================================================
# Score every candidate using fixed formulas.
#
# Ground truth is not used in candidate selection.
# ==================================================

for config_id in CONFIG_IDS:

    cfg = configs[config_id]

    detector_col = DETECTOR_COLUMNS[
        cfg["detector"]
    ]

    d = features[detector_col].to_numpy()

    s = features.score_consensus.to_numpy()

    a = features.score_anatomy.to_numpy()

    if cfg["cam"] == "NONE":

        c = np.zeros(len(features))

    else:

        c = features[
            f"score_{cfg['cam']}"
        ].to_numpy()

    scores = (

        cfg["wd"] * d

        + cfg["ws"] * s

        + cfg["wa"] * a

        + cfg["wc"] * c
    )

    assert np.isfinite(scores).all()

    score_lookup = pd.Series(

        scores,

        index=features.candidate_id
    )

    for pool_name in POOLS:

        selected = membership[
            membership.pool.eq(pool_name)
        ].copy()

        selected["score"] = selected.candidate_id.map(
            score_lookup
        )

        assert selected.score.notna().all()

        selected = selected.sort_values(

            [
                "sha256",
                "score",
                "pool_position"
            ],

            ascending=[
                True,
                False,
                True
            ],

            kind="stable"
        )

        best = selected.drop_duplicates(
            "sha256"
        ).set_index("sha256")

        assert len(best) == 348

        for digest, row in best.iterrows():

            base_id = baseline_ids[digest]

            base_score = float(
                score_lookup.loc[base_id]
            )

            best_score = float(row.score)

            chosen_id = row.candidate_id

            # Retain Hybrid Top-1 unless the alternative
            # exceeds the historical switching margin.

            if best_score <= (
                base_score + cfg["margin"]
            ):

                chosen_id = base_id

            predictions.append({

                "sha256": digest,

                "method":

                    f"{config_id}__{pool_name}",

                "config_id": config_id,

                "pool": pool_name,

                "candidate_id": chosen_id,

                "selected_score":

                    float(
                        score_lookup.loc[chosen_id]
                    ),

                "baseline_score": base_score,

                "switched":

                    int(chosen_id != base_id)
            })

    print(config_id, "| 4 pools: COMPLETE")


predictions = pd.DataFrame(predictions)

assert len(predictions) == 348 * 29

assert not predictions.duplicated([
    "sha256", "method"
]).any()


# ==================================================
# Evaluate selected candidates only after ranking.
# ==================================================

results = predictions.merge(

    targets[[
        "candidate_id",
        "max_gt_iou"
    ]],

    on="candidate_id",

    validate="many_to_one"
)

results = results.merge(

    images[[

        "sha256",

        "source",

        "cohort",

        "gt_zone",

        "evaluation_group",

        "selected_balanced",

        "hybrid_top1_iou",

        "cls_b_decision"

    ]],

    on="sha256",

    validate="many_to_one"
)

results["hit50"] = (
    results.max_gt_iou >= 0.50
).astype(int)

results["hit75"] = (
    results.max_gt_iou >= 0.75
).astype(int)

results["baseline_hit50"] = (
    results.hybrid_top1_iou >= 0.50
).astype(int)

results["baseline_hit75"] = (
    results.hybrid_top1_iou >= 0.75
).astype(int)

results["iou_gain"] = (

    results.max_gt_iou

    - results.hybrid_top1_iou
)

results["rescued50"] = (

    results.baseline_hit50.eq(0)

    & results.hit50.eq(1)

).astype(int)

results["regressed50"] = (

    results.baseline_hit50.eq(1)

    & results.hit50.eq(0)

).astype(int)

results["rescued75"] = (

    results.baseline_hit75.eq(0)

    & results.hit75.eq(1)

).astype(int)

results["regressed75"] = (

    results.baseline_hit75.eq(1)

    & results.hit75.eq(0)

).astype(int)

baseline_control = results[
    results.config_id.eq("BASELINE")
]

assert baseline_control.iou_gain.abs().max() < 1e-8

print("\nHybrid Top-1 evaluation control: PASS")


# ==================================================
# Evaluate cohorts.
# ==================================================

cohorts = {

    "FULL348": results,

    "BALANCED228": results[

        results.selected_balanced.astype(str)
        .str.lower().isin(["true", "1"])
    ],

    "PRIMARY46": results[
        results.cohort.eq("PRIMARY")
    ],

    "EXTENDED186": results[
        results.cohort.eq("EXTENDED")
    ],

    "NEW_UNUSED116": results[
        results.cohort.eq("NEW_UNUSED")
    ],

    "NEW_SHAFT56": results[

        results.cohort.eq("NEW_UNUSED")

        & results.gt_zone.eq("Shaft")
    ],

    "NEW_PROXIMAL59": results[

        results.cohort.eq("NEW_UNUSED")

        & results.gt_zone.eq("Proximal")
    ]
}

summaries = []

for name, subset in cohorts.items():

    summary = subset.groupby([

        "method",
        "config_id",
        "pool"

    ]).agg(

        images=("sha256", "size"),

        mean_iou=("max_gt_iou", "mean"),

        median_iou=("max_gt_iou", "median"),

        hit50=("hit50", "mean"),

        hit75=("hit75", "mean"),

        mean_iou_gain=("iou_gain", "mean"),

        rescued50=("rescued50", "sum"),

        regressed50=("regressed50", "sum"),

        rescued75=("rescued75", "sum"),

        regressed75=("regressed75", "sum"),

        switch_rate=("switched", "mean")

    ).reset_index()

    summary["objective"] = (

        0.5 * summary.mean_iou

        + 0.3 * summary.hit50

        + 0.2 * summary.hit75
    )

    summary.insert(
        0, "cohort", name
    )

    summaries.append(summary)

summary = pd.concat(
    summaries,
    ignore_index=True
)


# ==================================================
# Compact terminal output.
# ==================================================

columns = [

    "config_id",

    "pool",

    "mean_iou",

    "hit50",

    "hit75",

    "mean_iou_gain",

    "rescued50",

    "regressed50",

    "switch_rate"
]

for name in [

    "FULL348",

    "BALANCED228",

    "NEW_UNUSED116",

    "NEW_SHAFT56",

    "NEW_PROXIMAL59"

]:

    subset = summary[
        summary.cohort.eq(name)
    ]

    best = subset.sort_values(

        "objective",
        ascending=False

    ).head(5)

    control = subset[
        subset.config_id.eq("BASELINE")
    ]

    display = pd.concat(

        [control, best],

        ignore_index=True

    ).drop_duplicates("method")

    print("\nTOP RESULTS -", name)

    print(
        display[columns]
        .round(5)
        .to_string(index=False)
    )


# ==================================================
# Save full evaluation and method definitions.
# ==================================================

results = results.merge(

    features[[

        "candidate_id",

        "source_model",

        "source_rank",

        "x1", "y1", "x2", "y2"

    ]],

    on="candidate_id",

    validate="many_to_one"
)

outputs = {}

for name, table in {

    "fixed_localization_predictions":
        results,

    "fixed_localization_summary":
        summary

}.items():

    path = OUT / f"{name}.csv"

    table.to_csv(

        path,
        index=False,
        encoding="utf-8-sig"
    )

    outputs[name] = entry(path)

registry_path = OUT / "fixed_method_registry.json"

registry_path.write_text(

    json.dumps({

        "configurations": {

            cid: configs[cid]

            for cid in CONFIG_IDS
        },

        "pools": POOLS,

        "calibration_policy":

            "HISTORICAL_INDIVIDUAL_CALIBRATORS_RAW_FUSED_FALLBACK",

        "switch_policy":

            "ALTERNATIVE_SCORE_MUST_EXCEED_BASELINE_PLUS_MARGIN"

    }, indent=2),

    encoding="utf-8"
)

report = {

    "status":

        "FULL348_FIXED_LOCALIZATION_EVALUATION_COMPLETE",

    "images": 348,

    "candidate_features": len(features),

    "configurations": len(CONFIG_IDS),

    "pools": len(POOLS),

    "evaluated_variants": 29,

    "prediction_rows": len(results),

    "summary_rows": len(summary),

    "original_scoring_functions_reused":

        len(nodes),

    "baseline_control_passed": True,

    "new_model_inference": False,

    "new_calibration_fitting": False,

    "new_weight_optimization": False,

    "gt_used_to_select_candidates": False,

    "zone_specific_selection_rules": False,

    "model_weights_modified": False,

    "protected_test_images_used": False,

    "historical_nested_exact_reproduction": False,

    "final_localization_selected": False,

    "evaluation_type":

        "EXPLORATORY_FIXED_VALIDATION_TRANSFER",

    "method_registry": entry(registry_path),

    "feature_report": entry(feature_report_path),

    "transfer_report": entry(transfer_path),

    "outputs": outputs,

    "runtime_seconds":

        time.perf_counter()-START
}

(OUT / "fixed_localization_evaluation_report.json").write_text(

    json.dumps(

        report,
        indent=2,
        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key:value

    for key,value in report.items()

    if not isinstance(value,dict)

},indent=2))

print("\nRESULTS:",OUT)

