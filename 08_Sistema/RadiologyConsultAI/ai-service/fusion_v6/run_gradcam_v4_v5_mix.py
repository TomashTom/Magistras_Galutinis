import ast
import json
import time
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

from gradcam_mix_metrics import (
    evaluate_heatmap,
    xywh_to_xyxy,
    boxes_to_mask
)

EXP = Path(__file__).resolve().parent
GRAD = EXP / "results/gradcam_mix_v1"
VAL = GRAD / "validation_final"
INF = GRAD / "inference"
IND = GRAD / "individual_analysis"
MULTI = GRAD / "multilayer_analysis"

OUT = GRAD / "v4_v5_mix_analysis"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()
SHAPE = (256, 256)
EPS = 1e-10

print("=" * 90)
print("GRAD-CAM MIX - V4/V5 CROSS-VERSION ANALYSIS")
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


lock_path = VAL / "_FROZEN.json"
lock = read_json(lock_path)
lock_hash = sha256_file(lock_path)

inference = read_json(
    INF / "inference_report_positive.json"
)

individual = read_json(
    IND / "individual_analysis_report.json"
)

multilayer = read_json(
    MULTI / "multilayer_analysis_report.json"
)

assert lock["status"] == "FROZEN"

assert inference["status"] == (
    "GRADCAM_INFERENCE_COMPLETE"
)

assert individual["status"] == (
    "GRADCAM_INDIVIDUAL_ANALYSIS_COMPLETE"
)

assert multilayer["status"] == (
    "GRADCAM_MULTILAYER_ANALYSIS_COMPLETE"
)

for report in [inference, individual, multilayer]:

    assert report["validation_lock_sha256"] == lock_hash
    assert report["test_images_used"] is False

assert inference["core_sha256"] == sha256_file(
    EXP / "gradcam_mix_core.py"
)

assert inference["metrics_sha256"] == sha256_file(
    EXP / "gradcam_mix_metrics.py"
)

metrics_path = INF / "cam_metrics_positive.csv"

assert individual["input_metrics_sha256"] == (
    sha256_file(metrics_path)
)

multi_path = MULTI / "all_multilayer_case_metrics.csv"

assert multilayer["case_metrics_sha256"] == (
    sha256_file(multi_path)
)

print("Frozen dependencies: PASS")


# ==================================================
# Correct numerical counting in previous report.
# Preserve original report without modification.
# ==================================================

comparison = pd.read_csv(
    MULTI / "best_mix_vs_individual.csv"
)

delta = comparison.delta_top1_pp

correction = {

    "original_report_sha256": sha256_file(
        MULTI / "multilayer_analysis_report.json"
    ),

    "comparison_tolerance_pp": EPS,

    "models_improved_top1":
        int(delta.gt(EPS).sum()),

    "models_unchanged_top1":
        int(delta.abs().le(EPS).sum()),

    "models_worsened_top1":
        int(delta.lt(-EPS).sum())
}

(OUT / "multilayer_count_correction.json").write_text(

    json.dumps(correction, indent=2),

    encoding="utf-8"
)

print("\nMULTILAYER COUNT CORRECTION")

print(json.dumps(correction, indent=2))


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

valid = valid[
    valid.label.eq(1)
].copy()

assert len(valid) == 46
assert valid.sha256.is_unique

MODELS = entry["models"]

assert len(MODELS) == 20

gt = {}

for row in valid.itertuples(index=False):

    boxes = xywh_to_xyxy(
        json.loads(row.evaluation_boxes_json)
    )

    gt[row.sha256] = {

        "boxes": boxes,

        "mask": boxes_to_mask(boxes, SHAPE),

        "fold": int(row.cam_fold),

        "source": row.source,

        "patient_group": row.global_patient_group
    }

folds = sorted(valid.cam_fold.unique())

assert len(folds) == 5

for fold in folds:

    train = valid[valid.cam_fold.ne(fold)]
    heldout = valid[valid.cam_fold.eq(fold)]

    assert not (
        set(train.global_patient_group)
        & set(heldout.global_patient_group)
    )


# ==================================================
# Reuse the exact multilayer implementation.
# No execution of the previous experiment script.
# ==================================================

source_path = EXP / "run_gradcam_multilayer_mix.py"

source = source_path.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

required_constants = {
    "METHODS",
    "LAYERS",
    "WEIGHTS",
    "METHOD_PAIRS"
}

required_functions = {
    "normalize",
    "weighted_mix",
    "geometric_mix",
    "create_combinations"
}

namespace = {
    "np": np,
    "SHAPE": SHAPE
}

selected_nodes = []

for node in tree.body:

    if isinstance(node, ast.Assign):

        names = {
            target.id
            for target in node.targets
            if isinstance(target, ast.Name)
        }

        if names & required_constants:

            selected_nodes.append(node)

    elif isinstance(node, ast.FunctionDef):

        if node.name in required_functions:

            selected_nodes.append(node)

module = ast.Module(
    body=selected_nodes,
    type_ignores=[]
)

exec(
    compile(module, str(source_path), "exec"),
    namespace
)

assert required_constants <= set(namespace)
assert required_functions <= set(namespace)

normalize = namespace["normalize"]
weighted_mix = namespace["weighted_mix"]
create_combinations = namespace["create_combinations"]

print("Multilayer implementation reuse: PASS")


# ==================================================
# Individual and multilayer metrics.
# ==================================================

base = pd.read_csv(
    metrics_path,
    dtype={"sha256": str}
)

base = base[

    base.sha256.isin(valid.sha256)

    & base.model_id.isin(MODELS)

].copy()

assert len(base) == 20 * 46 * 15

base["configuration"] = (

    base.layer + "__" + base.method
)

base["family"] = "INDIVIDUAL"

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

multi = pd.read_csv(
    multi_path,
    dtype={"sha256": str}
)

assert len(multi) == 20 * 46 * 93

columns = [

    "model_id",
    "sha256",
    "configuration",
    "family",
    "fold",
    "patient_group",
    "top1_hit",
    "top3_hit",
    "top5_hit",
    "pixel_ap"
]

all_cases = pd.concat(

    [base[columns], multi[columns]],

    ignore_index=True
)

assert not all_cases.duplicated([

    "model_id",
    "sha256",
    "configuration"

]).any()


# ==================================================
# Fold-wise selection.
# ==================================================

def select_config(frame, objective="TOP1"):

    scores = frame.groupby(
        "configuration"
    ).agg(

        top1=("top1_hit", "mean"),

        top3=("top3_hit", "mean"),

        top5=("top5_hit", "mean"),

        pixel_ap=("pixel_ap", "mean")

    ).reset_index()

    if objective == "TOP1":

        order = ["top1", "top3", "pixel_ap"]

    elif objective == "TOP5":

        order = ["top5", "top3", "pixel_ap"]

    elif objective == "BALANCED":

        scores["balanced"] = (

            0.40 * scores.top1

            + 0.30 * scores.top3

            + 0.20 * scores.top5

            + 0.10 * scores.pixel_ap
        )

        order = ["balanced", "top1", "pixel_ap"]

    else:

        raise ValueError(objective)

    return scores.sort_values(

        order + ["configuration"],

        ascending=[False] * len(order) + [True]

    ).iloc[0].configuration


oof_records = []

for model_id in MODELS:

    frame = all_cases[
        all_cases.model_id.eq(model_id)
    ]

    for fold in folds:

        train = frame[
            frame.fold.ne(fold)
        ]

        heldout = frame[
            frame.fold.eq(fold)
        ]

        for family in [
            "INDIVIDUAL",
            "COMBINED_ONLY",
            "ALL_AVAILABLE"
        ]:

            if family == "INDIVIDUAL":

                eligible = train[
                    train.family.eq("INDIVIDUAL")
                ]

            elif family == "COMBINED_ONLY":

                eligible = train[
                    train.family.ne("INDIVIDUAL")
                ]

            else:

                eligible = train

            chosen = select_config(eligible)

            selected = heldout[
                heldout.configuration.eq(chosen)
            ].copy()

            assert selected.sha256.is_unique

            selected["selection_family"] = family

            oof_records.append(selected)

baseline_oof = pd.concat(
    oof_records,
    ignore_index=True
)

assert len(baseline_oof) == 20 * 46 * 3

baseline_oof.to_csv(

    OUT / "fair_single_model_oof_cases.csv",

    index=False,

    encoding="utf-8-sig"
)

baseline_summary = baseline_oof.groupby([

    "model_id",
    "selection_family"

]).agg(

    images=("sha256", "size"),

    top1=("top1_hit", "mean"),

    top3=("top3_hit", "mean"),

    top5=("top5_hit", "mean"),

    pixel_ap=("pixel_ap", "mean")

).reset_index()

baseline_summary.to_csv(

    OUT / "fair_single_model_oof_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nFAIR INDIVIDUAL VS COMBINED OOF")

pivot = baseline_summary.pivot(

    index="model_id",

    columns="selection_family",

    values="top1"
)

print(pivot.round(6).to_string())


# ==================================================
# Frozen CAM cache.
# ==================================================

jobs_path = Path(lock["positive_jobs"]["path"])

assert sha256_file(jobs_path) == (
    lock["positive_jobs"]["sha256"]
)

jobs = pd.read_csv(
    jobs_path,
    dtype={"sha256": str}
)

jobs = jobs[

    jobs.model_id.isin(MODELS)

    & jobs.sha256.isin(valid.sha256)

].copy()

assert len(jobs) == 920

job_lookup = jobs.set_index([

    "model_id",
    "sha256"

]).to_dict("index")


def load_maps(model_id, digest):

    job = job_lookup[
        (model_id, digest)
    ]

    meta = read_json(

        INF / "metadata"

        / f"{job['job_id']}.json"
    )

    path = (

        INF / "maps"

        / model_id

        / f"{digest}.npz"
    )

    assert meta["status"] == "COMPLETE"
    assert meta["sha256"] == digest
    assert meta["model_id"] == model_id

    assert meta["validation_lock_sha256"] == lock_hash

    assert meta["core_sha256"] == (
        inference["core_sha256"]
    )

    assert sha256_file(path) == (
        meta["map_file_sha256"]
    )

    with np.load(path, allow_pickle=False) as data:

        maps = {
            key: data[key].astype(np.float32)
            for key in data.files
        }

    assert len(maps) == 15

    assert all(
        cam.shape == SHAPE
        and np.isfinite(cam).all()
        and cam.min() >= 0
        and cam.max() <= 1.000001

        for cam in maps.values()
    )

    return maps


def resolve_configurations(maps, requested):

    result = {

        name: cam

        for name, cam in maps.items()

        if name in requested
    }

    remaining = set(requested) - set(result)

    if remaining:

        for name, family, cam in create_combinations(maps):

            if name in remaining:

                result[name] = cam

    assert set(result) == set(requested)

    return result


# ==================================================
# Candidate model pairs.
# ==================================================

suffixes = [

    "DenseNet_A",
    "DenseNet_B",
    "DenseNet_C",
    "DenseNet_D",
    "DenseNet_E",
    "DenseNet_F",
    "ConvNeXtTiny",
    "EfficientNetV2S",
    "ResNet50",
    "SwinTiny"
]

PAIRS = [

    (f"V4_{suffix}", f"V5_{suffix}")

    for suffix in suffixes
]

OBJECTIVES = [
    "TOP1",
    "TOP5",
    "BALANCED"
]

ALPHAS = [
    0.25,
    0.50,
    0.75
]

records = []
selection_records = []


# ==================================================
# Same-configuration and adaptive configuration MIX.
# All adaptive choices exclude heldout patient groups.
# ==================================================

for index, (v4, v5) in enumerate(PAIRS, 1):

    print(
        f"\nPAIR {index:02d}/{len(PAIRS)}: {v4} + {v5}",
        flush=True
    )

    choices = {}

    for fold in folds:

        for objective in OBJECTIVES:

            selected = []

            for model_id in [v4, v5]:

                train = all_cases[

                    all_cases.model_id.eq(model_id)

                    & all_cases.fold.ne(fold)
                ]

                chosen = select_config(
                    train,
                    objective
                )

                selected.append(chosen)

                selection_records.append({

                    "pair": v4 + "__" + v5,

                    "model_id": model_id,

                    "fold": int(fold),

                    "objective": objective,

                    "configuration": chosen
                })

            choices[(fold, objective)] = selected

    pair_count = 0

    for digest, truth in gt.items():

        fold = truth["fold"]

        maps4 = load_maps(v4, digest)
        maps5 = load_maps(v5, digest)

        required4 = {

            choices[(fold, objective)][0]

            for objective in OBJECTIVES
        }

        required5 = {

            choices[(fold, objective)][1]

            for objective in OBJECTIVES
        }

        resolved4 = resolve_configurations(
            maps4,
            required4
        )

        resolved5 = resolve_configurations(
            maps5,
            required5
        )

        def evaluate(name, family, cam):

            values = evaluate_heatmap(

                cam,

                truth["boxes"],

                gt_mask=truth["mask"]
            )

            records.append({

                "pair": v4 + "__" + v5,

                "architecture_variant":
                    v4.removeprefix("V4_"),

                "sha256": digest,

                "source": truth["source"],

                "fold": fold,

                "patient_group":
                    truth["patient_group"],

                "family": family,

                "configuration": name,

                **values
            })

        # 15 common individual configurations.
        # Each with 3 weights and 2 additional operators.

        for key in sorted(maps4):

            a = maps4[key]
            b = maps5[key]

            for alpha in ALPHAS:

                evaluate(

                    f"{key}__V4_WEIGHT_{alpha:.2f}",

                    "MATCHED_CONFIGURATION",

                    weighted_mix(
                        [a, b],
                        [alpha, 1-alpha]
                    )
                )

            evaluate(

                f"{key}__MAXIMUM",

                "MATCHED_CONFIGURATION",

                normalize(np.maximum(a, b))
            )

            evaluate(

                f"{key}__GEOMETRIC",

                "MATCHED_CONFIGURATION",

                normalize(np.sqrt(a * b))
            )

        # Fold-selected configurations.
        # V4 and V5 may use different layers/methods.

        for objective in OBJECTIVES:

            name4, name5 = choices[
                (fold, objective)
            ]

            a = resolved4[name4]
            b = resolved5[name5]

            for alpha in ALPHAS:

                evaluate(

                    f"OOF_{objective}__V4_WEIGHT_{alpha:.2f}",

                    "FOLD_SELECTED_CONFIGURATION",

                    weighted_mix(
                        [a, b],
                        [alpha, 1-alpha]
                    )
                )

            evaluate(

                f"OOF_{objective}__MAXIMUM",

                "FOLD_SELECTED_CONFIGURATION",

                normalize(np.maximum(a, b))
            )

            evaluate(

                f"OOF_{objective}__GEOMETRIC",

                "FOLD_SELECTED_CONFIGURATION",

                normalize(np.sqrt(a * b))
            )

        pair_count += 90

    print(
        f"  evaluated={pair_count}",
        flush=True
    )


# ==================================================
# Full validation summaries.
# ==================================================

results = pd.DataFrame(records)

assert len(results) == 10 * 46 * 90

assert not results.duplicated([

    "pair",
    "sha256",
    "configuration"

]).any()

case_path = OUT / "v4_v5_case_metrics.csv"

results.to_csv(

    case_path,

    index=False,

    encoding="utf-8-sig"
)

pd.DataFrame(selection_records).to_csv(

    OUT / "fold_selected_model_configurations.csv",

    index=False,

    encoding="utf-8-sig"
)

summary = results.groupby([

    "pair",
    "architecture_variant",
    "family",
    "configuration"

]).agg(

    images=("sha256", "size"),

    top1=("top1_hit", "mean"),

    top3=("top3_hit", "mean"),

    top5=("top5_hit", "mean"),

    pixel_ap=("pixel_ap", "mean"),

    energy_inside=("energy_inside_gt", "mean"),

    empty_rate=("empty_map", "mean")

).reset_index()

assert len(summary) == 900
assert summary.images.eq(46).all()

summary = summary.sort_values(

    ["top1", "top3", "pixel_ap"],

    ascending=False
)

summary.to_csv(

    OUT / "v4_v5_all_rankings.csv",

    index=False,

    encoding="utf-8-sig"
)

cols = [

    "architecture_variant",

    "configuration",

    "top1",

    "top3",

    "top5",

    "pixel_ap"
]

print("\nBEST OVERALL V4/V5 MIX")

print(

    summary[cols].head(15)

    .round(6).to_string(index=False)
)

print("\nBEST MIX PER MODEL PAIR")

best_pairs = summary.groupby(
    "pair",
    sort=False
).head(1)

print(

    best_pairs[cols].round(6)

    .to_string(index=False)
)

best_pairs.to_csv(

    OUT / "best_mix_per_pair.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nBEST FOLD-SELECTED CONFIGURATION MIX")

adaptive = summary[

    summary.family.eq(
        "FOLD_SELECTED_CONFIGURATION"
    )
]

print(

    adaptive[cols].head(10)

    .round(6).to_string(index=False)
)


# ==================================================
# Restricted OOF for fixed matching configurations.
# Adaptive candidates are excluded here because
# their cross-fold dependency is different.
# ==================================================

fixed = results[

    results.family.eq("MATCHED_CONFIGURATION")

]

pair_oof = []

for pair, frame in fixed.groupby("pair"):

    for fold in folds:

        train = frame[
            frame.fold.ne(fold)
        ]

        heldout = frame[
            frame.fold.eq(fold)
        ]

        assert not (

            set(train.patient_group)

            & set(heldout.patient_group)
        )

        chosen = select_config(train)

        selected = heldout[

            heldout.configuration.eq(chosen)

        ].copy()

        assert selected.sha256.is_unique

        pair_oof.append(selected)

pair_oof = pd.concat(

    pair_oof,

    ignore_index=True
)

assert len(pair_oof) == 460

pair_oof.to_csv(

    OUT / "fixed_pair_restricted_oof_cases.csv",

    index=False,

    encoding="utf-8-sig"
)

pair_oof_summary = pair_oof.groupby([

    "pair",

    "architecture_variant"

]).agg(

    images=("sha256", "size"),

    top1=("top1_hit", "mean"),

    top3=("top3_hit", "mean"),

    top5=("top5_hit", "mean"),

    pixel_ap=("pixel_ap", "mean")

).reset_index().sort_values(

    ["top1", "top3", "pixel_ap"],

    ascending=False
)

pair_oof_summary.to_csv(

    OUT / "fixed_pair_restricted_oof_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nRESTRICTED OOF V4/V5 FIXED MIX")

print(

    pair_oof_summary.drop(columns="pair")

    .round(6).to_string(index=False)
)


# ==================================================
# Final report.
# ==================================================

best = summary.iloc[0]

best_oof = pair_oof_summary.iloc[0]

report = {

    "status": "GRADCAM_V4_V5_MIX_ANALYSIS_COMPLETE",

    "primary_cohort": "MODERN_COMMON",

    "positive_images": 46,

    "model_pairs": 10,

    "fixed_configurations_per_pair": 75,

    "fold_selected_recipes_per_pair": 15,

    "total_configurations": len(summary),

    "evaluated_maps": len(results),

    "best_pair": str(best.pair),

    "best_configuration": str(best.configuration),

    "best_top1": float(best.top1),

    "best_top3": float(best.top3),

    "best_top5": float(best.top5),

    "best_pixel_ap": float(best.pixel_ap),

    "fair_single_model_oof_predictions":
        len(baseline_oof),

    "fixed_pair_oof_predictions":
        len(pair_oof),

    "best_fixed_oof_pair":
        str(best_oof.pair),

    "best_fixed_oof_top1":
        float(best_oof.top1),

    "best_fixed_oof_top3":
        float(best_oof.top3),

    "best_fixed_oof_top5":
        float(best_oof.top5),

    "best_fixed_oof_pixel_ap":
        float(best_oof.pixel_ap),

    "multilayer_count_correction":
        correction,

    "adaptive_recipe_ranking_exploratory": True,

    "new_gpu_inference": False,

    "anatomy_used_for_cam_mix": False,

    "test_images_used": False,

    "independent_evaluation": False,

    "gradcam_component_frozen": False,

    "validation_lock_sha256": lock_hash,

    "multilayer_source_sha256":
        sha256_file(source_path),

    "case_metrics_sha256":
        sha256_file(case_path),

    "runtime_seconds":
        time.perf_counter() - START
}

(OUT / "v4_v5_mix_analysis_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

