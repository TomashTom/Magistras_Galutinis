import json
import time
import hashlib

from pathlib import Path
from collections import defaultdict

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

OUT = GRAD / "multilayer_analysis"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

print("=" * 90)
print("GRAD-CAM MIX - MULTI-LAYER AND MULTI-METHOD ANALYSIS")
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

assert lock["status"] == "FROZEN"

lock_hash = sha256_file(lock_path)

inference = read_json(
    INF / "inference_report_positive.json"
)

analysis = read_json(
    IND / "individual_analysis_report.json"
)

assert inference["status"] == "GRADCAM_INFERENCE_COMPLETE"

assert analysis["status"] == (
    "GRADCAM_INDIVIDUAL_ANALYSIS_COMPLETE"
)

assert inference["validation_lock_sha256"] == lock_hash
assert analysis["validation_lock_sha256"] == lock_hash

assert inference["metrics_sha256"] == sha256_file(
    EXP / "gradcam_mix_metrics.py"
)

assert inference["core_sha256"] == sha256_file(
    EXP / "gradcam_mix_core.py"
)

assert analysis["input_metrics_sha256"] == sha256_file(
    INF / "cam_metrics_positive.csv"
)

print("Frozen dependencies: PASS")


# ==================================================
# Primary common validation.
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

MODELS = entry["models"]

assert len(MODELS) == 20

METHODS = [
    "GRADCAM",
    "GRADCAM_PLUS_PLUS",
    "LAYERCAM",
    "HIRESCAM",
    "EIGENCAM"
]

LAYERS = ["L1", "L2", "L3"]

SHAPE = (256, 256)


# ==================================================
# Fixed layer combinations.
# ==================================================

WEIGHTS = {
    "L1_L2_EQUAL": [0.50, 0.50, 0.00],
    "L1_L3_EQUAL": [0.50, 0.00, 0.50],
    "L2_L3_EQUAL": [0.00, 0.50, 0.50],
    "ALL_EQUAL": [1/3, 1/3, 1/3],
    "EARLY_FOCUS": [0.60, 0.30, 0.10],
    "MIDDLE_FOCUS": [0.20, 0.60, 0.20],
    "DEEP_FOCUS": [0.10, 0.30, 0.60]
}

METHOD_PAIRS = [
    ("LAYERCAM", "HIRESCAM"),
    ("LAYERCAM", "GRADCAM"),
    ("HIRESCAM", "GRADCAM"),
    ("LAYERCAM", "GRADCAM_PLUS_PLUS"),
    ("LAYERCAM", "EIGENCAM")
]


def normalize(cam):

    cam = np.maximum(
        np.asarray(cam, dtype=np.float32),
        0
    )

    assert np.isfinite(cam).all()

    lo = float(cam.min())
    hi = float(cam.max())

    if hi - lo <= 1e-12:

        return np.zeros_like(cam)

    return (cam - lo) / (hi - lo)


def weighted_mix(maps, weights):

    result = np.zeros(
        SHAPE,
        dtype=np.float32
    )

    assert np.isclose(sum(weights), 1.0)

    for cam, weight in zip(maps, weights):

        result += np.float32(weight) * cam

    return normalize(result)


def geometric_mix(maps):

    stack = np.stack(maps).astype(
        np.float64
    )

    # True zero support remains zero.
    product = np.prod(
        stack,
        axis=0
    )

    result = product ** (
        1.0 / len(maps)
    )

    return normalize(result)


def create_combinations(maps):

    # Same CAM method, different layers.

    for method in METHODS:

        layers = [
            maps[f"{layer}__{method}"]
            for layer in LAYERS
        ]

        for name, weights in WEIGHTS.items():

            yield (
                f"{method}__{name}",
                "MULTILAYER",
                weighted_mix(layers, weights)
            )

        yield (
            f"{method}__MAXIMUM",
            "MULTILAYER",
            normalize(np.maximum.reduce(layers))
        )

        yield (
            f"{method}__GEOMETRIC",
            "MULTILAYER",
            geometric_mix(layers)
        )

    # Same layer, different CAM methods.

    for layer in LAYERS:

        for first, second in METHOD_PAIRS:

            pair = [
                maps[f"{layer}__{first}"],
                maps[f"{layer}__{second}"]
            ]

            for alpha in [0.25, 0.50, 0.75]:

                yield (
                    f"{layer}__{first}__{second}__A{alpha:.2f}",
                    "MULTIMETHOD",
                    weighted_mix(
                        pair,
                        [alpha, 1-alpha]
                    )
                )

    # Same layer, three main gradient methods.

    for layer in LAYERS:

        selected = [
            maps[f"{layer}__{method}"]

            for method in [
                "LAYERCAM",
                "HIRESCAM",
                "GRADCAM"
            ]
        ]

        yield (
            f"{layer}__THREE_GRADIENT_METHODS",
            "MULTIMETHOD",
            weighted_mix(
                selected,
                [1/3, 1/3, 1/3]
            )
        )


# ==================================================
# Cached metadata and ground truth.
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

assert not jobs.duplicated([
    "model_id", "sha256"
]).any()

job_lookup = jobs.set_index([
    "model_id", "sha256"
]).to_dict("index")

gt = {}

for row in valid.itertuples(index=False):

    boxes = xywh_to_xyxy(
        json.loads(row.evaluation_boxes_json)
    )

    gt[row.sha256] = {

        "boxes": boxes,

        "mask": boxes_to_mask(
            boxes, SHAPE
        ),

        "fold": int(row.cam_fold),

        "source": row.source,

        "patient_group":
            row.global_patient_group
    }


# ==================================================
# Evaluate cached CAM combinations.
# ==================================================

records = []

expected_map_names = {
    f"{layer}__{method}"
    for layer in LAYERS
    for method in METHODS
}

combinations_per_model = None

for index, model_id in enumerate(MODELS, 1):

    model_records = 0

    print(
        f"MODEL {index:02d}/{len(MODELS)}: {model_id}",
        flush=True
    )

    for digest, truth in gt.items():

        job = job_lookup[
            (model_id, digest)
        ]

        meta_path = (
            INF / "metadata"
            / f"{job['job_id']}.json"
        )

        meta = read_json(meta_path)

        assert meta["status"] == "COMPLETE"
        assert meta["sha256"] == digest
        assert meta["model_id"] == model_id
        assert meta["validation_lock_sha256"] == lock_hash

        assert meta["core_sha256"] == inference["core_sha256"]

        map_path = (
            INF / "maps" / model_id
            / f"{digest}.npz"
        )

        assert sha256_file(map_path) == (
            meta["map_file_sha256"]
        )

        with np.load(
            map_path,
            allow_pickle=False
        ) as data:

            assert set(data.files) == expected_map_names

            maps = {
                name: data[name].astype(np.float32)
                for name in data.files
            }

        assert all(
            cam.shape == SHAPE
            and np.isfinite(cam).all()
            and cam.min() >= 0
            and cam.max() <= 1.000001

            for cam in maps.values()
        )

        for name, family, cam in create_combinations(maps):

            values = evaluate_heatmap(
                cam,
                truth["boxes"],
                gt_mask=truth["mask"]
            )

            records.append({

                "model_id": model_id,

                "architecture": meta["architecture"],

                "sha256": digest,

                "source": truth["source"],

                "fold": truth["fold"],

                "patient_group":
                    truth["patient_group"],

                "configuration": name,

                "family": family,

                **values
            })

            model_records += 1

    assert model_records == 46 * 93

    print(
        f"  evaluated={model_records}",
        flush=True
    )


results = pd.DataFrame(records)

assert len(results) == 20 * 46 * 93

assert not results.duplicated([
    "model_id", "sha256", "configuration"
]).any()

case_path = OUT / "all_multilayer_case_metrics.csv"

results.to_csv(
    case_path,
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Configuration-level ranking.
# ==================================================

summary = results.groupby([

    "model_id",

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

    energy_enrichment=("energy_enrichment", "mean"),

    empty_rate=("empty_map", "mean")

).reset_index()

assert len(summary) == 20 * 93

assert summary.images.eq(46).all()

summary = summary.sort_values(

    ["top1", "top3", "pixel_ap"],

    ascending=False

).reset_index(drop=True)

summary["rank"] = np.arange(
    1, len(summary)+1
)

summary.to_csv(
    OUT / "all_multilayer_rankings.csv",
    index=False,
    encoding="utf-8-sig"
)

columns = [
    "model_id",
    "configuration",
    "top1",
    "top3",
    "top5",
    "pixel_ap"
]

print("\nBEST OVERALL COMBINATIONS")

print(
    summary[columns].head(15)
    .round(6).to_string(index=False)
)

print("\nBEST MULTILAYER COMBINATIONS")

print(
    summary.loc[
        summary.family.eq("MULTILAYER"),
        columns
    ].head(10).round(6).to_string(index=False)
)

print("\nBEST MULTIMETHOD COMBINATIONS")

print(
    summary.loc[
        summary.family.eq("MULTIMETHOD"),
        columns
    ].head(10).round(6).to_string(index=False)
)


# ==================================================
# Compare each model against its best individual CAM.
# ==================================================

baseline = pd.read_csv(
    IND / "modern_best_per_model.csv"
)

best_mix = summary.groupby(
    "model_id",
    sort=False
).head(1)

comparison = best_mix.merge(

    baseline[[
        "model_id",
        "layer",
        "method",
        "top1",
        "top3",
        "top5",
        "pixel_ap"
    ]],

    on="model_id",

    suffixes=("_mix", "_single"),

    validate="one_to_one"
)

for metric in [
    "top1", "top3", "top5", "pixel_ap"
]:

    comparison[f"delta_{metric}_pp"] = 100 * (

        comparison[f"{metric}_mix"]

        - comparison[f"{metric}_single"]
    )

comparison = comparison.sort_values(
    "delta_top1_pp",
    ascending=False
)

comparison.to_csv(
    OUT / "best_mix_vs_individual.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nBEST MIX VS BEST INDIVIDUAL")

print(

    comparison[[
        "model_id",
        "top1_single",
        "top1_mix",
        "delta_top1_pp",
        "delta_top3_pp",
        "delta_top5_pp",
        "delta_pixel_ap_pp"
    ]].round(5).to_string(index=False)
)


# ==================================================
# Fold-wise configuration selection.
#
# Select only on the other four primary folds.
# This is restricted OOF analysis, not a fully
# independent evaluation of the research process.
# ==================================================

oof_records = []

selection_records = []

for model_id, frame in results.groupby("model_id"):

    for fold in sorted(frame.fold.unique()):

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

        scores = train.groupby(
            "configuration"
        ).agg(

            top1=("top1_hit", "mean"),

            top3=("top3_hit", "mean"),

            pixel_ap=("pixel_ap", "mean")

        ).reset_index()

        scores = scores.sort_values(

            ["top1", "top3", "pixel_ap", "configuration"],

            ascending=[False, False, False, True]
        )

        chosen = scores.iloc[0].configuration

        selected = heldout[
            heldout.configuration.eq(chosen)
        ].copy()

        assert selected.sha256.is_unique

        assert len(selected) == heldout.sha256.nunique()

        selection_records.append({

            "model_id": model_id,

            "fold": int(fold),

            "selected_configuration": chosen,

            "training_images": train.sha256.nunique(),

            "heldout_images": len(selected)
        })

        oof_records.append(selected)

oof = pd.concat(
    oof_records,
    ignore_index=True
)

assert len(oof) == 920

assert not oof.duplicated([
    "model_id", "sha256"
]).any()

oof.to_csv(
    OUT / "restricted_oof_case_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(selection_records).to_csv(
    OUT / "restricted_oof_selected_configurations.csv",
    index=False,
    encoding="utf-8-sig"
)

oof_summary = oof.groupby("model_id").agg(

    images=("sha256", "size"),

    top1=("top1_hit", "mean"),

    top3=("top3_hit", "mean"),

    top5=("top5_hit", "mean"),

    pixel_ap=("pixel_ap", "mean")

).reset_index().sort_values(
    ["top1", "top3", "pixel_ap"],
    ascending=False
)

oof_summary.to_csv(
    OUT / "restricted_oof_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nRESTRICTED OOF MULTILAYER/MULTIMETHOD RESULTS")

print(
    oof_summary.round(6).to_string(index=False)
)


# ==================================================
# Final summary.
# ==================================================

best = summary.iloc[0]

best_oof = oof_summary.iloc[0]

report = {

    "status": "GRADCAM_MULTILAYER_ANALYSIS_COMPLETE",

    "primary_cohort": "MODERN_COMMON",

    "positive_images": 46,

    "models": 20,

    "multilayer_configurations_per_model": 45,

    "multimethod_configurations_per_model": 48,

    "configurations_per_model": 93,

    "total_configurations": len(summary),

    "evaluated_maps": len(results),

    "best_model": str(best.model_id),

    "best_configuration": str(best.configuration),

    "best_top1": float(best.top1),

    "best_top3": float(best.top3),

    "best_top5": float(best.top5),

    "best_pixel_ap": float(best.pixel_ap),

    "models_improved_top1":

        int(comparison.delta_top1_pp.gt(0).sum()),

    "models_unchanged_top1":

        int(comparison.delta_top1_pp.eq(0).sum()),

    "models_worsened_top1":

        int(comparison.delta_top1_pp.lt(0).sum()),

    "restricted_oof_predictions": len(oof),

    "best_oof_model": str(best_oof.model_id),

    "best_oof_top1": float(best_oof.top1),

    "best_oof_top3": float(best_oof.top3),

    "best_oof_top5": float(best_oof.top5),

    "best_oof_pixel_ap": float(best_oof.pixel_ap),

    "new_gpu_inference": False,

    "anatomy_used_for_cam_mix": False,

    "test_images_used": False,

    "independent_evaluation": False,

    "selection_scope": "EXPLORATORY_VALID_ONLY",

    "validation_lock_sha256": lock_hash,

    "case_metrics_sha256": sha256_file(case_path),

    "runtime_seconds": time.perf_counter() - START
}

(OUT / "multilayer_analysis_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

