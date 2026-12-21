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
HET = GRAD / "heterogeneous_analysis"

OUT = HET / "weighted_consensus"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()
SHAPE = (256, 256)
EPS = 1e-12

print("=" * 90)
print("HETEROGENEOUS GRAD-CAM MIX - WEIGHTED AND CONSENSUS")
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
# Frozen inputs.
# ==================================================

lock_path = VAL / "_FROZEN.json"
lock = read_json(lock_path)
lock_hash = sha256_file(lock_path)

inference = read_json(
    INF / "inference_report_positive.json"
)

preparation = read_json(
    HET / "candidate_preparation_report.json"
)

assert lock["status"] == "FROZEN"

assert inference["status"] == (
    "GRADCAM_INFERENCE_COMPLETE"
)

assert preparation["status"] == (
    "GRADCAM_HETEROGENEOUS_CANDIDATES_PREPARED"
)

assert preparation["validation_lock_sha256"] == lock_hash
assert inference["validation_lock_sha256"] == lock_hash

assert preparation["test_images_used"] is False
assert inference["test_images_used"] is False

assert inference["core_sha256"] == sha256_file(
    EXP / "gradcam_mix_core.py"
)

assert inference["metrics_sha256"] == sha256_file(
    EXP / "gradcam_mix_metrics.py"
)

selection_path = HET / "fold_selected_candidates.csv"

assert sha256_file(selection_path) == (
    preparation["candidate_selection_sha256"]
)

selected = pd.read_csv(selection_path)

assert len(selected) == 375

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

valid = valid[valid.label.eq(1)].copy()

assert len(valid) == 46

assert valid.sha256.is_unique

folds = sorted(valid.cam_fold.unique())

assert len(folds) == 5

for fold in folds:

    train = valid[valid.cam_fold.ne(fold)]
    test = valid[valid.cam_fold.eq(fold)]

    assert not (
        set(train.global_patient_group)
        & set(test.global_patient_group)
    )

print("Primary validation: PASS")


# ==================================================
# Reuse exact previous MIX implementation.
# ==================================================

source_path = EXP / "run_gradcam_multilayer_mix.py"

source = source_path.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

constants = {
    "METHODS",
    "LAYERS",
    "WEIGHTS",
    "METHOD_PAIRS"
}

functions = {
    "normalize",
    "weighted_mix",
    "geometric_mix",
    "create_combinations"
}

namespace = {
    "np": np,
    "SHAPE": SHAPE
}

nodes = []

for node in tree.body:

    if isinstance(node, ast.Assign):

        names = {
            target.id
            for target in node.targets
            if isinstance(target, ast.Name)
        }

        if names & constants:

            nodes.append(node)

    elif isinstance(node, ast.FunctionDef):

        if node.name in functions:

            nodes.append(node)

module = ast.Module(
    body=nodes,
    type_ignores=[]
)

exec(
    compile(module, str(source_path), "exec"),
    namespace
)

assert constants <= set(namespace)
assert functions <= set(namespace)

normalize = namespace["normalize"]
weighted_mix = namespace["weighted_mix"]
create_combinations = namespace["create_combinations"]

print("Previous CAM implementation reuse: PASS")


# ==================================================
# Architecture combinations.
# ==================================================

C = "ConvNeXt-Tiny"
D = "DenseNet161"
S = "Swin-Tiny"
E = "EfficientNetV2-S"
R = "ResNet50"

GROUPS = {

    "G01_CONVNEXT_DENSENET": [C, D],

    "G02_CONVNEXT_SWIN": [C, S],

    "G03_DENSENET_SWIN": [D, S],

    "G04_CONVNEXT_EFFICIENTNET": [C, E],

    "G05_CONVNEXT_RESNET": [C, R],

    "G06_CONVNEXT_DENSENET_SWIN": [C, D, S],

    "G07_CONVNEXT_DENSENET_EFFICIENTNET": [C, D, E],

    "G08_CONVNEXT_DENSENET_RESNET": [C, D, R],

    "G09_CONVNEXT_EFFICIENTNET_SWIN": [C, E, S],

    "G10_FOUR_WITH_EFFICIENTNET": [C, D, S, E],

    "G11_FOUR_WITH_RESNET": [C, D, S, R],

    "G12_ALL_ARCHITECTURES": [C, D, S, E, R],

    "G13_CLASSIFIER_B_ARCHITECTURES": [C, E, R, S]
}

OBJECTIVES = [
    "TOP1",
    "TOP3",
    "TOP5",
    "PIXEL_AP",
    "BALANCED"
]


# ==================================================
# Cached inference job registry.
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
    jobs.model_id.isin(entry["models"])
    & jobs.sha256.isin(valid.sha256)
].copy()

assert len(jobs) == 920

job_lookup = jobs.set_index([
    "model_id", "sha256"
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
        INF / "maps" / model_id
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

        result = {
            key: data[key].astype(np.float32)
            for key in data.files
        }

    assert len(result) == 15

    assert all(
        cam.shape == SHAPE
        and np.isfinite(cam).all()
        and cam.min() >= 0
        and cam.max() <= 1.000001

        for cam in result.values()
    )

    return result


# ==================================================
# Candidate reconstruction.
# ==================================================

def resolve_single(maps, configuration):

    if configuration in maps:

        return maps[configuration]

    for name, family, cam in create_combinations(maps):

        if name == configuration:

            return cam

    raise KeyError(configuration)


def resolve_pair(maps_a, maps_b, configuration):

    parts = configuration.split("__")

    base_name = "__".join(parts[:2])

    a = maps_a[base_name]
    b = maps_b[base_name]

    operation = parts[2]

    if operation.startswith("V4_WEIGHT_"):

        alpha = float(
            operation.removeprefix("V4_WEIGHT_")
        )

        return weighted_mix(
            [a, b],
            [alpha, 1-alpha]
        )

    if operation == "MAXIMUM":

        return normalize(
            np.maximum(a, b)
        )

    if operation == "GEOMETRIC":

        return normalize(
            np.sqrt(a*b)
        )

    raise ValueError(configuration)


def resolve_candidate(
    row,
    digest,
    model_cache,
    candidate_cache
):

    candidate_id = row.candidate_id

    if candidate_id in candidate_cache:

        return candidate_cache[candidate_id]

    models = row.candidate_model.split("__")

    assert len(models) in [1, 2]

    for model_id in models:

        if model_id not in model_cache:

            model_cache[model_id] = load_maps(
                model_id,
                digest
            )

    if row.candidate_type == "SINGLE_MODEL":

        assert len(models) == 1

        result = resolve_single(
            model_cache[models[0]],
            row.configuration
        )

    elif row.candidate_type == "MODEL_PAIR":

        assert len(models) == 2

        result = resolve_pair(
            model_cache[models[0]],
            model_cache[models[1]],
            row.configuration
        )

    else:

        raise ValueError(row.candidate_type)

    candidate_cache[candidate_id] = result

    return result


# ==================================================
# Fusion algorithms.
# ==================================================

def quality_weights(rows, field):

    values = np.asarray(
        [getattr(row, field) for row in rows],
        dtype=np.float64
    )

    values = np.maximum(values, EPS)

    return values / values.sum()


def weighted_average(stack, weights):

    weights = np.asarray(
        weights,
        dtype=np.float32
    )

    assert len(weights) == len(stack)

    return normalize(
        np.sum(
            stack * weights[:, None, None],
            axis=0
        )
    )


def mix_algorithms(stack, rows):

    n = len(stack)

    assert n >= 2

    equal = np.ones(n) / n

    mean_map = stack.mean(axis=0)

    maximum_map = stack.max(axis=0)

    yield (
        "EQUAL",
        weighted_average(stack, equal)
    )

    for name, field in [

        ("QUALITY_TOP1", "training_top1"),

        ("QUALITY_TOP3", "training_top3"),

        ("QUALITY_BALANCED", "training_balanced")
    ]:

        yield (
            name,
            weighted_average(
                stack,
                quality_weights(rows, field)
            )
        )

    yield (
        "MAXIMUM",
        normalize(maximum_map)
    )

    yield (
        "GEOMETRIC",
        normalize(
            np.prod(
                stack.astype(np.float64),
                axis=0
            ) ** (1/n)
        )
    )

    yield (
        "RMS",
        normalize(
            np.sqrt(
                np.mean(stack**2, axis=0)
            )
        )
    )

    # Soft consensus across candidate maps.

    for threshold in [0.20, 0.40, 0.60]:

        support = (
            stack >= threshold
        ).mean(axis=0)

        for strength in [0.5, 1.0]:

            cam = mean_map * (

                (1-strength)

                + strength * support
            )

            yield (

                f"CONSENSUS_T{threshold:.2f}"
                f"_S{strength:.2f}",

                normalize(cam)
            )

    # Mean map combined with maximum activation.

    for alpha in [0.25, 0.50, 0.75]:

        yield (

            f"HYBRID_MAX_{alpha:.2f}",

            normalize(

                (1-alpha) * mean_map

                + alpha * maximum_map
            )
        )

    # Training-fold quality anchor.

    quality = np.asarray([
        row.training_balanced
        for row in rows
    ])

    anchor = int(np.argmax(quality))

    for strength in [0.50, 0.75]:

        weights = np.full(
            n,
            (1-strength)/(n-1)
        )

        weights[anchor] = strength

        yield (

            f"ANCHOR_{strength:.2f}",

            weighted_average(
                stack,
                weights
            )
        )


# ==================================================
# Evaluate heldout images only.
# ==================================================

records = []

selection_records = []

EXPECTED_ALGORITHMS = 18

reconstruction_checks = 0

maximum_reconstruction_difference = 0.0

candidate_cases_path = (
    HET / "heterogeneous_candidate_case_metrics.csv"
)

assert sha256_file(candidate_cases_path) == (
    preparation["candidate_case_metrics_sha256"]
)

candidate_cases = pd.read_csv(

    candidate_cases_path,

    dtype={"sha256": str}
)

reference_lookup = candidate_cases.set_index([

    "candidate_id",

    "sha256"

]).to_dict("index")


for index, image in enumerate(
    valid.itertuples(index=False),
    1
):

    digest = image.sha256
    fold = int(image.cam_fold)

    boxes = xywh_to_xyxy(
        json.loads(image.evaluation_boxes_json)
    )

    mask = boxes_to_mask(
        boxes,
        SHAPE
    )

    model_cache = {}
    candidate_cache = {}

    image_count = 0

    for objective in OBJECTIVES:

        eligible = selected[

            selected.fold.eq(fold)

            & selected.objective.eq(objective)

            & selected.priority.eq(1)

        ].copy()

        assert len(eligible) == 5

        lookup = {
            row.architecture: row
            for row in eligible.itertuples(index=False)
        }

        maps = {}

        for architecture, row in lookup.items():

            cam = resolve_candidate(

                row,

                digest,

                model_cache,

                candidate_cache
            )

            maps[architecture] = cam

            # Verify reconstructed map against previous
            # individual / multilayer / pair metrics.

            current = evaluate_heatmap(
                cam,
                boxes,
                gt_mask=mask
            )

            reference = reference_lookup[

                (row.candidate_id, digest)
            ]

            for metric in [

                "top1_hit",

                "top3_hit",

                "top5_hit"
            ]:

                assert int(current[metric]) == int(
                    reference[metric]
                ), (digest, row.candidate_id, metric)

            difference = abs(

                current["pixel_ap"]

                - reference["pixel_ap"]
            )

            assert difference <= 1e-8

            maximum_reconstruction_difference = max(

                maximum_reconstruction_difference,

                difference
            )

            reconstruction_checks += 1

        for group, architectures in GROUPS.items():

            rows = [
                lookup[architecture]
                for architecture in architectures
            ]

            stack = np.stack([

                maps[architecture]

                for architecture in architectures

            ]).astype(np.float32)

            model_ids = []

            for row in rows:

                model_ids.extend(
                    row.candidate_model.split("__")
                )

            # No base model duplicated across architectures.

            assert len(model_ids) == len(set(model_ids))

            selection_records.append({

                "sha256": digest,

                "fold": fold,

                "objective": objective,

                "group": group,

                "architectures": len(architectures),

                "base_models": len(model_ids),

                "model_ids": ";".join(model_ids),

                "candidate_ids": json.dumps([

                    row.candidate_id

                    for row in rows
                ])
            })

            count = 0

            for algorithm, cam in mix_algorithms(
                stack,
                rows
            ):

                metrics = evaluate_heatmap(

                    cam,

                    boxes,

                    gt_mask=mask
                )

                records.append({

                    "sha256": digest,

                    "source": image.source,

                    "fold": fold,

                    "patient_group":
                        image.global_patient_group,

                    "objective": objective,

                    "group": group,

                    "algorithm": algorithm,

                    "configuration":

                        objective + "|||"
                        + group + "|||"
                        + algorithm,

                    "architectures":
                        len(architectures),

                    "base_models":
                        len(model_ids),

                    **metrics
                })

                count += 1

                image_count += 1

            assert count == EXPECTED_ALGORITHMS

    assert image_count == (

        len(OBJECTIVES)

        * len(GROUPS)

        * EXPECTED_ALGORITHMS
    )

    print(

        f"IMAGE {index:02d}/{len(valid)}"

        f" | configurations={image_count}"

        f" | loaded_models={len(model_cache)}",

        flush=True
    )


# ==================================================
# Save and rank all recipes.
# ==================================================

results = pd.DataFrame(records)

expected = (

    46 * 5 * 13 * EXPECTED_ALGORITHMS
)

assert len(results) == expected

assert not results.duplicated([

    "sha256",

    "configuration"

]).any()

case_path = OUT / "heterogeneous_case_metrics.csv"

results.to_csv(

    case_path,

    index=False,

    encoding="utf-8-sig"
)

selection_frame = pd.DataFrame(selection_records)

selection_frame.to_csv(

    OUT / "image_candidate_members.csv",

    index=False,

    encoding="utf-8-sig"
)

summary = results.groupby([

    "configuration",

    "objective",

    "group",

    "algorithm",

    "architectures"

]).agg(

    images=("sha256", "size"),

    top1=("top1_hit", "mean"),

    top3=("top3_hit", "mean"),

    top5=("top5_hit", "mean"),

    pixel_ap=("pixel_ap", "mean"),

    energy_inside=("energy_inside_gt", "mean"),

    energy_enrichment=("energy_enrichment", "mean"),

    empty_rate=("empty_map", "mean"),

    mean_base_models=("base_models", "mean"),

    max_base_models=("base_models", "max")

).reset_index()

assert len(summary) == 5 * 13 * EXPECTED_ALGORITHMS

assert summary.images.eq(46).all()

summary["balanced"] = (

    0.40 * summary.top1

    + 0.30 * summary.top3

    + 0.20 * summary.top5

    + 0.10 * summary.pixel_ap
)

ranking = summary.sort_values(

    ["top1", "top3", "pixel_ap", "configuration"],

    ascending=[False, False, False, True]
)

ranking.to_csv(

    OUT / "all_heterogeneous_rankings.csv",

    index=False,

    encoding="utf-8-sig"
)

cols = [

    "objective",

    "group",

    "algorithm",

    "top1",

    "top3",

    "top5",

    "pixel_ap",

    "mean_base_models"
]

print("\nBEST OVERALL HETEROGENEOUS MIX")

print(

    ranking[cols].head(15)

    .round(6).to_string(index=False)
)

print("\nBEST BALANCED HETEROGENEOUS MIX")

balanced = summary.sort_values(

    ["balanced", "top1", "pixel_ap"],

    ascending=False
)

print(

    balanced[cols + ["balanced"]]

    .head(10).round(6).to_string(index=False)
)

print("\nBEST MIX BY ARCHITECTURE COUNT")

by_count = ranking.groupby(

    "architectures",

    sort=False

).head(1)

print(

    by_count[cols + ["architectures"]]

    .round(6).to_string(index=False)
)

by_count.to_csv(

    OUT / "best_mix_by_architecture_count.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nBEST CLASSIFIER B ARCHITECTURE MIX")

classifier_architecture_mix = ranking[

    ranking.group.eq(
        "G13_CLASSIFIER_B_ARCHITECTURES"
    )
]

print(

    classifier_architecture_mix[cols]

    .head(5).round(6).to_string(index=False)
)


# ==================================================
# Pareto frontier.
#
# Avoid choosing solely by Top-1.
# ==================================================

values = summary[[

    "top1",

    "top3",

    "top5",

    "pixel_ap"

]].to_numpy()

pareto = []

for i, point in enumerate(values):

    dominated = (

        np.all(values >= point - 1e-12, axis=1)

        & np.any(values > point + 1e-12, axis=1)
    )

    if not dominated.any():

        pareto.append(i)

frontier = summary.iloc[pareto].sort_values(

    ["top1", "top3", "pixel_ap"],

    ascending=False
)

frontier.to_csv(

    OUT / "heterogeneous_pareto_frontier.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nPARETO FRONTIER - TOP 10")

print(

    frontier[cols].head(10)

    .round(6).to_string(index=False)
)


# ==================================================
# Final summary.
# ==================================================

best = ranking.iloc[0]

best_balanced = balanced.iloc[0]

report = {

    "status":

        "GRADCAM_HETEROGENEOUS_MIX_ANALYSIS_COMPLETE",

    "primary_cohort": "MODERN_COMMON",

    "positive_images": 46,

    "architecture_groups": len(GROUPS),

    "candidate_selection_objectives":
        len(OBJECTIVES),

    "algorithms_per_group":
        EXPECTED_ALGORITHMS,

    "total_configurations":
        len(summary),

    "evaluated_maps":
        len(results),

    "reconstruction_checks":
        reconstruction_checks,

    "maximum_reconstruction_ap_difference":
        maximum_reconstruction_difference,

    "best_configuration":
        str(best.configuration),

    "best_top1":
        float(best.top1),

    "best_top3":
        float(best.top3),

    "best_top5":
        float(best.top5),

    "best_pixel_ap":
        float(best.pixel_ap),

    "best_mean_base_models":
        float(best.mean_base_models),

    "best_balanced_configuration":
        str(best_balanced.configuration),

    "best_balanced_top1":
        float(best_balanced.top1),

    "best_balanced_top3":
        float(best_balanced.top3),

    "best_balanced_top5":
        float(best_balanced.top5),

    "best_balanced_pixel_ap":
        float(best_balanced.pixel_ap),

    "pareto_configurations":
        len(frontier),

    "duplicate_base_models_within_mix":
        False,

    "heldout_groups_excluded_from_candidate_selection":
        True,

    "final_recipe_selection_independently_evaluated":
        False,

    "classifier_b_exact_members_only":
        False,

    "anatomy_used_for_cam_mix":
        False,

    "new_gpu_inference":
        False,

    "test_images_used":
        False,

    "gradcam_component_frozen":
        False,

    "validation_lock_sha256":
        lock_hash,

    "candidate_selection_sha256":
        sha256_file(selection_path),

    "case_metrics_sha256":
        sha256_file(case_path),

    "runtime_seconds":
        time.perf_counter() - START
}

(OUT / "heterogeneous_mix_analysis_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

