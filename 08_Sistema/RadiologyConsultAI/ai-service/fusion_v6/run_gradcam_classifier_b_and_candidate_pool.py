import ast
import json
import time
import hashlib

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from gradcam_mix_metrics import (
    evaluate_heatmap,
    xywh_to_xyxy,
    boxes_to_mask,
    extract_peaks,
    point_inside_boxes
)

EXP = Path(__file__).resolve().parent

GRAD = EXP / "results/gradcam_mix_v1"
VAL = GRAD / "validation_final"
INF = GRAD / "inference"
HET = GRAD / "heterogeneous_analysis"

PREVIOUS = HET / "weighted_consensus"

OUT = HET / "classifier_b_candidate_pool"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()
SHAPE = (256, 256)
EPS = 1e-12

print("=" * 90)
print("CLASSIFIER MIX B CAM AND CANDIDATE POOL")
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
# Frozen dependencies.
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

previous = read_json(
    PREVIOUS / "heterogeneous_mix_analysis_report.json"
)

assert lock["status"] == "FROZEN"

assert previous["status"] == (
    "GRADCAM_HETEROGENEOUS_MIX_ANALYSIS_COMPLETE"
)

for report in [inference, preparation, previous]:

    assert report["validation_lock_sha256"] == lock_hash
    assert report["test_images_used"] is False

assert inference["core_sha256"] == sha256_file(
    EXP / "gradcam_mix_core.py"
)

assert inference["metrics_sha256"] == sha256_file(
    EXP / "gradcam_mix_metrics.py"
)

classifier_lock_path = Path(
    lock["dependencies"]["classifier"]["path"]
)

assert sha256_file(classifier_lock_path) == (
    lock["dependencies"]["classifier"]["sha256"]
)

assert read_json(classifier_lock_path)["status"] == "FROZEN"

case_path = (
    HET / "heterogeneous_candidate_case_metrics.csv"
)

selection_path = HET / "fold_selected_candidates.csv"

assert sha256_file(case_path) == (
    preparation["candidate_case_metrics_sha256"]
)

assert sha256_file(selection_path) == (
    preparation["candidate_selection_sha256"]
)

cases = pd.read_csv(
    case_path,
    dtype={"sha256": str}
)

selected = pd.read_csv(selection_path)

assert len(cases) == 133860
assert len(selected) == 375

print("Frozen dependencies: PASS")


# ==================================================
# Primary validation.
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

folds = sorted(valid.cam_fold.unique())

assert len(folds) == 5

for fold in folds:

    train = valid[valid.cam_fold.ne(fold)]
    heldout = valid[valid.cam_fold.eq(fold)]

    assert not (
        set(train.global_patient_group)
        & set(heldout.global_patient_group)
    )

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
]

assert len(jobs) == 920

job_lookup = jobs.set_index([
    "model_id", "sha256"
]).to_dict("index")


# ==================================================
# Reuse previous verified functions.
# ==================================================

def extract_functions(path, names, namespace):

    tree = ast.parse(
        Path(path).read_text(encoding="utf-8-sig")
    )

    nodes = []

    for node in tree.body:

        if isinstance(node, ast.FunctionDef):

            if node.name in names:
                nodes.append(node)

        elif isinstance(node, ast.Assign):

            targets = {
                x.id for x in node.targets
                if isinstance(x, ast.Name)
            }

            if targets & names:
                nodes.append(node)

    module = ast.Module(
        body=nodes,
        type_ignores=[]
    )

    exec(
        compile(module, str(path), "exec"),
        namespace
    )

    assert set(names) <= set(namespace)


namespace = dict(globals())

extract_functions(

    EXP / "run_gradcam_multilayer_mix.py",

    {
        "METHODS",
        "LAYERS",
        "WEIGHTS",
        "METHOD_PAIRS",
        "normalize",
        "weighted_mix",
        "geometric_mix",
        "create_combinations"
    },

    namespace
)

extract_functions(

    EXP / "run_gradcam_heterogeneous_mix.py",

    {
        "load_maps",
        "resolve_single",
        "resolve_pair",
        "resolve_candidate",
        "quality_weights",
        "weighted_average",
        "mix_algorithms"
    },

    namespace
)

resolve_candidate = namespace["resolve_candidate"]
normalize = namespace["normalize"]
mix_algorithms = namespace["mix_algorithms"]

weighted_average = namespace["weighted_average"]

print("Previous implementation reuse: PASS")


# ==================================================
# Exact Classifier MIX B model membership.
# ==================================================

B_MODELS = [

    "V4_ConvNeXtTiny",
    "V4_EfficientNetV2S",
    "V4_ResNet50",
    "V4_SwinTiny",

    "V5_ConvNeXtTiny",
    "V5_EfficientNetV2S",
    "V5_ResNet50",
    "V5_SwinTiny"
]

assert set(B_MODELS) <= set(entry["models"])

# Classifier weights from frozen MIX B.
# Rounded weights are renormalized before use.

B_WEIGHTS = np.asarray([

    0.129386,
    0.117390,
    0.109415,
    0.111868,

    0.136090,
    0.131290,
    0.131055,
    0.133505

], dtype=np.float64)

B_WEIGHTS /= B_WEIGHTS.sum()

OBJECTIVES = [
    "TOP1",
    "TOP3",
    "TOP5",
    "PIXEL_AP",
    "BALANCED"
]


# ==================================================
# Select single-model CAM configuration per B member.
# ==================================================

b_selection = []

for fold in folds:

    train = cases[

        cases.fold.ne(fold)

        & cases.candidate_type.eq("SINGLE_MODEL")

        & cases.candidate_model.isin(B_MODELS)
    ]

    scores = train.groupby([

        "candidate_id",
        "candidate_model",
        "candidate_type",
        "configuration",
        "architecture"

    ]).agg(

        training_top1=("top1_hit", "mean"),

        training_top3=("top3_hit", "mean"),

        training_top5=("top5_hit", "mean"),

        training_pixel_ap=("pixel_ap", "mean")

    ).reset_index()

    scores["training_balanced"] = (

        0.40 * scores.training_top1

        + 0.30 * scores.training_top3

        + 0.20 * scores.training_top5

        + 0.10 * scores.training_pixel_ap
    )

    for objective in OBJECTIVES:

        field = "training_" + objective.lower()

        ranked = scores.sort_values(

            list(dict.fromkeys([

                field,

                "training_top1",

                "training_top3",

                "training_pixel_ap",

                "candidate_id"
            ])),

            ascending=[False] * (

                len(set([

                    field,

                    "training_top1",

                    "training_top3",

                    "training_pixel_ap",

                    "candidate_id"
                ])) - 1

            ) + [True]
        )

        chosen = ranked.drop_duplicates(
            "candidate_model"
        )

        assert len(chosen) == 8

        for row in chosen.to_dict("records"):

            b_selection.append({

                "fold": int(fold),

                "objective": objective,

                **row
            })

b_selection = pd.DataFrame(b_selection)

assert len(b_selection) == 200

b_selection.to_csv(

    OUT / "classifier_b_fold_selected_cams.csv",

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# Candidate pool implementation.
# ==================================================

GROUPS = {

    "CONVNEXT_SWIN": [

        "ConvNeXt-Tiny",
        "Swin-Tiny"
    ],

    "CONVNEXT_SWIN_DENSENET": [

        "ConvNeXt-Tiny",
        "Swin-Tiny",
        "DenseNet161"
    ],

    "CLASSIFIER_B_ARCHITECTURES": [

        "ConvNeXt-Tiny",
        "Swin-Tiny",
        "EfficientNetV2-S",
        "ResNet50"
    ],

    "ALL_ARCHITECTURES": [

        "ConvNeXt-Tiny",
        "Swin-Tiny",
        "DenseNet161",
        "EfficientNetV2-S",
        "ResNet50"
    ]
}


def candidate_pool(maps, rows, per_map_k):

    candidates = []

    for index, (cam, row) in enumerate(
        zip(maps, rows)
    ):

        peaks = extract_peaks(

            cam,

            k=per_map_k,

            minimum_distance=0.05
        )

        for rank, peak in enumerate(peaks, 1):

            candidates.append({

                "x": peak["x"],

                "y": peak["y"],

                "score": peak["score"],

                "rank": rank,

                "architecture_index": index,

                "quality": float(
                    row.training_balanced
                )
            })

    return candidates


def rank_pool(candidates, maps, mode):

    result = []

    for item in candidates:

        candidate = dict(item)

        x = candidate["x"]
        y = candidate["y"]

        px = min(
            SHAPE[1]-1,
            int(x * SHAPE[1])
        )

        py = min(
            SHAPE[0]-1,
            int(y * SHAPE[0])
        )

        activations = np.asarray([

            cam[py, px]

            for cam in maps
        ])

        support = float(
            (activations >= 0.40).mean()
        )

        mean_activation = float(
            activations.mean()
        )

        raw = candidate["score"]
        quality = candidate["quality"]
        rank = candidate["rank"]

        if mode == "RAW":

            score = raw

        elif mode == "QUALITY":

            score = raw * quality

        elif mode == "RANK":

            score = raw / rank

        elif mode == "QUALITY_RANK":

            score = raw * quality / rank

        elif mode == "CONSENSUS":

            score = raw * support

        elif mode == "SOFT_CONSENSUS":

            score = raw * (0.5 + 0.5*support)

        elif mode == "MEAN_ACTIVATION":

            score = mean_activation

        elif mode == "HYBRID":

            score = (

                0.35 * raw

                + 0.35 * mean_activation

                + 0.20 * support

                + 0.10 * quality
            )

        else:

            raise ValueError(mode)

        candidate["support"] = support

        candidate["ranking_score"] = float(score)

        result.append(candidate)

    return sorted(

        result,

        key=lambda x: (

            -x["ranking_score"],

            x["rank"],

            x["architecture_index"],

            x["y"],

            x["x"]
        )
    )


def suppress_candidates(candidates, radius):

    selected = []

    for point in candidates:

        if any(

            np.hypot(

                point["x"] - other["x"],

                point["y"] - other["y"]

            ) < radius

            for other in selected
        ):

            continue

        selected.append(point)

    return selected


def evaluate_pool(points, boxes):

    hits = [

        point_inside_boxes(

            (point["x"], point["y"]),

            boxes
        )

        for point in points
    ]

    return {

        "top1_hit": int(any(hits[:1])),

        "top3_hit": int(any(hits[:3])),

        "top5_hit": int(any(hits[:5])),

        "top10_hit": int(any(hits[:10])),

        "pool_oracle_hit": int(any(hits)),

        "candidate_count": len(points)
    }


RANKERS = [

    "RAW",
    "QUALITY",
    "RANK",
    "QUALITY_RANK",
    "CONSENSUS",
    "SOFT_CONSENSUS",
    "MEAN_ACTIVATION",
    "HYBRID"
]

b_records = []
pool_records = []
pool_points = []

# ==================================================
# Main experiment.
# ==================================================

for index, image in enumerate(
    valid.itertuples(index=False),
    1
):

    digest = image.sha256
    fold = int(image.cam_fold)

    boxes = xywh_to_xyxy(
        json.loads(image.evaluation_boxes_json)
    )

    mask = boxes_to_mask(boxes, SHAPE)

    model_cache = {}
    candidate_cache = {}

    common = {

        "sha256": digest,

        "fold": fold,

        "patient_group":
            image.global_patient_group,

        "source": image.source
    }

    for objective in OBJECTIVES:

        # ==========================================
        # Exact eight-member Classifier B.
        # ==========================================

        chosen = b_selection[

            b_selection.fold.eq(fold)

            & b_selection.objective.eq(objective)

        ].set_index(
            "candidate_model",
            drop=False
        ).loc[B_MODELS]

        rows = list(
            chosen.itertuples(index=False)
        )

        assert [r.candidate_model for r in rows] == B_MODELS

        maps = [

            resolve_candidate(

                row,

                digest,

                model_cache,

                candidate_cache
            )

            for row in rows
        ]

        stack = np.stack(maps)

        algorithms = list(
            mix_algorithms(stack, rows)
        )

        algorithms.append((

            "CLASSIFIER_B_WEIGHTS",

            weighted_average(
                stack,
                B_WEIGHTS
            )
        ))

        assert len(algorithms) == 19

        for algorithm, cam in algorithms:

            metrics = evaluate_heatmap(

                cam,

                boxes,

                gt_mask=mask
            )

            b_records.append({

                **common,

                "objective": objective,

                "algorithm": algorithm,

                **metrics
            })

        # ==========================================
        # Multi-architecture candidate pool.
        # ==========================================

        architecture_selection = selected[

            selected.fold.eq(fold)

            & selected.objective.eq(objective)

            & selected.priority.eq(1)
        ]

        lookup = {

            row.architecture: row

            for row in architecture_selection.itertuples(
                index=False
            )
        }

        for group, architectures in GROUPS.items():

            rows = [
                lookup[a] for a in architectures
            ]

            maps = [

                resolve_candidate(

                    row,

                    digest,

                    model_cache,

                    candidate_cache
                )

                for row in rows
            ]

            for per_map_k in [3, 5]:

                candidates = candidate_pool(

                    maps,

                    rows,

                    per_map_k
                )

                for ranker in RANKERS:

                    ranked = rank_pool(

                        candidates,

                        maps,

                        ranker
                    )

                    for radius in [0.025, 0.05]:

                        points = suppress_candidates(

                            ranked,

                            radius
                        )

                        configuration = (

                            f"{objective}|||{group}"

                            f"|||K{per_map_k}"

                            f"|||{ranker}"

                            f"|||R{radius:.3f}"
                        )

                        metrics = evaluate_pool(
                            points,
                            boxes
                        )

                        pool_records.append({

                            **common,

                            "configuration":
                                configuration,

                            "objective": objective,

                            "group": group,

                            "per_map_k": per_map_k,

                            "ranker": ranker,

                            "radius": radius,

                            **metrics
                        })

                        # Preserve ranked candidates
                        # for future detector integration.

                        pool_points.append({

                            "sha256": digest,

                            "configuration":
                                configuration,

                            "points": points[:10]
                        })

    print(

        f"IMAGE {index:02d}/{len(valid)}"

        f" | B_CAM={len(b_records)}"

        f" | POOL={len(pool_records)}",

        flush=True
    )


# ==================================================
# Save results.
# ==================================================

b = pd.DataFrame(b_records)
pool = pd.DataFrame(pool_records)

assert len(b) == 46 * 5 * 19

assert len(pool) == 46 * 5 * 4 * 2 * 8 * 2

assert not b.duplicated([

    "sha256",

    "objective",

    "algorithm"

]).any()

assert not pool.duplicated([

    "sha256",

    "configuration"

]).any()

b_path = OUT / "classifier_b_cam_case_metrics.csv"

pool_path = OUT / "candidate_pool_case_metrics.csv"

b.to_csv(

    b_path,

    index=False,

    encoding="utf-8-sig"
)

pool.to_csv(

    pool_path,

    index=False,

    encoding="utf-8-sig"
)

with (
    OUT / "candidate_pool_ranked_points.jsonl"
).open("w", encoding="utf-8") as file:

    for record in pool_points:

        file.write(

            json.dumps(record, allow_nan=False)

            + "\n"
        )


# ==================================================
# Rankings.
# ==================================================

b_summary = b.groupby([

    "objective",

    "algorithm"

]).agg(

    images=("sha256", "size"),

    top1=("top1_hit", "mean"),

    top3=("top3_hit", "mean"),

    top5=("top5_hit", "mean"),

    pixel_ap=("pixel_ap", "mean"),

    energy_inside=("energy_inside_gt", "mean"),

    empty_rate=("empty_map", "mean")

).reset_index().sort_values(

    ["top1", "top3", "pixel_ap"],

    ascending=False
)

b_summary.to_csv(

    OUT / "classifier_b_cam_rankings.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nBEST EXACT CLASSIFIER B CAM")

print(

    b_summary.head(10)

    .round(6).to_string(index=False)
)

pool_summary = pool.groupby([

    "configuration",

    "objective",

    "group",

    "per_map_k",

    "ranker",

    "radius"

]).agg(

    images=("sha256", "size"),

    top1=("top1_hit", "mean"),

    top3=("top3_hit", "mean"),

    top5=("top5_hit", "mean"),

    top10=("top10_hit", "mean"),

    oracle=("pool_oracle_hit", "mean"),

    mean_candidates=("candidate_count", "mean")

).reset_index().sort_values(

    ["top1", "top3", "top5", "top10"],

    ascending=False
)

assert len(b_summary) == 95

assert len(pool_summary) == 640

assert b_summary.images.eq(46).all()

assert pool_summary.images.eq(46).all()

pool_summary.to_csv(

    OUT / "candidate_pool_rankings.csv",

    index=False,

    encoding="utf-8-sig"
)

columns = [

    "objective",

    "group",

    "per_map_k",

    "ranker",

    "radius",

    "top1",

    "top3",

    "top5",

    "top10",

    "oracle"
]

print("\nBEST CANDIDATE POOL - TOP1")

print(

    pool_summary[columns].head(10)

    .round(6).to_string(index=False)
)

print("\nBEST CANDIDATE POOL - TOP5")

print(

    pool_summary.sort_values(

        ["top5", "top3", "top1", "top10"],

        ascending=False

    )[columns].head(10)

    .round(6).to_string(index=False)
)

print("\nBEST CANDIDATE POOL PER GROUP")

print(

    pool_summary.groupby(

        "group", sort=False

    ).head(1)[columns]

    .round(6).to_string(index=False)
)


# ==================================================
# Final report.
# ==================================================

best_b = b_summary.iloc[0]

best_pool = pool_summary.iloc[0]

best_pool_top5 = pool_summary.sort_values(

    ["top5", "top3", "top1"],

    ascending=False

).iloc[0]

report = {

    "status":

        "GRADCAM_CLASSIFIER_B_AND_CANDIDATE_POOL_COMPLETE",

    "primary_cohort": "MODERN_COMMON",

    "positive_images": 46,

    "classifier_b_exact_members": B_MODELS,

    "classifier_b_model_count": 8,

    "classifier_b_configurations": len(b_summary),

    "classifier_b_evaluated_maps": len(b),

    "classifier_b_best_objective":
        str(best_b.objective),

    "classifier_b_best_algorithm":
        str(best_b.algorithm),

    "classifier_b_best_top1":
        float(best_b.top1),

    "classifier_b_best_top3":
        float(best_b.top3),

    "classifier_b_best_top5":
        float(best_b.top5),

    "classifier_b_best_pixel_ap":
        float(best_b.pixel_ap),

    "candidate_pool_configurations":
        len(pool_summary),

    "candidate_pool_evaluations":
        len(pool),

    "candidate_pool_best_configuration":
        str(best_pool.configuration),

    "candidate_pool_best_top1":
        float(best_pool.top1),

    "candidate_pool_best_top3":
        float(best_pool.top3),

    "candidate_pool_best_top5":
        float(best_pool.top5),

    "candidate_pool_best_top10":
        float(best_pool.top10),

    "candidate_pool_best_top5_configuration":
        str(best_pool_top5.configuration),

    "maximum_pool_top5":
        float(best_pool_top5.top5),

    "classifier_b_weights_rounded_and_renormalized":
        True,

    "candidate_selection_excludes_heldout_groups":
        True,

    "final_recipe_selection_independently_evaluated":
        False,

    "anatomy_used_for_cam_mix": False,

    "test_images_used": False,

    "new_gpu_inference": False,

    "gradcam_component_frozen": False,

    "validation_lock_sha256": lock_hash,

    "classifier_b_case_metrics_sha256":
        sha256_file(b_path),

    "candidate_pool_case_metrics_sha256":
        sha256_file(pool_path),

    "runtime_seconds":
        time.perf_counter() - START
}

(OUT / "classifier_b_candidate_pool_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

