import ast
import json
import hashlib
import time

from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict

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
ANA = GRAD / "anatomy_integration"

OUT = GRAD / "nested_cv" / "heterogeneous"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

SHAPE = (256, 256)
EPS = 1e-12

print("=" * 90)
print("GRAD-CAM HETEROGENEOUS NESTED CV")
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

assert lock["status"] == "FROZEN"

for name, dependency in lock["dependencies"].items():

    assert sha256_file(
        Path(dependency["path"])
    ) == dependency["sha256"]

inference = read_json(
    INF / "inference_report_positive.json"
)

preparation = read_json(
    HET / "candidate_preparation_report.json"
)

anatomy_report = read_json(
    ANA / "anatomy_preparation_report.json"
)

fixed_report = read_json(

    GRAD / "nested_cv"
    / "fixed_recipes"
    / "fixed_recipe_nested_cv_report.json"
)

b_report = read_json(

    HET / "classifier_b_candidate_pool"
    / "classifier_b_candidate_pool_report.json"
)

assert fixed_report["status"] == (
    "GRADCAM_FIXED_RECIPE_NESTED_CV_COMPLETE"
)

for report in [

    inference,
    preparation,
    anatomy_report,
    fixed_report,
    b_report

]:

    assert report["validation_lock_sha256"] == lock_hash
    assert report["test_images_used"] is False

assert inference["core_sha256"] == sha256_file(
    EXP / "gradcam_mix_core.py"
)

assert inference["metrics_sha256"] == sha256_file(
    EXP / "gradcam_mix_metrics.py"
)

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

valid = valid[
    valid.label.eq(1)
].copy()

assert len(valid) == 46
assert valid.sha256.is_unique

valid = valid.sort_values(
    "sha256"
).reset_index(drop=True)

folds = sorted(
    valid.cam_fold.unique()
)

assert len(folds) == 5

DIGESTS = valid.sha256.tolist()

truth = {}

for row in valid.itertuples(index=False):

    boxes = xywh_to_xyxy(
        json.loads(row.evaluation_boxes_json)
    )

    truth[row.sha256] = {

        "boxes": boxes,

        "mask": boxes_to_mask(
            boxes, SHAPE
        ),

        "fold": int(row.cam_fold),

        "source": row.source,

        "patient_group":
            str(row.global_patient_group)
    }


def digests_for(included_folds):

    return valid[

        valid.cam_fold.isin(
            included_folds
        )

    ].sha256.tolist()


def verify_split(train, heldout):

    assert train and heldout

    assert not (
        set(train) & set(heldout)
    )

    train_groups = {

        truth[d]["patient_group"]

        for d in train
    }

    test_groups = {

        truth[d]["patient_group"]

        for d in heldout
    }

    assert not (
        train_groups & test_groups
    )


print("Validation positives:", len(valid))
print("Patient / identity groups:",
      valid.global_patient_group.nunique())


# ==================================================
# Fixed CAM candidate metrics.
#
# No previously adaptive OOF predictions.
# ==================================================

candidate_path = (
    HET / "heterogeneous_candidate_case_metrics.csv"
)

assert sha256_file(candidate_path) == (
    preparation["candidate_case_metrics_sha256"]
)

cases = pd.read_csv(

    candidate_path,

    dtype={"sha256": str}
)

assert len(cases) == 133860

assert cases.candidate_id.nunique() == 2910

assert not cases.duplicated([

    "candidate_id",
    "sha256"

]).any()

assert cases.groupby(
    "candidate_id"
).size().eq(46).all()


# ==================================================
# Cached inference job registry.
# ==================================================

jobs_path = Path(
    lock["positive_jobs"]["path"]
)

assert sha256_file(jobs_path) == (
    lock["positive_jobs"]["sha256"]
)

jobs = pd.read_csv(

    jobs_path,

    dtype={"sha256": str}
)

jobs = jobs[

    jobs.model_id.isin(entry["models"])

    & jobs.sha256.isin(DIGESTS)
]

assert len(jobs) == 920

job_lookup = jobs.set_index([

    "model_id",
    "sha256"

]).to_dict("index")


# ==================================================
# Reuse existing verified implementation.
# ==================================================

def extract_functions(path, names, namespace):

    tree = ast.parse(

        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )

    nodes = []

    for node in tree.body:

        if isinstance(node, ast.FunctionDef):

            if node.name in names:
                nodes.append(node)

        elif isinstance(node, ast.Assign):

            targets = {

                target.id

                for target in node.targets

                if isinstance(target, ast.Name)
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

extract_functions(

    EXP / "run_gradcam_classifier_b_and_candidate_pool.py",

    {

        "candidate_pool",
        "rank_pool",
        "suppress_candidates",
        "evaluate_pool"
    },

    namespace
)

extract_functions(

    EXP / "run_gradcam_anatomy_mix.py",

    {
        "apply_anatomy"
    },

    namespace
)

resolve_candidate = namespace["resolve_candidate"]

mix_algorithms = namespace["mix_algorithms"]

apply_anatomy = namespace["apply_anatomy"]

candidate_pool = namespace["candidate_pool"]
rank_pool = namespace["rank_pool"]

suppress_candidates = namespace[
    "suppress_candidates"
]

evaluate_pool = namespace["evaluate_pool"]

weighted_average = namespace["weighted_average"]

print("Previous implementation reuse: PASS")


# ==================================================
# Anatomy cache.
# ==================================================

feature_manifest_path = (
    ANA / "anatomy_feature_manifest.csv"
)

assert sha256_file(feature_manifest_path) == (
    anatomy_report["feature_manifest_sha256"]
)

feature_manifest = pd.read_csv(

    feature_manifest_path,

    dtype={"sha256": str}

).set_index("sha256")

anatomy_cache = {}

for digest in DIGESTS:

    path = (

        ANA / "anatomy_features"

        / f"{digest}.npz"
    )

    assert sha256_file(path) == (

        feature_manifest.loc[
            digest, "feature_file_sha256"
        ]
    )

    with np.load(path, allow_pickle=False) as data:

        anatomy_cache[digest] = {

            key: data[key]

            for key in data.files
        }

print("Anatomy cache: PASS")


# ==================================================
# Candidate selection.
#
# Every selection uses explicitly supplied training
# digests only.
# ==================================================

OBJECTIVES = [
    "TOP1",
    "BALANCED",
    "TOP5"
]

C = "ConvNeXt-Tiny"
D = "DenseNet161"
S = "Swin-Tiny"
E = "EfficientNetV2-S"
R = "ResNet50"

GROUPS = {

    "CONVNEXT_SWIN": [C, S],

    "CONVNEXT_SWIN_DENSENET": [C, S, D],

    "CLASSIFIER_B_ARCHITECTURES": [
        C, E, R, S
    ],

    "ALL_ARCHITECTURES": [
        C, S, D, E, R
    ]
}

B_MODELS = b_report[
    "classifier_b_exact_members"
]

assert len(B_MODELS) == 8

selection_cache = {}


def select_candidates(training_digests, objective):

    key = (

        tuple(sorted(training_digests)),

        objective
    )

    if key in selection_cache:

        return selection_cache[key]

    train = cases[

        cases.sha256.isin(
            training_digests
        )
    ]

    assert len(train) == (

        2910 * len(training_digests)
    )

    scores = train.groupby([

        "candidate_id",

        "candidate_model",

        "candidate_type",

        "architecture",

        "configuration"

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

    field = "training_" + objective.lower()

    columns = list(dict.fromkeys([

        field,

        "training_top1",

        "training_top3",

        "training_pixel_ap",

        "candidate_id"
    ]))

    ranked = scores.sort_values(

        columns,

        ascending=[False] * (

            len(columns)-1

        ) + [True]
    )

    chosen_architectures = ranked.drop_duplicates(

        "architecture"
    )

    assert len(chosen_architectures) == 5

    architecture_lookup = {

        row.architecture: row

        for row in
        chosen_architectures.itertuples(index=False)
    }

    b_ranked = ranked[

        ranked.candidate_type.eq(
            "SINGLE_MODEL"
        )

        & ranked.candidate_model.isin(B_MODELS)
    ].drop_duplicates("candidate_model")

    assert len(b_ranked) == 8

    b_lookup = {

        row.candidate_model: row

        for row in b_ranked.itertuples(
            index=False
        )
    }

    result = (

        architecture_lookup,

        [b_lookup[m] for m in B_MODELS]
    )

    selection_cache[key] = result

    return result


# ==================================================
# Limited recipe search space.
# ==================================================

MAP_ALGORITHMS = [

    "EQUAL",

    "QUALITY_TOP1",

    "QUALITY_BALANCED",

    "CONSENSUS_T0.40_S0.50",

    "CONSENSUS_T0.40_S1.00",

    "HYBRID_MAX_0.25"
]

ANATOMY_METHODS = [

    "RAW_CAM",

    "ADD_INSIDE_W0.50",

    "SOFT_GAUSSIAN_A0.10",

    "MULT_INSIDE_W0.90",

    "OUTSIDE_DECAY_S0.025",

    "OUTSIDE_DECAY_S0.050"
]

B_ALGORITHMS = [

    "ANCHOR_0.50",

    "QUALITY_TOP1",

    "EQUAL"
]

POOL_RANKERS = [

    "CONSENSUS",

    "QUALITY_RANK",

    "MEAN_ACTIVATION"
]

POOL_ANATOMY_METHODS = [

    "RAW_POOL",

    "OUTSIDE_DECAY_0.025",

    "OUTSIDE_DECAY_0.050",

    "SOFT_GAUSSIAN_0.10",

    "ADD_INSIDE_0.50"
]


# ==================================================
# Candidate pool anatomical reranking.
# ==================================================

def rerank_pool(points, anatomy, method):

    if method == "RAW_POOL":

        return list(points)

    if not anatomy["union_mask"].any():

        return list(points)

    if not points:

        return []

    raw = np.asarray([

        p["ranking_score"]

        for p in points

    ], dtype=np.float64)

    raw = raw / max(float(raw.max()), EPS)

    result = []

    for rank, (point, score) in enumerate(

        zip(points, raw)
    ):

        x = min(
            255,
            int(point["x"] * 256)
        )

        y = min(
            255,
            int(point["y"] * 256)
        )

        if method.startswith("OUTSIDE_DECAY_"):

            sigma = float(
                method.rsplit("_", 1)[1]
            )

            value = score * np.exp(

                -float(
                    anatomy["distance_outside"][y, x]
                ) / sigma
            )

        elif method == "SOFT_GAUSSIAN_0.10":

            value = score * (

                0.1

                + 0.9 * float(

                    anatomy["soft_anatomy"][y, x]
                )
            )

        elif method == "ADD_INSIDE_0.50":

            value = (

                0.5 * score

                + 0.5 * float(

                    anatomy[
                        "distance_inside_normalized"
                    ][y, x]
                )
            )

        else:

            raise ValueError(method)

        result.append((

            float(value),

            rank,

            point
        ))

    result.sort(

        key=lambda item: (
            -item[0],
            item[1]
        )
    )

    return [
        item[2] for item in result
    ]


# ==================================================
# Evaluate recipes for a specific training split.
#
# Map cache limited to one image at a time.
# ==================================================

def evaluate_split(
    training_digests,
    evaluation_digests,
    selected_recipe_ids=None
):

    verify_split(
        training_digests,
        evaluation_digests
    )

    records = []

    selections = {

        objective:

            select_candidates(
                training_digests,
                objective
            )

        for objective in OBJECTIVES
    }

    for digest in evaluation_digests:

        gt = truth[digest]

        anatomy = anatomy_cache[digest]

        model_cache = {}
        candidate_cache = {}

        def emit_map(
            recipe,
            family,
            cam
        ):

            if (

                selected_recipe_ids is not None

                and recipe not in selected_recipe_ids
            ):

                return

            values = evaluate_heatmap(

                cam,

                gt["boxes"],

                gt_mask=gt["mask"],

                anatomy_mask=anatomy["union_mask"]
            )

            records.append({

                "sha256": digest,

                "source": gt["source"],

                "patient_group": gt["patient_group"],

                "recipe": recipe,

                "family": family,

                "top1_hit": values["top1_hit"],

                "top3_hit": values["top3_hit"],

                "top5_hit": values["top5_hit"],

                "pixel_ap": values["pixel_ap"]
            })

        def emit_pool(
            recipe,
            family,
            points
        ):

            if (

                selected_recipe_ids is not None

                and recipe not in selected_recipe_ids
            ):

                return

            values = evaluate_pool(

                points,
                gt["boxes"]
            )

            records.append({

                "sha256": digest,

                "source": gt["source"],

                "patient_group": gt["patient_group"],

                "recipe": recipe,

                "family": family,

                "top1_hit": values["top1_hit"],

                "top3_hit": values["top3_hit"],

                "top5_hit": values["top5_hit"],

                "pixel_ap": np.nan
            })

        for objective in OBJECTIVES:

            lookup, b_rows = selections[objective]

            maps = {

                architecture:

                    resolve_candidate(

                        row,

                        digest,

                        model_cache,

                        candidate_cache
                    )

                for architecture, row in lookup.items()
            }

            # --------------------------------------
            # Heterogeneous architecture combinations.
            # --------------------------------------

            for group, architectures in GROUPS.items():

                rows = [
                    lookup[a]
                    for a in architectures
                ]

                stack = np.stack([

                    maps[a]

                    for a in architectures
                ])

                combinations = dict(

                    mix_algorithms(stack, rows)
                )

                for algorithm in MAP_ALGORITHMS:

                    base = combinations[algorithm]

                    variants = dict(

                        apply_anatomy(
                            base, anatomy
                        )
                    )

                    for method in ANATOMY_METHODS:

                        family = (

                            "HET_MAP"

                            if method == "RAW_CAM"

                            else "HET_MAP_ANATOMY"
                        )

                        recipe = "|||".join([

                            objective,

                            group,

                            algorithm,

                            method
                        ])

                        emit_map(

                            recipe,

                            family,

                            variants[method]
                        )

                # ----------------------------------
                # Candidate pool.
                # ----------------------------------

                for k in [3, 5]:

                    candidates = candidate_pool(

                        list(stack),

                        rows,

                        k
                    )

                    for ranker in POOL_RANKERS:

                        ranked = rank_pool(

                            candidates,

                            list(stack),

                            ranker
                        )

                        points = suppress_candidates(

                            ranked,

                            0.05
                        )[:10]

                        for method in POOL_ANATOMY_METHODS:

                            family = (

                                "POOL"

                                if method == "RAW_POOL"

                                else "POOL_ANATOMY"
                            )

                            recipe = "|||".join([

                                objective,

                                group,

                                f"K{k}",

                                ranker,

                                method
                            ])

                            reranked = rerank_pool(

                                points,

                                anatomy,

                                method
                            )

                            emit_pool(

                                recipe,

                                family,

                                reranked
                            )

            # --------------------------------------
            # Exact Classifier MIX B members.
            # --------------------------------------

            stack = np.stack([

                resolve_candidate(

                    row,

                    digest,

                    model_cache,

                    candidate_cache
                )

                for row in b_rows
            ])

            combinations = dict(

                mix_algorithms(
                    stack, b_rows
                )
            )

            for algorithm in B_ALGORITHMS:

                base = combinations[algorithm]

                variants = dict(

                    apply_anatomy(
                        base, anatomy
                    )
                )

                for method in ANATOMY_METHODS:

                    family = (

                        "CLASSIFIER_B"

                        if method == "RAW_CAM"

                        else "CLASSIFIER_B_ANATOMY"
                    )

                    recipe = "|||".join([

                        objective,

                        "EXACT_CLASSIFIER_B",

                        algorithm,

                        method
                    ])

                    emit_map(

                        recipe,

                        family,

                        variants[method]
                    )

    result = pd.DataFrame(records)

    assert not result.duplicated([

        "sha256",

        "recipe"

    ]).any()

    assert result.groupby(
        "recipe"
    ).size().eq(
        len(evaluation_digests)
    ).all()

    return result


# ==================================================
# Recipe ranking.
#
# Common pointing objective for both maps and pools.
# Pixel AP preserved for map methods only.
# ==================================================

def rank_recipes(frame, objective):

    scores = frame.groupby([

        "recipe",
        "family"

    ]).agg(

        images=("sha256", "size"),

        top1=("top1_hit", "mean"),

        top3=("top3_hit", "mean"),

        top5=("top5_hit", "mean"),

        pixel_ap=("pixel_ap", "mean")

    ).reset_index()

    if objective == "TOP1":

        scores["score"] = scores.top1

    elif objective == "TOP5":

        scores["score"] = scores.top5

    elif objective == "BALANCED":

        scores["score"] = (

            0.50 * scores.top1

            + 0.30 * scores.top3

            + 0.20 * scores.top5
        )

    else:

        raise ValueError(objective)

    return scores.sort_values(

        [
            "score",
            "top1",
            "top3",
            "top5",
            "recipe"
        ],

        ascending=[
            False,
            False,
            False,
            False,
            True
        ]
    )


# ==================================================
# Outer / inner nested cross-validation.
# ==================================================

outer_records = []
inner_records = []
choice_records = []

# Different outer folds may reuse the same
# training/evaluation split only if it is identical.

split_cache = {}

for outer_fold in folds:

    outer_train_folds = [

        fold

        for fold in folds

        if fold != outer_fold
    ]

    outer_train = digests_for(
        outer_train_folds
    )

    outer_test = digests_for(
        [outer_fold]
    )

    verify_split(
        outer_train,
        outer_test
    )

    print(

        f"\nOUTER FOLD {outer_fold}"

        f" | train={len(outer_train)}"

        f" | heldout={len(outer_test)}",

        flush=True
    )

    inner_parts = []

    for inner_fold in outer_train_folds:

        inner_train_folds = [

            fold

            for fold in outer_train_folds

            if fold != inner_fold
        ]

        inner_train = digests_for(
            inner_train_folds
        )

        inner_test = digests_for(
            [inner_fold]
        )

        verify_split(
            inner_train,
            inner_test
        )

        verify_split(
            inner_train,
            outer_test
        )

        verify_split(
            inner_test,
            outer_test
        )

        cache_key = (

            tuple(inner_train_folds),

            inner_fold
        )

        if cache_key not in split_cache:

            split_cache[cache_key] = evaluate_split(

                inner_train,

                inner_test
            )

        inner = split_cache[
            cache_key
        ].copy()

        inner["outer_fold"] = outer_fold
        inner["inner_fold"] = inner_fold

        inner_parts.append(inner)

        print(

            f"  INNER {inner_fold}"

            f" | train={len(inner_train)}"

            f" | heldout={len(inner_test)}"

            f" | records={len(inner)}",

            flush=True
        )

    inner = pd.concat(

        inner_parts,

        ignore_index=True
    )

    assert inner.groupby(
        "recipe"
    ).size().eq(
        len(outer_train)
    ).all()

    inner_records.append(inner)

    selected_recipes = {}

    for objective in OBJECTIVES:

        ranked = rank_recipes(

            inner,

            objective
        )

        selected_recipes[

            (objective, "ALL_FAMILIES")

        ] = ranked.iloc[0].recipe

        for family, frame in ranked.groupby(

            "family",

            sort=False
        ):

            selected_recipes[

                (objective, family)

            ] = frame.iloc[0].recipe

    # Refit CAM candidate selection using every
    # outer-training image, excluding outer test.

    selected_ids = set(

        selected_recipes.values()
    )

    outer = evaluate_split(

        outer_train,

        outer_test,

        selected_recipe_ids=selected_ids
    )

    assert set(outer.recipe) == selected_ids

    for (objective, family), recipe in (

        selected_recipes.items()
    ):

        chosen = outer[

            outer.recipe.eq(recipe)

        ].copy()

        assert len(chosen) == len(outer_test)

        chosen["outer_fold"] = outer_fold

        chosen["selection_objective"] = objective

        chosen["selection_family"] = family

        outer_records.append(chosen)

        choice_records.append({

            "outer_fold": int(outer_fold),

            "selection_objective": objective,

            "selection_family": family,

            "recipe": recipe,

            "training_images": len(outer_train),

            "heldout_images": len(outer_test)
        })

    print(

        f"  OUTER {outer_fold}: COMPLETE"

        f" | selected_recipes={len(selected_ids)}",

        flush=True
    )


# ==================================================
# Save and summarize.
# ==================================================

outer = pd.concat(

    outer_records,

    ignore_index=True
)

inner = pd.concat(

    inner_records,

    ignore_index=True
)

choices = pd.DataFrame(
    choice_records
)

assert not outer.duplicated([

    "selection_objective",

    "selection_family",

    "sha256"

]).any()

assert outer.groupby([

    "selection_objective",

    "selection_family"

]).size().eq(46).all()

outer_path = OUT / "outer_oof_case_metrics.csv"

outer.to_csv(

    outer_path,

    index=False,

    encoding="utf-8-sig"
)

inner.to_csv(

    OUT / "inner_oof_case_metrics.csv",

    index=False,

    encoding="utf-8-sig"
)

choices.to_csv(

    OUT / "nested_fold_selections.csv",

    index=False,

    encoding="utf-8-sig"
)

summary = outer.groupby([

    "selection_family",

    "selection_objective"

]).agg(

    images=("sha256", "size"),

    top1=("top1_hit", "mean"),

    top3=("top3_hit", "mean"),

    top5=("top5_hit", "mean"),

    pixel_ap=("pixel_ap", "mean"),

    pixel_ap_images=("pixel_ap", "count")

).reset_index()

# If selected recipes mix map and pool types,
# Pixel AP is not a common metric.

summary.loc[

    summary.pixel_ap_images.ne(
        summary.images
    ),

    "pixel_ap"

] = np.nan

summary.to_csv(

    OUT / "heterogeneous_nested_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nNESTED SELECTION - ALL FAMILIES")

print(

    summary[

        summary.selection_family.eq(
            "ALL_FAMILIES"
        )

    ].round(6).to_string(index=False)
)

print("\nFAMILY-SPECIFIC NESTED OOF - TOP1")

print(

    summary[

        summary.selection_objective.eq(
            "TOP1"
        )

    ].sort_values(

        ["top1", "top3", "top5"],

        ascending=False

    ).round(6).to_string(index=False)
)

print("\nFAMILY-SPECIFIC NESTED OOF - BALANCED")

print(

    summary[

        summary.selection_objective.eq(
            "BALANCED"
        )

    ].sort_values(

        ["top1", "top3", "top5"],

        ascending=False

    ).round(6).to_string(index=False)
)

print("\nFAMILY SELECTION STABILITY")

stability = choices.groupby([

    "selection_objective",

    "selection_family",

    "recipe"

]).size().reset_index(

    name="selected_folds"
)

stability.to_csv(

    OUT / "recipe_selection_stability.csv",

    index=False,

    encoding="utf-8-sig"
)

print(

    stability[

        stability.selection_family.eq(
            "ALL_FAMILIES"
        )

    ].to_string(index=False)
)


# ==================================================
# Final report.
# ==================================================

report = {

    "status":

        "GRADCAM_HETEROGENEOUS_NESTED_CV_COMPLETE",

    "primary_cohort": "MODERN_COMMON",

    "positive_images": 46,

    "outer_folds": 5,

    "inner_folds_per_outer_fold": 4,

    "unique_inner_splits": len(split_cache),

    "fixed_candidate_configurations": 2910,

    "selection_objectives": OBJECTIVES,

    "outer_oof_records": len(outer),

    "inner_oof_records": len(inner),

    "outer_fold_selections": len(choices),

    "recipes_per_inner_split":

        int(inner.recipe.nunique()),

    "candidate_selection_refitted_in_every_split":
        True,

    "outer_heldout_groups_excluded_from_inner_selection":
        True,

    "previous_adaptive_oof_predictions_used":
        False,

    "historical_model_selection_exposure":
        True,

    "recipe_search_space_informed_by_previous_valid":
        True,

    "complete_original_research_history_nested":
        False,

    "independent_evaluation": False,

    "test_images_used": False,

    "new_gpu_inference": False,

    "model_weights_modified": False,

    "gradcam_component_frozen": False,

    "validation_lock_sha256": lock_hash,

    "outer_oof_sha256":
        sha256_file(outer_path),

    "runtime_seconds":
        time.perf_counter() - START
}

(OUT / "heterogeneous_nested_cv_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

