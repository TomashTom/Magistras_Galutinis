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
    boxes_to_mask
)

EXP = Path(__file__).resolve().parent

GRAD = EXP / "results/gradcam_mix_v1"
VAL = GRAD / "validation_final"
INF = GRAD / "inference"
HET = GRAD / "heterogeneous_analysis"

IND = GRAD / "individual_analysis"
PAIR = GRAD / "v4_v5_mix_analysis"

WEIGHTED = HET / "weighted_consensus"
BCAM = HET / "classifier_b_candidate_pool"

ANA = GRAD / "anatomy_integration"

OUT = ANA / "cam_distance_mix"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

SHAPE = (256, 256)
EPS = 1e-12

print("=" * 90)
print("HETEROGENEOUS CAM + ANATOMY DISTANCE MIX")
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

assert lock["status"] == "FROZEN"

inference = read_json(
    INF / "inference_report_positive.json"
)

preparation = read_json(
    HET / "candidate_preparation_report.json"
)

heterogeneous = read_json(
    WEIGHTED / "heterogeneous_mix_analysis_report.json"
)

b_report = read_json(
    BCAM / "classifier_b_candidate_pool_report.json"
)

anatomy_report = read_json(
    ANA / "anatomy_preparation_report.json"
)

individual_report = read_json(
    IND / "individual_analysis_report.json"
)

pair_report = read_json(
    PAIR / "v4_v5_mix_analysis_report.json"
)

assert anatomy_report["status"] == (
    "GRADCAM_ANATOMY_FEATURES_PREPARED"
)

for report in [

    inference,
    preparation,
    heterogeneous,
    b_report,
    anatomy_report,
    individual_report,
    pair_report
]:

    assert report["validation_lock_sha256"] == lock_hash
    assert report["test_images_used"] is False

for name, dependency in lock["dependencies"].items():

    assert sha256_file(
        Path(dependency["path"])
    ) == dependency["sha256"]

assert inference["core_sha256"] == sha256_file(
    EXP / "gradcam_mix_core.py"
)

assert inference["metrics_sha256"] == sha256_file(
    EXP / "gradcam_mix_metrics.py"
)

print("Frozen dependencies: PASS")


# ==================================================
# Frozen validation.
# ==================================================

entry = lock["cohorts"]["MODERN_COMMON"]

manifest = Path(entry["path"])

assert sha256_file(manifest) == entry["sha256"]

valid = pd.read_csv(
    manifest,
    dtype={"sha256": str}
)

assert len(valid) == 154

valid = valid[valid.label.eq(1)].copy()

assert len(valid) == 46
assert valid.sha256.is_unique

folds = sorted(valid.cam_fold.unique())

for fold in folds:

    train = valid[valid.cam_fold.ne(fold)]

    heldout = valid[valid.cam_fold.eq(fold)]

    assert not (

        set(train.global_patient_group)

        & set(heldout.global_patient_group)
    )

print("Primary validation: PASS")


# ==================================================
# Verified CAM cache.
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
]

assert len(jobs) == 920

job_lookup = jobs.set_index([

    "model_id",
    "sha256"

]).to_dict("index")


# ==================================================
# Reuse verified CAM reconstruction functions.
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

        "C",
        "D",
        "S",
        "E",
        "R",
        "GROUPS",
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

normalize = namespace["normalize"]
resolve_candidate = namespace["resolve_candidate"]

mix_algorithms = namespace["mix_algorithms"]
weighted_average = namespace["weighted_average"]

GROUPS = namespace["GROUPS"]

print("CAM implementation reuse: PASS")


# ==================================================
# Candidate selection metadata.
# ==================================================

selection_path = HET / "fold_selected_candidates.csv"

assert sha256_file(selection_path) == (
    preparation["candidate_selection_sha256"]
)

selected = pd.read_csv(selection_path)

assert len(selected) == 375

b_selected = pd.read_csv(
    BCAM / "classifier_b_fold_selected_cams.csv"
)

assert len(b_selected) == 200

B_MODELS = b_report["classifier_b_exact_members"]

assert len(B_MODELS) == 8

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


# ==================================================
# Anatomy feature cache.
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


def load_anatomy(digest):

    path = (

        ANA / "anatomy_features"

        / f"{digest}.npz"
    )

    row = feature_manifest.loc[digest]

    assert sha256_file(path) == (
        row.feature_file_sha256
    )

    with np.load(path, allow_pickle=False) as data:

        result = {
            key: data[key]
            for key in data.files
        }

    assert result["union_mask"].shape == SHAPE

    assert bool(result["union_mask"].any()) == (
        bool(row.anatomy_available)
    )

    assert all(
        np.isfinite(array).all()
        for array in result.values()
    )

    return result


# ==================================================
# Select diverse CAM baselines.
#
# This shortlist is exploratory and informed
# by earlier validation results.
# ==================================================

FIXED_CAM = {

    "IND_CONVNEXT_V4":

        (
            "V4_ConvNeXtTiny",
            "L2__LAYERCAM",
            "SINGLE_MODEL"
        ),

    "IND_DENSENET_V5_B":

        (
            "V5_DenseNet_B",
            "L2__LAYERCAM",
            "SINGLE_MODEL"
        ),

    "IND_DENSENET_V5_D":

        (
            "V5_DenseNet_D",
            "L2__GRADCAM",
            "SINGLE_MODEL"
        ),

    "IND_SWIN_V5":

        (
            "V5_SwinTiny",
            "L1__HIRESCAM",
            "SINGLE_MODEL"
        ),

    "MULTI_CONVNEXT_V4":

        (
            "V4_ConvNeXtTiny",
            "L2__LAYERCAM__EIGENCAM__A0.75",
            "SINGLE_MODEL"
        ),

    "MULTI_DENSENET_V5_D":

        (
            "V5_DenseNet_D",
            "GRADCAM__L2_L3_EQUAL",
            "SINGLE_MODEL"
        ),

    "PAIR_CONVNEXT":

        (
            "V4_ConvNeXtTiny__V5_ConvNeXtTiny",
            "L2__LAYERCAM__V4_WEIGHT_0.75",
            "MODEL_PAIR"
        ),

    "PAIR_SWIN":

        (
            "V4_SwinTiny__V5_SwinTiny",
            "L1__HIRESCAM__GEOMETRIC",
            "MODEL_PAIR"
        )
}

HET_CAM = {

    "HET_CONSENSUS_STRONG":

        (
            "TOP1",
            "G02_CONVNEXT_SWIN",
            "CONSENSUS_T0.40_S1.00"
        ),

    "HET_CONSENSUS_SOFT":

        (
            "TOP1",
            "G02_CONVNEXT_SWIN",
            "CONSENSUS_T0.40_S0.50"
        ),

    "HET_HYBRID_BALANCED":

        (
            "BALANCED",
            "G02_CONVNEXT_SWIN",
            "HYBRID_MAX_0.25"
        ),

    "HET_CONSENSUS_LOW":

        (
            "TOP1",
            "G02_CONVNEXT_SWIN",
            "CONSENSUS_T0.20_S0.50"
        ),

    "HET_THREE_EQUAL":

        (
            "TOP1",
            "G06_CONVNEXT_DENSENET_SWIN",
            "EQUAL"
        ),

    "HET_THREE_CONSENSUS":

        (
            "TOP1",
            "G06_CONVNEXT_DENSENET_SWIN",
            "CONSENSUS_T0.40_S0.50"
        ),

    "HET_THREE_HYBRID":

        (
            "TOP1",
            "G06_CONVNEXT_DENSENET_SWIN",
            "HYBRID_MAX_0.25"
        ),

    "HET_THREE_QUALITY":

        (
            "TOP1",
            "G06_CONVNEXT_DENSENET_SWIN",
            "QUALITY_TOP1"
        )
}

B_CAM = {

    "CLASSIFIER_B_ANCHOR":

        ("TOP1", "ANCHOR_0.50"),

    "CLASSIFIER_B_QUALITY":

        ("TOP1", "QUALITY_TOP1"),

    "CLASSIFIER_B_WEIGHTED":

        ("BALANCED", "CLASSIFIER_B_WEIGHTS")
}


def create_base_maps(digest, fold):

    model_cache = {}
    candidate_cache = {}

    result = {}

    for name, recipe in FIXED_CAM.items():

        model_id, configuration, candidate_type = recipe

        row = SimpleNamespace(

            candidate_id=model_id+"|||"+configuration,

            candidate_model=model_id,

            configuration=configuration,

            candidate_type=candidate_type
        )

        result[name] = resolve_candidate(

            row,
            digest,
            model_cache,
            candidate_cache
        )

    for name, recipe in HET_CAM.items():

        objective, group, algorithm = recipe

        selection = selected[

            selected.fold.eq(fold)

            & selected.objective.eq(objective)

            & selected.priority.eq(1)
        ]

        lookup = {

            row.architecture: row

            for row in selection.itertuples(index=False)
        }

        rows = [
            lookup[a]
            for a in GROUPS[group]
        ]

        stack = np.stack([

            resolve_candidate(

                row,
                digest,
                model_cache,
                candidate_cache
            )

            for row in rows
        ])

        combinations = dict(
            mix_algorithms(stack, rows)
        )

        result[name] = combinations[algorithm]

    for name, recipe in B_CAM.items():

        objective, algorithm = recipe

        selection = b_selected[

            b_selected.fold.eq(fold)

            & b_selected.objective.eq(objective)

        ].set_index(

            "candidate_model",
            drop=False

        ).loc[B_MODELS]

        rows = list(
            selection.itertuples(index=False)
        )

        stack = np.stack([

            resolve_candidate(

                row,
                digest,
                model_cache,
                candidate_cache
            )

            for row in rows
        ])

        if algorithm == "CLASSIFIER_B_WEIGHTS":

            result[name] = weighted_average(
                stack, B_WEIGHTS
            )

        else:

            combinations = dict(
                mix_algorithms(stack, rows)
            )

            result[name] = combinations[algorithm]

    assert len(result) == 19

    return result


# ==================================================
# CAM + anatomy combinations.
# ==================================================

def apply_anatomy(cam, anatomy):

    cam = np.asarray(cam, dtype=np.float32)

    mask = anatomy["union_mask"].astype(
        np.float32
    )

    soft = anatomy["soft_anatomy"]

    inside = anatomy[
        "distance_inside_normalized"
    ]

    outside = anatomy["distance_outside"]

    zone_distance = anatomy[
        "zone_distance_normalized"
    ].max(axis=0)

    available = bool(mask.any())

    # Missing anatomy must not eliminate CAM.

    def output(value):

        if not available:
            return cam.copy()

        return normalize(value)

    yield "RAW_CAM", cam

    yield "HARD_ANATOMY", output(
        cam * mask
    )

    # Soft anatomical restriction.

    for alpha in [

        0.05, 0.10, 0.20, 0.35, 0.50
    ]:

        yield (

            f"SOFT_ANATOMY_A{alpha:.2f}",

            output(
                cam * (alpha + (1-alpha)*mask)
            )
        )

        yield (

            f"SOFT_GAUSSIAN_A{alpha:.2f}",

            output(
                cam * (alpha + (1-alpha)*soft)
            )
        )

    # Additive and multiplicative distance MIX.

    for weight in [

        0.10, 0.25, 0.50, 0.75, 0.90
    ]:

        yield (

            f"ADD_INSIDE_W{weight:.2f}",

            output(
                (1-weight)*cam + weight*inside
            )
        )

        yield (

            f"MULT_INSIDE_W{weight:.2f}",

            output(
                cam * ((1-weight) + weight*inside)
            )
        )

        yield (

            f"ADD_ZONE_W{weight:.2f}",

            output(
                (1-weight)*cam + weight*zone_distance
            )
        )

        yield (

            f"MULT_ZONE_W{weight:.2f}",

            output(
                cam * ((1-weight) + weight*zone_distance)
            )
        )

    # Geometric support.

    for weight in [0.25, 0.50, 0.75]:

        yield (

            f"GEOMETRIC_INSIDE_W{weight:.2f}",

            output(
                np.power(cam, 1-weight)
                * np.power(inside, weight)
            )
        )

    # Decay outside the anatomy.

    for sigma in [0.01, 0.025, 0.05, 0.10]:

        decay = np.exp(
            -outside / sigma
        )

        yield (

            f"OUTSIDE_DECAY_S{sigma:.3f}",

            output(cam * decay)
        )

    # Soft restriction + distance prior.

    for alpha in [0.10, 0.25, 0.50]:

        restricted = cam * (

            alpha + (1-alpha)*mask
        )

        restricted = normalize(restricted)

        for weight in [0.25, 0.50, 0.75]:

            yield (

                f"HYBRID_A{alpha:.2f}_W{weight:.2f}",

                output(

                    (1-weight)*restricted

                    + weight*inside
                )
            )


# ==================================================
# Evaluate every selected base map.
# ==================================================

records = []

expected_methods = 48

for index, image in enumerate(

    valid.itertuples(index=False),

    start=1
):

    digest = image.sha256
    fold = int(image.cam_fold)

    boxes = xywh_to_xyxy(
        json.loads(image.evaluation_boxes_json)
    )

    mask = boxes_to_mask(
        boxes, SHAPE
    )

    anatomy = load_anatomy(digest)

    base_maps = create_base_maps(
        digest, fold
    )

    count = 0

    for base_name, base_map in base_maps.items():

        combinations = list(
            apply_anatomy(base_map, anatomy)
        )

        assert len(combinations) == expected_methods

        for method, cam in combinations:

            assert cam.shape == SHAPE
            assert np.isfinite(cam).all()

            metrics = evaluate_heatmap(

                cam,

                boxes,

                gt_mask=mask,

                anatomy_mask=anatomy["union_mask"]
            )

            records.append({

                "sha256": digest,

                "source": image.source,

                "fold": fold,

                "patient_group":
                    image.global_patient_group,

                "base_cam": base_name,

                "anatomy_method": method,

                "configuration":
                    base_name+"|||"+method,

                **metrics
            })

            count += 1

    assert count == 19 * expected_methods

    print(

        f"IMAGE {index:02d}/{len(valid)}"

        f" | evaluated={count}",

        flush=True
    )


# ==================================================
# Results.
# ==================================================

results = pd.DataFrame(records)

assert len(results) == 46 * 19 * expected_methods

assert not results.duplicated([

    "sha256",
    "configuration"

]).any()

case_path = OUT / "cam_anatomy_case_metrics.csv"

results.to_csv(

    case_path,

    index=False,

    encoding="utf-8-sig"
)


def aggregate(frame):

    return frame.groupby([

        "configuration",

        "base_cam",

        "anatomy_method"

    ]).agg(

        images=("sha256", "size"),

        top1=("top1_hit", "mean"),

        top3=("top3_hit", "mean"),

        top5=("top5_hit", "mean"),

        pixel_ap=("pixel_ap", "mean"),

        energy_inside=("energy_inside_gt", "mean"),

        anatomy_energy=("anatomy_energy", "mean"),

        empty_rate=("empty_map", "mean")

    ).reset_index()


summary = aggregate(results)

assert len(summary) == 19 * expected_methods
assert summary.images.eq(46).all()

summary["balanced"] = (

    0.40 * summary.top1

    + 0.30 * summary.top3

    + 0.20 * summary.top5

    + 0.10 * summary.pixel_ap
)

ranking = summary.sort_values(

    ["top1", "top3", "pixel_ap"],

    ascending=False
)

ranking.to_csv(

    OUT / "cam_anatomy_all_rankings.csv",

    index=False,

    encoding="utf-8-sig"
)

cols = [

    "base_cam",

    "anatomy_method",

    "top1",

    "top3",

    "top5",

    "pixel_ap"
]

print("\nBEST OVERALL CAM + ANATOMY MIX")

print(

    ranking[cols].head(15)

    .round(6).to_string(index=False)
)

print("\nBEST BALANCED CAM + ANATOMY MIX")

balanced = summary.sort_values(

    ["balanced", "top1", "pixel_ap"],

    ascending=False
)

print(

    balanced[cols+["balanced"]].head(10)

    .round(6).to_string(index=False)
)


# ==================================================
# Compare each CAM baseline against anatomy MIX.
# ==================================================

raw = summary[

    summary.anatomy_method.eq("RAW_CAM")
]

best_per_base = ranking[

    ranking.anatomy_method.ne("RAW_CAM")

].groupby(

    "base_cam",
    sort=False

).head(1)

comparison = best_per_base.merge(

    raw[[
        "base_cam",
        "top1",
        "top3",
        "top5",
        "pixel_ap"
    ]],

    on="base_cam",

    suffixes=("_mix", "_raw"),

    validate="one_to_one"
)

for metric in [

    "top1",
    "top3",
    "top5",
    "pixel_ap"
]:

    comparison[f"delta_{metric}_pp"] = 100 * (

        comparison[f"{metric}_mix"]

        - comparison[f"{metric}_raw"]
    )

comparison.to_csv(

    OUT / "cam_anatomy_vs_raw_comparison.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nBEST ANATOMY MIX VS RAW CAM")

print(

    comparison[[

        "base_cam",

        "anatomy_method",

        "top1_raw",

        "top1_mix",

        "delta_top1_pp",

        "delta_top3_pp",

        "delta_top5_pp"

    ]].round(5).to_string(index=False)
)


# ==================================================
# Fixed CAM baseline restricted OOF anatomy selection.
#
# Exclude adaptive CAM recipes from this analysis.
# Their upstream fold selection requires nested CV.
# ==================================================

fixed_results = results[

    results.base_cam.isin(FIXED_CAM)
]

oof_records = []

oof_choices = []

for base_name, frame in fixed_results.groupby("base_cam"):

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

        scores = aggregate(train)

        scores = scores.sort_values(

            [
                "top1",
                "top3",
                "pixel_ap",
                "configuration"
            ],

            ascending=[False, False, False, True]
        )

        chosen = scores.iloc[0].configuration

        prediction = heldout[

            heldout.configuration.eq(chosen)
        ].copy()

        assert prediction.sha256.is_unique

        oof_records.append(prediction)

        oof_choices.append({

            "base_cam": base_name,

            "fold": int(fold),

            "configuration": chosen
        })

oof = pd.concat(
    oof_records,
    ignore_index=True
)

assert len(oof) == 46 * len(FIXED_CAM)

oof.to_csv(

    OUT / "fixed_cam_restricted_oof_cases.csv",

    index=False,

    encoding="utf-8-sig"
)

pd.DataFrame(oof_choices).to_csv(

    OUT / "fixed_cam_restricted_oof_choices.csv",

    index=False,

    encoding="utf-8-sig"
)

oof_summary = oof.groupby("base_cam").agg(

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

    OUT / "fixed_cam_restricted_oof_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nFIXED CAM RESTRICTED OOF ANATOMY MIX")

print(
    oof_summary.round(6).to_string(index=False)
)


# ==================================================
# Anatomy-only comparison.
# ==================================================

baseline_path = ANA / "anatomy_only_case_metrics.csv"

assert sha256_file(baseline_path) == (

    anatomy_report["baseline_case_metrics_sha256"]
)

baseline = pd.read_csv(

    baseline_path,

    dtype={"sha256": str}
)

anatomy_only = baseline[

    baseline.method.eq("ANATOMY_DISTANCE_INSIDE")
]

best = ranking.iloc[0]

best_cases = results[

    results.configuration.eq(best.configuration)
]

paired = best_cases.merge(

    anatomy_only[[
        "sha256",
        "top1_hit",
        "top3_hit",
        "top5_hit",
        "pixel_ap"
    ]],

    on="sha256",

    suffixes=("_mix", "_anatomy"),

    validate="one_to_one"
)

assert len(paired) == 46

paired["top1_rescued"] = (

    paired.top1_hit_mix.eq(1)

    & paired.top1_hit_anatomy.eq(0)
)

paired["top1_regression"] = (

    paired.top1_hit_mix.eq(0)

    & paired.top1_hit_anatomy.eq(1)
)

paired.to_csv(

    OUT / "best_mix_vs_anatomy_only_cases.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nBEST MIX VS ANATOMY-ONLY")

print(

    "Anatomy-only Top1:",

    round(anatomy_only.top1_hit.mean(), 6)
)

print(
    "Best CAM + Anatomy Top1:",
    round(best.top1, 6)
)

print(
    "Rescued cases:",
    int(paired.top1_rescued.sum())
)

print(
    "Regression cases:",
    int(paired.top1_regression.sum())
)


# ==================================================
# Final summary.
# ==================================================

best_oof = oof_summary.iloc[0]

report = {

    "status":

        "GRADCAM_ANATOMY_MIX_ANALYSIS_COMPLETE",

    "primary_cohort": "MODERN_COMMON",

    "positive_images": 46,

    "base_cam_configurations": 19,

    "anatomy_methods_per_cam":
        expected_methods,

    "total_configurations":
        len(summary),

    "evaluated_maps":
        len(results),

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

    "anatomy_only_top1":
        float(anatomy_only.top1_hit.mean()),

    "top1_gain_vs_anatomy_only_pp":

        100 * float(

            best.top1

            - anatomy_only.top1_hit.mean()
        ),

    "top1_rescued_vs_anatomy_only":
        int(paired.top1_rescued.sum()),

    "top1_regressions_vs_anatomy_only":
        int(paired.top1_regression.sum()),

    "fixed_cam_restricted_oof_predictions":
        len(oof),

    "best_fixed_cam_oof":
        str(best_oof.base_cam),

    "best_fixed_cam_oof_top1":
        float(best_oof.top1),

    "best_fixed_cam_oof_top3":
        float(best_oof.top3),

    "best_fixed_cam_oof_top5":
        float(best_oof.top5),

    "missing_anatomy_policy":
        "RETURN_RAW_CAM",

    "base_cam_shortlist_selected_using_prior_valid":
        True,

    "adaptive_cam_recipes_excluded_from_second_level_oof":
        True,

    "independent_evaluation":
        False,

    "new_gpu_inference":
        False,

    "test_images_used":
        False,

    "model_weights_modified":
        False,

    "gradcam_component_frozen":
        False,

    "validation_lock_sha256":
        lock_hash,

    "anatomy_lock_sha256":
        anatomy_report["anatomy_lock_sha256"],

    "case_metrics_sha256":
        sha256_file(case_path),

    "runtime_seconds":
        time.perf_counter() - START
}

(OUT / "cam_anatomy_mix_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

