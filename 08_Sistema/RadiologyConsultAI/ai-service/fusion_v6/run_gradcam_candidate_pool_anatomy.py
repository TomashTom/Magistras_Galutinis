import json
import time
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

from gradcam_mix_metrics import (
    xywh_to_xyxy,
    point_inside_boxes,
    extract_peaks
)

EXP = Path(__file__).resolve().parent

GRAD = EXP / "results/gradcam_mix_v1"
VAL = GRAD / "validation_final"

POOL = (
    GRAD / "heterogeneous_analysis"
    / "classifier_b_candidate_pool"
)

ANA = GRAD / "anatomy_integration"

OUT = ANA / "candidate_pool_anatomy"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()
SHAPE = (256, 256)
EPS = 1e-12

print("=" * 90)
print("CAM CANDIDATE POOL + ANATOMY MIX")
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

pool_report = read_json(
    POOL / "classifier_b_candidate_pool_report.json"
)

anatomy_report = read_json(
    ANA / "anatomy_preparation_report.json"
)

mix_report = read_json(
    ANA / "cam_distance_mix"
    / "cam_anatomy_mix_report.json"
)

assert pool_report["status"] == (
    "GRADCAM_CLASSIFIER_B_AND_CANDIDATE_POOL_COMPLETE"
)

assert anatomy_report["status"] == (
    "GRADCAM_ANATOMY_FEATURES_PREPARED"
)

assert mix_report["status"] == (
    "GRADCAM_ANATOMY_MIX_ANALYSIS_COMPLETE"
)

for report in [pool_report, anatomy_report, mix_report]:

    assert report["validation_lock_sha256"] == lock_hash
    assert report["test_images_used"] is False

for name, dependency in lock["dependencies"].items():

    assert sha256_file(
        Path(dependency["path"])
    ) == dependency["sha256"]

print("Frozen dependencies: PASS")


# ==================================================
# Frozen positive validation.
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

gt = {}

for row in valid.itertuples(index=False):

    gt[row.sha256] = {

        "boxes": xywh_to_xyxy(
            json.loads(row.evaluation_boxes_json)
        ),

        "source": row.source,

        "fold": int(row.cam_fold),

        "patient_group":
            row.global_patient_group
    }


# ==================================================
# Original pool results.
# ==================================================

pool_cases_path = (
    POOL / "candidate_pool_case_metrics.csv"
)

assert sha256_file(pool_cases_path) == (
    pool_report["candidate_pool_case_metrics_sha256"]
)

pool_cases = pd.read_csv(
    pool_cases_path,
    dtype={"sha256": str}
)

assert len(pool_cases) == 29440

reference = pool_cases.set_index([

    "sha256",
    "configuration"

]).to_dict("index")

ranking = pd.read_csv(
    POOL / "candidate_pool_rankings.csv"
)

assert len(ranking) == 640

# Select diverse promising recipes.
# This is an exploratory VALID shortlist.

shortlist = set()

for metric in ["top1", "top3", "top5", "top10"]:

    columns = list(dict.fromkeys([

        metric,
        "top1",
        "top3",
        "top5",
        "top10"
    ]))

    ordered = ranking.sort_values(

        columns + ["configuration"],

        ascending=[False]*len(columns) + [True]
    )

    shortlist.update(

        ordered.configuration.head(12)
    )

for group, frame in ranking.groupby("group"):

    for metric in ["top1", "top5"]:

        columns = list(dict.fromkeys([

            metric,
            "top1",
            "top3",
            "top5"
        ]))

        chosen = frame.sort_values(

            columns + ["configuration"],

            ascending=[False]*len(columns) + [True]

        ).iloc[0]

        shortlist.add(chosen.configuration)

shortlist = sorted(shortlist)

print("Selected base pool recipes:", len(shortlist))

pd.DataFrame({

    "configuration": shortlist

}).to_csv(

    OUT / "base_pool_shortlist.csv",

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# Load ranked candidate points.
# ==================================================

points_path = (
    POOL / "candidate_pool_ranked_points.jsonl"
)

point_cache = {}

with points_path.open(
    "r", encoding="utf-8"
) as file:

    for line in file:

        record = json.loads(line)

        config = record["configuration"]

        if config not in shortlist:
            continue

        key = (
            record["sha256"], config
        )

        assert key not in point_cache

        point_cache[key] = record["points"]

assert len(point_cache) == 46 * len(shortlist)

print("Ranked candidate cache: PASS")


# ==================================================
# Anatomy features.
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

    assert sha256_file(path) == (

        feature_manifest.loc[
            digest, "feature_file_sha256"
        ]
    )

    with np.load(path, allow_pickle=False) as data:

        result = {
            key: data[key]
            for key in data.files
        }

    assert result["union_mask"].shape == SHAPE

    assert all(
        np.isfinite(array).all()
        for array in result.values()
    )

    return result


# ==================================================
# Candidate feature extraction.
# ==================================================

def enrich_points(points, anatomy):

    result = []

    for rank, point in enumerate(points, 1):

        item = dict(point)

        x = float(item["x"])
        y = float(item["y"])

        assert 0 <= x <= 1
        assert 0 <= y <= 1

        px = min(
            SHAPE[1]-1,
            int(x * SHAPE[1])
        )

        py = min(
            SHAPE[0]-1,
            int(y * SHAPE[0])
        )

        item["original_rank"] = rank

        item["raw_ranking_score"] = float(
            item["ranking_score"]
        )

        item["inside_anatomy"] = int(

            anatomy["union_mask"][py, px]
        )

        item["soft_anatomy"] = float(

            anatomy["soft_anatomy"][py, px]
        )

        item["inside_distance"] = float(

            anatomy[
                "distance_inside_normalized"
            ][py, px]
        )

        item["outside_distance"] = float(

            anatomy[
                "distance_outside"
            ][py, px]
        )

        item["zone_distance"] = float(

            anatomy[
                "zone_distance_normalized"
            ][:, py, px].max()
        )

        result.append(item)

    return result


def normalized_scores(points):

    values = np.asarray([

        point["raw_ranking_score"]

        for point in points

    ], dtype=np.float64)

    if not len(values):

        return values

    maximum = values.max()

    if maximum <= EPS:

        return np.zeros_like(values)

    return values / maximum


# ==================================================
# Anatomy reranking.
# ==================================================

def rerank(points, scores):

    return sorted(

        [

            {

                **point,

                "anatomy_ranking_score":
                    float(score)
            }

            for point, score in zip(points, scores)
        ],

        key=lambda item: (

            -item["anatomy_ranking_score"],

            item["original_rank"]
        )
    )


def create_rankings(points, anatomy):

    raw = normalized_scores(points)

    inside = np.asarray([

        p["inside_anatomy"]

        for p in points
    ])

    soft = np.asarray([

        p["soft_anatomy"]

        for p in points
    ])

    distance = np.asarray([

        p["inside_distance"]

        for p in points
    ])

    outside = np.asarray([

        p["outside_distance"]

        for p in points
    ])

    zone = np.asarray([

        p["zone_distance"]

        for p in points
    ])

    available = bool(
        anatomy["union_mask"].any()
    )

    def output(scores):

        if not available:

            return list(points)

        return rerank(points, scores)

    yield "RAW_POOL", list(points)

    # Hard restriction may discard candidates.

    if available:

        hard = [

            p for p in points

            if p["inside_anatomy"]
        ]

    else:

        hard = list(points)

    yield "HARD_FILTER", hard

    for alpha in [0.05, 0.10, 0.25, 0.50]:

        yield (

            f"SOFT_MASK_A{alpha:.2f}",

            output(
                raw * (alpha+(1-alpha)*inside)
            )
        )

        yield (

            f"SOFT_GAUSSIAN_A{alpha:.2f}",

            output(
                raw * (alpha+(1-alpha)*soft)
            )
        )

    for weight in [0.10, 0.25, 0.50, 0.75, 0.90]:

        yield (

            f"ADD_INSIDE_W{weight:.2f}",

            output(
                (1-weight)*raw + weight*distance
            )
        )

        yield (

            f"MULT_INSIDE_W{weight:.2f}",

            output(
                raw*((1-weight)+weight*distance)
            )
        )

        yield (

            f"ADD_ZONE_W{weight:.2f}",

            output(
                (1-weight)*raw + weight*zone
            )
        )

        yield (

            f"MULT_ZONE_W{weight:.2f}",

            output(
                raw*((1-weight)+weight*zone)
            )
        )

    for sigma in [0.01, 0.025, 0.05, 0.10]:

        yield (

            f"OUTSIDE_DECAY_S{sigma:.3f}",

            output(
                raw * np.exp(-outside/sigma)
            )
        )

    for alpha in [0.10, 0.25, 0.50]:

        restricted = raw * (

            alpha + (1-alpha)*inside
        )

        if len(restricted) and restricted.max() > EPS:

            restricted = (

                restricted / restricted.max()
            )

        for weight in [0.25, 0.50, 0.75]:

            yield (

                f"HYBRID_A{alpha:.2f}_W{weight:.2f}",

                output(

                    (1-weight)*restricted

                    + weight*distance
                )
            )


# ==================================================
# Candidate evaluation.
# ==================================================

def evaluate_points(points, boxes):

    hits = [

        point_inside_boxes(

            (float(p["x"]), float(p["y"])),

            boxes
        )

        for p in points
    ]

    return {

        "top1_hit": int(any(hits[:1])),

        "top3_hit": int(any(hits[:3])),

        "top5_hit": int(any(hits[:5])),

        "top10_hit": int(any(hits[:10])),

        "candidate_count": len(points)
    }


# ==================================================
# Main experiment.
# ==================================================

records = []

ranked_records = []

reproduction_checks = 0

METHOD_COUNT = 43

for index, digest in enumerate(
    gt, 1
):

    truth = gt[digest]

    boxes = truth["boxes"]

    anatomy = load_anatomy(digest)

    image_count = 0

    for config in shortlist:

        points = point_cache[
            (digest, config)
        ]

        enriched = enrich_points(
            points, anatomy
        )

        raw = evaluate_points(
            enriched, boxes
        )

        previous = reference[
            (digest, config)
        ]

        for metric in [

            "top1_hit",
            "top3_hit",
            "top5_hit",
            "top10_hit"
        ]:

            assert raw[metric] == int(
                previous[metric]
            ), (digest, config, metric)

        reproduction_checks += 1

        count = 0

        for method, ranked in create_rankings(

            enriched, anatomy
        ):

            metrics = evaluate_points(
                ranked, boxes
            )

            # Reranking cannot invent new points.

            if method != "HARD_FILTER":

                assert metrics["top10_hit"] == (
                    raw["top10_hit"]
                )

                assert len(ranked) == len(enriched)

            else:

                assert len(ranked) <= len(enriched)

            name = config + "|||" + method

            records.append({

                "sha256": digest,

                "source": truth["source"],

                "fold": truth["fold"],

                "patient_group":
                    truth["patient_group"],

                "base_pool": config,

                "anatomy_method": method,

                "configuration": name,

                "anatomy_available": bool(
                    anatomy["union_mask"].any()
                ),

                **metrics
            })

            ranked_records.append({

                "sha256": digest,

                "configuration": name,

                "points": ranked
            })

            count += 1
            image_count += 1

        assert count == METHOD_COUNT

    print(

        f"IMAGE {index:02d}/{len(gt)}"

        f" | evaluated={image_count}",

        flush=True
    )


# ==================================================
# Save case metrics.
# ==================================================

results = pd.DataFrame(records)

assert len(results) == (

    46 * len(shortlist) * METHOD_COUNT
)

assert not results.duplicated([

    "sha256",
    "configuration"

]).any()

case_path = OUT / "pool_anatomy_case_metrics.csv"

results.to_csv(

    case_path,

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# Summary and ranking.
# ==================================================

summary = results.groupby([

    "configuration",
    "base_pool",
    "anatomy_method"

]).agg(

    images=("sha256", "size"),

    top1=("top1_hit", "mean"),

    top3=("top3_hit", "mean"),

    top5=("top5_hit", "mean"),

    top10=("top10_hit", "mean"),

    mean_candidates=("candidate_count", "mean")

).reset_index()

assert summary.images.eq(46).all()

assert len(summary) == (
    len(shortlist) * METHOD_COUNT
)

summary["balanced"] = (

    0.40 * summary.top1

    + 0.30 * summary.top3

    + 0.20 * summary.top5

    + 0.10 * summary.top10
)

ordered = summary.sort_values(

    ["top1", "top3", "top5", "top10", "configuration"],

    ascending=[False, False, False, False, True]
)

ordered.to_csv(

    OUT / "pool_anatomy_rankings.csv",

    index=False,

    encoding="utf-8-sig"
)

columns = [

    "base_pool",

    "anatomy_method",

    "top1",

    "top3",

    "top5",

    "top10"
]

print("\nBEST OVERALL POOL + ANATOMY")

print(

    ordered[columns].head(10)

    .round(6).to_string(index=False)
)

print("\nBEST BALANCED POOL + ANATOMY")

balanced = summary.sort_values(

    ["balanced", "top1", "top5", "configuration"],

    ascending=[False, False, False, True]
)

print(

    balanced[columns+["balanced"]].head(10)

    .round(6).to_string(index=False)
)

print("\nBEST TOP5 POOL + ANATOMY")

print(

    summary.sort_values(

        ["top5", "top3", "top1"],

        ascending=False

    )[columns].head(10)

    .round(6).to_string(index=False)
)


# ==================================================
# Compare against the original pool.
# ==================================================

best = ordered.iloc[0]

best_cases = results[

    results.configuration.eq(
        best.configuration
    )
]

raw_cases = results[

    results.base_pool.eq(best.base_pool)

    & results.anatomy_method.eq("RAW_POOL")
]

paired = best_cases.merge(

    raw_cases[[
        "sha256",
        "top1_hit",
        "top3_hit",
        "top5_hit",
        "top10_hit"
    ]],

    on="sha256",

    suffixes=("_mix", "_raw"),

    validate="one_to_one"
)

assert len(paired) == 46

rescued = int((

    paired.top1_hit_mix.eq(1)

    & paired.top1_hit_raw.eq(0)

).sum())

regressions = int((

    paired.top1_hit_mix.eq(0)

    & paired.top1_hit_raw.eq(1)

).sum())

paired.to_csv(

    OUT / "best_pool_vs_raw_cases.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nBEST POOL VS ORIGINAL POOL")

print("Raw Top1:", raw_cases.top1_hit.mean())

print("MIX Top1:", best.top1)

print("Rescued:", rescued)

print("Regressions:", regressions)


# ==================================================
# Compare with anatomy-only baseline.
# ==================================================

baseline_path = (
    ANA / "anatomy_only_case_metrics.csv"
)

assert sha256_file(baseline_path) == (

    anatomy_report["baseline_case_metrics_sha256"]
)

baseline = pd.read_csv(

    baseline_path,

    dtype={"sha256": str}
)

baseline = baseline[

    baseline.method.eq(
        "ANATOMY_DISTANCE_INSIDE"
    )
]

paired_anatomy = best_cases.merge(

    baseline[[
        "sha256",
        "top1_hit",
        "top3_hit",
        "top5_hit"
    ]],

    on="sha256",

    suffixes=("_pool", "_anatomy"),

    validate="one_to_one"
)

assert len(paired_anatomy) == 46

paired_anatomy.to_csv(

    OUT / "best_pool_vs_anatomy_only_cases.csv",

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# Preserve top-ranked candidates for later fusion.
# ==================================================

keep = set(

    ordered.configuration.head(10)
)

keep.update(

    balanced.configuration.head(10)
)

keep.update(

    summary.sort_values(

        ["top5", "top3", "top1"],

        ascending=False

    ).configuration.head(10)
)

# Also preserve original versions of the chosen pools.

for config in list(keep):

    base_pool = config.rsplit("|||", 1)[0]

    keep.add(base_pool + "|||RAW_POOL")

saved = 0

points_out = OUT / "selected_ranked_points.jsonl"

with points_out.open(
    "w", encoding="utf-8"
) as file:

    for record in ranked_records:

        if record["configuration"] not in keep:
            continue

        file.write(

            json.dumps(
                record,
                allow_nan=False
            ) + "\n"
        )

        saved += 1

assert saved == 46 * len(keep)


# ==================================================
# Final report.
# ==================================================

best_balanced = balanced.iloc[0]

report = {

    "status":

        "GRADCAM_CANDIDATE_POOL_ANATOMY_COMPLETE",

    "primary_cohort": "MODERN_COMMON",

    "positive_images": 46,

    "selected_base_pool_recipes":
        len(shortlist),

    "anatomy_methods_per_pool":
        METHOD_COUNT,

    "total_configurations":
        len(summary),

    "evaluated_pools":
        len(results),

    "original_pool_reproduction_checks":
        reproduction_checks,

    "best_configuration":
        str(best.configuration),

    "best_top1":
        float(best.top1),

    "best_top3":
        float(best.top3),

    "best_top5":
        float(best.top5),

    "best_top10":
        float(best.top10),

    "best_original_pool_top1":
        float(raw_cases.top1_hit.mean()),

    "top1_rescued_vs_original_pool":
        rescued,

    "top1_regressions_vs_original_pool":
        regressions,

    "best_balanced_configuration":
        str(best_balanced.configuration),

    "best_balanced_top1":
        float(best_balanced.top1),

    "best_balanced_top3":
        float(best_balanced.top3),

    "best_balanced_top5":
        float(best_balanced.top5),

    "best_balanced_top10":
        float(best_balanced.top10),

    "maximum_top5":
        float(summary.top5.max()),

    "anatomy_only_top1":
        float(baseline.top1_hit.mean()),

    "best_cam_anatomy_map_top1":
        float(mix_report["best_top1"]),

    "saved_point_configurations":
        len(keep),

    "saved_point_records":
        saved,

    "candidate_input_limit":
        10,

    "new_points_generated":
        False,

    "missing_anatomy_policy":
        "KEEP_ORIGINAL_POOL",

    "shortlist_selected_using_prior_valid":
        True,

    "independent_evaluation":
        False,

    "test_images_used":
        False,

    "new_gpu_inference":
        False,

    "gradcam_component_frozen":
        False,

    "validation_lock_sha256":
        lock_hash,

    "input_points_sha256":
        sha256_file(points_path),

    "case_metrics_sha256":
        sha256_file(case_path),

    "selected_points_sha256":
        sha256_file(points_out),

    "runtime_seconds":
        time.perf_counter() - START
}

(OUT / "pool_anatomy_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

