import ast
import json
import time
import hashlib

from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from scipy.special import expit, logit
from scipy.ndimage import distance_transform_edt

EXP = Path(__file__).resolve().parent

DET = EXP / "results/detector_mix_v1"
ANA = DET / "anatomy_integration"

VALID = ANA / "validation_final"
FEATURES = ANA / "feature_analysis"
BASE = ANA / "baseline_evaluation"
POST = ANA / "post_fusion_anatomy"
INF = ANA / "inference"

OUT = ANA / "pre_fusion_anatomy"
OUT.mkdir(parents=True, exist_ok=True)

EPS = 1e-6

started = time.perf_counter()

print("=" * 90)
print("DETECTOR MIX - PRE FUSION ANATOMY")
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
# Verify frozen inputs.
# ==================================================

lock_path = VALID / "_FROZEN.json"
lock = read_json(lock_path)

assert lock["status"] == "FROZEN"

lock_hash = sha256_file(lock_path)

group = lock["primary_group"]
entry = lock["groups"][group]

valid_path = Path(entry["path"])

assert sha256_file(valid_path) == entry["sha256"]

valid = pd.read_csv(
    valid_path,
    dtype={"sha256": str}
)

assert len(valid) == 154
assert valid.label.astype(int).sum() == 46

eligible = set(valid.sha256)

baseline_report = read_json(
    BASE / "clean_baseline_report.json"
)

post_report = read_json(
    POST / "post_fusion_anatomy_report.json"
)

assert baseline_report[
    "validation_lock_sha256"
] == lock_hash

assert post_report[
    "validation_lock_sha256"
] == lock_hash

feature_path = (
    FEATURES / "all_detector_anatomy_features.csv"
)

assert sha256_file(feature_path) == (
    post_report["feature_dataset_sha256"]
)

feature_data = pd.read_csv(
    feature_path,
    dtype={"sha256": str}
)

assert len(feature_data) == 56396

geometry_config = read_json(
    DET / "robust_geometry_fusion"
    / "best_configuration.json"
)

MEMBERS = geometry_config["models"].split(";")

assert len(MEMBERS) == 4

assert geometry_config["geometry_method"] == (
    "WEIGHTED_MEAN"
)

FLOOR = float(
    geometry_config["input_threshold"]
)

TOPK = int(
    geometry_config["topk_per_model"]
)

FUSION_IOU = float(
    geometry_config["fusion_iou"]
)

CONSENSUS = float(
    geometry_config["consensus_power"]
)

SCORE_MODE = geometry_config["score_mode"]

print("Models:", MEMBERS)
print("Images:", len(valid))
print("Positive:", valid.label.astype(int).sum())
print("Frozen inputs: PASS")


# ==================================================
# Reuse clean baseline implementation.
#
# The initialization already restricts calibration
# fitting to the frozen VALID_154 population.
# ==================================================

source_path = (
    EXP / "evaluate_detector_anatomy_clean_baselines.py"
)

source = source_path.read_text(
    encoding="utf-8-sig"
)

marker = "# Individual detector predictions."

assert marker in source

prefix = source.split(marker, 1)[0]

# Avoid modifying the previous baseline artifacts.

old_output = (
    '"anatomy_integration/baseline_evaluation"'
)

new_output = (
    '"anatomy_integration/pre_fusion_anatomy"'
)

prefix = prefix.replace(
    old_output,
    new_output
)

namespace = {
    "__file__": str(source_path),
    "__name__": "pre_fusion_anatomy_base"
}

exec(
    compile(
        prefix,
        str(source_path),
        "exec"
    ),
    namespace
)

fold_data = namespace["fold_data"]
evaluate = namespace["evaluate"]
fuse_image = namespace["fuse_image"]

reliability_namespace = (
    namespace["namespace"]
)

iou_matrix = reliability_namespace[
    "iou_matrix"
]

architecture = reliability_namespace[
    "architecture"
]

assert set(namespace["valid"].sha256) == eligible

fold_map = valid.set_index(
    "sha256"
).fold.to_dict()


# ==================================================
# Prepare candidate-level anatomy features.
# ==================================================

selected = feature_data[
    (feature_data.method_type == "INDIVIDUAL")
    & feature_data.model_id.isin(MEMBERS)
].copy()

assert not selected.duplicated([
    "model_id", "sha256", "rank"
]).any()

FEATURE_NAMES = [
    "anatomy_iou",
    "anatomy_overlap",
    "dilated_overlap_02",
    "center_distance_score",
    "mean_anatomy_vote",
    "anatomy_agreement"
]

feature_lookup = {}

for (model, digest), g in selected.groupby([
    "model_id", "sha256"
]):

    g = g.sort_values("rank")

    available = (
        g.anatomy_available.astype(str)
        .str.lower().eq("true")
        .to_numpy()
    )

    assert len(set(available)) == 1

    item = {
        "available": bool(available[0]),

        "boxes": g[[
            "x1", "y1", "x2", "y2"
        ]].to_numpy(dtype=float),

        "confidence": g.confidence.to_numpy(
            dtype=float
        )
    }

    for name in FEATURE_NAMES:

        x = g[name].to_numpy(dtype=float)

        assert np.isfinite(x[available]).all()

        item[name] = np.clip(
            np.nan_to_num(x, nan=0.0),
            0, 1
        )

    feature_lookup[(model, digest)] = item

print("\nCandidate anatomy records:", len(selected))


# ==================================================
# Build a common candidate cache.
#
# Candidate admission is unchanged:
# RAW confidence >= 0.01 and RAW Top-K = 10.
# ==================================================

candidate_cache = {}

for fold, info in fold_data.items():

    weights = np.array([
        info["reliability"][m]["TOP1"]
        for m in MEMBERS
    ], dtype=float)

    families = [
        architecture[m]
        for m in MEMBERS
    ]

    for family in set(families):

        idx = np.array([
            i for i, value in enumerate(families)
            if value == family
        ])

        weights[idx] /= weights[idx].sum()

    weights /= weights.sum()

    for digest in info["heldout"]:

        candidates = []

        for m_idx, model in enumerate(MEMBERS):

            item = info["predictions"][model].get(
                digest
            )

            if item is None:
                continue

            anatomy = feature_lookup[
                (model, digest)
            ]

            assert len(item["boxes"]) == len(
                anatomy["boxes"]
            )

            assert np.allclose(
                item["boxes"],
                anatomy["boxes"],
                atol=1e-10,
                rtol=0
            )

            assert np.allclose(
                item["RAW"],
                anatomy["confidence"],
                atol=1e-10,
                rtol=0
            )

            keep = np.flatnonzero(
                item["RAW"] >= FLOOR
            )[:TOPK]

            for idx in keep:

                a_iou = float(
                    anatomy["anatomy_iou"][idx]
                )

                a_overlap = float(
                    anatomy["anatomy_overlap"][idx]
                )

                a_dilated = float(
                    anatomy["dilated_overlap_02"][idx]
                )

                a_distance = float(
                    anatomy["center_distance_score"][idx]
                )

                a_vote = float(
                    anatomy["mean_anatomy_vote"][idx]
                )

                agreement = float(
                    anatomy["anatomy_agreement"][idx]
                )

                candidates.append({
                    "model_index": m_idx,

                    "box": item["boxes"][idx].copy(),

                    "base_score": float(
                        item[SCORE_MODE][idx]
                    ),

                    "coordinate_score": float(
                        item["EXPECTED"][idx]
                    ),

                    "model_weight": float(
                        weights[m_idx]
                    ),

                    "anatomy_available":
                        anatomy["available"],

                    "agreement": agreement,

                    "ANATOMY_IOU": a_iou,

                    "ANATOMY_IOU_X2":
                        min(2 * a_iou, 1.0),

                    "ANATOMY_OVERLAP":
                        a_overlap,

                    "DILATED_02":
                        a_dilated,

                    "CENTER_DISTANCE":
                        a_distance,

                    "IOU_DILATED":
                        0.5 * min(2 * a_iou, 1.0)
                        + 0.5 * a_dilated,

                    "IOU_DISTANCE":
                        0.5 * min(2 * a_iou, 1.0)
                        + 0.5 * a_distance,

                    "HYBRID":
                        0.4 * min(2 * a_iou, 1.0)
                        + 0.3 * a_dilated
                        + 0.2 * a_distance
                        + 0.1 * a_vote
                })

        candidate_cache[digest] = candidates

assert set(candidate_cache) == eligible

print(
    "Admitted individual candidates:",
    sum(len(v) for v in candidate_cache.values())
)


# ==================================================
# Anatomy-aware WBF.
#
# Ranking, coordinate weighting and final confidence
# are controlled independently.
# ==================================================

PROFILES = {
    "P0_BASELINE":
        (False, False, False, False),

    "P1_RANKING":
        (True, False, False, False),

    "P2_COORDINATES":
        (False, True, False, False),

    "P3_CONFIDENCE":
        (False, False, True, False),

    "P4_RANK_COORD":
        (True, True, False, False),

    "P5_RANK_CONF":
        (True, False, True, False),

    "P6_COORD_CONF":
        (False, True, True, False),

    "P7_FULL":
        (True, True, True, False),

    "P8_ADAPTIVE":
        (True, True, True, True)
}


def anatomy_adjust(score, anatomy, alpha, mode):

    if alpha == 0:

        return score

    if mode == "MULTIPLICATIVE":

        a = min(alpha, 0.95)

        return score * (
            1.0 - a + a * anatomy
        )

    if mode == "LOGIT":

        return float(
            expit(
                logit(
                    np.clip(score, EPS, 1 - EPS)
                )
                + alpha * (2 * anatomy - 1)
            )
        )

    raise ValueError(mode)


def fuse_anatomy(
    candidates,
    profile,
    feature_name,
    alpha,
    mode,
    fusion_iou
):

    use_rank, use_coords, use_conf, adaptive = (
        PROFILES[profile]
    )

    if not candidates:

        return (
            np.empty((0, 4)),
            np.empty(0)
        )

    prepared = []

    for c in candidates:

        available = c["anatomy_available"]

        a = c[feature_name]

        effective_alpha = (
            alpha if available else 0.0
        )

        if adaptive:

            effective_alpha *= c["agreement"]

        rank_score = c["base_score"]

        output_score = c["base_score"]

        coordinate_score = (
            c["coordinate_score"]
        )

        if use_rank:

            rank_score = anatomy_adjust(
                rank_score,
                a,
                effective_alpha,
                mode
            )

        if use_conf:

            output_score = anatomy_adjust(
                output_score,
                a,
                effective_alpha,
                mode
            )

        if use_coords:

            # Coordinate weights use a nonzero
            # soft multiplier, not hard filtering.

            coordinate_score *= (
                1.0 - min(
                    effective_alpha, 0.95
                )
                + min(
                    effective_alpha, 0.95
                ) * a
            )

        prepared.append({
            **c,

            "rank_score": rank_score,

            "output_score": output_score,

            "coordinate_weight": max(
                EPS,
                coordinate_score
                * c["model_weight"]
            )
        })

    rank = np.array([
        c["rank_score"]
        for c in prepared
    ])

    order = np.argsort(
        -rank, kind="stable"
    )

    clusters = []

    for idx in order:

        c = prepared[idx]

        b = c["box"]
        m = c["model_index"]

        cw = c["coordinate_weight"]
        w = c["model_weight"]
        score = c["output_score"]

        eligible_clusters = [
            j for j, cluster in enumerate(clusters)
            if m not in cluster["members"]
        ]

        chosen = None

        if eligible_clusters:

            current = np.asarray([
                clusters[j]["box"]
                for j in eligible_clusters
            ])

            overlap = iou_matrix(
                b.reshape(1, 4),
                current
            )[0]

            j = int(np.argmax(overlap))

            if overlap[j] >= fusion_iou:

                chosen = eligible_clusters[j]

        if chosen is None:

            clusters.append({
                "box": b.copy(),

                "coordinate_sum": b * cw,
                "coordinate_weight": cw,

                "weighted_score": score * w,

                "support": w,

                "members": {m}
            })

        else:

            cluster = clusters[chosen]

            cluster["coordinate_sum"] += (
                b * cw
            )

            cluster["coordinate_weight"] += cw

            cluster["box"] = (
                cluster["coordinate_sum"]
                / cluster["coordinate_weight"]
            )

            cluster["weighted_score"] += (
                score * w
            )

            cluster["support"] += w

            cluster["members"].add(m)

    boxes = np.asarray([
        c["box"]
        for c in clusters
    ], dtype=float).reshape(-1, 4)

    scores = np.asarray([
        (
            c["weighted_score"]
            / c["support"]
        ) * c["support"]**CONSENSUS

        for c in clusters
    ])

    order = np.argsort(
        -scores, kind="stable"
    )

    return boxes[order], scores[order]


def generate(
    profile,
    feature_name,
    alpha,
    mode,
    fusion_iou
):

    return {
        digest: fuse_anatomy(
            candidates,
            profile,
            feature_name,
            alpha,
            mode,
            fusion_iou
        )

        for digest, candidates
        in candidate_cache.items()
    }


# ==================================================
# Exact baseline reproduction.
# ==================================================

baseline_predictions = generate(
    "P0_BASELINE",
    "ANATOMY_IOU",
    0.0,
    "MULTIPLICATIVE",
    FUSION_IOU
)

baseline = evaluate(
    baseline_predictions
)

expected = baseline_report[
    "control_detector_mix"
]["mAP50_95"]

difference = abs(
    baseline["mAP50_95"] - expected
)

print("\nCONTROL REPRODUCTION")
print("Expected mAP50-95:", expected)
print("Actual mAP50-95:", baseline["mAP50_95"])
print("Difference:", difference)

assert difference <= 1e-6

print("Control: PASS")


# ==================================================
# Search fixed pre-fusion anatomy configurations.
# ==================================================

ANATOMY_FEATURES = [
    "ANATOMY_IOU",
    "ANATOMY_IOU_X2",
    "ANATOMY_OVERLAP",
    "DILATED_02",
    "CENTER_DISTANCE",
    "IOU_DILATED",
    "IOU_DISTANCE",
    "HYBRID"
]

ALPHAS = [
    0.05,
    0.10,
    0.20,
    0.30,
    0.50,
    0.75
]

MODES = [
    "MULTIPLICATIVE",
    "LOGIT"
]

active_profiles = [
    p for p in PROFILES
    if p != "P0_BASELINE"
]

# Keep geometry threshold fixed initially.
# This isolates the contribution of anatomy.

total = (
    len(active_profiles)
    * len(ANATOMY_FEATURES)
    * len(ALPHAS)
    * len(MODES)
)

print("\nPre-fusion configurations:", total)

records = [{
    "profile": "P0_BASELINE",
    "anatomy_feature": "NONE",
    "mode": "NONE",
    "alpha": 0.0,
    "fusion_iou": FUSION_IOU,
    **baseline
}]

best_score = baseline["mAP50_95"]
best_config = records[0].copy()
best_predictions = baseline_predictions

best_profile_configs = {}

for profile in active_profiles:

    current = []

    for feature_name, alpha, mode in product(
        ANATOMY_FEATURES,
        ALPHAS,
        MODES
    ):

        predictions = generate(
            profile,
            feature_name,
            alpha,
            mode,
            FUSION_IOU
        )

        metrics = evaluate(predictions)

        row = {
            "profile": profile,

            "anatomy_feature": feature_name,

            "mode": mode,

            "alpha": alpha,

            "fusion_iou": FUSION_IOU,

            **metrics
        }

        records.append(row)
        current.append(row)

        if row["mAP50_95"] > best_score:

            best_score = row["mAP50_95"]
            best_config = row.copy()
            best_predictions = predictions

    current = pd.DataFrame(current)

    best = current.loc[
        current.mAP50_95.idxmax()
    ]

    best_profile_configs[profile] = (
        json.loads(best.to_json())
    )

    print(
        f"{profile}: {best.anatomy_feature}"
        f" | {best['mode']}"
        f" | alpha={best.alpha:.2f}"
        f" | mAP50-95={best.mAP50_95:.4f}"
        f" | Top1={best.mean_top1_iou:.4f}"
        f" | Oracle={best.mean_oracle_iou:.4f}",
        flush=True
    )

    pd.DataFrame(records).to_csv(
        OUT / "pre_fusion_results.csv",
        index=False,
        encoding="utf-8-sig"
    )


# ==================================================
# Limited geometry sensitivity experiment.
#
# Evaluate alternative clustering thresholds for
# each best profile plus anatomy-free controls.
# ==================================================

print("\nGEOMETRY SENSITIVITY")

sensitivity_records = []

for fusion_iou in [0.15, 0.20, 0.25, 0.30]:

    for profile, row in {
        "P0_BASELINE": {
            "anatomy_feature": "ANATOMY_IOU",
            "alpha": 0.0,
            "mode": "MULTIPLICATIVE"
        },
        **best_profile_configs
    }.items():

        predictions = generate(
            profile,
            row["anatomy_feature"],
            float(row["alpha"]),
            row["mode"],
            fusion_iou
        )

        metrics = evaluate(predictions)

        result = {
            "profile": profile,

            "anatomy_feature":
                row["anatomy_feature"],

            "mode": row["mode"],

            "alpha": float(row["alpha"]),

            "fusion_iou": fusion_iou,

            **metrics
        }

        sensitivity_records.append(result)

        if result["mAP50_95"] > best_score:

            best_score = result["mAP50_95"]

            best_config = result.copy()

            best_predictions = predictions

sensitivity = pd.DataFrame(
    sensitivity_records
)

sensitivity.to_csv(
    OUT / "geometry_sensitivity_results.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Save main results and best predictions.
# ==================================================

results = pd.DataFrame(records).sort_values(
    "mAP50_95",
    ascending=False
)

results.to_csv(
    OUT / "pre_fusion_results.csv",
    index=False,
    encoding="utf-8-sig"
)

best_profiles = results.groupby(
    "profile",
    sort=False
).head(1)

best_features = results[
    results.profile != "P0_BASELINE"
].groupby(
    "anatomy_feature",
    sort=False
).head(1)

best_profiles.to_csv(
    OUT / "best_by_profile.csv",
    index=False,
    encoding="utf-8-sig"
)

best_features.to_csv(
    OUT / "best_by_anatomy_feature.csv",
    index=False,
    encoding="utf-8-sig"
)

(OUT / "best_configuration.json").write_text(
    json.dumps(best_config, indent=2),
    encoding="utf-8"
)

with (OUT / "best_predictions.jsonl").open(
    "w",
    encoding="utf-8"
) as f:

    for digest, (boxes, scores) in (
        best_predictions.items()
    ):

        f.write(
            json.dumps({
                "sha256": digest,

                "fold": int(
                    fold_map[digest]
                ),

                "boxes": boxes.tolist(),

                "scores": scores.tolist(),

                "coordinate_frame":
                    "NORMALIZED_XYXY"
            }) + "\n"
        )


# ==================================================
# Missing anatomy fallback verification.
# ==================================================

missing_images = []

for digest in eligible:

    diagnostic = read_json(
        INF / "diagnostics"
        / f"{digest}.json"
    )

    if not diagnostic["anatomy_available"]:

        missing_images.append(digest)

assert len(missing_images) == 1

for digest in missing_images:

    # Compare against an anatomy-free WBF using
    # identical geometry settings.

    reference = fuse_anatomy(
        candidate_cache[digest],
        "P0_BASELINE",
        "ANATOMY_IOU",
        0.0,
        "MULTIPLICATIVE",
        best_config["fusion_iou"]
    )

    candidate = best_predictions[digest]

    assert np.allclose(
        reference[0],
        candidate[0],
        atol=1e-10,
        rtol=0
    )

    assert np.allclose(
        reference[1],
        candidate[1],
        atol=1e-10,
        rtol=0
    )


# ==================================================
# Summaries
# ==================================================

columns = [
    "profile",
    "anatomy_feature",
    "mode",
    "alpha",
    "fusion_iou",
    "mAP50",
    "mAP75",
    "mAP50_95",
    "mean_top1_iou",
    "mean_oracle_iou"
]

print("\nBEST BY PRE-FUSION PROFILE")

print(
    best_profiles[columns]
    .round(4)
    .to_string(index=False)
)

print("\nBEST BY ANATOMY FEATURE")

print(
    best_features[columns]
    .round(4)
    .to_string(index=False)
)

print("\nBEST GEOMETRY SENSITIVITY")

print(
    sensitivity.sort_values(
        "mAP50_95",
        ascending=False
    )[columns]
    .head(8)
    .round(4)
    .to_string(index=False)
)

post = post_report[
    "best_fixed_configuration"
]

comparison = pd.DataFrame([
    {
        "method": "BASELINE",
        **baseline
    },
    {
        **post,
        "method": "POST_FUSION"
    },
    {
        **best_config,
        "method": "BEST_PRE_FUSION_SEARCH"
    }
])

print("\nBASELINE VS POST VS PRE")

print(
    comparison[[
        "method",
        "mAP50",
        "mAP75",
        "mAP50_95",
        "mean_top1_iou",
        "mean_oracle_iou",
        "output_boxes"
    ]].round(5).to_string(index=False)
)

best_no_anatomy = sensitivity[
    sensitivity.profile == "P0_BASELINE"
].sort_values(
    "mAP50_95",
    ascending=False
).iloc[0]

all_search = pd.concat(
    [results, sensitivity],
    ignore_index=True
)

best_anatomy_only = all_search[
    all_search.profile != "P0_BASELINE"
].sort_values(
    "mAP50_95",
    ascending=False
).iloc[0]

report = {
    "status": "PRE_FUSION_ANATOMY_COMPLETE",

    "group": group,

    "images": len(valid),

    "positive_images":
        int(valid.label.astype(int).sum()),

    "models": MEMBERS,

    "admitted_candidates": sum(
        len(v)
        for v in candidate_cache.values()
    ),

    "fixed_configurations":
        len(results),

    "geometry_sensitivity_evaluations":
        len(sensitivity),

    "total_evaluations":
        len(results) + len(sensitivity),

    "baseline_mAP50_95":
        baseline["mAP50_95"],

    "post_fusion_mAP50_95":
        post["mAP50_95"],

    "best_configuration":
        best_config,

    "best_anatomy_configuration":
        json.loads(best_anatomy_only.to_json()),

    "best_anatomy_free_geometry_control":
        json.loads(best_no_anatomy.to_json()),

    "gain_over_baseline_percentage_points":
        100 * (
            best_score
            - baseline["mAP50_95"]
        ),

    "gain_over_best_anatomy_free_control_pp":
        100 * (
            float(best_anatomy_only.mAP50_95)
            - float(best_no_anatomy.mAP50_95)
        ),

    "control_pass": True,

    "missing_anatomy_fallback_pass": True,

    "individual_candidate_admission_modified":
        False,

    "bbox_geometry_can_change": True,

    "hard_anatomy_filter_used": False,

    "individual_zone_preference_used": False,

    "configuration_selection_on_valid": True,

    "final_component_frozen": False,

    "test_images_used": False,

    "new_gpu_inference": False,

    "new_neural_network_training": False,

    "validation_lock_sha256":
        lock_hash,

    "runtime_seconds":
        time.perf_counter() - started
}

(OUT / "pre_fusion_anatomy_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

