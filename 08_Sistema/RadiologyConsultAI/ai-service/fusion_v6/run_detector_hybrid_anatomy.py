import json
import time
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.special import expit, logit
from scipy.ndimage import distance_transform_edt

EXP = Path(__file__).resolve().parent

DET = EXP / "results/detector_mix_v1"
ANA = DET / "anatomy_integration"

VALID = ANA / "validation_final"
INF = ANA / "inference"
BASE = ANA / "baseline_evaluation"
POST = ANA / "post_fusion_anatomy"
PRE = ANA / "pre_fusion_anatomy"

OUT = ANA / "hybrid_anatomy"
OUT.mkdir(parents=True, exist_ok=True)

EPS = 1e-6

started = time.perf_counter()

print("=" * 90)
print("DETECTOR MIX - HYBRID PRE/POST ANATOMY")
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
# Verify frozen experiment inputs.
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

metadata = valid.set_index(
    "sha256"
).to_dict("index")

base_report = read_json(
    BASE / "clean_baseline_report.json"
)

post_report = read_json(
    POST / "post_fusion_anatomy_report.json"
)

pre_report = read_json(
    PRE / "pre_fusion_anatomy_report.json"
)

inf_report = read_json(
    INF / "anatomy_inference_report.json"
)

for report in [
    base_report,
    post_report,
    pre_report,
    inf_report
]:

    assert (
        report["validation_lock_sha256"]
        == lock_hash
    )

assert pre_report["status"] == (
    "PRE_FUSION_ANATOMY_COMPLETE"
)

assert post_report["status"] == (
    "POST_FUSION_ANATOMY_COMPLETE"
)

print("Frozen inputs: PASS")
print("Images:", len(valid))
print("Positive:", valid.label.astype(int).sum())


# ==================================================
# Reuse verified Pre-Fusion implementation.
#
# Stop before configuration search.
# ==================================================

source_path = (
    EXP / "run_detector_pre_fusion_anatomy.py"
)

source = source_path.read_text(
    encoding="utf-8-sig"
)

marker = "# Exact baseline reproduction."

assert marker in source

prefix = source.split(marker, 1)[0]

# Redirect intermediate output directories.

prefix = prefix.replace(
    'OUT = ANA / "pre_fusion_anatomy"',
    'OUT = ANA / "hybrid_anatomy"'
)

prefix = prefix.replace(
    '"anatomy_integration/pre_fusion_anatomy"',
    '"anatomy_integration/hybrid_anatomy"'
)

namespace = {
    "__file__": str(source_path),
    "__name__": "hybrid_anatomy_base"
}

exec(
    compile(
        prefix,
        str(source_path),
        "exec"
    ),
    namespace
)

generate = namespace["generate"]
evaluate = namespace["evaluate"]

assert set(
    namespace["candidate_cache"]
) == eligible

assert len(namespace["MEMBERS"]) == 4


# ==================================================
# Fixed candidate profiles from previous searches.
# ==================================================

profiles = {
    "H0_BASELINE_020": {
        "profile": "P0_BASELINE",
        "feature_name": "ANATOMY_IOU",
        "alpha": 0.0,
        "mode": "MULTIPLICATIVE",
        "fusion_iou": 0.20
    },

    "H1_BASELINE_015": {
        "profile": "P0_BASELINE",
        "feature_name": "ANATOMY_IOU",
        "alpha": 0.0,
        "mode": "MULTIPLICATIVE",
        "fusion_iou": 0.15
    },

    "H2_PRE_RANKING": {
        "profile": "P1_RANKING",
        "feature_name": "ANATOMY_IOU_X2",
        "alpha": 0.75,
        "mode": "LOGIT",
        "fusion_iou": 0.15
    },

    "H3_PRE_RANK_COORD": {
        "profile": "P4_RANK_COORD",
        "feature_name": "ANATOMY_IOU_X2",
        "alpha": 0.75,
        "mode": "LOGIT",
        "fusion_iou": 0.20
    },

    "H4_PRE_COORD": {
        "profile": "P2_COORDINATES",
        "feature_name": "IOU_DILATED",
        "alpha": 0.75,
        "mode": "MULTIPLICATIVE",
        "fusion_iou": 0.20
    }
}

base_predictions = {}
base_metrics = {}

print("\nPRE-FUSION PROFILE REPRODUCTION")

for profile, config in profiles.items():

    predictions = generate(**config)

    assert set(predictions) == eligible

    metrics = evaluate(predictions)

    base_predictions[profile] = predictions
    base_metrics[profile] = metrics

    print(
        f"{profile}: "
        f"mAP50-95={metrics['mAP50_95']:.8f}"
        f" | Top1={metrics['mean_top1_iou']:.6f}"
        f" | Oracle={metrics['mean_oracle_iou']:.6f}"
    )

expected_base = base_report[
    "control_detector_mix"
]["mAP50_95"]

expected_pre = pre_report[
    "best_configuration"
]["mAP50_95"]

expected_control015 = pre_report[
    "best_anatomy_free_geometry_control"
]["mAP50_95"]

assert abs(
    base_metrics["H0_BASELINE_020"]["mAP50_95"]
    - expected_base
) <= 1e-6

assert abs(
    base_metrics["H1_BASELINE_015"]["mAP50_95"]
    - expected_control015
) <= 1e-6

assert abs(
    base_metrics["H2_PRE_RANKING"]["mAP50_95"]
    - expected_pre
) <= 1e-6

print("Control reproduction: PASS")


# ==================================================
# Geometry helper functions.
# ==================================================

def integral_image(array):

    result = np.zeros(
        (
            array.shape[0] + 1,
            array.shape[1] + 1
        ),
        dtype=np.float64
    )

    result[1:, 1:] = (
        np.asarray(
            array,
            dtype=np.float64
        )
        .cumsum(axis=0)
        .cumsum(axis=1)
    )

    return result


def region_sum(ii, x1, y1, x2, y2):

    return float(
        ii[y2, x2]
        - ii[y1, x2]
        - ii[y2, x1]
        + ii[y1, x1]
    )


def pixel_box(box, width, height):

    x1 = int(
        np.floor(box[0] * width)
    )

    y1 = int(
        np.floor(box[1] * height)
    )

    x2 = int(
        np.ceil(box[2] * width)
    )

    y2 = int(
        np.ceil(box[3] * height)
    )

    x1 = int(np.clip(
        x1, 0, width - 1
    ))

    y1 = int(np.clip(
        y1, 0, height - 1
    ))

    x2 = int(np.clip(
        x2, x1 + 1, width
    ))

    y2 = int(np.clip(
        y2, y1 + 1, height
    ))

    return x1, y1, x2, y2


# ==================================================
# Recalculate anatomy features for newly fused boxes.
# ==================================================

feature_cache = {
    profile: {}
    for profile in profiles
}

feature_records = []

missing_images = []

for index, digest in enumerate(
    sorted(eligible), 1
):

    row = metadata[digest]

    diagnostic = read_json(
        INF / "diagnostics"
        / f"{digest}.json"
    )

    mask_path = (
        INF / "masks"
        / f"{digest}.npz"
    )

    assert diagnostic["status"] == "COMPLETE"

    assert diagnostic["sha256"] == digest

    assert (
        diagnostic["component_sha256"]
        == inf_report["anatomy_component_sha256"]
    )

    assert (
        diagnostic["validation_lock_sha256"]
        == lock_hash
    )

    assert (
        sha256_file(mask_path)
        == diagnostic["mask_file_sha256"]
    )

    with np.load(
        mask_path,
        allow_pickle=False
    ) as cached:

        masks = cached["masks"].astype(bool)

        union = cached[
            "union_mask"
        ].astype(bool)

        votes = cached["vote_maps"].astype(
            np.float32
        )

    width = int(row["width"])
    height = int(row["height"])

    assert masks.shape == (
        3, height, width
    )

    assert union.shape == (
        height, width
    )

    assert votes.shape == masks.shape

    assert np.array_equal(
        union,
        masks.any(axis=0)
    )

    assert np.isfinite(votes).all()

    available = bool(union.any())

    assert available == bool(
        diagnostic["anatomy_available"]
    )

    if available:

        diagonal = np.hypot(
            width, height
        )

        distance = distance_transform_edt(
            ~union
        )

        vote_max = np.clip(
            votes.max(axis=0),
            0, 1
        )

        union_area = float(
            union.sum()
        )

        tables = {
            "union":
                integral_image(union),

            "accepted_vote":
                integral_image(
                    vote_max * union
                ),

            "dilated02":
                integral_image(
                    distance <= 0.02 * diagonal
                )
        }

    else:

        missing_images.append(digest)

    for profile, predictions in (
        base_predictions.items()
    ):

        boxes, raw_scores = predictions[digest]

        records = []

        for box_index, box in enumerate(boxes):

            if not available:

                values = {
                    "anatomy_iou": 0.0,
                    "anatomy_iou_x2": 0.0,
                    "dilated02": 0.0,
                    "distance_score": 0.0,
                    "agreement": 0.0,
                    "iou_distance": 0.0
                }

            else:

                x1, y1, x2, y2 = pixel_box(
                    box, width, height
                )

                area = float(
                    (x2 - x1) * (y2 - y1)
                )

                overlap = region_sum(
                    tables["union"],
                    x1, y1, x2, y2
                )

                anatomy_iou = (
                    overlap / max(
                        area + union_area - overlap,
                        EPS
                    )
                )

                anatomy_iou_x2 = min(
                    2 * anatomy_iou,
                    1.0
                )

                dilated02 = (
                    region_sum(
                        tables["dilated02"],
                        x1, y1, x2, y2
                    ) / area
                )

                cx = int(np.clip(
                    (box[0] + box[2])
                    * width / 2,
                    0, width - 1
                ))

                cy = int(np.clip(
                    (box[1] + box[3])
                    * height / 2,
                    0, height - 1
                ))

                distance_score = float(
                    np.exp(
                        -distance[cy, cx]
                        / diagonal
                        / 0.05
                    )
                )

                agreement = (
                    region_sum(
                        tables["accepted_vote"],
                        x1, y1, x2, y2
                    )
                    / max(overlap, EPS)
                )

                values = {
                    "anatomy_iou":
                        anatomy_iou,

                    "anatomy_iou_x2":
                        anatomy_iou_x2,

                    "dilated02":
                        dilated02,

                    "distance_score":
                        distance_score,

                    "agreement":
                        agreement,

                    "iou_distance":
                        0.5 * anatomy_iou_x2
                        + 0.5 * distance_score
                }

                values = {
                    key: float(np.clip(
                        value, 0, 1
                    ))
                    for key, value in values.items()
                }

            records.append(values)

            feature_records.append({
                "profile": profile,

                "sha256": digest,

                "box_index": box_index,

                "anatomy_available":
                    available,

                "confidence":
                    float(raw_scores[box_index]),

                "x1": float(box[0]),
                "y1": float(box[1]),
                "x2": float(box[2]),
                "y2": float(box[3]),

                **values
            })

        names = [
            "anatomy_iou",
            "anatomy_iou_x2",
            "dilated02",
            "distance_score",
            "agreement",
            "iou_distance"
        ]

        feature_cache[profile][digest] = {
            "available": available,

            **{
                name: np.asarray(
                    [r[name] for r in records],
                    dtype=float
                )

                for name in names
            }
        }

    if (
        index % 25 == 0
        or index == len(eligible)
    ):

        print(
            f"Anatomy features: "
            f"{index}/{len(eligible)}",
            flush=True
        )

assert len(missing_images) == 1

feature_frame = pd.DataFrame(
    feature_records
)

feature_frame.to_csv(
    OUT / "hybrid_bbox_anatomy_features.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nRecalculated BBox features:", len(feature_frame))


# ==================================================
# Post-Fusion configurations.
# ==================================================

post_configs = [
    {
        "feature": "NONE",
        "mode": "NONE",
        "alpha": 0.0
    }
]

for feature, mode, alphas in [
    (
        "anatomy_iou",
        "LOGIT",
        [0.05, 0.10, 0.20, 0.30]
    ),

    (
        "anatomy_iou",
        "MULTIPLICATIVE",
        [0.05, 0.10, 0.20]
    ),

    (
        "anatomy_iou_x2",
        "LOGIT",
        [0.05, 0.10, 0.20]
    ),

    (
        "iou_distance",
        "ADAPTIVE",
        [0.05, 0.10, 0.20]
    ),

    (
        "dilated02",
        "ADAPTIVE",
        [0.05, 0.10, 0.20]
    )
]:

    for alpha in alphas:

        post_configs.append({
            "feature": feature,
            "mode": mode,
            "alpha": alpha
        })


def post_rescore(profile, config):

    predictions = {}

    for digest, (boxes, raw) in (
        base_predictions[profile].items()
    ):

        anatomy = feature_cache[
            profile
        ][digest]

        if (
            config["mode"] == "NONE"
            or not anatomy["available"]
            or len(raw) == 0
        ):

            predictions[digest] = (
                boxes.copy(),
                raw.copy()
            )

            continue

        a = anatomy[
            config["feature"]
        ]

        alpha = config["alpha"]
        mode = config["mode"]

        if mode == "LOGIT":

            scores = expit(
                logit(
                    np.clip(
                        raw, EPS, 1 - EPS
                    )
                )
                + alpha * (2 * a - 1)
            )

        elif mode == "MULTIPLICATIVE":

            scores = raw * (
                1 - alpha + alpha * a
            )

        elif mode == "ADAPTIVE":

            effective_alpha = (
                alpha * anatomy["agreement"]
            )

            scores = raw * (
                1 - effective_alpha
                + effective_alpha * a
            )

        else:

            raise ValueError(mode)

        scores = np.clip(
            scores, 0, 1
        )

        assert np.isfinite(scores).all()

        order = np.argsort(
            -scores, kind="stable"
        )

        predictions[digest] = (
            boxes[order].copy(),
            scores[order].copy()
        )

    return predictions


# ==================================================
# Limited hybrid configuration search.
# ==================================================

results = []

prediction_cache = {}

print("\nHYBRID CONFIGURATION SEARCH")

for profile in profiles:

    current = []

    for post_index, config in enumerate(
        post_configs
    ):

        predictions = post_rescore(
            profile,
            config
        )

        metrics = evaluate(
            predictions
        )

        assert metrics["output_boxes"] == (
            base_metrics[profile]["output_boxes"]
        )

        assert abs(
            metrics["mean_oracle_iou"]
            - base_metrics[profile]["mean_oracle_iou"]
        ) <= 1e-8

        for digest in missing_images:

            reference = base_predictions[
                profile
            ][digest]

            candidate = predictions[digest]

            assert np.array_equal(
                reference[0],
                candidate[0]
            )

            assert np.array_equal(
                reference[1],
                candidate[1]
            )

        method = (
            f"{profile}__POST_{post_index:02d}"
        )

        row = {
            "method": method,

            "pre_profile": profile,

            "pre_method":
                profiles[profile]["profile"],

            "pre_feature":
                profiles[profile]["feature_name"],

            "pre_alpha":
                profiles[profile]["alpha"],

            "pre_mode":
                profiles[profile]["mode"],

            "fusion_iou":
                profiles[profile]["fusion_iou"],

            "post_feature":
                config["feature"],

            "post_mode":
                config["mode"],

            "post_alpha":
                config["alpha"],

            **metrics
        }

        results.append(row)
        current.append(row)

        prediction_cache[method] = predictions

    frame = pd.DataFrame(current)

    best = frame.loc[
        frame.mAP50_95.idxmax()
    ]

    print(
        f"{profile}: "
        f"{best.post_feature}"
        f" | {best.post_mode}"
        f" | alpha={best.post_alpha:.2f}"
        f" | mAP50-95={best.mAP50_95:.5f}",
        flush=True
    )


# ==================================================
# Result selection and reproduction checks.
# ==================================================

results = pd.DataFrame(results)

assert len(results) == 85

results = results.sort_values(
    "mAP50_95",
    ascending=False
)

results.to_csv(
    OUT / "hybrid_anatomy_results.csv",
    index=False,
    encoding="utf-8-sig"
)

# Reproduce previously selected Post-Fusion result.

post_control = results[
    (
        results.pre_profile
        == "H0_BASELINE_020"
    )
    & (
        results.post_feature
        == "anatomy_iou"
    )
    & (
        results.post_mode
        == "LOGIT"
    )
    & np.isclose(
        results.post_alpha,
        0.20
    )
].iloc[0]

assert abs(
    post_control.mAP50_95
    - post_report[
        "best_fixed_configuration"
    ]["mAP50_95"]
) <= 1e-6

print("\nPrevious Post-Fusion reproduction: PASS")

best = results.iloc[0]

best_by_profile = results.groupby(
    "pre_profile",
    sort=False
).head(1)

best_by_profile.to_csv(
    OUT / "best_by_pre_profile.csv",
    index=False,
    encoding="utf-8-sig"
)

best_hybrid = results[
    results.pre_method.ne("P0_BASELINE")
    & results.post_mode.ne("NONE")
].iloc[0]

best_pre_only = results[
    results.pre_method.ne("P0_BASELINE")
    & results.post_mode.eq("NONE")
].iloc[0]

best_post_only = results[
    results.pre_method.eq("P0_BASELINE")
    & results.post_mode.ne("NONE")
].iloc[0]

best_no_anatomy = results[
    results.pre_method.eq("P0_BASELINE")
    & results.post_mode.eq("NONE")
].iloc[0]

selected = {
    "BEST_OVERALL": best,

    "BEST_HYBRID": best_hybrid,

    "BEST_PRE_ONLY": best_pre_only,

    "BEST_POST_ONLY": best_post_only,

    "BEST_NO_ANATOMY": best_no_anatomy
}


# ==================================================
# Save candidates for later paired statistical tests.
# ==================================================

candidate_configs = {}

for name, row in selected.items():

    config = json.loads(
        row.to_json()
    )

    candidate_configs[name] = config

    predictions = prediction_cache[
        row.method
    ]

    with (
        OUT / f"{name}_predictions.jsonl"
    ).open(
        "w", encoding="utf-8"
    ) as f:

        for digest, (boxes, scores) in (
            predictions.items()
        ):

            f.write(
                json.dumps({
                    "sha256": digest,

                    "fold": int(
                        metadata[digest]["fold"]
                    ),

                    "boxes": boxes.tolist(),

                    "scores": scores.tolist(),

                    "coordinate_frame":
                        "NORMALIZED_XYXY"
                }) + "\n"
            )

(OUT / "selected_configurations.json").write_text(
    json.dumps(
        candidate_configs,
        indent=2
    ),
    encoding="utf-8"
)

(OUT / "best_configuration.json").write_text(
    json.dumps(
        candidate_configs["BEST_OVERALL"],
        indent=2
    ),
    encoding="utf-8"
)


# ==================================================
# Summary tables.
# ==================================================

columns = [
    "pre_profile",
    "post_feature",
    "post_mode",
    "post_alpha",
    "mAP50",
    "mAP75",
    "mAP50_95",
    "mean_top1_iou",
    "mean_oracle_iou"
]

print("\nBEST BY PRE-FUSION PROFILE")

print(
    best_by_profile[columns]
    .round(5)
    .to_string(index=False)
)

print("\nTOP 10 HYBRID CONFIGURATIONS")

print(
    results[columns]
    .head(10)
    .round(5)
    .to_string(index=False)
)

comparison = pd.DataFrame([
    {
        "candidate": name,
        **json.loads(row.to_json())
    }

    for name, row in selected.items()
])

comparison.to_csv(
    OUT / "selected_candidate_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nFINAL CANDIDATE COMPARISON")

print(
    comparison[[
        "candidate",
        "mAP50",
        "mAP75",
        "mAP50_95",
        "mean_top1_iou",
        "mean_oracle_iou"
    ]].round(5).to_string(index=False)
)


# ==================================================
# Per-fold descriptive stability.
#
# These are not independent nested model-selection
# estimates, because candidates were selected on
# the same VALID population.
# ==================================================

fold_records = []

for name, row in selected.items():

    predictions = prediction_cache[
        row.method
    ]

    for fold in sorted(
        valid.fold.unique()
    ):

        fold_sha = set(
            valid.loc[
                valid.fold == fold,
                "sha256"
            ]
        )

        subset = {
            digest: predictions[digest]
            for digest in sorted(fold_sha)
        }

        metrics = evaluate(subset)

        fold_records.append({
            "candidate": name,

            "fold": int(fold),

            "images": len(fold_sha),

            "positive": int(
                valid.loc[
                    valid.fold == fold,
                    "label"
                ].astype(int).sum()
            ),

            **metrics
        })

fold_results = pd.DataFrame(
    fold_records
)

fold_results.to_csv(
    OUT / "selected_candidate_fold_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nFOLD MAP50-95 COMPARISON")

print(
    fold_results.pivot(
        index="fold",
        columns="candidate",
        values="mAP50_95"
    ).round(5).to_string()
)


# ==================================================
# Final report.
# ==================================================

report = {
    "status": "HYBRID_ANATOMY_COMPLETE",

    "group": group,

    "images": len(valid),

    "positive_images":
        int(valid.label.astype(int).sum()),

    "pre_profiles": len(profiles),

    "post_configurations_per_profile":
        len(post_configs),

    "total_evaluations": len(results),

    "recalculated_bbox_feature_records":
        len(feature_frame),

    "baseline_mAP50_95":
        float(expected_base),

    "previous_pre_fusion_mAP50_95":
        float(expected_pre),

    "selected_configurations":
        candidate_configs,

    "best_overall_gain_vs_original_pp":
        100 * (
            float(best.mAP50_95)
            - float(expected_base)
        ),

    "best_hybrid_gain_vs_pre_only_pp":
        100 * (
            float(best_hybrid.mAP50_95)
            - float(best_pre_only.mAP50_95)
        ),

    "best_overall_gain_vs_anatomy_free_pp":
        100 * (
            float(best.mAP50_95)
            - float(best_no_anatomy.mAP50_95)
        ),

    "hybrid_features_recalculated": True,

    "control_reproduction_pass": True,

    "previous_post_reproduction_pass": True,

    "missing_anatomy_fallback_pass": True,

    "post_fusion_oracle_preserved": True,

    "hard_anatomy_filter_used": False,

    "configuration_selection_on_valid": True,

    "fully_nested_evaluation": False,

    "final_component_frozen": False,

    "test_images_used": False,

    "new_gpu_inference": False,

    "new_neural_network_training": False,

    "validation_lock_sha256": lock_hash,

    "runtime_seconds":
        time.perf_counter() - started
}

(OUT / "hybrid_anatomy_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

