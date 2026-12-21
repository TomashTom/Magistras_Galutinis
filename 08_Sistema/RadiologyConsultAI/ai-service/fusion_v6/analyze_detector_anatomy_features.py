import json
import time
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.ndimage import distance_transform_edt
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import spearmanr

EXP = Path(__file__).resolve().parent

DET = EXP / "results/detector_mix_v1"
ANA = DET / "anatomy_integration"

VALID = ANA / "validation_final"
INF = ANA / "inference"
BASE = ANA / "baseline_evaluation"

OUT = ANA / "feature_analysis"
OUT.mkdir(parents=True, exist_ok=True)

EPS = 1e-8

started = time.perf_counter()

print("=" * 90)
print("DETECTOR + ANATOMY - FEATURE ANALYSIS")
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
# Verify frozen validation and anatomy cache.
# ==================================================

lock_path = VALID / "_FROZEN.json"

lock = read_json(lock_path)

assert lock["status"] == "FROZEN"

lock_hash = sha256_file(lock_path)

group = lock["primary_group"]
config = lock["groups"][group]

valid_path = Path(config["path"])

assert sha256_file(valid_path) == config["sha256"]

valid = pd.read_csv(
    valid_path,
    dtype={"sha256": str}
)

assert len(valid) == 154
assert valid.class_id.astype(int).sum() == 46

valid_map = valid.set_index(
    "sha256"
).to_dict("index")

eligible = set(valid.sha256)

inference_report = read_json(
    INF / "anatomy_inference_report.json"
)

assert (
    inference_report["status"]
    == "ANATOMY_MIX_INFERENCE_COMPLETE"
)

assert (
    inference_report["validation_lock_sha256"]
    == lock_hash
)

component_hash = inference_report[
    "anatomy_component_sha256"
]

baseline_report = read_json(
    BASE / "clean_baseline_report.json"
)

assert (
    baseline_report["validation_lock_sha256"]
    == lock_hash
)

print("Frozen validation integrity: PASS")
print("Anatomy cache provenance: PASS")
print("Images:", len(valid))
print("Positive:", valid.class_id.astype(int).sum())


# ==================================================
# Load individual detector predictions.
# ==================================================

data = pd.read_csv(
    DET / "confidence_calibration"
    / "box_calibration_dataset.csv",
    dtype={"sha256": str}
)

data = data[
    data.sha256.isin(eligible)
].copy()

assert len(data) == 51680
assert data.model_id.nunique() == 24

assert not data.duplicated([
    "model_id", "sha256", "rank"
]).any()

predictions = {}

for digest, frame in data.groupby("sha256"):

    entries = []

    for row in frame.itertuples(index=False):

        entries.append({
            "model_id": row.model_id,
            "method_type": "INDIVIDUAL",
            "rank": int(row.rank),

            "box": np.array([
                row.x1,
                row.y1,
                row.x2,
                row.y2
            ], dtype=float),

            "confidence": float(
                row.raw_confidence
            )
        })

    predictions[digest] = entries

print("Individual BBoxes:", len(data))


# ==================================================
# Load fused detector predictions.
# ==================================================

MIX_METHODS = [
    "BASELINE_WBF_H",
    "RELIABILITY_WBF_D",
    "OPTIMIZED_GEOMETRY_WBF_D"
]

mix_counts = {}

for model in MIX_METHODS:

    path = BASE / f"{model}_predictions.jsonl"

    seen = set()
    count = 0

    with path.open(encoding="utf-8") as f:

        for line in f:

            row = json.loads(line)

            digest = row["sha256"]

            assert digest in eligible
            assert digest not in seen

            assert (
                row["coordinate_frame"]
                == "NORMALIZED_XYXY"
            )

            seen.add(digest)

            boxes = np.asarray(
                row["boxes"],
                dtype=float
            ).reshape(-1, 4)

            scores = np.asarray(
                row["scores"],
                dtype=float
            )

            assert len(boxes) == len(scores)

            entries = predictions.setdefault(
                digest, []
            )

            order = np.argsort(
                -scores, kind="stable"
            )

            for rank, idx in enumerate(order, 1):

                entries.append({
                    "model_id": model,
                    "method_type": "FUSION",
                    "rank": rank,
                    "box": boxes[idx],
                    "confidence": float(
                        scores[idx]
                    )
                })

                count += 1

    assert seen == eligible

    mix_counts[model] = count

print("Fusion BBoxes:", mix_counts)


# ==================================================
# Geometry helpers
# ==================================================

def ground_truth(row):

    boxes = np.asarray(
        json.loads(
            row["evaluation_boxes_json"]
        ),
        dtype=float
    ).reshape(-1, 4)

    result = np.empty_like(boxes)

    if len(boxes):

        result[:, :2] = (
            boxes[:, :2]
            - boxes[:, 2:] / 2
        )

        result[:, 2:] = (
            boxes[:, :2]
            + boxes[:, 2:] / 2
        )

    return result


def maximum_iou(box, gt):

    if not len(gt):
        return 0.0

    left = np.maximum(
        box[:2], gt[:, :2]
    )

    right = np.minimum(
        box[2:], gt[:, 2:]
    )

    wh = np.maximum(
        right - left, 0
    )

    intersection = wh[:, 0] * wh[:, 1]

    area_box = np.prod(
        np.maximum(
            box[2:] - box[:2], 0
        )
    )

    area_gt = np.prod(
        np.maximum(
            gt[:, 2:] - gt[:, :2], 0
        ),
        axis=1
    )

    union = (
        area_box
        + area_gt
        - intersection
    )

    iou = np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection),
        where=union > 0
    )

    return float(iou.max())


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
            array, dtype=np.float64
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

    x1 = int(np.clip(x1, 0, width - 1))
    y1 = int(np.clip(y1, 0, height - 1))

    x2 = int(np.clip(x2, x1 + 1, width))
    y2 = int(np.clip(y2, y1 + 1, height))

    return x1, y1, x2, y2


# ==================================================
# Anatomy feature extraction.
# ==================================================

FEATURES = [
    "anatomy_overlap",
    "anatomy_iou",
    "center_inside",
    "center_distance_score",
    "dilated_overlap_01",
    "dilated_overlap_02",
    "dilated_overlap_05",
    "mean_anatomy_vote",
    "distal_overlap",
    "proximal_overlap",
    "shaft_overlap",
    "zone_dominance",
    "anatomy_agreement"
]

records = []
gt_records = []

missing_anatomy = 0

for index, digest in enumerate(
    sorted(eligible), 1
):

    metadata = valid_map[digest]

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
        == component_hash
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

        votes = cached[
            "vote_maps"
        ].astype(np.float32)

    height = int(metadata["height"])
    width = int(metadata["width"])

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

    assert diagnostic["zone_order"] == [
        "Distal", "Proximal", "Shaft"
    ]

    available = bool(union.any())

    assert available == bool(
        diagnostic["anatomy_available"]
    )

    if not available:
        missing_anatomy += 1

    gt = ground_truth(metadata)

    union_area = float(union.sum())

    diagonal = np.hypot(
        width, height
    )

    if available:

        distance = distance_transform_edt(
            ~union
        )

        vote_max = np.clip(
            votes.max(axis=0),
            0, 1
        )

        # Agreement is measured inside the
        # accepted anatomy region.

        accepted_vote = vote_max * union

        tables = {
            "union": integral_image(union),

            "distal": integral_image(masks[0]),

            "proximal": integral_image(masks[1]),

            "shaft": integral_image(masks[2]),

            "votes": integral_image(vote_max),

            "accepted_vote":
                integral_image(accepted_vote)
        }

        for suffix, fraction in [
            ("01", 0.01),
            ("02", 0.02),
            ("05", 0.05)
        ]:

            radius = fraction * diagonal

            tables[f"dilated_{suffix}"] = (
                integral_image(
                    distance <= radius
                )
            )

    def extract(box):

        if not available:

            result = {
                f: np.nan
                for f in FEATURES
            }

            result["center_distance"] = np.nan

            return result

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

        normalized_distance = (
            float(distance[cy, cx])
            / diagonal
        )

        zone_overlaps = []

        for zone in [
            "distal",
            "proximal",
            "shaft"
        ]:

            zone_overlaps.append(
                region_sum(
                    tables[zone],
                    x1, y1, x2, y2
                ) / area
            )

        result = {
            "anatomy_overlap":
                overlap / area,

            "anatomy_iou":
                overlap / max(
                    area + union_area - overlap,
                    EPS
                ),

            "center_inside":
                float(union[cy, cx]),

            "center_distance":
                normalized_distance,

            "center_distance_score":
                float(np.exp(
                    -normalized_distance / 0.05
                )),

            "mean_anatomy_vote":
                region_sum(
                    tables["votes"],
                    x1, y1, x2, y2
                ) / area,

            "distal_overlap":
                zone_overlaps[0],

            "proximal_overlap":
                zone_overlaps[1],

            "shaft_overlap":
                zone_overlaps[2],

            "zone_dominance":
                max(zone_overlaps),

            "anatomy_agreement":
                region_sum(
                    tables["accepted_vote"],
                    x1, y1, x2, y2
                ) / max(overlap, EPS)
        }

        for suffix in ["01", "02", "05"]:

            result[
                f"dilated_overlap_{suffix}"
            ] = (
                region_sum(
                    tables[f"dilated_{suffix}"],
                    x1, y1, x2, y2
                ) / area
            )

        return result

    # Ground truth coverage is diagnostic only.

    for gt_idx, box in enumerate(gt):

        gt_records.append({
            "sha256": digest,
            "gt_index": gt_idx,
            "anatomy_available": available,
            **extract(box)
        })

    # Extract anatomical features for every
    # individual and fused detector proposal.

    for item in predictions.get(digest, []):

        box = item["box"]

        assert np.isfinite(box).all()
        assert box[2] > box[0]
        assert box[3] > box[1]

        actual_iou = maximum_iou(
            box, gt
        )

        records.append({
            "sha256": digest,

            "fold": int(
                metadata["fold"]
            ),

            "patient_group":
                metadata["patient_group"],

            "image_label": int(
                metadata["class_id"]
            ),

            "model_id": item["model_id"],

            "method_type":
                item["method_type"],

            "rank": item["rank"],

            "confidence":
                item["confidence"],

            "x1": float(box[0]),
            "y1": float(box[1]),
            "x2": float(box[2]),
            "y2": float(box[3]),

            "actual_iou": actual_iou,

            "iou50": int(
                actual_iou >= 0.50
            ),

            "iou75": int(
                actual_iou >= 0.75
            ),

            "anatomy_available": available,

            **extract(box)
        })

    if (
        index % 25 == 0
        or index == len(eligible)
    ):

        print(
            f"Processed: {index}/{len(eligible)}",
            flush=True
        )


features = pd.DataFrame(records)

gt_features = pd.DataFrame(gt_records)

assert missing_anatomy == 1

expected = len(data) + sum(
    mix_counts.values()
)

assert len(features) == expected

assert not features.duplicated([
    "model_id", "sha256", "rank"
]).any()

features.to_csv(
    OUT / "all_detector_anatomy_features.csv",
    index=False,
    encoding="utf-8-sig"
)

gt_features.to_csv(
    OUT / "ground_truth_anatomy_features.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Verify reproduced baseline localization.
# ==================================================

MIX = "OPTIMIZED_GEOMETRY_WBF_D"

mix = features[
    features.model_id == MIX
].copy()

top1 = mix[
    (mix["rank"] == 1)
    & (mix.image_label == 1)
]

positive_images = valid.loc[
    valid.class_id.astype(int).eq(1),
    "sha256"
]

top1_iou = (
    top1.set_index("sha256")
    .actual_iou
    .reindex(
        positive_images,
        fill_value=0.0
    )
    .mean()
)

expected_iou = baseline_report[
    "control_detector_mix"
]["mean_top1_iou"]

assert abs(
    top1_iou - expected_iou
) < 1e-6

print("\nCONTROL REPRODUCTION")
print("Expected Top1 IoU:", expected_iou)
print("Actual Top1 IoU:", top1_iou)
print("Control: PASS")


# ==================================================
# Ground truth anatomy coverage.
# ==================================================

gt_available = gt_features[
    gt_features.anatomy_available
]

gt_summary = {
    "ground_truth_boxes": len(gt_features),

    "boxes_with_available_anatomy":
        len(gt_available),

    "mean_anatomy_overlap":
        float(
            gt_available.anatomy_overlap.mean()
        ),

    "median_anatomy_overlap":
        float(
            gt_available.anatomy_overlap.median()
        ),

    "center_inside_rate":
        float(
            gt_available.center_inside.mean()
        ),

    "mean_dilated_overlap_01":
        float(
            gt_available.dilated_overlap_01.mean()
        ),

    "mean_dilated_overlap_02":
        float(
            gt_available.dilated_overlap_02.mean()
        ),

    "mean_dilated_overlap_05":
        float(
            gt_available.dilated_overlap_05.mean()
        )
}

print("\nGROUND TRUTH ANATOMY COVERAGE")

print(json.dumps(gt_summary, indent=2))


# ==================================================
# Discrimination analysis.
#
# Each image receives equal total weight within
# each evaluated model/proposal subset.
# ==================================================

def image_weights(frame):

    counts = frame.groupby(
        "sha256"
    ).sha256.transform("size")

    return 1.0 / counts.to_numpy()


def discriminate(frame, subset_name):

    frame = frame[
        frame.anatomy_available
    ].copy()

    rows = []

    if len(frame) == 0:
        return rows

    weights = image_weights(frame)

    for target in ["iou50", "iou75"]:

        y = frame[target].to_numpy()

        if len(np.unique(y)) < 2:
            continue

        for feature in [
            "confidence"
        ] + FEATURES:

            x = frame[feature].to_numpy()

            assert np.isfinite(x).all()

            auc = roc_auc_score(
                y, x,
                sample_weight=weights
            )

            ap = average_precision_score(
                y, x,
                sample_weight=weights
            )

            if len(np.unique(x)) > 1:

                corr = spearmanr(
                    x,
                    frame.actual_iou.to_numpy()
                ).statistic

            else:

                corr = np.nan

            rows.append({
                "subset": subset_name,

                "target": target,
                "feature": feature,

                "boxes": len(frame),
                "images": frame.sha256.nunique(),

                "positive_boxes": int(y.sum()),

                "weighted_prevalence":
                    float(np.average(
                        y, weights=weights
                    )),

                "roc_auc": float(auc),

                "average_precision": float(ap),

                "spearman_iou_unweighted":
                    float(corr),

                "weighted_positive_mean":
                    float(np.average(
                        x[y == 1],
                        weights=weights[y == 1]
                    )),

                "weighted_negative_mean":
                    float(np.average(
                        x[y == 0],
                        weights=weights[y == 0]
                    ))
            })

    return rows


analysis_records = []

for model, frame in features.groupby(
    "model_id"
):

    for subset_name, subset in [
        ("ALL", frame),

        (
            "TOP10",
            frame[frame["rank"] <= 10]
        ),

        (
            "TOP1",
            frame[frame["rank"] == 1]
        ),

        (
            "TOP10_POSITIVE_IMAGES",
            frame[
                (frame["rank"] <= 10)
                & (frame.image_label == 1)
            ]
        )
    ]:

        analysis_records.extend(
            discriminate(
                subset,
                f"{model}__{subset_name}"
            )
        )

analysis = pd.DataFrame(
    analysis_records
)

analysis.to_csv(
    OUT / "feature_discrimination_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Main Detector MIX results.
# ==================================================

columns = [
    "feature",
    "roc_auc",
    "average_precision",
    "spearman_iou_unweighted",
    "weighted_positive_mean",
    "weighted_negative_mean"
]

main_results = analysis[
    analysis.subset.eq(
        MIX + "__TOP10"
    )
]

print("\nDETECTOR MIX - IOU50 FEATURE DISCRIMINATION")

print(
    main_results[
        main_results.target == "iou50"
    ][columns]
    .sort_values(
        "roc_auc", ascending=False
    )
    .round(4)
    .to_string(index=False)
)

print("\nDETECTOR MIX - IOU75 FEATURE DISCRIMINATION")

print(
    main_results[
        main_results.target == "iou75"
    ][columns]
    .sort_values(
        "roc_auc", ascending=False
    )
    .round(4)
    .to_string(index=False)
)

positive_only = analysis[
    analysis.subset.eq(
        MIX + "__TOP10_POSITIVE_IMAGES"
    )
]

print("\nDETECTOR MIX - POSITIVE IMAGES ONLY")

print(
    positive_only[
        positive_only.target == "iou50"
    ][columns]
    .sort_values(
        "roc_auc", ascending=False
    )
    .round(4)
    .to_string(index=False)
)


# ==================================================
# Individual model macro summary.
# ==================================================

individual_models = sorted(
    data.model_id.unique()
)

individual_subsets = {
    model + "__TOP10"
    for model in individual_models
}

individual_summary = (
    analysis[
        analysis.subset.isin(
            individual_subsets
        )
    ]
    .groupby(["target", "feature"])
    .agg(
        mean_roc_auc=("roc_auc", "mean"),

        mean_ap=(
            "average_precision", "mean"
        ),

        models=("subset", "nunique")
    )
    .reset_index()
)

individual_summary.to_csv(
    OUT / "individual_feature_macro_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Evaluate risk of hard anatomical filtering.
# ==================================================

risk_records = []

correct = mix[
    (mix.actual_iou >= 0.50)
    & mix.anatomy_available
].copy()

assert len(correct) > 0

all_correct_images = set(
    mix.loc[
        mix.actual_iou >= 0.50,
        "sha256"
    ]
)

for feature, thresholds in [
    (
        "anatomy_overlap",
        [0.05, 0.10, 0.20, 0.30, 0.50]
    ),

    (
        "center_inside",
        [0.50]
    ),

    (
        "dilated_overlap_02",
        [0.10, 0.30, 0.50]
    )
]:

    for threshold in thresholds:

        keep = (
            ~mix.anatomy_available
            | mix[feature].ge(threshold)
        )

        retained = mix[keep]

        remaining_images = set(
            retained.loc[
                retained.actual_iou >= 0.50,
                "sha256"
            ]
        )

        correct_removed = int(
            correct[feature].lt(
                threshold
            ).sum()
        )

        risk_records.append({
            "feature": feature,

            "threshold": threshold,

            "correct_boxes_removed":
                correct_removed,

            "correct_boxes_removed_pct":
                100 * correct_removed
                / len(correct),

            "positive_images_losing_all_correct_boxes":
                len(
                    all_correct_images
                    - remaining_images
                ),

            "all_boxes_removed": int(
                (~keep).sum()
            )
        })

risk = pd.DataFrame(
    risk_records
)

risk.to_csv(
    OUT / "hard_anatomy_filter_risk.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nHARD ANATOMY FILTER RISK")

print(
    risk.round(4)
    .to_string(index=False)
)


# ==================================================
# Final summary.
# ==================================================

best_features = {}

for target in ["iou50", "iou75"]:

    candidates = main_results[
        (main_results.target == target)
        & (
            main_results.feature
            != "confidence"
        )
    ].sort_values(
        "roc_auc",
        ascending=False
    )

    best = candidates.iloc[0]

    raw = main_results[
        (main_results.target == target)
        & (
            main_results.feature
            == "confidence"
        )
    ].iloc[0]

    best_features[target] = {
        "best_anatomy_feature":
            str(best.feature),

        "anatomy_feature_auc":
            float(best.roc_auc),

        "confidence_auc":
            float(raw.roc_auc),

        "anatomy_feature_ap":
            float(best.average_precision),

        "confidence_ap":
            float(raw.average_precision)
    }

report = {
    "status": "ANATOMY_FEATURE_ANALYSIS_COMPLETE",

    "group": group,

    "images": len(valid),

    "positive_images":
        int(valid.class_id.astype(int).sum()),

    "individual_models": 24,

    "fusion_methods": len(MIX_METHODS),

    "individual_boxes": len(data),

    "fusion_boxes": sum(
        mix_counts.values()
    ),

    "total_feature_records": len(features),

    "anatomy_features": len(FEATURES),

    "discrimination_metric_records":
        len(analysis),

    "images_without_anatomy":
        missing_anatomy,

    "control_reproduction_pass": True,

    "ground_truth_coverage":
        gt_summary,

    "best_anatomy_features":
        best_features,

    "image_balanced_discrimination": True,

    "ground_truth_used_only_for_analysis": True,

    "anatomy_scores_are_probabilities": False,

    "confidence_modified": False,

    "hard_filter_applied": False,

    "configuration_frozen": False,

    "test_images_used": False,

    "new_gpu_inference": False,

    "new_training": False,

    "runtime_seconds":
        time.perf_counter() - started
}

(OUT / "anatomy_feature_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

