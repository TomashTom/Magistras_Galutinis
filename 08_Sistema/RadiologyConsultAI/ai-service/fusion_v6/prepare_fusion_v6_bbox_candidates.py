import json
import hashlib
import time

from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent

FUSION = EXP / "results/fusion_v6"

PREP = FUSION / "validation_preparation"

OUT = FUSION / "bbox_candidate_registry"

OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

print("=" * 90)
print("FUSION V6 - BBOX CANDIDATE REGISTRY")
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


def file_entry(path):

    return {
        "path": str(Path(path).resolve()),
        "sha256": sha256_file(path)
    }


# ==================================================
# Verify Fusion validation preparation.
# ==================================================

preparation_path = (
    PREP / "fusion_validation_preparation_report.json"
)

prep = read_json(preparation_path)

assert prep["status"] == (
    "FUSION_V6_VALIDATION_PREPARED"
)

assert prep["test_images_used"] is False

assert prep["detector_frozen_artifact_hashes_verified"]

assert prep["protected_test_exact_overlap"] == 0

for name, entry in prep["frozen_components"].items():

    assert sha256_file(entry["path"]) == (
        entry["sha256"]
    ), name

    assert read_json(entry["path"])["status"] == "FROZEN"

print("Frozen components: PASS")


def verified_csv(entry):

    assert sha256_file(entry["path"]) == (
        entry["sha256"]
    )

    return pd.read_csv(
        entry["path"],
        dtype={"sha256": str}
    )


valid = verified_csv(
    prep["validation_manifest"]
)

registry = verified_csv(
    prep["detector_prediction_registry"]
)

assert len(valid) == 154
assert valid.sha256.is_unique

assert valid.label.eq(1).sum() == 46
assert valid.label.eq(0).sum() == 108

assert len(registry) == 9

DIGESTS = set(valid.sha256)

print("Validation manifest: PASS")
print("Detector registry: PASS")


# ==================================================
# Detector model identifiers.
# ==================================================

INDIVIDUAL = prep["detector_individual_models"]

FUSED = prep["detector_fused_methods"]

HYBRID = "MIX_FULL_HYBRID"

assert len(INDIVIDUAL) == 4
assert len(FUSED) == 5

assert HYBRID in FUSED


# ==================================================
# Geometry utilities.
# ==================================================

def xywh_to_xyxy(boxes):

    boxes = np.asarray(
        boxes,
        dtype=np.float64
    ).reshape(-1, 4)

    if len(boxes) == 0:

        return np.empty(
            (0, 4),
            dtype=np.float64
        )

    x, y, w, h = boxes.T

    result = np.stack([

        x - w / 2,
        y - h / 2,
        x + w / 2,
        y + h / 2

    ], axis=1)

    return np.clip(
        result, 0, 1
    )


def iou_matrix(a, b):

    a = np.asarray(
        a,
        dtype=np.float64
    ).reshape(-1, 4)

    b = np.asarray(
        b,
        dtype=np.float64
    ).reshape(-1, 4)

    if not len(a) or not len(b):

        return np.zeros(
            (len(a), len(b)),
            dtype=np.float64
        )

    x1 = np.maximum(
        a[:, None, 0],
        b[None, :, 0]
    )

    y1 = np.maximum(
        a[:, None, 1],
        b[None, :, 1]
    )

    x2 = np.minimum(
        a[:, None, 2],
        b[None, :, 2]
    )

    y2 = np.minimum(
        a[:, None, 3],
        b[None, :, 3]
    )

    intersection = (

        np.maximum(x2-x1, 0)

        * np.maximum(y2-y1, 0)
    )

    area_a = (

        (a[:, 2]-a[:, 0])

        * (a[:, 3]-a[:, 1])
    )

    area_b = (

        (b[:, 2]-b[:, 0])

        * (b[:, 3]-b[:, 1])
    )

    union = (

        area_a[:, None]

        + area_b[None, :]

        - intersection
    )

    return np.divide(

        intersection,

        union,

        out=np.zeros_like(intersection),

        where=union > 0
    )


# ==================================================
# Load ground truth.
#
# Used ONLY for evaluation, never candidate creation.
# ==================================================

truth = {}

for row in valid.itertuples(index=False):

    if int(row.label) == 1:

        boxes = xywh_to_xyxy(

            json.loads(
                row.evaluation_boxes_json
            )
        )

        assert len(boxes) > 0

        assert np.isfinite(boxes).all()

        assert (
            boxes[:, 2] > boxes[:, 0]
        ).all()

        assert (
            boxes[:, 3] > boxes[:, 1]
        ).all()

    else:

        boxes = np.empty(
            (0, 4),
            dtype=np.float64
        )

    truth[row.sha256] = boxes

print(
    "Positive GT boxes:",
    sum(len(x) for x in truth.values())
)


# ==================================================
# Load frozen detector predictions.
# ==================================================

detector_lock = read_json(

    prep["frozen_components"]["detector"]["path"]
)

predictions = {}

all_records = []

invalid_boxes = 0

for item in registry.itertuples(index=False):

    path = Path(item.path)

    assert sha256_file(path) == item.sha256

    model = item.model

    prediction_type = item.prediction_type

    prefix = (

        "live_individual_"

        if prediction_type == "INDIVIDUAL"

        else "live_fused_"
    )

    frozen = detector_lock["artifact_hashes"][

        prefix + model
    ]

    assert sha256_file(path) == frozen["sha256"]

    model_predictions = {}

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as f:

        for line in f:

            if not line.strip():
                continue

            record = json.loads(line)

            digest = record["sha256"]

            assert digest in DIGESTS

            assert digest not in model_predictions

            assert record["coordinate_frame"] == (
                "NORMALIZED_XYXY"
            )

            if prediction_type == "INDIVIDUAL":

                assert record["model_id"] == model

            boxes = np.asarray(

                record["boxes"],

                dtype=np.float64

            ).reshape(-1, 4)

            scores = np.asarray(

                record["scores"],

                dtype=np.float64
            ).reshape(-1)

            assert len(boxes) == len(scores)

            assert np.isfinite(boxes).all()

            assert np.isfinite(scores).all()

            assert (
                (boxes >= -1e-6)
                & (boxes <= 1.000001)
            ).all()

            boxes = np.clip(
                boxes, 0, 1
            )

            usable = (

                (boxes[:, 2] > boxes[:, 0])

                &

                (boxes[:, 3] > boxes[:, 1])
            )

            invalid_boxes += int(
                (~usable).sum()
            )

            original_indices = np.arange(
                len(boxes)
            )[usable]

            boxes = boxes[usable]

            scores = scores[usable]

            order = np.argsort(

                -scores,

                kind="stable"
            )

            boxes = boxes[order]

            scores = scores[order]

            original_indices = (
                original_indices[order]
            )

            rows = []

            for rank, (box, score, original_index) in enumerate(

                zip(
                    boxes,
                    scores,
                    original_indices
                ),

                1
            ):

                candidate_id = (

                    digest

                    + "|||"

                    + model

                    + "|||"

                    + str(rank)
                )

                row = {

                    "candidate_id": candidate_id,

                    "sha256": digest,

                    "source_model": model,

                    "prediction_type": prediction_type,

                    "source_rank": rank,

                    "original_index": int(original_index),

                    "detector_score": float(score),

                    "x1": float(box[0]),

                    "y1": float(box[1]),

                    "x2": float(box[2]),

                    "y2": float(box[3]),

                    "box_area": float(

                        (box[2]-box[0])

                        * (box[3]-box[1])
                    )
                }

                rows.append(row)

                all_records.append(row)

            model_predictions[digest] = rows

    assert set(model_predictions) == DIGESTS

    predictions[model] = model_predictions

    print(

        f"{model:28s}"

        f" | images={len(model_predictions)}"

        f" | candidates="

        f"{sum(len(x) for x in model_predictions.values())}"
    )


assert len(predictions) == 9

candidates = pd.DataFrame(all_records)

assert candidates.candidate_id.is_unique

assert candidates.box_area.gt(0).all()

candidate_path = OUT / "all_bbox_candidates.csv"

candidates.to_csv(

    candidate_path,

    index=False,

    encoding="utf-8-sig"
)

print("\nCandidate geometry: PASS")

print("Degenerate boxes removed:", invalid_boxes)

print("Total valid candidates:", len(candidates))


# ==================================================
# Candidate pool construction.
#
# No ground-truth-dependent decisions.
# ==================================================

OTHER_MIX = [
    model for model in FUSED
    if model != HYBRID
]

POOL_SPECS = {

    "P01_HYBRID_TOP1": [
        (HYBRID, 1)
    ],

    "P02_HYBRID_TOP3": [
        (HYBRID, 3)
    ],

    "P03_HYBRID_TOP5": [
        (HYBRID, 5)
    ],

    "P04_HYBRID_TOP10": [
        (HYBRID, 10)
    ],

    "P05_INDIVIDUAL_TOP1": [
        (m, 1) for m in INDIVIDUAL
    ],

    "P06_INDIVIDUAL_TOP3": [
        (m, 3) for m in INDIVIDUAL
    ],

    "P07_INDIVIDUAL_TOP5": [
        (m, 5) for m in INDIVIDUAL
    ],

    "P08_HYBRID5_IND3": [

        (HYBRID, 5)

    ] + [
        (m, 3) for m in INDIVIDUAL
    ],

    "P09_HYBRID10_IND5": [

        (HYBRID, 10)

    ] + [
        (m, 5) for m in INDIVIDUAL
    ],

    "P10_HYBRID10_IND10": [

        (HYBRID, 10)

    ] + [
        (m, 10) for m in INDIVIDUAL
    ],

    "P11_HYBRID10_PRE5": [

        (HYBRID, 10),

        ("MIX_FULL_PRE", 5)
    ],

    "P12_HYBRID10_OTHER_MIX5": [

        (HYBRID, 10)

    ] + [
        (m, 5) for m in OTHER_MIX
    ],

    "P13_ALL_INDIVIDUAL_HYBRID": [

        (HYBRID, None)

    ] + [
        (m, None) for m in INDIVIDUAL
    ]
}


def make_pool(digest, specification):

    rows = []

    for model, top_k in specification:

        source = predictions[model][digest]

        selected = (

            source

            if top_k is None

            else source[:top_k]
        )

        rows.extend(selected)

    assert len({

        row["candidate_id"]

        for row in rows

    }) == len(rows)

    return rows


# ==================================================
# Candidate box duplication.
#
# Greedy IoU matching is descriptive only.
# Original candidates remain unchanged.
# ==================================================

def count_unique_boxes(boxes, threshold):

    if not len(boxes):
        return 0

    overlaps = iou_matrix(
        boxes, boxes
    )

    selected = []

    for index in range(len(boxes)):

        if selected:

            if (

                overlaps[index, selected]

                >= threshold

            ).any():

                continue

        selected.append(index)

    return len(selected)


# ==================================================
# Oracle evaluation and pool membership.
# ==================================================

pool_records = []
membership = []
target_records = []

for row in valid.itertuples(index=False):

    digest = row.sha256

    gt_boxes = truth[digest]

    baseline = make_pool(

        digest,

        POOL_SPECS["P01_HYBRID_TOP1"]
    )

    baseline_boxes = [

        [

            p["x1"],
            p["y1"],
            p["x2"],
            p["y2"]
        ]

        for p in baseline
    ]

    baseline_iou = iou_matrix(

        baseline_boxes,

        gt_boxes
    )

    baseline_best = (

        float(baseline_iou.max())

        if baseline_iou.size

        else 0.0
    )

    for pool_name, specification in POOL_SPECS.items():

        pool = make_pool(

            digest,

            specification
        )

        boxes = np.asarray([

            [

                p["x1"],
                p["y1"],
                p["x2"],
                p["y2"]
            ]

            for p in pool

        ], dtype=np.float64).reshape(-1, 4)

        # Membership registry is GT-independent.

        for position, candidate in enumerate(

            pool, 1
        ):

            membership.append({

                "sha256": digest,

                "pool": pool_name,

                "pool_position": position,

                "candidate_id":

                    candidate["candidate_id"]
            })

        result = {

            "sha256": digest,

            "source": row.source,

            "label": int(row.label),

            "fold": int(row.cam_fold),

            "patient_group":

                str(row.global_patient_group),

            "pool": pool_name,

            "candidate_count": len(pool),

            "unique_boxes_iou90":

                count_unique_boxes(boxes, 0.90),

            "unique_boxes_iou95":

                count_unique_boxes(boxes, 0.95)
        }

        if int(row.label) == 1:

            overlaps = iou_matrix(

                boxes,

                gt_boxes
            )

            best_iou = (

                float(overlaps.max())

                if overlaps.size

                else 0.0
            )

            best_per_gt = (

                overlaps.max(axis=0)

                if len(boxes)

                else np.zeros(len(gt_boxes))
            )

            if overlaps.size:

                index = np.unravel_index(

                    int(np.argmax(overlaps)),

                    overlaps.shape
                )

                best_candidate = pool[index[0]]

                best_model = (
                    best_candidate["source_model"]
                )

                best_rank = (
                    best_candidate["source_rank"]
                )

            else:

                best_model = None
                best_rank = None

            result.update({

                "baseline_iou": baseline_best,

                "oracle_iou": best_iou,

                "oracle_gain_iou":

                    best_iou-baseline_best,

                "oracle_hit50":

                    int(best_iou >= 0.50),

                "oracle_hit75":

                    int(best_iou >= 0.75),

                "baseline_hit50":

                    int(baseline_best >= 0.50),

                "baseline_hit75":

                    int(baseline_best >= 0.75),

                "rescued50":

                    int(

                        baseline_best < 0.50

                        and best_iou >= 0.50
                    ),

                "rescued75":

                    int(

                        baseline_best < 0.75

                        and best_iou >= 0.75
                    ),

                "gt_boxes": len(gt_boxes),

                "covered_gt_boxes50":

                    int((best_per_gt >= 0.50).sum()),

                "covered_gt_boxes75":

                    int((best_per_gt >= 0.75).sum()),

                "all_gt_boxes_covered50":

                    int((best_per_gt >= 0.50).all()),

                "oracle_source_model": best_model,

                "oracle_source_rank": best_rank
            })

        pool_records.append(result)

    # Candidate-level supervised targets are saved
    # separately from input candidate features.

    image_candidates = [

        candidate

        for model in predictions

        for candidate in predictions[model][digest]
    ]

    image_boxes = [

        [

            p["x1"],
            p["y1"],
            p["x2"],
            p["y2"]
        ]

        for p in image_candidates
    ]

    overlaps = iou_matrix(

        image_boxes,

        gt_boxes
    )

    max_ious = (

        overlaps.max(axis=1)

        if len(gt_boxes)

        else np.zeros(len(image_candidates))
    )

    for candidate, max_iou in zip(

        image_candidates,

        max_ious
    ):

        target_records.append({

            "candidate_id":

                candidate["candidate_id"],

            "sha256": digest,

            "label": int(row.label),

            "max_gt_iou": float(max_iou),

            "target_iou50":

                int(max_iou >= 0.50),

            "target_iou75":

                int(max_iou >= 0.75)
        })


# ==================================================
# Save pool artifacts.
# ==================================================

pools = pd.DataFrame(pool_records)

members = pd.DataFrame(membership)

targets = pd.DataFrame(target_records)

assert len(pools) == 154 * len(POOL_SPECS)

assert len(targets) == len(candidates)

assert targets.candidate_id.is_unique

assert set(targets.candidate_id) == (

    set(candidates.candidate_id)
)

assert set(members.candidate_id) <= (

    set(candidates.candidate_id)
)

assert not members.duplicated([

    "pool",

    "candidate_id"

]).any()

pool_path = OUT / "pool_case_metrics.csv"

membership_path = OUT / "pool_membership.csv"

targets_path = OUT / "bbox_evaluation_targets.csv"

for frame, path in [

    (pools, pool_path),

    (members, membership_path),

    (targets, targets_path)
]:

    frame.to_csv(

        path,

        index=False,

        encoding="utf-8-sig"
    )


# ==================================================
# Positive pool comparison.
# ==================================================

positive = pools[
    pools.label.eq(1)
]

summary = positive.groupby("pool").agg(

    images=("sha256", "size"),

    mean_candidates=("candidate_count", "mean"),

    mean_unique_iou95=("unique_boxes_iou95", "mean"),

    mean_oracle_iou=("oracle_iou", "mean"),

    hits50=("oracle_hit50", "sum"),

    hits75=("oracle_hit75", "sum"),

    rescued50=("rescued50", "sum"),

    rescued75=("rescued75", "sum"),

    gt_boxes=("gt_boxes", "sum"),

    covered_gt50=("covered_gt_boxes50", "sum"),

    covered_gt75=("covered_gt_boxes75", "sum")

).reset_index()

assert summary.images.eq(46).all()

summary_path = OUT / "positive_pool_summary.csv"

summary.to_csv(

    summary_path,

    index=False,

    encoding="utf-8-sig"
)

print("\nPOSITIVE BBOX POOL COMPARISON")

print(

    summary[[

        "pool",

        "mean_candidates",

        "mean_unique_iou95",

        "mean_oracle_iou",

        "hits50",

        "hits75",

        "rescued50",

        "rescued75"

    ]].round(5).to_string(index=False)
)


# ==================================================
# Negative candidate burden.
# ==================================================

negative = pools[
    pools.label.eq(0)
]

negative_summary = negative.groupby("pool").agg(

    images=("sha256", "size"),

    mean_candidates=("candidate_count", "mean"),

    mean_unique_iou95=("unique_boxes_iou95", "mean"),

    maximum_candidates=("candidate_count", "max"),

    nonempty_images=(

        "candidate_count",

        lambda x: int(x.gt(0).sum())
    )

).reset_index()

assert negative_summary.images.eq(108).all()

negative_path = OUT / "negative_pool_summary.csv"

negative_summary.to_csv(

    negative_path,

    index=False,

    encoding="utf-8-sig"
)

print("\nNEGATIVE BBOX CANDIDATE BURDEN")

print(

    negative_summary.round(5).to_string(index=False)
)


# ==================================================
# Model-specific localization coverage.
# ==================================================

model_cases = []

for model in predictions:

    for row in valid[

        valid.label.eq(1)

    ].itertuples(index=False):

        digest = row.sha256

        source = predictions[model][digest]

        for k in [1, 3, 5, 10]:

            subset = source[:k]

            boxes = [

                [
                    p["x1"],
                    p["y1"],
                    p["x2"],
                    p["y2"]
                ]

                for p in subset
            ]

            overlaps = iou_matrix(

                boxes,

                truth[digest]
            )

            best = (

                float(overlaps.max())

                if overlaps.size

                else 0.0
            )

            model_cases.append({

                "model": model,

                "sha256": digest,

                "top_k": k,

                "oracle_iou": best,

                "hit50": int(best >= 0.50),

                "hit75": int(best >= 0.75)
            })

model_summary = pd.DataFrame(

    model_cases

).groupby([

    "model",
    "top_k"

]).agg(

    images=("sha256", "size"),

    mean_iou=("oracle_iou", "mean"),

    hits50=("hit50", "sum"),

    hits75=("hit75", "sum")

).reset_index()

model_path = OUT / "detector_topk_coverage.csv"

model_summary.to_csv(

    model_path,

    index=False,

    encoding="utf-8-sig"
)

print("\nINDIVIDUAL DETECTOR TOP5 COVERAGE")

print(

    model_summary[

        model_summary.model.isin(INDIVIDUAL)

        & model_summary.top_k.eq(5)

    ].round(5).to_string(index=False)
)


# ==================================================
# Recoverable localization failures.
# ==================================================

primary = positive[

    positive.pool.eq(
        "P09_HYBRID10_IND5"
    )
].copy()

recoverable = primary[

    primary.baseline_hit50.eq(0)

    & primary.oracle_hit50.eq(1)
]

recoverable_path = (

    OUT / "recoverable_top1_failures.csv"
)

recoverable.to_csv(

    recoverable_path,

    index=False,

    encoding="utf-8-sig"
)

print("\nRECOVERABLE HYBRID TOP1 FAILURES")

print(

    recoverable[[

        "source",

        "baseline_iou",

        "oracle_iou",

        "oracle_source_model",

        "oracle_source_rank"

    ]].round(5).to_string(index=False)
)


# ==================================================
# Final pool specification.
# ==================================================

specification_path = OUT / "pool_specifications.json"

specification_path.write_text(

    json.dumps(

        POOL_SPECS,

        indent=2
    ),

    encoding="utf-8"
)


# ==================================================
# Final summary.
# ==================================================

lookup = summary.set_index("pool")

baseline = lookup.loc[
    "P01_HYBRID_TOP1"
]

main_pool = lookup.loc[
    "P09_HYBRID10_IND5"
]

complete_pool = lookup.loc[
    "P13_ALL_INDIVIDUAL_HYBRID"
]

report = {

    "status":

        "FUSION_V6_BBOX_CANDIDATE_REGISTRY_COMPLETE",

    "validation_images": 154,

    "positive_images": 46,

    "negative_images": 108,

    "frozen_detector_prediction_files": 9,

    "all_bbox_candidates": len(candidates),

    "degenerate_boxes_removed": invalid_boxes,

    "pool_configurations": len(POOL_SPECS),

    "pool_image_evaluations": len(pools),

    "pool_membership_records": len(members),

    "candidate_target_records": len(targets),

    "baseline_hybrid_top1_mean_iou":

        float(baseline.mean_oracle_iou),

    "baseline_hybrid_top1_hits50":

        int(baseline.hits50),

    "baseline_hybrid_top1_hits75":

        int(baseline.hits75),

    "main_candidate_pool":

        "P09_HYBRID10_IND5",

    "main_pool_mean_candidates":

        float(main_pool.mean_candidates),

    "main_pool_oracle_iou":

        float(main_pool.mean_oracle_iou),

    "main_pool_oracle_hits50":

        int(main_pool.hits50),

    "main_pool_oracle_hits75":

        int(main_pool.hits75),

    "main_pool_recoverable_failures50":

        int(len(recoverable)),

    "all_candidates_oracle_iou":

        float(complete_pool.mean_oracle_iou),

    "all_candidates_oracle_hits50":

        int(complete_pool.hits50),

    "all_candidates_oracle_hits75":

        int(complete_pool.hits75),

    "ground_truth_used_for_candidate_creation": False,

    "ground_truth_used_for_evaluation_only": True,

    "candidate_features_and_targets_separated": True,

    "cross_model_scores_directly_compared": False,

    "candidate_boxes_modified": False,

    "degenerate_box_filter_applied": True,

    "cam_reranking_applied": False,

    "anatomy_reranking_applied": False,

    "classifier_hard_gate_applied": False,

    "new_gpu_inference": False,

    "model_weights_modified": False,

    "test_images_used": False,

    "independent_evaluation": False,

    "fusion_algorithm_selected": False,

    "fusion_component_frozen": False,

    "preparation_report": file_entry(

        preparation_path
    ),

    "candidate_registry": file_entry(

        candidate_path
    ),

    "pool_membership": file_entry(

        membership_path
    ),

    "evaluation_targets": file_entry(

        targets_path
    ),

    "pool_case_metrics": file_entry(

        pool_path
    ),

    "pool_specifications": file_entry(

        specification_path
    ),

    "positive_pool_summary": file_entry(

        summary_path
    ),

    "negative_pool_summary": file_entry(

        negative_path
    ),

    "runtime_seconds":

        time.perf_counter()-START
}

(OUT / "bbox_candidate_registry_report.json").write_text(

    json.dumps(

        report,

        indent=2,

        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

