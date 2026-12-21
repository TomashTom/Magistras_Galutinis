import gc
import ast
import json
import time
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scipy.optimize import linear_sum_assignment

from detector_mix_final import (
    DetectorMIX,
    CONFIG_PATH,
    iou_matrix
)

from anatomy_mix_final import AnatomyMIX

EXP = Path(__file__).resolve().parent

DET = EXP / "results/detector_mix_v1"
ANA = DET / "anatomy_integration"
FINAL = DET / "final_component"

OUT = FINAL / "full_valid_gpu_verification"
OUT.mkdir(parents=True, exist_ok=True)

started = time.perf_counter()

print("=" * 90)
print("DETECTOR MIX - FULL VALID LIVE GPU VERIFICATION")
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


config = read_json(CONFIG_PATH)

runtime_path = (
    EXP / "detector_mix_final.py"
)

algorithm = read_json(

    FINAL / "algorithm_verification"
    / "algorithm_verification_report.json"
)

assert algorithm["status"] == (
    "DETECTOR_RUNTIME_ALGORITHM_VERIFIED"
)

assert algorithm[
    "oof_prediction_checks_passed"
] == 770

assert sha256_file(runtime_path) == (
    algorithm["runtime_sha256"]
)

assert sha256_file(CONFIG_PATH) == (
    algorithm["configuration_sha256"]
)

assert not (FINAL / "_FROZEN.json").exists()

lock_path = (

    ANA / "validation_final"
    / "_FROZEN.json"
)

lock = read_json(lock_path)

lock_hash = sha256_file(lock_path)

assert lock_hash == (
    config["validation_lock_sha256"]
)

entry = lock["groups"][
    lock["primary_group"]
]

valid_path = Path(entry["path"])

assert sha256_file(valid_path) == (
    entry["sha256"]
)

valid = pd.read_csv(
    valid_path,
    dtype={"sha256": str}
).sort_values(
    "sha256"
).reset_index(drop=True)

assert len(valid) == 154
assert valid.sha256.is_unique
assert valid.label.astype(int).sum() == 46

eligible = set(valid.sha256)

MEMBERS = list(config["models"])
METHODS = list(config["methods"])

metadata = valid.set_index(
    "sha256"
).to_dict("index")

print("Runtime provenance: PASS")
print("Frozen validation: PASS")
print("Images:", len(valid))
print("Positive:", int(valid.label.sum()))
print("GPU:", torch.cuda.get_device_name(0))


# ==================================================
# Reuse verified metric evaluation.
# ==================================================

source_path = (
    EXP / "run_detector_mix_nested_cv.py"
)

source = source_path.read_text(
    encoding="utf-8-sig"
)

marker = (
    "# Outer-fold reproduction against previous results"
)

assert marker in source

prefix = source.split(marker, 1)[0]

prefix = prefix.replace(
    'OUT = ANA / "nested_cv"',
    'OUT = ANA / "full_valid_gpu_helpers"'
)

ns = {
    "__file__": str(source_path),
    "__name__": "full_valid_gpu_verification"
}

exec(
    compile(
        prefix,
        str(source_path),
        "exec"
    ),
    ns
)

evaluate = ns["evaluate"]

ground_truth = {}

for row in valid.itertuples(index=False):

    boxes = np.asarray(
        json.loads(row.evaluation_boxes_json),
        dtype=np.float64
    ).reshape(-1, 4)

    # Convert normalized YOLO XYWH to XYXY.
    xyxy = np.empty_like(boxes)

    xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2

    ground_truth[row.sha256] = np.clip(
        xyxy, 0.0, 1.0
    )

assert len(ground_truth) == 154
assert sum(len(b) for b in ground_truth.values()) == 49
assert sum(bool(len(b)) for b in ground_truth.values()) == 46

print("Ground Truth reconstruction: PASS")
print("Ground Truth images:", len(ground_truth))
print("Ground Truth boxes:", sum(len(b) for b in ground_truth.values()))

assert set(ns["eligible"]) == eligible


# ==================================================
# Original full-refit fused predictions.
# ==================================================

reference = {}

for method in METHODS:

    path = (

        FINAL / "algorithm_verification"
        / "refit_predictions"
        / f"{method}.jsonl"
    )

    records = {}

    with path.open(
        encoding="utf-8-sig"
    ) as f:

        for line in f:

            row = json.loads(line)

            digest = row["sha256"]

            assert digest in eligible

            assert digest not in records

            records[digest] = (

                np.asarray(
                    row["boxes"],
                    dtype=np.float64
                ).reshape(-1, 4),

                np.asarray(
                    row["scores"],
                    dtype=np.float64
                )
            )

    assert set(records) == eligible

    reference[method] = records


# ==================================================
# Original individual prediction cache.
# ==================================================

individual_reference = {}

for model_id in MEMBERS:

    path = (

        DET / "inference"
        / "model_predictions"
        / f"{model_id}.jsonl"
    )

    records = {}

    with path.open(
        encoding="utf-8-sig"
    ) as f:

        for line in f:

            row = json.loads(line)

            digest = row["sha256"]

            if digest not in eligible:
                continue

            assert digest not in records

            assert row["model_id"] == model_id

            assert row["coordinate_frame"] == (
                "RAW_IMAGE_XYXY_PIXELS"
            )

            width = int(row["width"])
            height = int(row["height"])

            assert width == int(
                metadata[digest]["width"]
            )

            assert height == int(
                metadata[digest]["height"]
            )

            boxes = np.asarray(
                row["boxes"],
                dtype=np.float64
            ).reshape(-1, 4)

            if len(boxes):

                boxes[:, [0, 2]] /= width
                boxes[:, [1, 3]] /= height

            records[digest] = {

                "boxes": boxes,

                "scores": np.asarray(
                    row["scores"],
                    dtype=np.float64
                )
            }

    assert set(records) == eligible

    individual_reference[model_id] = (
        records
    )


# ==================================================
# Comparison helpers.
# ==================================================

def top1_overlap(a, b):

    if not len(a) and not len(b):
        return 1.0

    if not len(a) or not len(b):
        return 0.0

    return float(

        iou_matrix(
            a[:1],
            b[:1]
        )[0, 0]
    )


def top1_ground_truth(boxes, gt):

    if not len(boxes) or not len(gt):

        return 0.0

    return float(

        iou_matrix(
            boxes[:1],
            gt
        ).max()
    )


def oracle_ground_truth(boxes, gt):

    if not len(boxes) or not len(gt):

        return 0.0

    return float(
        iou_matrix(boxes, gt).max()
    )


def match_boxes(a, b):

    n = len(a)
    m = len(b)

    if n == 0 and m == 0:

        return {
            "mean_matched_iou": 1.0,
            "minimum_matched_iou": 1.0,
            "unmatched_at_iou_090": 0
        }

    if n == 0 or m == 0:

        return {
            "mean_matched_iou": None,
            "minimum_matched_iou": None,
            "unmatched_at_iou_090": n + m
        }

    overlap = iou_matrix(a, b)

    ia, ib = linear_sum_assignment(
        1.0 - overlap
    )

    values = overlap[ia, ib]

    matched = int(
        (values >= 0.90).sum()
    )

    return {

        "mean_matched_iou":
            float(values.mean()),

        "minimum_matched_iou":
            float(values.min()),

        "unmatched_at_iou_090":
            n + m - 2 * matched
    }


def admitted(item):

    boxes = np.asarray(
        item["boxes"]
    ).reshape(-1, 4)

    scores = np.asarray(
        item["scores"]
    )

    order = np.argsort(
        -scores,
        kind="stable"
    )

    order = order[
        scores[order] >= 0.01
    ][:10]

    return boxes[order], scores[order]


# ==================================================
# GPU runtime.
# ==================================================

gc.collect()

torch.cuda.empty_cache()

torch.cuda.reset_peak_memory_stats()

detector = DetectorMIX(
    method="MIX_FULL_HYBRID",
    device="cuda:0",
    verify_hashes=True
)

anatomy = AnatomyMIX(
    device=0,
    verify_hashes=True
)

live_predictions = {
    method: {}
    for method in METHODS
}

# Controlled comparison: live detector predictions
# with the original cached anatomy masks.

controlled_predictions = {
    method: {}
    for method in METHODS
}

case_records = []
individual_checks = []
anatomy_checks = []

PRED = OUT / "live_predictions"
PRED.mkdir(exist_ok=True)

IND = OUT / "live_individual_predictions"
IND.mkdir(exist_ok=True)


# ==================================================
# Run full frozen VALID inference.
# ==================================================

try:

    for index, row in enumerate(
        valid.itertuples(index=False),
        1
    ):

        digest = row.sha256

        path = Path(row.image_path)

        assert path.is_file()

        assert sha256_file(path) == digest

        shape = (
            int(row.height),
            int(row.width)
        )

        live_anatomy = anatomy.predict(

            path,

            method="MIX_E",

            return_individual=False
        )

        live_union = np.asarray(
            live_anatomy["union_mask"],
            dtype=bool
        )

        assert live_union.shape == shape

        mask_path = (

            ANA / "inference"
            / "masks"
            / f"{digest}.npz"
        )

        diag = read_json(

            ANA / "inference"
            / "diagnostics"
            / f"{digest}.json"
        )

        assert diag["sha256"] == digest

        assert diag["method"] == "MIX_E"

        assert sha256_file(mask_path) == (
            diag["mask_file_sha256"]
        )

        with np.load(
            mask_path,
            allow_pickle=False
        ) as cached:

            old_union = cached[
                "union_mask"
            ].astype(bool)

            old_masks = cached[
                "masks"
            ].astype(bool)

        new_masks = np.asarray(
            live_anatomy["masks"],
            dtype=bool
        )

        assert new_masks.shape == (
            old_masks.shape
        )

        anatomy_checks.append({

            "sha256": digest,

            "zone_different_pixels":

                int(np.count_nonzero(
                    new_masks != old_masks
                )),

            "union_different_pixels":

                int(np.count_nonzero(
                    live_union != old_union
                ))
        })

        cached_anatomy = {

            "union_mask": old_union,

            "anatomy_available":
                bool(old_union.any())
        }

        live_individual = (
            detector.predict_individual(

                path,

                members=MEMBERS
            )
        )

        for model_id in MEMBERS:

            actual = live_individual[
                model_id
            ]

            expected = individual_reference[
                model_id
            ][digest]

            a, sa = admitted(actual)
            b, sb = admitted(expected)

            individual_checks.append({

                "sha256": digest,

                "model_id": model_id,

                "source": row.source,

                "label": int(row.label),

                "actual_candidates": len(a),

                "reference_candidates": len(b),

                "top1_overlap":

                    top1_overlap(
                        actual["boxes"],
                        expected["boxes"]
                    ),

                **match_boxes(a, b)
            })

            # Preserve live individual outputs
            # for later Fusion V6 research.

            with (

                IND / f"{model_id}.jsonl"

            ).open(
                "a" if index > 1 else "w",
                encoding="utf-8"
            ) as f:

                f.write(

                    json.dumps({

                        "sha256": digest,

                        "model_id": model_id,

                        "boxes":

                            actual["boxes"].tolist(),

                        "scores":

                            actual["scores"].tolist(),

                        "image_shape": list(shape),

                        "coordinate_frame":
                            "NORMALIZED_XYXY"
                    })

                    + "\n"
                )

        for method in METHODS:

            result = detector.fuse_cached(

                live_individual,

                shape,

                method=method,

                anatomy_result=live_anatomy,

                return_individual=True,

                return_cluster_members=True
            )

            fused = result[
                "fused_predictions"
            ]

            boxes = fused["boxes"]
            scores = fused["scores"]

            live_predictions[method][digest] = (
                boxes,
                scores
            )

            controlled = detector.fuse_cached(

                live_individual,

                shape,

                method=method,

                anatomy_result=cached_anatomy,

                return_individual=False,

                return_cluster_members=False
            )["fused_predictions"]

            controlled_predictions[
                method
            ][digest] = (

                controlled["boxes"],

                controlled["scores"]
            )

            old_boxes, old_scores = (
                reference[method][digest]
            )

            gt = ground_truth[digest]

            old_top1 = top1_ground_truth(
                old_boxes,
                gt
            )

            new_top1 = top1_ground_truth(
                boxes,
                gt
            )

            old_oracle = oracle_ground_truth(
                old_boxes,
                gt
            )

            new_oracle = oracle_ground_truth(
                boxes,
                gt
            )

            case_records.append({

                "method": method,

                "sha256": digest,

                "source": row.source,

                "label": int(row.label),

                "reference_boxes":
                    len(old_boxes),

                "live_boxes":
                    len(boxes),

                "top1_prediction_overlap":

                    top1_overlap(
                        boxes,
                        old_boxes
                    ),

                "reference_top1_iou":
                    old_top1,

                "live_top1_iou":
                    new_top1,

                "delta_top1_iou":
                    new_top1 - old_top1,

                "reference_oracle_iou":
                    old_oracle,

                "live_oracle_iou":
                    new_oracle,

                "reference_max_score":

                    float(old_scores.max())

                    if len(old_scores)

                    else 0.0,

                "live_max_score":

                    float(scores.max())

                    if len(scores)

                    else 0.0
            })

    # Compact progress output.

        if index % 20 == 0 or index == len(valid):

            print(
                f"Completed {index}/{len(valid)}",
                flush=True
            )

finally:

    peak_allocated = (
        torch.cuda.max_memory_allocated()
        / 1024**2
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved()
        / 1024**2
    )

    detector.close()

    del anatomy

    gc.collect()

    torch.cuda.empty_cache()


# ==================================================
# Save full live predictions.
# ==================================================

for method in METHODS:

    with (

        PRED / f"{method}.jsonl"

    ).open(
        "w",
        encoding="utf-8"
    ) as f:

        for digest, (boxes, scores) in (
            live_predictions[method].items()
        ):

            f.write(

                json.dumps({

                    "sha256": digest,

                    "boxes": boxes.tolist(),

                    "scores": scores.tolist(),

                    "coordinate_frame":
                        "NORMALIZED_XYXY"
                })

                + "\n"
            )


# ==================================================
# Aggregate performance comparison.
# ==================================================

metrics_records = []

for method in METHODS:

    for scenario, predictions in [

        ("HISTORICAL_REFIT", reference),

        ("LIVE_CACHED_ANATOMY",
         controlled_predictions),

        ("LIVE_ALL", live_predictions)
    ]:

        metrics = evaluate(
            predictions[method]
        )

        metrics_records.append({

            "method": method,

            "scenario": scenario,

            **metrics
        })

metrics = pd.DataFrame(
    metrics_records
)

metrics.to_csv(

    OUT / "all_performance_metrics.csv",

    index=False,

    encoding="utf-8-sig"
)

historical = metrics[
    metrics.scenario.eq(
        "HISTORICAL_REFIT"
    )
].drop(columns="scenario")

live = metrics[
    metrics.scenario.eq(
        "LIVE_ALL"
    )
].drop(columns="scenario")

comparison = historical.merge(

    live,

    on="method",

    suffixes=("_reference", "_live"),

    validate="one_to_one"
)

for metric in [

    "mAP50",

    "mAP75",

    "mAP50_95",

    "mean_top1_iou",

    "mean_oracle_iou"
]:

    comparison[
        f"delta_{metric}_pp"
    ] = (

        comparison[f"{metric}_live"]

        - comparison[f"{metric}_reference"]

    ) * 100

comparison.to_csv(

    OUT / "historical_vs_live_metrics.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nFULL VALID LIVE METRICS")

print(

    metrics[[
        "method",
        "scenario",
        "mAP50",
        "mAP75",
        "mAP50_95",
        "mean_top1_iou",
        "mean_oracle_iou"
    ]].round(6).to_string(index=False)
)

print("\nHISTORICAL VS LIVE - DELTA PP")

print(

    comparison[[
        "method",
        "delta_mAP50_pp",
        "delta_mAP75_pp",
        "delta_mAP50_95_pp",
        "delta_mean_top1_iou_pp",
        "delta_mean_oracle_iou_pp"
    ]].round(6).to_string(index=False)
)


# ==================================================
# Anatomy and individual candidate diagnostics.
# ==================================================

cases = pd.DataFrame(
    case_records
)

individual_checks = pd.DataFrame(
    individual_checks
)

anatomy_checks = pd.DataFrame(
    anatomy_checks
)

assert len(cases) == 770
assert len(individual_checks) == 616
assert len(anatomy_checks) == 154

for name, frame in {

    "case_level_comparison": cases,

    "individual_candidate_checks":
        individual_checks,

    "anatomy_pixel_checks":
        anatomy_checks

}.items():

    frame.to_csv(

        OUT / f"{name}.csv",

        index=False,

        encoding="utf-8-sig"
    )

anatomy_exact = int((

    anatomy_checks.zone_different_pixels.eq(0)

    & anatomy_checks.union_different_pixels.eq(0)

).sum())

print("\nANATOMY EXACT REPRODUCTION")

print(
    f"{anatomy_exact}/154"
)

individual_summary = (

    individual_checks.groupby("model_id")

    .agg(

        cases=("sha256", "size"),

        min_top1_overlap=(
            "top1_overlap", "min"
        ),

        mean_wbf_matched_iou=(
            "mean_matched_iou", "mean"
        ),

        unmatched_wbf_candidates=(
            "unmatched_at_iou_090", "sum"
        )
    )

    .reset_index()
)

print("\nINDIVIDUAL CANDIDATE SUMMARY")

print(
    individual_summary.round(6)
    .to_string(index=False)
)


# ==================================================
# Positive case localization decision changes.
# ==================================================

positive = cases[
    cases.label.eq(1)
].copy()

change_records = []

for method, frame in positive.groupby(
    "method"
):

    for threshold in [0.50, 0.75]:

        old = (
            frame.reference_top1_iou
            >= threshold
        )

        new = (
            frame.live_top1_iou
            >= threshold
        )

        change_records.append({

            "method": method,

            "iou_threshold": threshold,

            "reference_correct":
                int(old.sum()),

            "live_correct":
                int(new.sum()),

            "improved":
                int((~old & new).sum()),

            "regressed":
                int((old & ~new).sum()),

            "changed":
                int((old != new).sum())
        })

changes = pd.DataFrame(
    change_records
)

changes.to_csv(

    OUT / "localization_threshold_changes.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nLOCALIZATION THRESHOLD CHANGES")

print(
    changes.to_string(index=False)
)

largest = positive.assign(

    abs_delta=(
        positive.delta_top1_iou.abs()
    )

).sort_values(
    "abs_delta",
    ascending=False
)

largest.to_csv(

    OUT / "positive_cases_sorted_by_change.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nLARGEST HYBRID LOCALIZATION CHANGES")

print(

    largest[
        largest.method.eq("MIX_FULL_HYBRID")
    ][[
        "sha256",
        "source",
        "reference_top1_iou",
        "live_top1_iou",
        "delta_top1_iou"
    ]].head(5).round(6).to_string(index=False)
)


# ==================================================
# Final report.
# No automatic acceptance or freeze.
# ==================================================

hybrid = comparison[
    comparison.method.eq("MIX_FULL_HYBRID")
].iloc[0]

report = {

    "status":
        "FULL_VALID_GPU_COMPARISON_COMPLETE",

    "images": len(valid),

    "positive_images":
        int(valid.label.sum()),

    "methods": len(METHODS),

    "individual_checks":
        len(individual_checks),

    "fused_case_comparisons":
        len(cases),

    "anatomy_exact_images":
        anatomy_exact,

    "hybrid_reference_mAP50_95":
        float(hybrid.mAP50_95_reference),

    "hybrid_live_mAP50_95":
        float(hybrid.mAP50_95_live),

    "hybrid_delta_mAP50_95_pp":
        float(hybrid.delta_mAP50_95_pp),

    "hybrid_delta_top1_iou_pp":
        float(hybrid.delta_mean_top1_iou_pp),

    "hybrid_delta_oracle_iou_pp":
        float(hybrid.delta_mean_oracle_iou_pp),

    "peak_allocated_vram_mib":
        peak_allocated,

    "peak_reserved_vram_mib":
        peak_reserved,

    "historical_and_live_same_calibrators":
        True,

    "cached_anatomy_control_completed":
        True,

    "independent_test_evaluation":
        False,

    "runtime_modified": False,

    "thresholds_modified": False,

    "test_images_used": False,

    "acceptance_requires_review": True,

    "final_component_frozen": False,

    "runtime_sha256":
        sha256_file(runtime_path),

    "configuration_sha256":
        sha256_file(CONFIG_PATH),

    "validation_lock_sha256":
        lock_hash,

    "runtime_seconds":
        time.perf_counter() - started
}

(OUT / "full_valid_gpu_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(
    json.dumps(report, indent=2)
)

print("\nRESULTS:", OUT)


