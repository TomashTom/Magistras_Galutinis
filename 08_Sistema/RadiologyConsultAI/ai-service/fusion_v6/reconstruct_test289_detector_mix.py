from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd

from detector_mix_final import DetectorMIX

P = Path(__file__).resolve().parent

R = P / "results/fusion_v6/final_test_evaluation"

T = R / "TEST_EXTENSION/TEST_EXTENSION289"

OUT = T / "detector_mix_cached_evaluation"

IND_CACHE = T / "individual_detector_evaluation/case_cache"

LIVE = T / "live_evaluation"

LOCK = P / (
    "results/fusion_v6/final_component/"
    "fusion_v6_FROZEN.json"
)

LOCK_SHA = (
    "8f3071e3c20c5986842101ad81cd50c7d"
    "3102152d73abb6ad9c2adc6422937d1"
)

METHODS = [
    "MIX_FULL_HYBRID",
    "MIX_FULL_PRE",
    "MIX_FULL_RAW",
    "MIX_FULL_NO_ANATOMY",
    "MIX_FAST",
]

INDIVIDUAL = [
    "YOLO11s_V5_C",
    "YOLO26s_V5_C",
    "YOLOv8s_V5_C",
    "FasterRCNN_V5_A",
]

def sha(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )

def iou(a, b):

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    wh = np.maximum(
        np.minimum(a[2:], b[2:])
        - np.maximum(a[:2], b[:2]),
        0
    )

    inter = float(np.prod(wh))

    union = (
        np.prod(a[2:] - a[:2])
        + np.prod(b[2:] - b[:2])
        - inter
    )

    return float(inter / union) if union > 0 else 0.0

print("=" * 75)
print("TEST289 - CACHED DETECTOR MIX RECONSTRUCTION")
print("=" * 75)

# ============================================================
# 1. INPUT INTEGRITY
# ============================================================

assert sha(LOCK) == LOCK_SHA

manifest_path = (
    R / "TEST_EXTENSION/TEST_EXTENSION289_preparation/"
    "TEST_EXTENSION289_preliminary_manifest.csv"
)

live_path = LIVE / "case_predictions.csv"

manifest = pd.read_csv(manifest_path)
live = pd.read_csv(live_path)

assert len(manifest) == len(live) == 289
assert manifest.sha256.is_unique
assert live.sha256.is_unique

assert set(manifest.sha256) == set(live.sha256)

assert manifest.label.sum() == 63
assert manifest.bbox_count.sum() == 66

input_hashes = {
    str(path): sha(path)
    for path in [
        LOCK,
        manifest_path,
        live_path,
        P / "detector_mix_final.py",
    ]
}

individual_files = {
    path.stem: path
    for path in IND_CACHE.glob("*.json")
}

array_files = {
    path.stem: path
    for path in LIVE.rglob("*.npz")
}

prediction_files = {
    path.stem: path
    for path in LIVE.rglob("*.json")
    if path.stem in set(manifest.sha256)
}

assert set(individual_files) == set(manifest.sha256)
assert set(array_files) == set(manifest.sha256)
assert set(prediction_files) == set(manifest.sha256)

for collection in [
    individual_files,
    array_files,
    prediction_files,
]:

    for path in collection.values():

        input_hashes[str(path)] = sha(path)

live_store = {
    row.sha256: row
    for row in live.itertuples(index=False)
}

print("Images:", len(manifest))
print("Individual caches:", len(individual_files))
print("Anatomy caches:", len(array_files))
print("Full Fusion prediction caches:", len(prediction_files))
print("Frozen lock: PASS")

# ============================================================
# 2. INITIALIZE FROZEN DETECTOR MIX
# ============================================================

detector = DetectorMIX(
    method="MIX_FULL_HYBRID",
    device="cuda:0",
    verify_hashes=True
)

for method in METHODS:

    assert method in detector.methods

    assert set(
        detector.methods[method]["members"]
    ) <= set(INDIVIDUAL)

    print(
        method,
        "| members:",
        detector.methods[method]["members"]
    )

OUT.mkdir(parents=True, exist_ok=True)

cases = []
candidates = []
compatibility = []

started = time.perf_counter()

# ============================================================
# 3. RECONSTRUCT FUSED CANDIDATES
# ============================================================

try:

    for index, row in enumerate(
        manifest.itertuples(index=False),
        start=1
    ):

        key = row.sha256

        cached = read_json(
            individual_files[key]
        )

        full = read_json(
            prediction_files[key]
        )

        assert cached["sha256"] == key
        assert full["sha256"] == key

        assert cached["identity"][
            "fusion_lock_sha256"
        ] == LOCK_SHA

        assert full["cache_identity"][
            "fusion_lock_sha256"
        ] == LOCK_SHA

        assert full["arrays_sha256"] == sha(
            array_files[key]
        )

        prediction = full["prediction"]

        # Restore anatomy union from verified arrays.

        with np.load(
            array_files[key],
            allow_pickle=False
        ) as arrays:

            masks = arrays["anatomy_masks"].copy()
            union = arrays["anatomy_union"].copy()

        assert masks.ndim == 3
        assert masks.shape[0] == 3
        assert union.ndim == 2

        assert np.array_equal(
            masks.any(axis=0),
            union
        )

        image_shape = tuple(union.shape)

        anatomy = {
            "union_mask": union,
            "image_shape": image_shape,
            "anatomy_available": bool(
                prediction["anatomy_available"]
            ),
        }

        # Restore individual detector output.

        individual = {}

        for model in INDIVIDUAL:

            item = cached["predictions"][model]

            boxes = np.asarray(
                item["boxes"],
                dtype=np.float64
            ).reshape(-1, 4)

            scores = np.asarray(
                item["scores"],
                dtype=np.float64
            ).reshape(-1)

            assert len(boxes) == len(scores)

            assert tuple(
                item["image_shape"]
            ) == image_shape

            assert np.isfinite(boxes).all()
            assert np.isfinite(scores).all()

            individual[model] = {
                "model_id": model,
                "boxes": boxes,
                "scores": scores,
                "coordinate_frame": "NORMALIZED_XYXY",
                "image_shape": image_shape,
                "inference_ms": item["inference_ms"],
            }

        gt = [
            item["xyxy"]
            for item in json.loads(row.boxes_json)
        ]

        assert len(gt) == row.bbox_count

        # No GT is passed to the fusion algorithm.

        for method in METHODS:

            result = detector.fuse_cached(
                individual,
                image_shape=image_shape,
                method=method,
                anatomy_result=anatomy,
                return_individual=False,
                return_cluster_members=False
            )

            fused = result["fused_predictions"]

            boxes = np.asarray(
                fused["boxes"],
                dtype=float
            ).reshape(-1, 4)

            scores = np.asarray(
                fused["scores"],
                dtype=float
            ).reshape(-1)

            assert len(boxes) == len(scores)

            assert len(boxes) == result["detection_count"]

            assert np.isfinite(boxes).all()
            assert np.isfinite(scores).all()

            assert (boxes >= -1e-6).all()
            assert (boxes <= 1 + 1e-6).all()
            assert (boxes[:, 2] > boxes[:, 0]).all()
            assert (boxes[:, 3] > boxes[:, 1]).all()

            assert (scores >= 0).all()
            assert (scores <= 1).all()

            # Preserve the frozen algorithm's candidate order.

            values = []

            for rank, (box, score) in enumerate(
                zip(boxes, scores),
                start=1
            ):

                best = max(
                    [iou(box, g) for g in gt],
                    default=0.0
                )

                values.append(best)

                candidates.append({
                    "sha256": key,
                    "method": method,
                    "rank": rank,
                    "label": int(row.label),
                    "source": row.source,
                    "score": float(score),
                    "x1": float(box[0]),
                    "y1": float(box[1]),
                    "x2": float(box[2]),
                    "y2": float(box[3]),
                    "max_gt_iou": best,
                })

            top1 = values[0] if values else 0.0
            top3 = max(values[:3], default=0.0)
            top5 = max(values[:5], default=0.0)
            oracle = max(values, default=0.0)

            cases.append({
                "sha256": key,
                "method": method,
                "label": int(row.label),
                "source": row.source,
                "gt_bbox_count": len(gt),
                "candidate_count": len(boxes),
                "maximum_score": (
                    float(scores.max())
                    if len(scores) else 0.0
                ),
                "top1_iou": top1 if row.label else np.nan,
                "top3_oracle_iou": top3 if row.label else np.nan,
                "top5_oracle_iou": top5 if row.label else np.nan,
                "all_candidate_oracle_iou": (
                    oracle if row.label else np.nan
                ),
                "top1_hit50": (
                    top1 >= 0.5 if row.label else np.nan
                ),
                "top1_hit75": (
                    top1 >= 0.75 if row.label else np.nan
                ),
                "top3_hit50": (
                    top3 >= 0.5 if row.label else np.nan
                ),
                "top5_hit50": (
                    top5 >= 0.5 if row.label else np.nan
                ),
                "oracle_hit50": (
                    oracle >= 0.5 if row.label else np.nan
                ),
                "anatomy_available": result["anatomy_available"],
                "fusion_ms": result["fusion_ms"],
                "provenance": "CACHED_COMPONENT_RECONSTRUCTION",
            })

            # Compare reconstructed primary MIX with live V6.

            if method == "MIX_FULL_HYBRID":

                original = live_store[key]

                original_box = np.asarray([
                    original.bbox_x1,
                    original.bbox_y1,
                    original.bbox_x2,
                    original.bbox_y2,
                ], dtype=float)

                live_available = bool(
                    np.isfinite(original_box).all()
                )

                reconstructed_available = bool(len(boxes))

                comparable = (
                    live_available
                    and reconstructed_available
                )

                compatibility.append({
                    "sha256": key,
                    "source": row.source,
                    "label": int(row.label),
                    "live_available": live_available,
                    "reconstructed_available": (
                        reconstructed_available
                    ),
                    "availability_matches": (
                        live_available
                        == reconstructed_available
                    ),
                    "bbox_iou_live_vs_reconstructed": (
                        iou(original_box, boxes[0])
                        if comparable else np.nan
                    ),
                    "max_coordinate_difference": (
                        float(
                            np.abs(
                                original_box - boxes[0]
                            ).max()
                        )
                        if comparable else np.nan
                    ),
                    "live_gt_iou": (
                        original.top1_iou
                        if row.label else np.nan
                    ),
                    "reconstructed_gt_iou": (
                        top1 if row.label else np.nan
                    ),
                    "gt_iou_absolute_difference": (
                        abs(top1 - original.top1_iou)
                        if row.label else np.nan
                    ),
                    "live_candidate_count": (
                        original.detector_candidate_count
                    ),
                    "reconstructed_candidate_count": len(boxes),
                })

        if index % 50 == 0 or index == len(manifest):

            print(
                f"[{index}/{len(manifest)}] "
                f"Elapsed={time.perf_counter()-started:.2f}s"
            )

finally:

    detector.close()

# ============================================================
# 4. SAVE AND SUMMARIZE
# ============================================================

cases = pd.DataFrame(cases)
candidates = pd.DataFrame(candidates)
compatibility = pd.DataFrame(compatibility)

assert len(cases) == 289 * len(METHODS)
assert len(compatibility) == 289

assert not cases.duplicated(
    ["sha256", "method"]
).any()

assert cases.candidate_count.sum() == len(candidates)

cases.to_csv(
    OUT / "case_predictions.csv",
    index=False
)

candidates.to_csv(
    OUT / "candidate_predictions.csv",
    index=False
)

compatibility.to_csv(
    OUT / "live_reconstruction_compatibility.csv",
    index=False
)

positive = cases[cases.label == 1]

summary = positive.groupby("method").agg(
    positive_images=("sha256", "size"),
    mean_iou=("top1_iou", "mean"),
    median_iou=("top1_iou", "median"),
    hit50=("top1_hit50", "mean"),
    hit75=("top1_hit75", "mean"),
    top3_hit50=("top3_hit50", "mean"),
    top5_hit50=("top5_hit50", "mean"),
    oracle_hit50=("oracle_hit50", "mean"),
)

summary.to_csv(
    OUT / "localization_summary.csv"
)

# ============================================================
# 5. FINAL INTEGRITY
# ============================================================

for path, expected in input_hashes.items():

    assert sha(path) == expected, path

assert sha(LOCK) == LOCK_SHA

comp_pos = compatibility[
    compatibility.label == 1
]

report = {
    "status": "CACHED_DETECTOR_MIX_RECONSTRUCTION_COMPLETE",
    "images": 289,
    "positive_images": 63,
    "negative_images": 226,
    "methods": METHODS,
    "case_prediction_rows": len(cases),
    "candidate_prediction_rows": len(candidates),
    "availability_mismatches": int(
        (~compatibility.availability_matches).sum()
    ),
    "candidate_count_mismatches": int(
        (
            compatibility.live_candidate_count
            != compatibility.reconstructed_candidate_count
        ).sum()
    ),
    "mean_gt_iou_absolute_difference": float(
        comp_pos.gt_iou_absolute_difference.mean()
    ),
    "max_gt_iou_absolute_difference": float(
        comp_pos.gt_iou_absolute_difference.max()
    ),
    "original_results_modified": False,
    "new_neural_network_inference": False,
    "model_training": False,
    "parameter_optimization": False,
    "test_based_model_selection": False,
    "ground_truth_used_for_fusion": False,
    "frozen_lock_sha256": LOCK_SHA,
    "input_hashes": input_hashes,
    "runtime_seconds": time.perf_counter() - started,
}

(OUT / "reconstruction_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n[TEST289 RECONSTRUCTED MIX METRICS]")
print(summary.round(4).to_string())

print("\n[LIVE V6 RECONSTRUCTION COMPATIBILITY]")

print(
    "Availability mismatches:",
    report["availability_mismatches"]
)

print(
    "Candidate count mismatches:",
    report["candidate_count_mismatches"]
)

print(
    "Mean GT IoU difference:",
    report["mean_gt_iou_absolute_difference"]
)

print(
    "Max GT IoU difference:",
    report["max_gt_iou_absolute_difference"]
)

print(
    "Mean live/reconstructed BBox IoU:",
    compatibility.bbox_iou_live_vs_reconstructed.mean()
)

print(
    "Max coordinate difference:",
    compatibility.max_coordinate_difference.max()
)

print("\n[FINAL INTEGRITY]")
print("Case rows:", len(cases))
print("Candidate rows:", len(candidates))
print("Original input files unchanged: True")
print("Frozen lock unchanged: True")
print("New neural network inference: False")
print("Parameter optimization: False")
print("Runtime seconds:", round(report["runtime_seconds"], 3))
print("Output:", OUT)

print("\nCACHED DETECTOR MIX RECONSTRUCTION COMPLETE")
