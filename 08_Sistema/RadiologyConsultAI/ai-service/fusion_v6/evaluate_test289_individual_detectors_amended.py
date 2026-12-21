from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch

from detector_mix_final import DetectorMIX

P = Path(__file__).resolve().parent

R = P / "results/fusion_v6/final_test_evaluation"

FINAL = P / "results/fusion_v6/final_component"

T = R / "TEST_EXTENSION/TEST_EXTENSION289"

INPUT = T / "live_evaluation/case_predictions.csv"

OUT = T / "individual_detector_evaluation"

CACHE = OUT / "case_cache"

MODELS = [
    "YOLO11s_V5_C",
    "YOLO26s_V5_C",
    "YOLOv8s_V5_C",
    "FasterRCNN_V5_A",
]

LOCK_SHA = (
    "8f3071e3c20c5986842101ad81cd50c7d"
    "3102152d73abb6ad9c2adc6422937d1"
)

def sha(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

def save_json(path, obj):
    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    tmp.replace(path)

print("=" * 75)
print("TEST289 - FROZEN INDIVIDUAL DETECTOR INFERENCE")
print("=" * 75)

# ============================================================
# 1. FROZEN SYSTEM INTEGRITY
# ============================================================

lock_path = FINAL / "fusion_v6_FROZEN.json"

assert sha(lock_path) == LOCK_SHA

lock = json.loads(
    lock_path.read_text(encoding="utf-8-sig")
)

assert lock["status"] == "FULL_FUSION_V6_FROZEN"

EXIF_AMENDMENT_PATH = (
    T / "exif_orientation_amendment.json"
)

EXIF_AMENDMENT = json.loads(
    EXIF_AMENDMENT_PATH.read_text(
        encoding="utf-8-sig"
    )
)

CANONICAL_IMAGE = Path(
    EXIF_AMENDMENT["canonical_image"]["path"]
)

AFFECTED_SHA = (
    "e984ccbb10a411496d0f55de9c20aacbf4"
    "d256b17bfc2b8f63b56dbf5aa2dccf"
)

assert sha(CANONICAL_IMAGE) == (
    EXIF_AMENDMENT["canonical_image"]["sha256"]
)

PRESERVATION_PATH = (
    OUT / "detector_exif_amendment.json"
)

PRESERVATION = json.loads(
    PRESERVATION_PATH.read_text(
        encoding="utf-8-sig"
    )
)

assert sha(EXIF_AMENDMENT_PATH) == (
    PRESERVATION["exif_amendment_sha256"]
)

assert sha(Path(__file__)) == (
    PRESERVATION["amended_script_sha256"]
)

assert sha(
    Path(PRESERVATION["original_script_path"])
) == PRESERVATION["original_script_sha256"]

PRESERVED = PRESERVATION["preserved_predictions"]

input_hash = sha(INPUT)

runtime_hash = sha(P / "detector_mix_final.py")

script_hash = sha(Path(__file__))

data = pd.read_csv(INPUT)

assert len(data) == 289
assert data.sha256.is_unique
assert data.gt_fracture.sum() == 63

assert torch.cuda.is_available()

print("Frozen Fusion V6 lock: PASS")
print("Images:", len(data))
print("Positive:", int(data.gt_fracture.sum()))
print("Negative:", int((data.gt_fracture == 0).sum()))
print("GPU:", torch.cuda.get_device_name(0))

OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. LOAD FROZEN DETECTORS
# ============================================================

detector = DetectorMIX(
    method="MIX_FULL_HYBRID",
    device="cuda:0",
    verify_hashes=True
)

members = list(
    detector.methods["MIX_FULL_HYBRID"]["members"]
)

assert set(members) == set(MODELS)

detector.load_models(MODELS)

print("\nLoaded models:")

for model in MODELS:
    print(" -", model)

identity = {
    "fusion_lock_sha256": LOCK_SHA,
    "input_sha256": input_hash,
    "detector_runtime_sha256": runtime_hash,
    "evaluation_script_sha256": script_hash,
    "models": MODELS,
    "torch_version": str(torch.__version__),
    "cuda_version": str(torch.version.cuda),
    "gpu": torch.cuda.get_device_name(0),
    "coordinate_frame": "NORMALIZED_XYXY",
}

# ============================================================
# 3. INDIVIDUAL INFERENCE
# ============================================================

records = []
case_records = []

new_cases = 0
cached_cases = 0

start = time.perf_counter()

torch.cuda.reset_peak_memory_stats()

try:

    for i, row in enumerate(
        data.itertuples(index=False),
        start=1
    ):

        image_path = Path(row.image_path)

        assert image_path.is_file(), image_path

        assert sha(image_path) == row.sha256, (
            "Image SHA256 mismatch",
            row.sha256,
            str(image_path)
        )

        cache_path = CACHE / f"{row.sha256}.json"

        if cache_path.exists():

            obj = json.loads(
                cache_path.read_text(
                    encoding="utf-8-sig"
                )
            )

            if row.sha256 in PRESERVED:

                assert sha(cache_path) == (
                    PRESERVED[row.sha256]["sha256"]
                )

                expected_identity = dict(identity)

                expected_identity[
                    "evaluation_script_sha256"
                ] = PRESERVATION[
                    "original_script_sha256"
                ]

                assert obj["identity"] == expected_identity

            else:

                assert obj["identity"] == identity
            assert obj["sha256"] == row.sha256
            assert set(obj["predictions"]) == set(MODELS)

            cached_cases += 1

        else:

            with torch.inference_mode():

                inference_path = (
                    CANONICAL_IMAGE
                    if row.sha256 == AFFECTED_SHA
                    else image_path
                )

                prediction = detector.predict_individual(
                    str(inference_path),
                    members=MODELS
                )

            torch.cuda.synchronize()

            assert set(prediction) == set(MODELS)

            saved = {}

            for model in MODELS:

                item = prediction[model]

                assert item["coordinate_frame"] == (
                    "NORMALIZED_XYXY"
                )

                boxes = np.asarray(
                    item["boxes"],
                    dtype=np.float64
                ).reshape(-1, 4)

                scores = np.asarray(
                    item["scores"],
                    dtype=np.float64
                ).reshape(-1)

                assert len(boxes) == len(scores)

                assert np.isfinite(boxes).all()
                assert np.isfinite(scores).all()

                assert (boxes >= -1e-6).all()
                assert (boxes <= 1 + 1e-6).all()

                assert (scores >= 0).all()
                assert (scores <= 1).all()

                assert (
                    boxes[:, 2] > boxes[:, 0]
                ).all()

                assert (
                    boxes[:, 3] > boxes[:, 1]
                ).all()

                # Rank by the original detector confidence.
                order = np.argsort(
                    -scores,
                    kind="stable"
                )

                boxes = boxes[order]
                scores = scores[order]

                saved[model] = {
                    "boxes": boxes.tolist(),
                    "scores": scores.tolist(),
                    "image_shape": [
                        int(v)
                        for v in item["image_shape"]
                    ],
                    "inference_ms": float(
                        item["inference_ms"]
                    ),
                }

            obj = {
                "identity": identity,
                "sha256": row.sha256,
                "test_id": str(row.test_id),
                "inference_image_path": str(inference_path),
                "inference_image_sha256": sha(inference_path),
                "canonicalized_input": (
                    row.sha256 == AFFECTED_SHA
                ),
                "predictions": saved,
            }

            save_json(cache_path, obj)

            new_cases += 1

        # Export all candidates and case-level summaries.

        for model in MODELS:

            item = obj["predictions"][model]

            boxes = item["boxes"]
            scores = item["scores"]

            assert len(boxes) == len(scores)

            case_records.append({
                "sha256": row.sha256,
                "test_id": row.test_id,
                "method": model,
                "label": int(row.gt_fracture),
                "source": row.source,
                "candidate_count": len(boxes),
                "maximum_score": (
                    max(scores) if scores else 0.0
                ),
                "inference_ms": item["inference_ms"],
            })

            for rank, (box, score) in enumerate(
                zip(boxes, scores),
                start=1
            ):

                records.append({
                    "sha256": row.sha256,
                    "method": model,
                    "rank": rank,
                    "label": int(row.gt_fracture),
                    "source": row.source,
                    "score": score,
                    "x1": box[0],
                    "y1": box[1],
                    "x2": box[2],
                    "y2": box[3],
                })

        if i % 25 == 0 or i == len(data):

            elapsed = time.perf_counter() - start

            print(
                f"[{i:3d}/{len(data)}] "
                f"New={new_cases} "
                f"Cached={cached_cases} "
                f"Elapsed={elapsed:.1f}s"
            )

    peak_allocated = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved() / 1024**3
    )

finally:

    detector.close()

# ============================================================
# 4. SAVE RESULTS
# ============================================================

cases = pd.DataFrame(case_records)

candidates = pd.DataFrame(records)

assert len(cases) == 289 * 4

assert not cases.duplicated(
    ["sha256", "method"]
).any()

assert cases.groupby("method").size().eq(289).all()

assert cases.candidate_count.sum() == len(candidates)

for entry in PRESERVED.values():
    assert sha(entry["path"]) == entry["sha256"]

assert sha(CANONICAL_IMAGE) == (
    EXIF_AMENDMENT["canonical_image"]["sha256"]
)

assert sha(INPUT) == input_hash

assert sha(lock_path) == LOCK_SHA

assert sha(P / "detector_mix_final.py") == runtime_hash

cases.to_csv(
    OUT / "case_predictions.csv",
    index=False
)

candidates.to_csv(
    OUT / "candidate_predictions.csv",
    index=False
)

summary = cases.groupby("method").agg(
    images=("sha256", "count"),
    candidates=("candidate_count", "sum"),
    mean_candidates=("candidate_count", "mean"),
    mean_inference_ms=("inference_ms", "mean"),
    median_inference_ms=("inference_ms", "median"),
)

summary.to_csv(
    OUT / "inference_summary.csv"
)

report = {
    "status": "TEST289_INDIVIDUAL_INFERENCE_COMPLETE",
    "identity": identity,
    "images": len(data),
    "positive_images": 63,
    "negative_images": 226,
    "individual_detectors": 4,
    "case_prediction_rows": len(cases),
    "candidate_prediction_rows": len(candidates),
    "new_cases": new_cases,
    "technical_exif_amendment_applied": True,
    "canonicalized_images": 1,
    "preserved_original_predictions": len(PRESERVED),
    "preserved_prediction_files_unchanged": True,
    "original_evaluation_script_sha256": (
        PRESERVATION["original_script_sha256"]
    ),
    "exif_amendment_sha256": sha(EXIF_AMENDMENT_PATH),
    "cached_cases": cached_cases,
    "runtime_seconds": time.perf_counter() - start,
    "peak_gpu_allocated_gb": peak_allocated,
    "peak_gpu_reserved_gb": peak_reserved,
    "original_fusion_predictions_changed": False,
    "frozen_lock_changed": False,
    "model_training": False,
    "parameter_optimization": False,
    "test_based_model_selection": False,
    "classifier_inference_repeated": False,
    "anatomy_inference_repeated": False,
    "gradcam_inference_repeated": False,
    "ground_truth_used_for_candidate_selection": False,
    "clinical_validation_completed": False,
}

save_json(
    OUT / "inference_report.json",
    report
)

print("\n[INFERENCE SUMMARY]")

print(summary.round(4).to_string())

print("\n[FINAL INTEGRITY]")
print("Images:", len(data))
print("Case prediction rows:", len(cases))
print("Candidate prediction rows:", len(candidates))
print("Original Fusion predictions unchanged: True")
print("Frozen lock unchanged: True")
print("Model training: False")
print("Parameter optimization: False")
print("Peak GPU allocated GB:", round(peak_allocated, 3))
print("Runtime seconds:", round(report["runtime_seconds"], 3))
print("Output:", OUT)

print("\nTEST289 INDIVIDUAL INFERENCE COMPLETE")
