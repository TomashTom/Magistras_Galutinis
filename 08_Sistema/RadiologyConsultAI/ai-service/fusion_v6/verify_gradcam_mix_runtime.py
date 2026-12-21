import gc
import json
import time
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gradcam_mix_final import (
    GradCAMMIX,
    build_anatomy_features
)

from gradcam_mix_metrics import (
    evaluate_heatmap,
    xywh_to_xyxy,
    point_inside_boxes
)

EXP = Path(__file__).resolve().parent

GRAD = EXP / "results/gradcam_mix_v1"
VAL = GRAD / "validation_final"
FINAL = GRAD / "final_component"

DET_ANA = (
    EXP / "results/detector_mix_v1"
    / "anatomy_integration/inference"
)

OUT = FINAL / "runtime_verification"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

print("=" * 90)
print("GRAD-CAM MIX - LIVE RUNTIME VERIFICATION")
print("=" * 90)


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):

            h.update(block)

    return h.hexdigest()


# ==================================================
# Frozen validation and component configuration.
# ==================================================

lock_path = VAL / "_FROZEN.json"

lock = read_json(lock_path)
lock_hash = sha256_file(lock_path)

assert lock["status"] == "FROZEN"

config_path = FINAL / "gradcam_mix_config.json"

config = read_json(config_path)

preparation = read_json(

    FINAL / "final_configuration_preparation_report.json"
)

assert preparation["config_sha256"] == (
    sha256_file(config_path)
)

assert preparation["test_images_used"] is False

assert preparation["validation_lock_sha256"] == (
    lock_hash
)

entry = lock["cohorts"]["MODERN_COMMON"]

manifest = Path(entry["path"])

assert sha256_file(manifest) == entry["sha256"]

valid = pd.read_csv(

    manifest,

    dtype={"sha256": str}
)

assert len(valid) == 154
assert valid.sha256.is_unique

assert valid.label.eq(1).sum() == 46
assert valid.label.eq(0).sum() == 108

print("Configuration integrity: PASS")
print("Validation integrity: PASS")


# ==================================================
# Select six representative validation images.
#
# Three positive sources, two negatives and
# the positive image with missing anatomy.
# ==================================================

feature_manifest = pd.read_csv(

    GRAD / "anatomy_integration"
    / "anatomy_feature_manifest.csv",

    dtype={"sha256": str}
)

audit = valid.merge(

    feature_manifest[[

        "sha256",

        "anatomy_available",

        "gt_anatomy_coverage"
    ]],

    on="sha256",

    validate="one_to_one"
)

selected = []

for source in ["BoneFract", "MURA", "PediaSHF"]:

    subset = audit[

        audit.label.eq(1)

        & audit.source.eq(source)

        & audit.anatomy_available.eq(True)
    ]

    assert len(subset) > 0

    selected.append(

        subset.sort_values("sha256").iloc[0]
    )

for source in ["BoneFract", "MURA"]:

    subset = audit[

        audit.label.eq(0)

        & audit.source.eq(source)
    ]

    assert len(subset) > 0

    selected.append(

        subset.sort_values("sha256").iloc[0]
    )

missing = audit[

    audit.label.eq(1)

    & audit.anatomy_available.eq(False)
]

assert len(missing) == 1

selected.append(missing.iloc[0])

sample = pd.DataFrame(selected)

assert len(sample) == 6
assert sample.sha256.is_unique

print("\nVERIFICATION SAMPLE")

print(

    sample[[

        "source",

        "label",

        "anatomy_available",

        "width",

        "height"

    ]].to_string(index=False)
)


# ==================================================
# Verified anatomy cache.
# ==================================================

def load_anatomy(row):

    path = (

        DET_ANA / "masks"

        / f"{row.sha256}.npz"
    )

    diag_path = (

        DET_ANA / "diagnostics"

        / f"{row.sha256}.json"
    )

    diag = read_json(diag_path)

    assert diag["sha256"] == row.sha256

    assert diag["method"] == "MIX_E"

    assert diag["component_lock_sha256"] == (

        lock["dependencies"]["anatomy"]["sha256"]
    )

    assert sha256_file(path) == (

        diag["mask_file_sha256"]
    )

    with np.load(path, allow_pickle=False) as data:

        masks = data["masks"].astype(bool)

        union = data["union_mask"].astype(bool)

    assert masks.shape == (

        3, int(row.height), int(row.width)
    )

    assert union.shape == (

        int(row.height), int(row.width)
    )

    assert np.array_equal(

        masks.any(axis=0),

        union
    )

    return {

        "masks": masks,

        "union_mask": union
    }


# ==================================================
# Reproduce anatomy features exactly.
# ==================================================

def verify_features(row, anatomy):

    actual = build_anatomy_features(

        anatomy,

        int(row.width),

        int(row.height)
    )

    path = (

        GRAD / "anatomy_integration"
        / "anatomy_features"

        / f"{row.sha256}.npz"
    )

    reference = feature_manifest[

        feature_manifest.sha256.eq(row.sha256)
    ].iloc[0]

    assert sha256_file(path) == (

        reference.feature_file_sha256
    )

    with np.load(path, allow_pickle=False) as expected:

        for key in expected.files:

            assert key in actual

            a = actual[key]
            b = expected[key]

            assert a.shape == b.shape

            assert np.array_equal(a, b), (

                row.sha256,

                key,

                float(

                    np.max(

                        np.abs(

                            a.astype(float)

                            - b.astype(float)
                        )
                    )
                )
            )

    return actual


# ==================================================
# Output verification.
# ==================================================

def verify_output(result):

    assert result["coordinate_frame"] == (

        "ORIGINAL_IMAGE_NORMALIZED"
    )

    points = result["points"]

    assert result["candidate_count"] == len(points)

    if result["output_type"] == "HEATMAP":

        cam = result["heatmap"]

        assert cam is not None

        assert cam.shape == (256, 256)

        assert np.isfinite(cam).all()

        assert cam.min() >= -1e-7

        assert cam.max() <= 1.000001

        assert len(points) <= 5

    else:

        assert result["heatmap"] is None

        assert len(points) <= 10

    for point in points:

        assert 0 <= float(point["x"]) <= 1

        assert 0 <= float(point["y"]) <= 1

        assert np.isfinite(float(point["score"]))


# ==================================================
# Compare live and cached fusion.
# ==================================================

def compare_predictions(first, second):

    assert first["output_type"] == second["output_type"]

    assert first["candidate_count"] == (

        second["candidate_count"]
    )

    if first["heatmap"] is not None:

        difference = float(

            np.max(

                np.abs(

                    first["heatmap"]

                    - second["heatmap"]
                )
            )
        )

        assert difference <= 1e-7

    else:

        difference = 0.0

    a = first["points"]
    b = second["points"]

    assert len(a) == len(b)

    for x, y in zip(a, b):

        assert abs(float(x["x"]) - float(y["x"])) <= 1e-9

        assert abs(float(x["y"]) - float(y["y"])) <= 1e-9

    return difference


# ==================================================
# Live inference.
# ==================================================

assert torch.cuda.is_available()

component = GradCAMMIX(

    device="cuda:0",

    verify_hashes=True
)

METHODS = [

    "CAM_A",

    "CAM_B",

    "CAM_C",

    "CAM_D",

    "CAM_E",

    "CAM_F",

    "CAM_G"
]

records = []

feature_checks = 0
output_checks = 0
cache_checks = 0
fallback_checks = 0

maximum_cache_difference = 0.0

try:

    for index, row in enumerate(

        sample.itertuples(index=False),

        1
    ):

        path = Path(row.image_path)

        assert sha256_file(path) == row.sha256

        anatomy = load_anatomy(row)

        features = verify_features(

            row,

            anatomy
        )

        feature_checks += 1

        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()

        prediction = component.predict_all_methods(

            image=path,

            methods=METHODS,

            anatomy_result=anatomy,

            use_anatomy=True,

            return_individual=True
        )

        torch.cuda.synchronize()

        memory_mb = (

            torch.cuda.max_memory_allocated()

            / (1024 ** 2)
        )

        assert prediction["anatomy_computed"] is False

        assert prediction["unique_base_models"] == 10

        assert prediction["modern_model_inferences"] == 10

        assert prediction["legacy_model_inferences"] == 1

        assert len(prediction["methods"]) == 7

        for method in METHODS:

            result = prediction["methods"][method]

            verify_output(result)

            output_checks += 1

            cached = component.fuse_cached(

                individual=prediction["individual"],

                anatomy=features,

                method_name=method,

                image_shape=(row.height, row.width),

                legacy=prediction["legacy"]
            )

            difference = compare_predictions(

                result,

                cached
            )

            maximum_cache_difference = max(

                maximum_cache_difference,

                difference
            )

            cache_checks += 1

            record = {

                "sha256": row.sha256,

                "source": row.source,

                "label": int(row.label),

                "method": method,

                "output_type": result["output_type"],

                "anatomy_available":

                    result["anatomy_available"],

                "candidate_count":

                    result["candidate_count"],

                "fusion_ms":

                    result["fusion_ms"],

                "image_total_ms":

                    prediction["timing"]["total_ms"],

                "peak_gpu_memory_mb": memory_mb,

                "cache_max_difference": difference
            }

            # Localization metrics only for positives.

            if row.label == 1:

                boxes = xywh_to_xyxy(

                    json.loads(

                        row.evaluation_boxes_json
                    )
                )

                if result["heatmap"] is not None:

                    metrics = evaluate_heatmap(

                        result["heatmap"],

                        boxes,

                        anatomy_mask=features["union_mask"]
                    )

                    record.update({

                        "top1_hit": metrics["top1_hit"],

                        "top3_hit": metrics["top3_hit"],

                        "top5_hit": metrics["top5_hit"],

                        "pixel_ap": metrics["pixel_ap"]
                    })

                else:

                    hits = [

                        point_inside_boxes(

                            (

                                float(p["x"]),

                                float(p["y"])
                            ),

                            boxes
                        )

                        for p in result["points"]
                    ]

                    record.update({

                        "top1_hit": int(any(hits[:1])),

                        "top3_hit": int(any(hits[:3])),

                        "top5_hit": int(any(hits[:5])),

                        "pixel_ap": np.nan
                    })

            records.append(record)

            # Verify explicit missing-anatomy policy
            # without rerunning the GPU.

            if not features["union_mask"].any():

                if result["raw_heatmap"] is not None:

                    assert np.array_equal(

                        result["heatmap"],

                        result["raw_heatmap"]
                    )

                    fallback_checks += 1

                elif method == "CAM_D":

                    assert result["points"] == (

                        result["raw_points"]
                    )

                    fallback_checks += 1

        combined = component.build_candidate_pool(

            prediction,

            methods=METHODS,

            per_method_k=5
        )

        for candidate in combined:

            assert 0 <= candidate["x"] <= 1

            assert 0 <= candidate["y"] <= 1

            assert candidate["support_count"] >= 1

        print(

            f"IMAGE {index}/6"

            f" | source={row.source}"

            f" | label={row.label}"

            f" | anatomy={bool(features['union_mask'].any())}"

            f" | methods=7"

            f" | combined_points={len(combined)}"

            f" | GPU_MB={memory_mb:.1f}"

            f" | total_ms={prediction['timing']['total_ms']:.1f}",

            flush=True
        )

        del prediction, combined

finally:

    component.close()

    gc.collect()

    torch.cuda.empty_cache()


# ==================================================
# Save verification results.
# ==================================================

results = pd.DataFrame(records)

assert len(results) == 42

assert feature_checks == 6

assert output_checks == 42

assert cache_checks == 42

assert fallback_checks == 5

assert not results.duplicated([

    "sha256",

    "method"

]).any()

case_path = OUT / "runtime_verification_cases.csv"

results.to_csv(

    case_path,

    index=False,

    encoding="utf-8-sig"
)

print("\nRUNTIME METHOD CHECKS")

print(

    results.groupby("method").agg(

        cases=("sha256", "size"),

        mean_points=("candidate_count", "mean"),

        mean_fusion_ms=("fusion_ms", "mean"),

        maximum_cache_difference=(

            "cache_max_difference", "max"
        )

    ).round(6).to_string()
)


# ==================================================
# Final report.
# ==================================================

report = {

    "status":

        "GRADCAM_RUNTIME_SMOKE_VERIFIED",

    "validation_images": 6,

    "positive_images": 4,

    "negative_images": 2,

    "methods": METHODS,

    "method_outputs_verified": output_checks,

    "anatomy_feature_checks": feature_checks,

    "cached_fusion_checks": cache_checks,

    "maximum_cached_fusion_difference":

        maximum_cache_difference,

    "missing_anatomy_fallback_checks":

        fallback_checks,

    "maximum_gpu_memory_mb":

        float(results.peak_gpu_memory_mb.max()),

    "all_methods_executed": True,

    "external_anatomy_reused": True,

    "historical_cache_reproduction_verified": False,

    "full_valid_refit_verified": False,

    "full_negative_validation_verified": False,

    "test_images_used": False,

    "model_weights_modified": False,

    "gradcam_component_frozen": False,

    "config_sha256":

        sha256_file(config_path),

    "runtime_sha256":

        sha256_file(EXP / "gradcam_mix_final.py"),

    "validation_lock_sha256":

        lock_hash,

    "case_metrics_sha256":

        sha256_file(case_path),

    "runtime_seconds":

        time.perf_counter() - START
}

(OUT / "runtime_verification_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

