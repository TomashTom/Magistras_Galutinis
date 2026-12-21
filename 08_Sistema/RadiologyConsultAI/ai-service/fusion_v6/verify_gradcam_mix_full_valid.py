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
    boxes_to_mask,
    point_inside_boxes
)

EXP = Path(__file__).resolve().parent

GRAD = EXP / "results/gradcam_mix_v1"
VAL = GRAD / "validation_final"
INF = GRAD / "inference"
ANA = GRAD / "anatomy_integration"
FINAL = GRAD / "final_component"

DET_ANA = (
    EXP / "results/detector_mix_v1"
    / "anatomy_integration/inference"
)

OUT = FINAL / "full_valid_verification"

MAPS = OUT / "heatmaps"

POINTS = OUT / "ranked_points"

for folder in [OUT, MAPS, POINTS]:

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

START = time.perf_counter()

SHAPE = (256, 256)

METHODS = [
    "CAM_A",
    "CAM_B",
    "CAM_C",
    "CAM_D",
    "CAM_E",
    "CAM_F",
    "CAM_G"
]

print("=" * 90)
print("GRAD-CAM MIX - FULL VALID VERIFICATION")
print("=" * 90)


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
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
# Frozen dependencies.
# ==================================================

lock_path = VAL / "_FROZEN.json"

lock = read_json(lock_path)

lock_hash = sha256_file(lock_path)

assert lock["status"] == "FROZEN"

for name, entry in lock["dependencies"].items():

    assert sha256_file(
        entry["path"]
    ) == entry["sha256"]

config_path = FINAL / "gradcam_mix_config.json"

config = read_json(config_path)

smoke = read_json(

    FINAL / "runtime_verification"
    / "runtime_verification_report.json"
)

assert smoke["status"] == (
    "GRADCAM_RUNTIME_SMOKE_VERIFIED"
)

assert smoke["config_sha256"] == (
    sha256_file(config_path)
)

assert smoke["runtime_sha256"] == (
    sha256_file(EXP / "gradcam_mix_final.py")
)

assert smoke["validation_lock_sha256"] == lock_hash

assert smoke["test_images_used"] is False

print("Frozen dependencies: PASS")
print("Runtime smoke verification: PASS")


# ==================================================
# Validation manifest.
# ==================================================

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

print("Validation images:", len(valid))
print("Positives:", valid.label.eq(1).sum())
print("Negatives:", valid.label.eq(0).sum())


# ==================================================
# Anatomy feature references.
# ==================================================

anatomy_report = read_json(

    ANA / "anatomy_preparation_report.json"
)

feature_path = ANA / "anatomy_feature_manifest.csv"

assert sha256_file(feature_path) == (

    anatomy_report["feature_manifest_sha256"]
)

feature_manifest = pd.read_csv(

    feature_path,

    dtype={"sha256": str}

).set_index("sha256")


def load_anatomy(row):

    path = (

        DET_ANA / "masks"

        / f"{row.sha256}.npz"
    )

    diag = read_json(

        DET_ANA / "diagnostics"

        / f"{row.sha256}.json"
    )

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

        3, row.height, row.width
    )

    assert union.shape == (

        row.height, row.width
    )

    assert np.array_equal(

        masks.any(axis=0),

        union
    )

    return {

        "masks": masks,

        "union_mask": union
    }


def verify_features(digest, features):

    path = (

        ANA / "anatomy_features"

        / f"{digest}.npz"
    )

    expected_hash = feature_manifest.loc[

        digest,

        "feature_file_sha256"
    ]

    assert sha256_file(path) == expected_hash

    with np.load(path, allow_pickle=False) as data:

        for key in data.files:

            assert np.array_equal(

                data[key],

                features[key]
            ), (digest, key)


# ==================================================
# Previous CAM inference metadata.
# ==================================================

inference_report = read_json(

    INF / "inference_report_positive.json"
)

assert inference_report["validation_lock_sha256"] == (

    lock_hash
)

assert inference_report["core_sha256"] == (

    sha256_file(EXP / "gradcam_mix_core.py")
)

jobs_path = Path(

    lock["positive_jobs"]["path"]
)

assert sha256_file(jobs_path) == (

    lock["positive_jobs"]["sha256"]
)

jobs = pd.read_csv(

    jobs_path,

    dtype={"sha256": str}
)

jobs = jobs[

    jobs.model_id.isin(config["models"])

    & jobs.sha256.isin(

        valid.loc[valid.label.eq(1), "sha256"]
    )
]

assert len(jobs) == 46 * 10

job_lookup = jobs.set_index([

    "model_id",

    "sha256"

]).to_dict("index")


# ==================================================
# Previously evaluated fixed method references.
# ==================================================

mix_report = read_json(

    ANA / "cam_distance_mix"

    / "cam_anatomy_mix_report.json"
)

modern_path = (

    ANA / "cam_distance_mix"

    / "cam_anatomy_case_metrics.csv"
)

assert sha256_file(modern_path) == (

    mix_report["case_metrics_sha256"]
)

modern = pd.read_csv(

    modern_path,

    dtype={"sha256": str}
)

historical_report = read_json(

    GRAD / "historical_comparison"

    / "historical_comparison_report.json"
)

historical_path = (

    GRAD / "historical_comparison"

    / "historical_case_metrics.csv"
)

assert sha256_file(historical_path) == (

    historical_report["case_metrics_sha256"]
)

historical = pd.read_csv(

    historical_path,

    dtype={"sha256": str}
)

references = {}

fixed_modern = {

    "CAM_A":

        "MULTI_DENSENET_V5_D|||ADD_INSIDE_W0.50",

    "CAM_B":

        "IND_DENSENET_V5_B|||SOFT_GAUSSIAN_A0.10"
}

for method, recipe in fixed_modern.items():

    subset = modern[

        modern.configuration.eq(recipe)
    ]

    assert len(subset) == 46

    references[method] = subset.set_index(

        "sha256"
    ).to_dict("index")

for method in ["CAM_F", "CAM_G"]:

    recipe = config["methods"][method]

    subset = historical[

        historical.model_id.eq(

            recipe["model_id"]
        )

        & historical.evaluation.eq(

            "LEGACY_CONTROLLED"
        )

        & historical.method.eq(

            recipe["legacy_configuration"]
        )
    ]

    assert len(subset) == 46

    references[method] = subset.set_index(

        "sha256"
    ).to_dict("index")

print("Historical reference metrics: PASS")


# ==================================================
# JSON serialization.
# ==================================================

def json_safe(value):

    if isinstance(value, dict):

        return {

            str(k): json_safe(v)

            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            json_safe(v)
            for v in value
        ]

    if isinstance(value, np.ndarray):

        return json_safe(value.tolist())

    if isinstance(value, np.generic):

        return json_safe(value.item())

    if isinstance(value, float):

        if not np.isfinite(value):

            return None

    return value


# ==================================================
# Compare live and previous individual CAM maps.
# ==================================================

def compare_individual(digest, individual):

    result = []

    for model_id, live in individual.items():

        job = job_lookup[(model_id, digest)]

        metadata = read_json(

            INF / "metadata"

            / f"{job['job_id']}.json"
        )

        assert metadata["sha256"] == digest
        assert metadata["model_id"] == model_id

        path = (

            INF / "maps"

            / model_id

            / f"{digest}.npz"
        )

        # Some earlier metadata versions may use
        # different names for the map-file checksum.

        checksum_keys = [

            "map_file_sha256",

            "maps_sha256",

            "map_sha256",

            "map_npz_sha256"
        ]

        available_keys = [

            key for key in checksum_keys

            if key in metadata
        ]

        if available_keys:

            expected = metadata[available_keys[0]]

            assert sha256_file(path) == expected

        with np.load(

            path,

            allow_pickle=False

        ) as previous:

            assert set(previous.files) == (

                set(live["maps"])
            )

            for method in previous.files:

                a = np.asarray(

                    live["maps"][method],

                    dtype=np.float64
                )

                b = np.asarray(

                    previous[method],

                    dtype=np.float64
                )

                assert a.shape == b.shape == SHAPE

                delta = np.abs(a-b)

                result.append({

                    "sha256": digest,

                    "model_id": model_id,

                    "cam_configuration": method,

                    "maximum_absolute_difference":

                        float(delta.max()),

                    "mean_absolute_difference":

                        float(delta.mean()),

                    "exact_equal":

                        bool(np.array_equal(a,b)),

                    "reference_checksum_verified":

                        bool(available_keys)
                })

    return result


# ==================================================
# Verify component outputs.
# ==================================================

def verify_result(result):

    assert result["coordinate_frame"] == (

        "ORIGINAL_IMAGE_NORMALIZED"
    )

    points = result["points"]

    assert len(points) == result["candidate_count"]

    if result["output_type"] == "HEATMAP":

        cam = result["heatmap"]

        assert cam is not None

        assert cam.shape == SHAPE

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

        assert np.isfinite(

            float(point["score"])
        )


# ==================================================
# Main inference.
# ==================================================

component = GradCAMMIX(

    device="cuda:0",

    verify_hashes=True
)

records = []

individual_checks = []

fixed_checks = []

artifact_records = []

timings = []

feature_checks = 0

fallback_checks = 0

try:

    for index, row in enumerate(

        valid.itertuples(index=False),

        1
    ):

        path = Path(row.image_path)

        assert sha256_file(path) == row.sha256

        anatomy = load_anatomy(row)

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

        features = prediction["anatomy_features"]

        verify_features(

            row.sha256,

            features
        )

        feature_checks += 1

        anatomy_available = bool(

            features["union_mask"].any()
        )

        if row.label == 1:

            boxes = xywh_to_xyxy(

                json.loads(

                    row.evaluation_boxes_json
                )
            )

            gt_mask = boxes_to_mask(

                boxes,

                SHAPE
            )

            assert gt_mask.any()

            individual_checks.extend(

                compare_individual(

                    row.sha256,

                    prediction["individual"]
                )
            )

        else:

            boxes = None

            gt_mask = None

        heatmap_data = {}

        point_data = {}

        for method in METHODS:

            result = prediction["methods"][method]

            verify_result(result)

            points = result["points"]

            cam = result["heatmap"]

            record = {

                "sha256": row.sha256,

                "source": row.source,

                "label": int(row.label),

                "fold": int(row.cam_fold),

                "patient_group":

                    row.global_patient_group,

                "method": method,

                "output_type":

                    result["output_type"],

                "anatomy_available":

                    anatomy_available,

                "candidate_count":

                    len(points),

                "fusion_ms":

                    result["fusion_ms"]
            }

            # --------------------------------------
            # Heatmap diagnostics for all images.
            # --------------------------------------

            if cam is not None:

                heatmap_data[method] = (

                    cam.astype(np.float32)
                )

                total = float(cam.sum())

                record.update({

                    "empty_map":

                        int(total <= 1e-12),

                    "map_mean":

                        float(cam.mean()),

                    "map_max":

                        float(cam.max()),

                    "anatomy_energy":

                        float(

                            cam[
                                features["union_mask"]
                            ].sum() / total

                        )

                        if total > 1e-12

                        and anatomy_available

                        else np.nan
                })

            else:

                record["empty_map"] = int(

                    len(points) == 0
                )

            raw_cam = result["raw_heatmap"]

            if raw_cam is not None:

                heatmap_data[

                    method + "__RAW"

                ] = raw_cam.astype(np.float32)

            # --------------------------------------
            # Missing anatomy fallback.
            # --------------------------------------

            if not anatomy_available:

                if raw_cam is not None:

                    assert np.array_equal(

                        cam,

                        raw_cam
                    )

                    fallback_checks += 1

                elif method == "CAM_D":

                    assert points == (

                        result["raw_points"]
                    )

                    fallback_checks += 1

            # --------------------------------------
            # Positive localization metrics.
            # --------------------------------------

            if row.label == 1:

                if cam is not None:

                    metrics = evaluate_heatmap(

                        cam,

                        boxes,

                        gt_mask=gt_mask,

                        anatomy_mask=(

                            features["union_mask"]
                        )
                    )

                    record.update({

                        "top1_hit":

                            metrics["top1_hit"],

                        "top3_hit":

                            metrics["top3_hit"],

                        "top5_hit":

                            metrics["top5_hit"],

                        "pixel_ap":

                            metrics["pixel_ap"],

                        "energy_inside_gt":

                            metrics["energy_inside_gt"],

                        "distance_to_gt":

                            metrics["distance_to_gt"]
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

                        for p in points
                    ]

                    record.update({

                        "top1_hit":

                            int(any(hits[:1])),

                        "top3_hit":

                            int(any(hits[:3])),

                        "top5_hit":

                            int(any(hits[:5])),

                        "top10_hit":

                            int(any(hits[:10])),

                        "pixel_ap": np.nan
                    })

                # ----------------------------------
                # Fixed recipe reproduction.
                # ----------------------------------

                if method in references:

                    reference = references[method][

                        row.sha256
                    ]

                    check = {

                        "sha256": row.sha256,

                        "method": method
                    }

                    for metric in [

                        "top1_hit",

                        "top3_hit",

                        "top5_hit",

                        "pixel_ap"
                    ]:

                        check[metric+"_live"] = (

                            record[metric]
                        )

                        check[metric+"_reference"] = (

                            reference[metric]
                        )

                        check[metric+"_difference"] = (

                            record[metric]

                            - reference[metric]
                        )

                    fixed_checks.append(check)

            # --------------------------------------
            # Preserve localization points.
            # --------------------------------------

            point_data[method] = {

                "output_type":

                    result["output_type"],

                "points": points,

                "raw_points":

                    result["raw_points"],

                "required_models":

                    result["required_models"]
            }

            records.append(record)

        # ==========================================
        # Persist outputs for subsequent Fusion.
        # ==========================================

        map_path = MAPS / f"{row.sha256}.npz"

        with map_path.open("wb") as file:

            np.savez_compressed(

                file,

                **heatmap_data
            )

        combined = component.build_candidate_pool(

            prediction,

            methods=METHODS,

            per_method_k=5
        )

        point_path = POINTS / f"{row.sha256}.json"

        payload = {

            "sha256": row.sha256,

            "image_shape":

                [row.height, row.width],

            "coordinate_frame":

                "ORIGINAL_IMAGE_NORMALIZED",

            "anatomy_available":

                anatomy_available,

            "methods": point_data,

            "combined_pool": combined,

            "individual_probabilities": {

                model_id:

                    value["probability"]

                for model_id, value in

                prediction["individual"].items()
            }
        }

        point_path.write_text(

            json.dumps(

                json_safe(payload),

                allow_nan=False,

                indent=2
            ),

            encoding="utf-8"
        )

        artifact_records.append({

            "sha256": row.sha256,

            "label": int(row.label),

            "heatmap_path": str(map_path),

            "heatmap_sha256":

                sha256_file(map_path),

            "points_path": str(point_path),

            "points_sha256":

                sha256_file(point_path)
        })

        timings.append({

            "sha256": row.sha256,

            "label": int(row.label),

            "cold_start": index == 1,

            "peak_gpu_memory_mb": memory_mb,

            **prediction["timing"]
        })

        if (

            index == 1

            or index % 10 == 0

            or index == len(valid)
        ):

            print(

                f"IMAGE {index:03d}/{len(valid)}"

                f" | label={row.label}"

                f" | anatomy={anatomy_available}"

                f" | methods=7"

                f" | GPU_MB={memory_mb:.1f}"

                f" | total_ms="

                f"{prediction['timing']['total_ms']:.1f}",

                flush=True
            )

        del prediction, heatmap_data

finally:

    component.close()

    gc.collect()

    torch.cuda.empty_cache()


# ==================================================
# Save full validation results.
# ==================================================

results = pd.DataFrame(records)

individual = pd.DataFrame(individual_checks)

fixed = pd.DataFrame(fixed_checks)

artifact_manifest = pd.DataFrame(

    artifact_records
)

timing = pd.DataFrame(timings)

assert len(results) == 154 * 7

assert len(individual) == 46 * 10 * 15

assert len(fixed) == 46 * 4

assert feature_checks == 154

assert len(artifact_manifest) == 154

assert len(timing) == 154

assert not results.duplicated([

    "sha256",

    "method"

]).any()

case_path = OUT / "full_valid_case_metrics.csv"

individual_path = OUT / "individual_cam_reproduction.csv"

fixed_path = OUT / "fixed_recipe_reproduction.csv"

artifact_path = OUT / "prediction_artifact_manifest.csv"

timing_path = OUT / "full_valid_timings.csv"

for frame, path in [

    (results, case_path),

    (individual, individual_path),

    (fixed, fixed_path),

    (artifact_manifest, artifact_path),

    (timing, timing_path)
]:

    frame.to_csv(

        path,

        index=False,

        encoding="utf-8-sig"
    )


# ==================================================
# Positive validation summary.
# ==================================================

positive = results[

    results.label.eq(1)
]

summary = positive.groupby("method").agg(

    images=("sha256", "size"),

    top1=("top1_hit", "mean"),

    top3=("top3_hit", "mean"),

    top5=("top5_hit", "mean"),

    pixel_ap=("pixel_ap", "mean"),

    mean_points=("candidate_count", "mean"),

    empty_rate=("empty_map", "mean")

).reset_index().sort_values(

    ["top1", "top3", "top5"],

    ascending=False
)

assert summary.images.eq(46).all()

summary.to_csv(

    OUT / "full_valid_positive_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nFULL VALID POSITIVE RESULTS")

print(

    summary.round(6).to_string(index=False)
)


# ==================================================
# Negative validation diagnostics.
#
# CAM activation is not a fracture decision.
# ==================================================

negative = results[

    results.label.eq(0)
]

negative_summary = negative.groupby("method").agg(

    images=("sha256", "size"),

    mean_points=("candidate_count", "mean"),

    empty_rate=("empty_map", "mean"),

    mean_anatomy_energy=("anatomy_energy", "mean")

).reset_index()

assert negative_summary.images.eq(108).all()

negative_summary.to_csv(

    OUT / "negative_cam_diagnostics.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nNEGATIVE VALIDATION DIAGNOSTICS")

print(

    negative_summary.round(6)

    .to_string(index=False)
)


# ==================================================
# Individual map reproduction.
# ==================================================

reproduction = individual.groupby("model_id").agg(

    maps=("cam_configuration", "size"),

    exact_maps=("exact_equal", "sum"),

    maximum_difference=(

        "maximum_absolute_difference", "max"
    ),

    mean_difference=(

        "mean_absolute_difference", "mean"
    ),

    verified_checksums=(

        "reference_checksum_verified", "sum"
    )

).reset_index()

reproduction.to_csv(

    OUT / "individual_cam_reproduction_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nINDIVIDUAL CAM REPRODUCTION")

print(

    reproduction.round(9).to_string(index=False)
)


# ==================================================
# Fixed recipe reproduction summary.
# ==================================================

comparison = []

for method, frame in fixed.groupby("method"):

    record = {

        "method": method,

        "images": len(frame)
    }

    for metric in [

        "top1_hit",

        "top3_hit",

        "top5_hit",

        "pixel_ap"
    ]:

        record[metric+"_live"] = (

            frame[metric+"_live"].mean()
        )

        record[metric+"_reference"] = (

            frame[metric+"_reference"].mean()
        )

        record[metric+"_delta_pp"] = (

            100 * frame[

                metric+"_difference"

            ].mean()
        )

        record[metric+"_changed_cases"] = int(

            frame[

                metric+"_difference"

            ].abs().gt(1e-7).sum()
        )

    comparison.append(record)

comparison = pd.DataFrame(comparison)

comparison.to_csv(

    OUT / "fixed_recipe_reproduction_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nFIXED RECIPE REPRODUCTION")

print(

    comparison[[

        "method",

        "top1_hit_reference",

        "top1_hit_live",

        "top1_hit_delta_pp",

        "top1_hit_changed_cases",

        "top3_hit_delta_pp",

        "top5_hit_delta_pp",

        "pixel_ap_delta_pp"

    ]].round(6).to_string(index=False)
)


# ==================================================
# Warm runtime summary.
# ==================================================

warm = timing[

    ~timing.cold_start
]

print("\nWARM RUNTIME")

for metric in [

    "anatomy_ms",

    "cam_inference_ms",

    "fusion_ms",

    "total_ms"
]:

    print(

        f"{metric:20s}"

        f" | mean={warm[metric].mean():.3f}"

        f" | median={warm[metric].median():.3f}"

        f" | p95={warm[metric].quantile(0.95):.3f}"
    )

print(

    "Maximum GPU memory MB:",

    round(

        timing.peak_gpu_memory_mb.max(),

        3
    )
)


# ==================================================
# Final report.
# ==================================================

top1_changes = int(

    fixed.top1_hit_difference.abs().gt(0).sum()
)

top3_changes = int(

    fixed.top3_hit_difference.abs().gt(0).sum()
)

top5_changes = int(

    fixed.top5_hit_difference.abs().gt(0).sum()
)

best = summary.iloc[0]

report = {

    "status":

        "GRADCAM_FULL_VALID_EXECUTION_COMPLETE",

    "primary_cohort": "MODERN_COMMON",

    "validation_images": 154,

    "positive_images": 46,

    "negative_images": 108,

    "methods": METHODS,

    "method_outputs": len(results),

    "anatomy_feature_checks":

        feature_checks,

    "missing_anatomy_fallback_checks":

        fallback_checks,

    "individual_cam_reproduction_checks":

        len(individual),

    "individual_exact_maps":

        int(individual.exact_equal.sum()),

    "individual_reference_checksum_checks":

        int(

            individual.reference_checksum_verified.sum()
        ),

    "maximum_individual_cam_difference":

        float(

            individual.maximum_absolute_difference.max()
        ),

    "mean_individual_cam_difference":

        float(

            individual.mean_absolute_difference.mean()
        ),

    "fixed_recipe_reproduction_checks":

        len(fixed),

    "fixed_recipe_top1_changed_cases":

        top1_changes,

    "fixed_recipe_top3_changed_cases":

        top3_changes,

    "fixed_recipe_top5_changed_cases":

        top5_changes,

    "fixed_recipe_pointing_exact":

        top1_changes == 0

        and top3_changes == 0

        and top5_changes == 0,

    "best_refit_method":

        str(best.method),

    "best_refit_top1":

        float(best.top1),

    "best_refit_top3":

        float(best.top3),

    "best_refit_top5":

        float(best.top5),

    "saved_heatmap_files":

        len(artifact_manifest),

    "saved_point_files":

        len(artifact_manifest),

    "full_negative_validation_executed": True,

    "negative_cam_activation_treated_as_false_positive":

        False,

    "warm_mean_total_ms":

        float(warm.total_ms.mean()),

    "warm_median_total_ms":

        float(warm.total_ms.median()),

    "warm_p95_total_ms":

        float(warm.total_ms.quantile(0.95)),

    "maximum_gpu_memory_mb":

        float(timing.peak_gpu_memory_mb.max()),

    "full_valid_refit_evaluated": True,

    "engineering_acceptance_completed": False,

    "independent_evaluation": False,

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

    "individual_reproduction_sha256":

        sha256_file(individual_path),

    "fixed_reproduction_sha256":

        sha256_file(fixed_path),

    "artifact_manifest_sha256":

        sha256_file(artifact_path),

    "timings_sha256":

        sha256_file(timing_path),

    "runtime_seconds":

        time.perf_counter()-START
}

(OUT / "full_valid_verification_report.json").write_text(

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

