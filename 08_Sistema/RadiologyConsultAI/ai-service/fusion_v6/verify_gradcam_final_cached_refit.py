import json
import time
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

from gradcam_mix_final import GradCAMMIX

from gradcam_mix_metrics import (
    evaluate_heatmap,
    xywh_to_xyxy,
    point_inside_boxes
)

EXP = Path(__file__).resolve().parent

GRAD = EXP / "results/gradcam_mix_v1"
VAL = GRAD / "validation_final"
INF = GRAD / "inference"
ANA = GRAD / "anatomy_integration"

FINAL = GRAD / "final_component"
FULL = FINAL / "full_valid_verification"

OUT = FINAL / "cached_refit_verification"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

METHODS = [
    "CAM_A",
    "CAM_B",
    "CAM_C",
    "CAM_D",
    "CAM_E"
]

print("=" * 90)
print("GRAD-CAM MIX - FINAL CACHED REFIT VERIFICATION")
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
# Verify component and previous results.
# ==================================================

lock_path = VAL / "_FROZEN.json"
lock = read_json(lock_path)
lock_hash = sha256_file(lock_path)

assert lock["status"] == "FROZEN"

config_path = FINAL / "gradcam_mix_config.json"
config = read_json(config_path)

runtime_path = EXP / "gradcam_mix_final.py"

full_report_path = (
    FULL / "full_valid_verification_report.json"
)

full_report = read_json(full_report_path)

benchmark = read_json(

    FINAL / "benchmark/benchmark_report.json"
)

audit = read_json(

    FINAL / "reproduction_audit"
    / "reproduction_audit_report.json"
)

assert benchmark["status"] == (
    "GRADCAM_FINAL_BENCHMARK_COMPLETE"
)

assert full_report["status"] == (
    "GRADCAM_FULL_VALID_EXECUTION_COMPLETE"
)

assert audit["status"] == (
    "GRADCAM_REPRODUCTION_AUDIT_COMPLETE"
)

for report in [benchmark, full_report]:

    assert report["config_sha256"] == (
        sha256_file(config_path)
    )

    assert report["runtime_sha256"] == (
        sha256_file(runtime_path)
    )

    assert report["validation_lock_sha256"] == (
        lock_hash
    )

    assert report["test_images_used"] is False

assert benchmark["full_valid_report_sha256"] == (
    sha256_file(full_report_path)
)

assert benchmark["legacy_fallback_exact"]

assert benchmark[
    "repeatability_exact_ranked_coordinates"
] == 21

assert audit["severe_used_cases"] == 0

assert full_report["fixed_recipe_pointing_exact"]

print("Previous verification reports: PASS")


# ==================================================
# Frozen validation manifest.
# ==================================================

entry = lock["cohorts"]["MODERN_COMMON"]

manifest = Path(entry["path"])

assert sha256_file(manifest) == entry["sha256"]

valid = pd.read_csv(
    manifest,
    dtype={"sha256": str}
)

valid = valid[
    valid.label.eq(1)
].copy()

assert len(valid) == 46
assert valid.sha256.is_unique


# ==================================================
# Verified previous individual CAM cache.
# ==================================================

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

    & jobs.sha256.isin(valid.sha256)
]

assert len(jobs) == 460

job_lookup = jobs.set_index([

    "model_id",
    "sha256"

]).to_dict("index")


def load_cached_maps(model_id, digest):

    job = job_lookup[
        (model_id, digest)
    ]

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

    checksum_keys = [

        "map_file_sha256",
        "maps_sha256",
        "map_sha256",
        "map_npz_sha256"
    ]

    keys = [

        key for key in checksum_keys

        if key in metadata
    ]

    assert keys, "Missing cache checksum"

    assert sha256_file(path) == metadata[keys[0]]

    with np.load(path, allow_pickle=False) as data:

        maps = {

            key: data[key]

            for key in data.files
        }

    assert len(maps) == 15

    for cam in maps.values():

        assert cam.shape == (256, 256)
        assert np.isfinite(cam).all()

    return {"maps": maps}


# ==================================================
# Verified anatomy features.
# ==================================================

anatomy_report = read_json(

    ANA / "anatomy_preparation_report.json"
)

feature_path = ANA / "anatomy_feature_manifest.csv"

assert sha256_file(feature_path) == (
    anatomy_report["feature_manifest_sha256"]
)

features = pd.read_csv(

    feature_path,
    dtype={"sha256": str}

).set_index("sha256")


def load_features(digest):

    path = (

        ANA / "anatomy_features"
        / f"{digest}.npz"
    )

    assert sha256_file(path) == (

        features.loc[
            digest, "feature_file_sha256"
        ]
    )

    with np.load(path, allow_pickle=False) as data:

        result = {

            key: data[key]

            for key in data.files
        }

    result["anatomy_available"] = bool(

        result["union_mask"].any()
    )

    return result


# ==================================================
# Verified live component outputs.
# ==================================================

artifact_path = (
    FULL / "prediction_artifact_manifest.csv"
)

assert sha256_file(artifact_path) == (

    full_report["artifact_manifest_sha256"]
)

artifacts = pd.read_csv(

    artifact_path,
    dtype={"sha256": str}

).set_index("sha256")

live_case_path = FULL / "full_valid_case_metrics.csv"

assert sha256_file(live_case_path) == (

    full_report["case_metrics_sha256"]
)

live_cases = pd.read_csv(

    live_case_path,
    dtype={"sha256": str}

).set_index(["sha256", "method"])

print("Cached and live artifacts: PASS")


# ==================================================
# Cached fusion only.
# No GPU model loading or inference.
# ==================================================

component = GradCAMMIX(

    device="cpu",

    verify_hashes=True
)

records = []

try:

    for index, row in enumerate(

        valid.itertuples(index=False),

        1
    ):

        digest = row.sha256

        anatomy = load_features(digest)

        individual = {

            model_id:

                load_cached_maps(model_id, digest)

            for model_id in config["models"]
        }

        boxes = xywh_to_xyxy(

            json.loads(
                row.evaluation_boxes_json
            )
        )

        artifact = artifacts.loc[digest]

        heatmap_path = Path(
            artifact.heatmap_path
        )

        points_path = Path(
            artifact.points_path
        )

        assert sha256_file(heatmap_path) == (

            artifact.heatmap_sha256
        )

        assert sha256_file(points_path) == (

            artifact.points_sha256
        )

        live_points = read_json(points_path)

        assert live_points["sha256"] == digest

        cache = {}

        with np.load(

            heatmap_path,
            allow_pickle=False

        ) as live_maps:

            for method in METHODS:

                result = component.fuse_cached(

                    individual=individual,

                    anatomy=anatomy,

                    method_name=method,

                    image_shape=(
                        row.height, row.width
                    ),

                    candidate_cache=cache
                )

                cam = result["heatmap"]

                points = result["points"]

                previous_points = (

                    live_points["methods"]
                    [method]["points"]
                )

                a = np.asarray([

                    [p["x"], p["y"]]

                    for p in points

                ]).reshape(-1, 2)

                b = np.asarray([

                    [p["x"], p["y"]]

                    for p in previous_points

                ]).reshape(-1, 2)

                exact_coordinates = (

                    np.array_equal(a, b)
                )

                if cam is not None:

                    delta = np.abs(

                        cam.astype(np.float64)

                        - live_maps[
                            method
                        ].astype(np.float64)
                    )

                    max_difference = float(
                        delta.max()
                    )

                    mean_difference = float(
                        delta.mean()
                    )

                    metrics = evaluate_heatmap(

                        cam,

                        boxes,

                        anatomy_mask=(
                            anatomy["union_mask"]
                        )
                    )

                    values = {

                        "top1_hit":
                            metrics["top1_hit"],

                        "top3_hit":
                            metrics["top3_hit"],

                        "top5_hit":
                            metrics["top5_hit"],

                        "pixel_ap":
                            metrics["pixel_ap"]
                    }

                else:

                    max_difference = np.nan

                    mean_difference = np.nan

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

                    values = {

                        "top1_hit":
                            int(any(hits[:1])),

                        "top3_hit":
                            int(any(hits[:3])),

                        "top5_hit":
                            int(any(hits[:5])),

                        "pixel_ap":
                            np.nan
                    }

                reference = live_cases.loc[
                    (digest, method)
                ]

                record = {

                    "sha256": digest,

                    "source": row.source,

                    "method": method,

                    "exact_ranked_coordinates":
                        exact_coordinates,

                    "cached_candidate_count":
                        len(points),

                    "live_candidate_count":
                        len(previous_points),

                    "maximum_heatmap_difference":
                        max_difference,

                    "mean_heatmap_difference":
                        mean_difference
                }

                for metric, value in values.items():

                    record[metric+"_cached"] = value

                    record[metric+"_live"] = (
                        reference[metric]
                    )

                    record[metric+"_difference"] = (

                        value - reference[metric]
                    )

                records.append(record)

        if index % 10 == 0 or index == 46:

            print(

                f"IMAGE {index:02d}/46"

                " | methods=5",

                flush=True
            )

finally:

    component.close()


# ==================================================
# Final comparison.
# ==================================================

results = pd.DataFrame(records)

assert len(results) == 230

assert not results.duplicated([

    "sha256", "method"

]).any()

case_path = OUT / "cached_refit_case_metrics.csv"

results.to_csv(

    case_path,

    index=False,

    encoding="utf-8-sig"
)

summary_records = []

for method, frame in results.groupby("method"):

    record = {

        "method": method,

        "images": len(frame),

        "exact_coordinates": int(

            frame.exact_ranked_coordinates.sum()
        ),

        "maximum_heatmap_difference": float(

            frame.maximum_heatmap_difference.max()
        ),

        "mean_heatmap_difference": float(

            frame.mean_heatmap_difference.mean()
        )
    }

    for metric in [

        "top1_hit",

        "top3_hit",

        "top5_hit",

        "pixel_ap"
    ]:

        record[metric+"_cached"] = (

            frame[metric+"_cached"].mean()
        )

        record[metric+"_live"] = (

            frame[metric+"_live"].mean()
        )

        record[metric+"_delta_pp"] = (

            100 * frame[metric+"_difference"].mean()
        )

        if metric != "pixel_ap":

            record[metric+"_changed_cases"] = int(

                frame[metric+"_difference"].ne(0).sum()
            )

    summary_records.append(record)

summary = pd.DataFrame(summary_records)

summary_path = OUT / "cached_refit_summary.csv"

summary.to_csv(

    summary_path,

    index=False,

    encoding="utf-8-sig"
)

print("\nCACHED REFIT VS LIVE GPU")

print(

    summary[[

        "method",

        "exact_coordinates",

        "maximum_heatmap_difference",

        "top1_hit_cached",

        "top1_hit_live",

        "top1_hit_changed_cases",

        "top3_hit_changed_cases",

        "top5_hit_changed_cases",

        "pixel_ap_delta_pp"

    ]].round(9).to_string(index=False)
)


# ==================================================
# Runtime implementation dependency hashes.
# ==================================================

sources = [

    "gradcam_mix_final.py",

    "gradcam_mix_core.py",

    "gradcam_mix_metrics.py",

    "classifier_mix_models.py",

    "run_gradcam_multilayer_mix.py",

    "run_gradcam_heterogeneous_mix.py",

    "run_gradcam_classifier_b_and_candidate_pool.py",

    "run_gradcam_anatomy_mix.py",

    "run_gradcam_heterogeneous_nested_cv.py",

    "run_v4_v5_gradcam_layer_selection.py",

    "run_v4_v5_gradcam_improved.py",

    "run_v4_v5_gradcam_anatomy_fusion.py",

    "run_gradcam_distance_mix_v1.py"
]

implementation_manifest = {

    name: {

        "path": str(EXP / name),

        "sha256": sha256_file(EXP / name)
    }

    for name in sources
}

implementation_path = (

    OUT / "runtime_source_dependencies.json"
)

implementation_path.write_text(

    json.dumps(

        implementation_manifest,

        indent=2
    ),

    encoding="utf-8"
)


# ==================================================
# Final report.
# ==================================================

report = {

    "status":

        "GRADCAM_FINAL_CACHED_REFIT_COMPLETE",

    "positive_images": 46,

    "methods": METHODS,

    "cached_refit_checks": len(results),

    "verified_original_map_files": 460,

    "exact_ranked_coordinates": int(

        results.exact_ranked_coordinates.sum()
    ),

    "maximum_heatmap_difference": float(

        results.maximum_heatmap_difference.max()
    ),

    "top1_changed_cases": int(

        results.top1_hit_difference.ne(0).sum()
    ),

    "top3_changed_cases": int(

        results.top3_hit_difference.ne(0).sum()
    ),

    "top5_changed_cases": int(

        results.top5_hit_difference.ne(0).sum()
    ),

    "runtime_source_dependencies":
        len(implementation_manifest),

    "runtime_source_manifest_sha256":
        sha256_file(implementation_path),

    "new_gpu_inference": False,

    "test_images_used": False,

    "model_weights_modified": False,

    "engineering_acceptance_completed": False,

    "gradcam_component_frozen": False,

    "config_sha256":
        sha256_file(config_path),

    "runtime_sha256":
        sha256_file(runtime_path),

    "validation_lock_sha256":
        lock_hash,

    "case_metrics_sha256":
        sha256_file(case_path),

    "summary_sha256":
        sha256_file(summary_path),

    "runtime_seconds":
        time.perf_counter()-START
}

(OUT / "cached_refit_verification_report.json").write_text(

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

