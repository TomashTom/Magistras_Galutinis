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

EXP = Path(__file__).resolve().parent

GRAD = EXP / "results/gradcam_mix_v1"
VAL = GRAD / "validation_final"
FINAL = GRAD / "final_component"

DET_ANA = (
    EXP / "results/detector_mix_v1"
    / "anatomy_integration/inference"
)

OUT = FINAL / "benchmark"

OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

DEVICE = "cuda:0"

SEED = 20261216

METHODS = [
    "CAM_A",
    "CAM_B",
    "CAM_C",
    "CAM_D",
    "CAM_E",
    "CAM_F",
    "CAM_G"
]

PROFILES = {

    "FAST": ["CAM_A"],

    "EXPLAINABILITY": ["CAM_B"],

    "HETEROGENEOUS": ["CAM_C"],

    "CANDIDATE_POOL": ["CAM_D"],

    "CLASSIFIER_REUSE": ["CAM_E"],

    "LEGACY_ADDITIVE": ["CAM_F"],

    "LEGACY_MULTIPLICATIVE": ["CAM_G"],

    "FAST_LEGACY": [
        "CAM_A", "CAM_F", "CAM_G"
    ],

    "SHARED_HETEROGENEOUS": [
        "CAM_C", "CAM_D"
    ],

    "RECOMMENDED": [
        "CAM_B", "CAM_D"
    ],

    "EXTENDED": [
        "CAM_A", "CAM_B", "CAM_C",
        "CAM_D", "CAM_F", "CAM_G"
    ],

    "FULL": METHODS
}

print("=" * 90)
print("GRAD-CAM MIX - FINAL GPU BENCHMARK")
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


def clean_gpu():

    gc.collect()

    torch.cuda.empty_cache()

    torch.cuda.synchronize()


# ==================================================
# Verify component and previous results.
# ==================================================

assert torch.cuda.is_available()

lock_path = VAL / "_FROZEN.json"

lock = read_json(lock_path)

lock_hash = sha256_file(lock_path)

assert lock["status"] == "FROZEN"

config_path = FINAL / "gradcam_mix_config.json"

config = read_json(config_path)

runtime_path = EXP / "gradcam_mix_final.py"

full_report_path = (

    FINAL / "full_valid_verification"

    / "full_valid_verification_report.json"
)

audit_report_path = (

    FINAL / "reproduction_audit"

    / "reproduction_audit_report.json"
)

full_report = read_json(full_report_path)

audit_report = read_json(audit_report_path)

assert full_report["status"] == (

    "GRADCAM_FULL_VALID_EXECUTION_COMPLETE"
)

assert audit_report["status"] == (

    "GRADCAM_REPRODUCTION_AUDIT_COMPLETE"
)

assert full_report["config_sha256"] == (

    sha256_file(config_path)
)

assert full_report["runtime_sha256"] == (

    sha256_file(runtime_path)
)

assert audit_report["config_sha256"] == (

    sha256_file(config_path)
)

assert full_report["validation_lock_sha256"] == (

    lock_hash
)

assert audit_report["source_reproduction_sha256"] == (

    full_report["individual_reproduction_sha256"]
)

assert sha256_file(

    FINAL / "full_valid_verification"

    / "individual_cam_reproduction.csv"

) == full_report["individual_reproduction_sha256"]

assert full_report["fixed_recipe_pointing_exact"]

assert audit_report["severe_used_cases"] == 0

assert full_report["test_images_used"] is False

assert audit_report["test_images_used"] is False

print("Configuration integrity: PASS")
print("Full VALID verification: PASS")
print("Reproduction audit: PASS")

print("GPU:", torch.cuda.get_device_name(0))

print("PyTorch:", torch.__version__)

print("CUDA:", torch.version.cuda)


# ==================================================
# Frozen validation sample.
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

anatomy_report = read_json(

    GRAD / "anatomy_integration"

    / "anatomy_preparation_report.json"
)

feature_path = (

    GRAD / "anatomy_integration"

    / "anatomy_feature_manifest.csv"
)

assert sha256_file(feature_path) == (

    anatomy_report["feature_manifest_sha256"]
)

features = pd.read_csv(

    feature_path,

    dtype={"sha256": str}
)

audit = valid.merge(

    features[[
        "sha256",
        "anatomy_available"
    ]],

    on="sha256",

    validate="one_to_one"
)

# ==================================================
# Twelve balanced benchmark images.
# ==================================================

parts = []

for source, count in [

    ("BoneFract", 2),

    ("MURA", 2),

    ("PediaSHF", 2)
]:

    subset = audit[

        audit.label.eq(1)

        & audit.source.eq(source)

        & audit.anatomy_available.eq(True)
    ]

    assert len(subset) >= count

    parts.append(

        subset.sample(

            n=count,

            random_state=SEED
        )
    )

for source in ["BoneFract", "MURA"]:

    subset = audit[

        audit.label.eq(0)

        & audit.source.eq(source)
    ]

    assert len(subset) >= 3

    parts.append(

        subset.sample(

            n=3,

            random_state=SEED
        )
    )

sample = pd.concat(

    parts,

    ignore_index=True
).sample(

    frac=1,

    random_state=SEED
).reset_index(drop=True)

assert len(sample) == 12

assert sample.sha256.is_unique

assert sample.label.eq(1).sum() == 6

assert sample.label.eq(0).sum() == 6

sample.to_csv(

    OUT / "benchmark_sample.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nBENCHMARK SAMPLE")

print(

    sample.groupby([

        "source",

        "label"

    ]).size().to_string()
)


# ==================================================
# Verified anatomy masks.
# ==================================================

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


anatomy_cache = {}

for row in sample.itertuples(index=False):

    assert sha256_file(row.image_path) == row.sha256

    anatomy_cache[row.sha256] = load_anatomy(row)


# ==================================================
# Runtime profiles.
#
# Each profile uses a fresh component.
# Cold-start latency reported separately.
# ==================================================

records = []

profile_records = []

for profile, methods in PROFILES.items():

    clean_gpu()

    print("\nPROFILE:", profile)

    component = GradCAMMIX(

        device=DEVICE,

        verify_hashes=True
    )

    first = sample.iloc[0]

    try:

        # Cold start: checkpoint loading + inference.
        torch.cuda.reset_peak_memory_stats()

        prediction = component.predict_all_methods(

            image=first.image_path,

            methods=methods,

            anatomy_result=anatomy_cache[first.sha256],

            return_individual=False
        )

        torch.cuda.synchronize()

        cold_ms = prediction["timing"]["total_ms"]

        cold_memory = (

            torch.cuda.max_memory_allocated()

            / (1024 ** 2)
        )

        expected_models = set()

        for method in methods:

            expected_models.update(

                config["methods"][method][
                    "required_models"
                ]
            )

        assert prediction["unique_base_models"] == (

            len(expected_models)
        )

        del prediction

        # Additional warm-up pass.
        warmup = component.predict_all_methods(

            image=first.image_path,

            methods=methods,

            anatomy_result=anatomy_cache[first.sha256]
        )

        del warmup

        torch.cuda.synchronize()

        for row in sample.itertuples(index=False):

            torch.cuda.reset_peak_memory_stats()

            prediction = component.predict_all_methods(

                image=row.image_path,

                methods=methods,

                anatomy_result=anatomy_cache[row.sha256]
            )

            torch.cuda.synchronize()

            assert prediction["anatomy_computed"] is False

            assert len(prediction["methods"]) == len(methods)

            assert prediction["unique_base_models"] == (

                len(expected_models)
            )

            memory_mb = (

                torch.cuda.max_memory_allocated()

                / (1024 ** 2)
            )

            reserved_mb = (

                torch.cuda.max_memory_reserved()

                / (1024 ** 2)
            )

            records.append({

                "profile": profile,

                "sha256": row.sha256,

                "label": int(row.label),

                "source": row.source,

                "method_count": len(methods),

                "unique_models":

                    prediction["unique_base_models"],

                "modern_inferences":

                    prediction["modern_model_inferences"],

                "legacy_inferences":

                    prediction["legacy_model_inferences"],

                "gpu_allocated_mb": memory_mb,

                "gpu_reserved_mb": reserved_mb,

                **prediction["timing"]
            })

            del prediction

        frame = pd.DataFrame([

            r for r in records

            if r["profile"] == profile
        ])

        assert len(frame) == 12

        result = {

            "profile": profile,

            "methods": ";".join(methods),

            "images": len(frame),

            "unique_models": len(expected_models),

            "modern_inferences":

                int(frame.modern_inferences.iloc[0]),

            "legacy_inferences":

                int(frame.legacy_inferences.iloc[0]),

            "cold_start_ms": float(cold_ms),

            "cold_gpu_allocated_mb":

                float(cold_memory),

            "warm_mean_ms":

                float(frame.total_ms.mean()),

            "warm_median_ms":

                float(frame.total_ms.median()),

            "warm_p95_ms":

                float(frame.total_ms.quantile(0.95)),

            "mean_inference_ms":

                float(frame.cam_inference_ms.mean()),

            "mean_fusion_ms":

                float(frame.fusion_ms.mean()),

            "maximum_gpu_allocated_mb":

                float(frame.gpu_allocated_mb.max()),

            "maximum_gpu_reserved_mb":

                float(frame.gpu_reserved_mb.max())
        }

        profile_records.append(result)

        print(

            f"  Models={result['unique_models']}"

            f" | Mean={result['warm_mean_ms']:.2f} ms"

            f" | P95={result['warm_p95_ms']:.2f} ms"

            f" | GPU={result['maximum_gpu_allocated_mb']:.1f} MiB",

            flush=True
        )

    finally:

        component.close()

        del component

        clean_gpu()


# ==================================================
# Missing-anatomy legacy fallback verification.
# ==================================================

missing = audit[

    audit.label.eq(1)

    & audit.anatomy_available.eq(False)
]

assert len(missing) == 1

row = next(

    missing.itertuples(index=False)
)

assert sha256_file(row.image_path) == row.sha256

component = GradCAMMIX(

    device=DEVICE,

    verify_hashes=True
)

legacy_checks = []

repeat_checks = []

try:

    prediction = component.predict_all_methods(

        image=row.image_path,

        methods=["CAM_F", "CAM_G"],

        anatomy_result=load_anatomy(row),

        return_individual=True
    )

    assert not prediction["anatomy_available"]

    legacy = prediction["legacy"]["V5_DenseNet_D"]

    anatomy = prediction["anatomy_features"]

    model_id = "V5_DenseNet_D"

    # Both original historical recipes must
    # fall back to their unmasked layer mixture.
    import run_v4_v5_gradcam_anatomy_fusion as af

    from gradcam_mix_final import extract_functions

    namespace = {

        "np": np,

        "af": af
    }

    import cv2

    namespace["cv2"] = cv2

    extract_functions(

        EXP / "run_gradcam_distance_mix_v1.py",

        {

            "normalize",

            "distance_map",

            "make_variants",

            "LAYER_WEIGHTS",

            "DISTANCE_WEIGHTS"
        },

        namespace
    )

    size = int(legacy["image_size"])

    empty = np.zeros(

        (size, size),

        dtype=bool
    )

    variants = namespace["make_variants"](

        legacy["maps"],

        empty
    )

    for method in ["CAM_F", "CAM_G"]:

        cfg = config["methods"][method]

        name = cfg["legacy_configuration"]

        expected = variants["LayerMix_DB3_0.25"]

        actual = variants[name]

        assert np.array_equal(actual, expected)

        raw_cfg = dict(cfg)

        raw_cfg["legacy_configuration"] = (

            "LayerMix_DB3_0.25"
        )

        restored = component.legacy_fuse(

            legacy,

            raw_cfg,

            anatomy,

            int(row.width),

            int(row.height)
        )

        actual_restored = prediction["methods"][

            method

        ]["heatmap"]

        difference = float(

            np.abs(

                restored - actual_restored

            ).max()
        )

        assert difference <= 1e-7

        legacy_checks.append({

            "method": method,

            "sha256": row.sha256,

            "padded_fallback_exact": True,

            "restored_max_difference": difference
        })

    print("\nLEGACY MISSING-ANATOMY FALLBACK")

    print(

        pd.DataFrame(legacy_checks)

        .drop(columns="sha256")

        .to_string(index=False)
    )

    del prediction

    # ==================================================
    # Repeatability of final method outputs.
    # Three validation images, two repeated executions.
    # ==================================================

    for row in sample.head(3).itertuples(index=False):

        kwargs = {

            "image": row.image_path,

            "methods": METHODS,

            "anatomy_result":

                anatomy_cache[row.sha256]
        }

        first_prediction = (

            component.predict_all_methods(**kwargs)
        )

        second_prediction = (

            component.predict_all_methods(**kwargs)
        )

        for method in METHODS:

            a = first_prediction["methods"][method]

            b = second_prediction["methods"][method]

            if a["heatmap"] is not None:

                difference = float(

                    np.abs(

                        a["heatmap"].astype(np.float64)

                        - b["heatmap"].astype(np.float64)

                    ).max()
                )

            else:

                difference = np.nan

            first_points = np.asarray([

                [float(p["x"]), float(p["y"])]

                for p in a["points"]

            ]).reshape(-1, 2)

            second_points = np.asarray([

                [float(p["x"]), float(p["y"])]

                for p in b["points"]

            ]).reshape(-1, 2)

            same_points = np.array_equal(

                first_points,

                second_points
            )

            repeat_checks.append({

                "sha256": row.sha256,

                "method": method,

                "heatmap_max_difference": difference,

                "ranked_coordinates_exact":

                    same_points
            })

        del first_prediction, second_prediction

finally:

    component.close()

    clean_gpu()


# ==================================================
# Save results.
# ==================================================

cases = pd.DataFrame(records)

summary = pd.DataFrame(profile_records)

legacy = pd.DataFrame(legacy_checks)

repeat = pd.DataFrame(repeat_checks)

assert len(cases) == 12 * len(PROFILES)

assert len(summary) == len(PROFILES)

assert len(legacy) == 2

assert len(repeat) == 21

case_path = OUT / "benchmark_case_metrics.csv"

summary_path = OUT / "benchmark_profile_summary.csv"

legacy_path = OUT / "legacy_fallback_checks.csv"

repeat_path = OUT / "runtime_repeatability_checks.csv"

for frame, path in [

    (cases, case_path),

    (summary, summary_path),

    (legacy, legacy_path),

    (repeat, repeat_path)
]:

    frame.to_csv(

        path,

        index=False,

        encoding="utf-8-sig"
    )

print("\nFINAL GPU BENCHMARK")

print(

    summary[[

        "profile",

        "unique_models",

        "modern_inferences",

        "legacy_inferences",

        "warm_mean_ms",

        "warm_p95_ms",

        "maximum_gpu_allocated_mb",

        "maximum_gpu_reserved_mb"

    ]].sort_values(

        "warm_mean_ms"

    ).round(3).to_string(index=False)
)

print("\nRUNTIME REPEATABILITY")

repeat_summary = repeat.groupby("method").agg(

    cases=("sha256", "size"),

    maximum_heatmap_difference=(

        "heatmap_max_difference", "max"
    ),

    exact_ranked_coordinates=(

        "ranked_coordinates_exact", "sum"
    )

).reset_index()

print(

    repeat_summary.round(9)

    .to_string(index=False)
)


# ==================================================
# Final report.
# ==================================================

report = {

    "status":

        "GRADCAM_FINAL_BENCHMARK_COMPLETE",

    "gpu":

        torch.cuda.get_device_name(0),

    "torch_version":

        str(torch.__version__),

    "cuda_version":

        str(torch.version.cuda),

    "benchmark_profiles": len(PROFILES),

    "images_per_profile": 12,

    "positive_images_per_profile": 6,

    "negative_images_per_profile": 6,

    "warm_benchmark_executions": len(cases),

    "cold_benchmark_executions": len(PROFILES),

    "additional_warmup_passes": len(PROFILES),

    "external_anatomy_reused": True,

    "anatomy_segmentation_latency_included": False,

    "legacy_fallback_checks": len(legacy),

    "legacy_fallback_exact": bool(

        legacy.padded_fallback_exact.all()

        and legacy.restored_max_difference.le(1e-7).all()
    ),

    "repeatability_checks": len(repeat),

    "repeatability_exact_ranked_coordinates": int(

        repeat.ranked_coordinates_exact.sum()
    ),

    "repeatability_maximum_heatmap_difference": float(

        repeat.heatmap_max_difference.max()
    ),

    "maximum_gpu_allocated_mb": float(

        summary.maximum_gpu_allocated_mb.max()
    ),

    "maximum_gpu_reserved_mb": float(

        summary.maximum_gpu_reserved_mb.max()
    ),

    "full_valid_reproduction_audit_completed": True,

    "severe_used_map_differences": 0,

    "unused_gradcam_plus_plus_instability_documented": True,

    "engineering_acceptance_completed": False,

    "test_images_used": False,

    "model_weights_modified": False,

    "gradcam_component_frozen": False,

    "config_sha256": sha256_file(config_path),

    "runtime_sha256": sha256_file(runtime_path),

    "validation_lock_sha256": lock_hash,

    "full_valid_report_sha256":

        sha256_file(full_report_path),

    "reproduction_audit_report_sha256":

        sha256_file(audit_report_path),

    "benchmark_case_metrics_sha256":

        sha256_file(case_path),

    "benchmark_profile_summary_sha256":

        sha256_file(summary_path),

    "legacy_fallback_checks_sha256":

        sha256_file(legacy_path),

    "repeatability_checks_sha256":

        sha256_file(repeat_path),

    "runtime_seconds":

        time.perf_counter()-START
}

(OUT / "benchmark_report.json").write_text(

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

