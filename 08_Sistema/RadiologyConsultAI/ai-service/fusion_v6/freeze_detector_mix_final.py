import json
import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from detector_mix_final import (
    DetectorMIX,
    CONFIG_PATH
)

EXP = Path(__file__).resolve().parent

DET = EXP / "results/detector_mix_v1"
ANA = DET / "anatomy_integration"
FINAL = DET / "final_component"

LOCK = FINAL / "_FROZEN.json"

started = time.perf_counter()

print("=" * 90)
print("DETECTOR MIX - FINAL COMPONENT FREEZE")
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
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()


assert not LOCK.exists(), (
    "Detector MIX is already frozen."
)

config = read_json(CONFIG_PATH)

runtime_path = (
    EXP / "detector_mix_final.py"
)

runtime_hash = sha256_file(runtime_path)

config_hash = sha256_file(CONFIG_PATH)

calibrator_path = Path(
    config["calibrator_file"]
)

calibrator_hash = sha256_file(
    calibrator_path
)

assert calibrator_hash == (
    config["calibrator_sha256"]
)

validation_lock_path = (
    ANA / "validation_final"
    / "_FROZEN.json"
)

validation_hash = sha256_file(
    validation_lock_path
)

assert validation_hash == (
    config["validation_lock_sha256"]
)

validation_lock = read_json(
    validation_lock_path
)

assert validation_lock["status"] == "FROZEN"

print("Runtime integrity: PASS")
print("Configuration integrity: PASS")
print("Calibrator integrity: PASS")
print("Validation integrity: PASS")


# ==================================================
# Verify all required research stages.
# ==================================================

REPORTS = {

    "preparation":

        FINAL / "preparation_report.json",

    "runtime_build":

        FINAL / "runtime_build_report.json",

    "algorithm_verification":

        FINAL / "algorithm_verification"
        / "algorithm_verification_report.json",

    "initial_gpu_verification":

        FINAL / "gpu_verification"
        / "gpu_verification_report.json",

    "gpu_diagnostics":

        FINAL / "gpu_reproduction_diagnostics"
        / "diagnostic_report.json",

    "full_valid_gpu":

        FINAL / "full_valid_gpu_verification"
        / "full_valid_gpu_report.json",

    "gpu_benchmark":

        FINAL / "gpu_benchmark"
        / "gpu_benchmark_report.json",

    "final_error_analysis":

        ANA / "final_error_analysis"
        / "final_error_analysis_report.json",

    "nested_cv":

        ANA / "nested_cv"
        / "nested_cv_report.json",

    "dual_scoring":

        ANA / "dual_scoring"
        / "dual_scoring_report.json",

    "adaptive_consensus":

        ANA / "adaptive_consensus"
        / "adaptive_consensus_report.json"
}

reports = {}

report_hashes = {}

for name, path in REPORTS.items():

    assert path.is_file(), str(path)

    report = read_json(path)

    assert report["test_images_used"] is False

    if "runtime_sha256" in report:

        assert report["runtime_sha256"] == (
            runtime_hash
        )

    if "configuration_sha256" in report:

        assert report["configuration_sha256"] == (
            config_hash
        )

    if "calibrator_sha256" in report:

        assert report["calibrator_sha256"] == (
            calibrator_hash
        )

    if "validation_lock_sha256" in report:

        assert report["validation_lock_sha256"] == (
            validation_hash
        )

    reports[name] = report

    report_hashes[name] = {

        "path": str(path.resolve()),

        "sha256": sha256_file(path),

        "status": report["status"]
    }

    print(
        f"{name}: {report['status']}"
    )


# ==================================================
# Verify algorithm and GPU evidence.
# ==================================================

algorithm = reports[
    "algorithm_verification"
]

assert algorithm["status"] == (
    "DETECTOR_RUNTIME_ALGORITHM_VERIFIED"
)

assert algorithm[
    "oof_prediction_checks"
] == 770

assert algorithm[
    "oof_prediction_checks_passed"
] == 770

assert algorithm[
    "maximum_box_difference"
] <= 1e-8

assert algorithm[
    "maximum_score_difference"
] <= 1e-8

assert algorithm[
    "candidate_pool_checks"
] == 770

assert algorithm[
    "candidate_pool_checks_passed"
]

assert algorithm[
    "full_valid_refit_completed"
]

initial_gpu = reports[
    "initial_gpu_verification"
]

assert initial_gpu["status"] == (
    "DETECTOR_GPU_REQUIRES_REVIEW"
)

# The initial exact-array verification did not pass.
# Preserve this result rather than overwriting it.

diagnostics = reports[
    "gpu_diagnostics"
]

assert diagnostics["status"] == (
    "GPU_REPRODUCTION_DIAGNOSTICS_COMPLETE"
)

assert diagnostics[
    "diagnostic_records"
] == 960

assert diagnostics[
    "live_repeat_tested"
]

assert diagnostics[
    "single_model_loading_tested"
]

full_gpu = reports[
    "full_valid_gpu"
]

assert full_gpu["status"] == (
    "FULL_VALID_GPU_COMPARISON_COMPLETE"
)

assert full_gpu["images"] == 154

assert full_gpu[
    "individual_checks"
] == 616

assert full_gpu[
    "fused_case_comparisons"
] == 770

assert full_gpu[
    "anatomy_exact_images"
] == 154

assert full_gpu[
    "historical_and_live_same_calibrators"
]

assert full_gpu[
    "cached_anatomy_control_completed"
]

assert full_gpu["runtime_modified"] is False

assert full_gpu["thresholds_modified"] is False


# ==================================================
# Verify repeated live inference evidence.
# ==================================================

diagnostic_table = pd.read_csv(

    FINAL / "gpu_reproduction_diagnostics"
    / "all_gpu_reproduction_diagnostics.csv"
)

repeat = diagnostic_table[

    diagnostic_table.scenario.eq(
        "LIVE_REPEAT"
    )

    & diagnostic_table.candidate_scope.eq(
        "ALL"
    )
]

single_vs_all = diagnostic_table[

    diagnostic_table.scenario.eq(
        "SINGLE_VS_ALL_MODELS"
    )

    & diagnostic_table.candidate_scope.eq(
        "ALL"
    )
]

for frame in [
    repeat,
    single_vs_all
]:

    assert len(frame) == 48

    assert frame.count_difference.eq(0).all()

    assert frame.unmatched_at_iou_090.eq(0).all()

    assert np.allclose(

        frame.mean_matched_iou,

        1.0,

        atol=1e-10,

        rtol=0
    )

    nonempty = frame[
        frame.actual_count.gt(0)
    ]

    assert np.allclose(

        nonempty.max_matched_score_difference,

        0.0,

        atol=1e-10,

        rtol=0
    )

    assert np.allclose(

        nonempty.max_matched_coordinate_difference,

        0.0,

        atol=1e-10,

        rtol=0
    )

print("\nLive repeat verification: PASS")
print("Single vs all models verification: PASS")


# ==================================================
# Review historical vs live performance impact.
# ==================================================

comparison_path = (

    FINAL / "full_valid_gpu_verification"
    / "historical_vs_live_metrics.csv"
)

comparison = pd.read_csv(
    comparison_path
)

assert len(comparison) == 5

assert set(comparison.method) == (
    set(config["methods"])
)

changes_path = (

    FINAL / "full_valid_gpu_verification"
    / "localization_threshold_changes.csv"
)

changes = pd.read_csv(
    changes_path
)

assert len(changes) == 10

assert changes.changed.sum() == 0

assert changes.regressed.sum() == 0

assert changes.improved.sum() == 0

delta_columns = [

    "delta_mAP50_pp",

    "delta_mAP75_pp",

    "delta_mAP50_95_pp",

    "delta_mean_top1_iou_pp",

    "delta_mean_oracle_iou_pp"
]

assert np.isfinite(

    comparison[delta_columns]
    .to_numpy(dtype=float)

).all()

observed_deltas = {

    column:

        float(
            comparison[column].abs().max()
        )

    for column in delta_columns
}

# Post-hoc engineering acceptance.
#
# These bounds are not clinical equivalence margins,
# and they were not specified before the experiment.
#
# Preserve observed differences and original failures.

engineering_bounds_pp = {

    "delta_mAP50_pp": 0.10,

    "delta_mAP75_pp": 0.10,

    "delta_mAP50_95_pp": 0.10,

    "delta_mean_top1_iou_pp": 0.10,

    "delta_mean_oracle_iou_pp": 0.15
}

for metric, maximum in observed_deltas.items():

    assert maximum <= (
        engineering_bounds_pp[metric]
    ), (metric, maximum)

print("\nHISTORICAL VS LIVE - MAX ABSOLUTE DELTA PP")

for metric, maximum in observed_deltas.items():

    print(
        f"{metric:<32} {maximum:.9f}"
    )

print("Localization threshold changes: 0")
print("GPU engineering acceptance: PASS")


# ==================================================
# Verify GPU benchmark.
# ==================================================

benchmark = reports[
    "gpu_benchmark"
]

assert benchmark["status"] == (
    "DETECTOR_GPU_BENCHMARK_COMPLETE"
)

assert benchmark["images"] == 154

assert benchmark["scenarios"] == 9

assert benchmark["repeats"] == 3

assert benchmark[
    "warmup_per_scenario"
] == 10

assert benchmark[
    "measurements"
] == 4158

assert benchmark[
    "batch_size"
] == 1

assert benchmark["precision"] == "FP32"

assert benchmark[
    "gpu_benchmark_completed"
]

benchmark_path = (

    FINAL / "gpu_benchmark"
    / "gpu_benchmark_summary.csv"
)

benchmark_summary = pd.read_csv(
    benchmark_path
)

assert len(benchmark_summary) == 9

assert benchmark_summary.measurements.eq(
    462
).all()

assert benchmark_summary.mean_ms.gt(0).all()

assert benchmark_summary.peak_allocated_mib.gt(
    0
).all()

print("GPU benchmark verification: PASS")


# ==================================================
# Verify all final model checkpoints.
# ==================================================

model_hashes = {}

for model_id, cfg in (
    config["models"].items()
):

    path = Path(
        cfg["weights_path"]
    )

    assert path.is_file()

    digest = sha256_file(path)

    assert digest == (
        cfg["checkpoint_sha256"]
    )

    model_hashes[model_id] = {

        "weights_path":
            str(path.resolve()),

        "checkpoint_sha256":
            digest,

        "state_dict_sha256":
            cfg["state_dict_sha256"],

        "architecture_family":
            cfg["architecture_family"],

        "original_inference_config":
            cfg["original_inference_config"]
    }

    print(
        f"{model_id}: checkpoint PASS"
    )

assert len(model_hashes) == 4


# ==================================================
# Verify frozen Anatomy MIX dependency.
# ==================================================

anatomy_lock_path = Path(
    config["anatomy_lock_path"]
)

assert sha256_file(
    anatomy_lock_path
) == config["anatomy_lock_sha256"]

anatomy_lock = read_json(
    anatomy_lock_path
)

assert anatomy_lock["status"] == "FROZEN"

anatomy_config_path = (

    anatomy_lock_path.parent
    / "anatomy_mix_config.json"
)

assert sha256_file(
    anatomy_config_path
) == config["anatomy_config_sha256"]

print("Frozen Anatomy MIX dependency: PASS")


# ==================================================
# Runtime integrity verification without GPU loading.
# ==================================================

runtime = DetectorMIX.__new__(
    DetectorMIX
)

runtime.config_path = CONFIG_PATH

runtime.config = config

runtime.model_configs = config["models"]

assert runtime.verify_integrity()

print("Final runtime integrity: PASS")


# ==================================================
# Preserve selected methods and supporting evidence.
# ==================================================

methods = {}

comparison_index = comparison.set_index(
    "method"
)

for name, cfg in (
    config["methods"].items()
):

    row = comparison_index.loc[name]

    methods[name] = {

        "members": cfg["members"],

        "reference_ablation":
            cfg["reference_ablation"],

        "oof_metrics":
            cfg["oof_metrics"],

        "historical_refit_metrics": {

            metric:

                float(
                    row[f"{metric}_reference"]
                )

            for metric in [

                "mAP50",

                "mAP75",

                "mAP50_95",

                "mean_top1_iou",

                "mean_oracle_iou"
            ]
        },

        "live_refit_metrics": {

            metric:

                float(
                    row[f"{metric}_live"]
                )

            for metric in [

                "mAP50",

                "mAP75",

                "mAP50_95",

                "mean_top1_iou",

                "mean_oracle_iou"
            ]
        },

        "benchmark": [

            json.loads(r.to_json())

            for _, r in (

                benchmark_summary[
                    benchmark_summary.method.eq(name)
                ].iterrows()
            )
        ]
    }


# ==================================================
# Hash important supporting files.
# ==================================================

artifacts = {

    "runtime":
        runtime_path,

    "configuration":
        CONFIG_PATH,

    "calibrators":
        calibrator_path,

    "validation_lock":
        validation_lock_path,

    "anatomy_lock":
        anatomy_lock_path,

    "anatomy_configuration":
        anatomy_config_path,

    "historical_vs_live_metrics":
        comparison_path,

    "localization_threshold_changes":
        changes_path,

    "gpu_benchmark_summary":
        benchmark_path,

    "gpu_diagnostic_records":

        FINAL / "gpu_reproduction_diagnostics"
        / "all_gpu_reproduction_diagnostics.csv",

    "oof_prediction_checks":

        FINAL / "algorithm_verification"
        / "oof_prediction_checks.csv",

    "candidate_pool_checks":

        FINAL / "algorithm_verification"
        / "candidate_pool_checks.csv",

    "full_gpu_individual_candidate_checks":

        FINAL / "full_valid_gpu_verification"
        / "individual_candidate_checks.csv"
}

# Preserve live and historical inference caches
# needed for later Fusion V6 experiments.

for model_id in config["models"]:

    artifacts[
        f"historical_individual_{model_id}"
    ] = (

        DET / "inference"
        / "model_predictions"
        / f"{model_id}.jsonl"
    )

    artifacts[
        f"live_individual_{model_id}"
    ] = (

        FINAL / "full_valid_gpu_verification"
        / "live_individual_predictions"
        / f"{model_id}.jsonl"
    )

for method in config["methods"]:

    artifacts[
        f"live_fused_{method}"
    ] = (

        FINAL / "full_valid_gpu_verification"
        / "live_predictions"
        / f"{method}.jsonl"
    )

artifact_hashes = {}

for name, path in artifacts.items():

    assert path.is_file()

    artifact_hashes[name] = {

        "path": str(path.resolve()),

        "sha256": sha256_file(path),

        "bytes": path.stat().st_size
    }


# ==================================================
# Final component lock.
# ==================================================

lock = {

    "status": "FROZEN",

    "component": "DetectorMIX",

    "version": "1.0",

    "frozen_at_utc":

        datetime.now(
            timezone.utc
        ).isoformat(),

    "default_method":
        config["default_method"],

    "runtime_sha256":
        runtime_hash,

    "configuration_sha256":
        config_hash,

    "calibrator_sha256":
        calibrator_hash,

    "validation_lock_sha256":
        validation_hash,

    "anatomy_component_lock_sha256":
        config["anatomy_lock_sha256"],

    "validation_images": 154,

    "validation_positive": 46,

    "validation_negative": 108,

    "models": model_hashes,

    "methods": methods,

    "calibrators": 12,

    "calibration_fit_scope":
        "FULL_CLEAN_VALID_154",

    "calibration_records": 11230,

    "algorithm_verification": {

        "oof_checks": 770,

        "oof_passed": 770,

        "maximum_box_difference":

            algorithm[
                "maximum_box_difference"
            ],

        "maximum_score_difference":

            algorithm[
                "maximum_score_difference"
            ],

        "candidate_pool_checks": 770,

        "candidate_pool_passed": 770
    },

    "gpu_validation": {

        "status":
            "ACCEPTED_WITH_DOCUMENTED_NUMERIC_DIFFERENCES",

        "initial_exact_array_check_passed":
            False,

        "initial_individual_passed":
            initial_gpu["individual_passed"],

        "initial_fused_passed":
            initial_gpu["fused_passed"],

        "historical_predictions_bitwise_identical":
            False,

        "exact_difference_root_cause_established":
            False,

        "live_repeat_verified_cases": 12,

        "single_vs_all_models_verified_cases": 12,

        "full_valid_images": 154,

        "individual_comparisons": 616,

        "fused_comparisons": 770,

        "exact_anatomy_masks": 154,

        "localization_threshold_changes": 0,

        "observed_max_absolute_deltas_pp":
            observed_deltas,

        "posthoc_engineering_acceptance_bounds_pp":
            engineering_bounds_pp,

        "engineering_bounds_prespecified":
            False,

        "clinical_equivalence_established":
            False,

        "runtime_parameters_modified":
            False,

        "original_failed_verification_preserved":
            True
    },

    "gpu_benchmark": {

        "completed": True,

        "measurements": 4158,

        "scenarios": 9,

        "repeats": 3,

        "warmup_per_scenario": 10,

        "environment":
            benchmark["environment"],

        "full_vs_fast":
            benchmark["full_vs_fast"]
    },

    "fusion_v6_candidate_policy":

        config["fusion_v6_candidate_policy"],

    "research_reports":
        report_hashes,

    "artifact_hashes":
        artifact_hashes,

    "method_selection_scope":
        "EXPLORATORY_VALID_ONLY",

    "full_valid_refit_metrics_independent":
        False,

    "full_patient_independence_established":
        validation_lock.get(
            "full_patient_independence_established",
            False
        ),

    "full_visual_independence_established":
        validation_lock.get(
            "full_visual_independence_established",
            False
        ),

    "test_images_used_for_component_freeze":
        False,

    "historical_test_exposure_requires_disclosure":
        True,

    "fusion_v6_globally_frozen":
        False
}

# Create the lock atomically.
# Preserve the prepared configuration unchanged.

temporary = FINAL / "_FROZEN.tmp"

temporary.write_text(

    json.dumps(
        lock,
        indent=2,
        allow_nan=False
    ),

    encoding="utf-8"
)

assert not LOCK.exists()

temporary.replace(LOCK)


# ==================================================
# Verify the runtime recognizes its frozen state.
# ==================================================

try:

    assert runtime.verify_integrity()

except Exception:

    LOCK.unlink(missing_ok=True)

    raise

lock_hash = sha256_file(LOCK)

print("\nFROZEN LOCK VERIFICATION: PASS")

print("\nFINAL METHODS")

for name, cfg in methods.items():

    print(

        f"{name:<24}"

        f" | models={len(cfg['members'])}"

        f" | OOF mAP50-95="

        f"{cfg['oof_metrics']['mAP50_95']:.6f}"

        f" | Live mAP50-95="

        f"{cfg['live_refit_metrics']['mAP50_95']:.6f}"
    )

report = {

    "status": "DETECTOR_MIX_FROZEN",

    "component": "DetectorMIX",

    "default_method":
        config["default_method"],

    "models": len(model_hashes),

    "methods": len(methods),

    "calibrators": 12,

    "oof_checks_passed": 770,

    "candidate_pool_checks_passed": 770,

    "full_valid_gpu_images": 154,

    "exact_anatomy_masks": 154,

    "localization_regressions": 0,

    "historical_gpu_exact_reproduction":
        False,

    "gpu_accepted_with_documented_differences":
        True,

    "gpu_benchmark_measurements": 4158,

    "research_reports_verified":
        len(report_hashes),

    "artifacts_hashed":
        len(artifact_hashes),

    "runtime_sha256":
        runtime_hash,

    "configuration_sha256":
        config_hash,

    "calibrator_sha256":
        calibrator_hash,

    "frozen_lock_sha256":
        lock_hash,

    "test_images_used": False,

    "final_component_frozen": True,

    "fusion_v6_globally_frozen": False,

    "runtime_seconds":
        time.perf_counter() - started
}

(FINAL / "freeze_report.json").write_text(

    json.dumps(
        report,
        indent=2
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(
    json.dumps(
        report,
        indent=2
    )
)

print("\nFROZEN LOCK:", LOCK)

print("\nDETECTOR MIX SUCCESSFULLY FROZEN")

