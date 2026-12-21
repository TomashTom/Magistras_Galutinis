import ast
import json
import hashlib
import shutil
import time

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent

GRAD = EXP / "results/gradcam_mix_v1"
VAL = GRAD / "validation_final"
FINAL = GRAD / "final_component"

FULL = FINAL / "full_valid_verification"
AUDIT = FINAL / "reproduction_audit"
BENCH = FINAL / "benchmark"
CACHE = FINAL / "cached_refit_verification"

CONFIG_PATH = FINAL / "gradcam_mix_config.json"
RUNTIME_PATH = EXP / "gradcam_mix_final.py"
LOCK_PATH = FINAL / "_FROZEN.json"

START = time.perf_counter()

print("=" * 90)
print("GRAD-CAM MIX - FINAL ENGINEERING ACCEPTANCE AND FREEZE")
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


def write_json(path, data):

    path = Path(path)

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(

        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ),

        encoding="utf-8"
    )

    temporary.replace(path)


def verified_entry(path):

    return {
        "path": str(Path(path).resolve()),
        "sha256": sha256_file(path)
    }


assert not LOCK_PATH.exists(), (
    "Grad-CAM component already frozen"
)


# ==================================================
# Original validated configuration and implementation.
# ==================================================

config = read_json(CONFIG_PATH)

original_config_hash = sha256_file(CONFIG_PATH)
original_runtime_hash = sha256_file(RUNTIME_PATH)

assert original_config_hash == (
    "91aff79c8220e6e76ba7034d9ed422566"
    "d91cee0b6e23449b7bd8897f69aa04c"
)

assert original_runtime_hash == (
    "905fc0b396ba654a35a8ed4c78f2f23242"
    "6e5d7edd955fb822b691ab5ce16a9a"
)

assert config["status"] == "PREPARED_NOT_FROZEN"

assert len(config["methods"]) == 7
assert len(config["models"]) == 10

validation_path = VAL / "_FROZEN.json"

validation_hash = sha256_file(validation_path)

validation = read_json(validation_path)

assert validation["status"] == "FROZEN"

assert validation_hash == (
    config["validation_lock"]["sha256"]
)

print("Original validated component: PASS")


# ==================================================
# Verify frozen upstream components.
# ==================================================

for name, entry in config["dependencies"].items():

    assert sha256_file(entry["path"]) == (
        entry["sha256"]
    ), name

    assert read_json(entry["path"])["status"] == (
        "FROZEN"
    )

    print(name.upper(), "dependency: PASS")


# ==================================================
# Load final verification reports.
# ==================================================

report_paths = {

    "configuration_preparation":
        FINAL / "final_configuration_preparation_report.json",

    "runtime_smoke":
        FINAL / "runtime_verification"
        / "runtime_verification_report.json",

    "full_valid":
        FULL / "full_valid_verification_report.json",

    "reproduction_audit":
        AUDIT / "reproduction_audit_report.json",

    "benchmark":
        BENCH / "benchmark_report.json",

    "cached_refit":
        CACHE / "cached_refit_verification_report.json"
}

reports = {}

report_dependencies = {}

for name, path in report_paths.items():

    report = read_json(path)

    assert report["test_images_used"] is False

    assert report["config_sha256"] == (
        original_config_hash
    )

    if "runtime_sha256" in report:

        assert report["runtime_sha256"] == (
            original_runtime_hash
        )

    if "validation_lock_sha256" in report:

        assert report["validation_lock_sha256"] == (
            validation_hash
        )

    reports[name] = report

    report_dependencies[name] = (
        verified_entry(path)
    )

full = reports["full_valid"]
audit = reports["reproduction_audit"]
benchmark = reports["benchmark"]
cached = reports["cached_refit"]
smoke = reports["runtime_smoke"]

assert full["status"] == (
    "GRADCAM_FULL_VALID_EXECUTION_COMPLETE"
)

assert audit["status"] == (
    "GRADCAM_REPRODUCTION_AUDIT_COMPLETE"
)

assert benchmark["status"] == (
    "GRADCAM_FINAL_BENCHMARK_COMPLETE"
)

assert cached["status"] == (
    "GRADCAM_FINAL_CACHED_REFIT_COMPLETE"
)

assert smoke["status"] == (
    "GRADCAM_RUNTIME_SMOKE_VERIFIED"
)

assert benchmark["full_valid_report_sha256"] == (
    sha256_file(report_paths["full_valid"])
)

assert benchmark["reproduction_audit_report_sha256"] == (
    sha256_file(report_paths["reproduction_audit"])
)

assert audit["source_reproduction_sha256"] == (
    full["individual_reproduction_sha256"]
)

print("Final verification reports: PASS")


# ==================================================
# Engineering acceptance criteria.
#
# Retrospective engineering limits, not
# preregistered scientific hypothesis tests.
# ==================================================

checks = {

    "all_runtime_methods_executed":

        smoke["all_methods_executed"] is True,

    "smoke_cached_fusion_exact":

        smoke["maximum_cached_fusion_difference"] == 0,

    "full_validation_complete":

        full["validation_images"] == 154
        and full["positive_images"] == 46
        and full["negative_images"] == 108,

    "all_method_outputs_complete":

        full["method_outputs"] == 1078,

    "anatomy_features_exact":

        full["anatomy_feature_checks"] == 154,

    "individual_reference_checksums_verified":

        full["individual_reference_checksum_checks"] == 6900,

    "fixed_recipe_pointing_reproduced":

        full["fixed_recipe_pointing_exact"] is True,

    "used_map_differences_below_engineering_limit":

        audit["used_maximum_difference"] <= 0.002,

    "no_severe_used_map_differences":

        audit["severe_used_cases"] == 0,

    "cached_refit_complete":

        cached["cached_refit_checks"] == 230,

    "cached_heatmap_difference_acceptable":

        cached["maximum_heatmap_difference"] <= 0.0002,

    "cached_pointing_metrics_exact":

        cached["top1_changed_cases"] == 0
        and cached["top3_changed_cases"] == 0
        and cached["top5_changed_cases"] == 0,

    "cached_coordinate_agreement_acceptable":

        cached["exact_ranked_coordinates"]
        / cached["cached_refit_checks"] >= 0.98,

    "legacy_fallback_exact":

        benchmark["legacy_fallback_exact"] is True,

    "all_missing_anatomy_checks_complete":

        full["missing_anatomy_fallback_checks"] == 5
        and benchmark["legacy_fallback_checks"] == 2,

    "runtime_repeatability_coordinates_exact":

        benchmark["repeatability_exact_ranked_coordinates"]
        == benchmark["repeatability_checks"]
        == 21,

    "runtime_repeatability_heatmaps_acceptable":

        benchmark["repeatability_maximum_heatmap_difference"]
        <= 0.0001,

    "all_benchmark_profiles_complete":

        benchmark["benchmark_profiles"] == 12
        and benchmark["warm_benchmark_executions"] == 144,

    "negative_validation_complete":

        full["full_negative_validation_executed"] is True
}

print("\nENGINEERING ACCEPTANCE")

for name, passed in checks.items():

    print(
        f"{name:50s}",
        "PASS" if passed else "FAIL"
    )

assert all(checks.values())


# ==================================================
# Verify original runtime-source manifest.
# ==================================================

implementation_path = (
    CACHE / "runtime_source_dependencies.json"
)

assert sha256_file(implementation_path) == (

    cached["runtime_source_manifest_sha256"]
)

implementation = read_json(
    implementation_path
)

assert len(implementation) == 13

for name, entry in implementation.items():

    assert sha256_file(entry["path"]) == (
        entry["sha256"]
    ), name

print("\nRuntime source dependencies: 13/13 PASS")


# ==================================================
# Verify model checkpoint hashes.
# ==================================================

for model_id, entry in config["models"].items():

    assert sha256_file(entry["weights"]) == (
        entry["checkpoint_sha256"]
    ), model_id

print("Classifier checkpoints: 10/10 PASS")


# ==================================================
# Verify research reports and supporting files.
# ==================================================

for name, entry in config["research_reports"].items():

    assert sha256_file(entry["path"]) == (
        entry["sha256"]
    ), name

    assert read_json(entry["path"])[
        "test_images_used"
    ] is False

print("Research reports: PASS")

artifacts_to_verify = [

    (
        FULL / "full_valid_case_metrics.csv",
        full["case_metrics_sha256"]
    ),

    (
        FULL / "individual_cam_reproduction.csv",
        full["individual_reproduction_sha256"]
    ),

    (
        FULL / "fixed_recipe_reproduction.csv",
        full["fixed_reproduction_sha256"]
    ),

    (
        FULL / "prediction_artifact_manifest.csv",
        full["artifact_manifest_sha256"]
    ),

    (
        FULL / "full_valid_timings.csv",
        full["timings_sha256"]
    ),

    (
        CACHE / "cached_refit_case_metrics.csv",
        cached["case_metrics_sha256"]
    ),

    (
        CACHE / "cached_refit_summary.csv",
        cached["summary_sha256"]
    ),

    (
        BENCH / "benchmark_case_metrics.csv",
        benchmark["benchmark_case_metrics_sha256"]
    ),

    (
        BENCH / "benchmark_profile_summary.csv",
        benchmark["benchmark_profile_summary_sha256"]
    ),

    (
        BENCH / "legacy_fallback_checks.csv",
        benchmark["legacy_fallback_checks_sha256"]
    ),

    (
        BENCH / "runtime_repeatability_checks.csv",
        benchmark["repeatability_checks_sha256"]
    )
]

verified_artifacts = {}

for path, expected_hash in artifacts_to_verify:

    assert sha256_file(path) == expected_hash, path

    verified_artifacts[path.name] = (
        verified_entry(path)
    )

print("Supporting verification artifacts: PASS")


# ==================================================
# Verify all 154 saved CAM prediction artifacts.
# ==================================================

artifact_path = FULL / "prediction_artifact_manifest.csv"

artifacts = pd.read_csv(

    artifact_path,

    dtype={"sha256": str}
)

assert len(artifacts) == 154
assert artifacts.sha256.is_unique

entry = validation["cohorts"]["MODERN_COMMON"]

assert sha256_file(entry["path"]) == entry["sha256"]

valid = pd.read_csv(

    entry["path"],

    dtype={"sha256": str}
)

assert len(valid) == 154

assert set(artifacts.sha256) == set(valid.sha256)

labels = valid.set_index("sha256").label

assert artifacts.label.eq(
    artifacts.sha256.map(labels)
).all()

artifact_checks = 0

METHODS = set(config["methods"])

HEATMAP_METHODS = METHODS - {"CAM_D"}

for row in artifacts.itertuples(index=False):

    assert sha256_file(row.heatmap_path) == (
        row.heatmap_sha256
    )

    assert sha256_file(row.points_path) == (
        row.points_sha256
    )

    points = read_json(row.points_path)

    assert points["sha256"] == row.sha256

    assert set(points["methods"]) == METHODS

    assert points["coordinate_frame"] == (
        "ORIGINAL_IMAGE_NORMALIZED"
    )

    with np.load(

        row.heatmap_path,

        allow_pickle=False

    ) as maps:

        assert HEATMAP_METHODS <= set(maps.files)

        for name in maps.files:

            array = maps[name]

            assert array.shape == (256, 256)
            assert np.isfinite(array).all()

    artifact_checks += 2

assert artifact_checks == 308

print("Saved prediction artifacts: 308/308 PASS")


# ==================================================
# Preserve validated original files.
# ==================================================

archive = FINAL / "pre_freeze_archive"

archive.mkdir(exist_ok=True)

archived_config = (
    archive / "gradcam_mix_config.pre_freeze.json"
)

archived_runtime = (
    archive / "gradcam_mix_final.pre_freeze.py"
)

shutil.copy2(
    CONFIG_PATH,
    archived_config
)

shutil.copy2(
    RUNTIME_PATH,
    archived_runtime
)

assert sha256_file(archived_config) == (
    original_config_hash
)

assert sha256_file(archived_runtime) == (
    original_runtime_hash
)


# ==================================================
# Runtime integrity hardening.
#
# No numerical algorithm changes.
#
# Verify runtime-source dependencies BEFORE
# executing dynamically extracted algorithms.
# ==================================================

source = RUNTIME_PATH.read_text(
    encoding="utf-8-sig"
)

old = """        self.alg = load_algorithms()

        if verify_hashes:

            self.verify_dependencies()"""

new = """        if verify_hashes:

            self.verify_dependencies()

        self.alg = load_algorithms()"""

assert source.count(old) == 1

source = source.replace(
    old,
    new,
    1
)

needle = """        lock_path = self.config_path.parent / "_FROZEN.json" """

needle = needle.rstrip()

assert source.count(needle) == 1

insertion = """        for name, entry in self.config.get(
            "runtime_source_dependencies", {}
        ).items():

            assert sha256_file(
                entry["path"]
            ) == entry["sha256"], name

        if self.config.get("status") == "FROZEN":

            assert (
                self.config_path.parent / "_FROZEN.json"
            ).is_file()

"""

source = source.replace(

    needle,

    insertion + needle,

    1
)

# Compile the modified source before replacing
# the existing validated implementation.

ast.parse(source)

compile(
    source,
    str(RUNTIME_PATH),
    "exec"
)

RUNTIME_PATH.write_text(

    source,

    encoding="utf-8"
)

runtime_hash = sha256_file(RUNTIME_PATH)

implementation["gradcam_mix_final.py"] = (
    verified_entry(RUNTIME_PATH)
)

# The anatomy component is imported when the
# runtime needs to calculate anatomy internally.

implementation["anatomy_mix_final.py"] = (
    verified_entry(EXP / "anatomy_mix_final.py")
)

print("Runtime integrity hardening: PASS")


# ==================================================
# Verify frozen upstream anatomy implementation
# when its lock exposes a runtime checksum.
# ==================================================

anatomy_lock = read_json(

    config["dependencies"]["anatomy"]["path"]
)

if "runtime_sha256" in anatomy_lock:

    assert anatomy_lock["runtime_sha256"] == (

        implementation["anatomy_mix_final.py"]["sha256"]
    )


# ==================================================
# Final numerical metrics.
# ==================================================

case_metrics = pd.read_csv(

    FULL / "full_valid_case_metrics.csv"
)

assert len(case_metrics) == 1078

positive = case_metrics[
    case_metrics.label.eq(1)
]

summary = positive.groupby("method").agg(

    images=("sha256", "size"),

    top1=("top1_hit", "mean"),

    top3=("top3_hit", "mean"),

    top5=("top5_hit", "mean"),

    pixel_ap=("pixel_ap", "mean")

).reset_index()

assert len(summary) == 7

assert summary.images.eq(46).all()

performance = {}

for row in summary.itertuples(index=False):

    performance[row.method] = {

        "images": int(row.images),

        "top1": float(row.top1),

        "top3": float(row.top3),

        "top5": float(row.top5),

        "pixel_ap":

            float(row.pixel_ap)

            if pd.notna(row.pixel_ap)

            else None
    }


# ==================================================
# Document limitations.
# ==================================================

limitations = [

    "The final component was selected using VALID data.",

    "Only 46 positive images and 45 patient/identity "
    "groups support the common localization comparison.",

    "Nested CV does not remove all historical "
    "model-selection exposure.",

    "Patient independence is limited by available "
    "patient metadata.",

    "Pixel AP uses fracture bounding-box rasterization, "
    "not pixel-level fracture segmentation labels.",

    "Grad-CAM activation on negative images is not "
    "itself a false-positive fracture diagnosis.",

    "DenseNet Grad-CAM++ L1/L2 maps showed numerical "
    "instability in unused configurations.",

    "The precise cause of Grad-CAM++ instability "
    "was not experimentally confirmed.",

    "The final selected configurations showed no "
    "severe individual map differences.",

    "Cached versus live ranked coordinates matched "
    "exactly in 226 of 230 method-image comparisons.",

    "Cached versus live Top-1, Top-3 and Top-5 "
    "outcomes matched in all 230 comparisons.",

    "Engineering acceptance tolerances were selected "
    "after observing validation diagnostics.",

    "The benchmark excludes actual anatomy segmentation "
    "and the other Fusion components.",

    "Final CAM methods remain candidates for downstream "
    "Fusion selection using VALID data only.",

    "No independent TEST evaluation has been completed."
]


# ==================================================
# Final frozen configuration.
# ==================================================

timestamp = datetime.now(
    timezone.utc
).isoformat()

config["status"] = "FROZEN"

config["frozen_at_utc"] = timestamp

config["runtime_source_dependencies"] = implementation

config["runtime_implementation"] = (
    verified_entry(RUNTIME_PATH)
)

config["validated_pre_freeze_configuration"] = (
    verified_entry(archived_config)
)

config["validated_pre_freeze_runtime"] = (
    verified_entry(archived_runtime)
)

config["refit_performance_verified"] = True

config["runtime_implementation_verified"] = True

config["negative_validation_verified"] = True

config["engineering_acceptance_completed"] = True

config["validation_performance"] = performance

config["limitations"] = limitations

config["engineering_acceptance_thresholds"] = {

    "maximum_used_individual_map_difference": 0.002,

    "maximum_cached_heatmap_difference": 0.0002,

    "minimum_cached_coordinate_exact_fraction": 0.98,

    "maximum_repeatability_heatmap_difference": 0.0001,

    "allowed_top1_top3_top5_metric_changes": 0,

    "thresholds_preregistered": False
}

config["final_verification_reports"] = (
    report_dependencies
)

config["verified_artifacts"] = verified_artifacts

config["independent_evaluation"] = False

config["test_images_used"] = False

config["model_weights_modified"] = False

write_json(
    CONFIG_PATH,
    config
)

config_hash = sha256_file(CONFIG_PATH)


# ==================================================
# Final engineering acceptance report.
# ==================================================

acceptance = {

    "status": "GRADCAM_ENGINEERING_ACCEPTED",

    "component": "GRADCAM_MIX",

    "accepted_at_utc": timestamp,

    "checks": checks,

    "passed_checks": int(sum(checks.values())),

    "total_checks": len(checks),

    "all_checks_passed": bool(all(checks.values())),

    "validation_images": 154,

    "positive_images": 46,

    "negative_images": 108,

    "methods": sorted(METHODS),

    "unique_models": 10,

    "verified_prediction_files": artifact_checks,

    "verified_runtime_sources": len(implementation),

    "cached_coordinate_exact_checks":

        cached["exact_ranked_coordinates"],

    "cached_coordinate_total_checks":

        cached["cached_refit_checks"],

    "cached_pointing_metric_changes": 0,

    "numerical_algorithms_changed_during_freeze": False,

    "runtime_integrity_verification_added": True,

    "post_freeze_runtime_smoke_required": True,

    "model_weights_modified": False,

    "independent_evaluation": False,

    "test_images_used": False,

    "config_sha256": config_hash,

    "runtime_sha256": runtime_hash,

    "validation_lock_sha256": validation_hash,

    "limitations": limitations
}

acceptance_path = (
    FINAL / "engineering_acceptance_report.json"
)

write_json(
    acceptance_path,
    acceptance
)


# ==================================================
# Component freeze lock.
# ==================================================

freeze = {

    "status": "FROZEN",

    "component": "GRADCAM_MIX",

    "version": config["version"],

    "frozen_at_utc": timestamp,

    "config_path": str(CONFIG_PATH),

    "config_sha256": config_hash,

    "runtime_path": str(RUNTIME_PATH),

    "runtime_sha256": runtime_hash,

    "validation_lock": (
        verified_entry(validation_path)
    ),

    "engineering_acceptance": (
        verified_entry(acceptance_path)
    ),

    "dependencies": config["dependencies"],

    "runtime_source_dependencies": implementation,

    "verification_reports": report_dependencies,

    "prediction_artifact_manifest": (
        verified_entry(artifact_path)
    ),

    "verified_artifacts": verified_artifacts,

    "methods": sorted(METHODS),

    "model_count": 10,

    "default_heatmap_method": "CAM_B",

    "default_candidate_pool_method": "CAM_D",

    "fast_heatmap_method": "CAM_A",

    "historical_comparator": "CAM_F",

    "classifier_hard_gate": False,

    "primary_validation": "MODERN_COMMON",

    "validation_images": 154,

    "positive_images": 46,

    "negative_images": 108,

    "validation_performance": performance,

    "independent_evaluation": False,

    "test_images_used": False,

    "model_weights_modified": False,

    "limitations": limitations
}

write_json(
    LOCK_PATH,
    freeze
)


# ==================================================
# Verify new frozen component import.
# ==================================================

from gradcam_mix_final import GradCAMMIX

component = GradCAMMIX(

    device="cpu",

    verify_hashes=True
)

try:

    assert component.config["status"] == "FROZEN"

    assert len(component.methods) == 7

    assert len(component.registry) == 10

    assert not component.models

    print("\nFrozen runtime integrity check: PASS")

finally:

    component.close()


# ==================================================
# Final summary.
# ==================================================

print("\nFINAL VALID PERFORMANCE")

print(

    summary.round(6).to_string(index=False)
)

print("\nFINAL SUMMARY")

result = {

    "status": "GRADCAM_MIX_FROZEN",

    "engineering_acceptance": "PASS",

    "engineering_checks": len(checks),

    "engineering_checks_passed": int(sum(checks.values())),

    "validation_images": 154,

    "final_methods": 7,

    "unique_models": 10,

    "verified_prediction_files": artifact_checks,

    "verified_runtime_sources": len(implementation),

    "cached_pointing_metric_changes": 0,

    "numerical_algorithms_modified": False,

    "model_weights_modified": False,

    "test_images_used": False,

    "independent_evaluation": False,

    "post_freeze_integrity_check": "PASS",

    "config_sha256": config_hash,

    "runtime_sha256": runtime_hash,

    "frozen_lock_sha256": sha256_file(LOCK_PATH),

    "runtime_seconds": time.perf_counter() - START
}

print(json.dumps(result, indent=2))

print("\nFROZEN LOCK:", LOCK_PATH)

print("\nNEXT STAGE: DETECTOR + CAM FUSION")

