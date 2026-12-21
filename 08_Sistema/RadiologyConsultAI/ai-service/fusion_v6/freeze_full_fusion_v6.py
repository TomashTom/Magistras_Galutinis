import ast
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import torch

from fusion_v6_final import FusionV6

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"
FUSION = RESULTS / "fusion_v6"
FINAL = FUSION / "final_component"
ABLATION = FUSION / "ablation"
ARCHIVE = RESULTS / "thesis_results_archive"

LOCK = FINAL / "fusion_v6_FROZEN.json"

print("=" * 75)
print("FULL FUSION V6 - FINAL FREEZE")
print("=" * 75)


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def sha256_file(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()


def entry(path):

    path = Path(path).resolve()

    assert path.is_file(), path

    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size
    }


def verify(item):

    path = Path(item["path"])

    assert path.is_file(), path

    assert sha256_file(path) == item["sha256"], path

    return path


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )


if LOCK.exists():

    raise RuntimeError(
        "Fusion V6 FROZEN lock already exists. "
        "Automatic overwrite is forbidden."
    )


# ==================================================
# 1. Verify completed research stages.
# ==================================================

required_reports = {

    "CONFIGURATION_PREPARATION": (

        FINAL / "fusion_v6_preparation_report.json",

        "FULL_FUSION_V6_CONFIGURATION_PREPARED"
    ),

    "CACHED_FULL348": (

        FINAL / "cached_full348_verification"
        / "cached_full348_verification_report.json",

        "FULL_FUSION_V6_CACHED_FULL348_VERIFIED"
    ),

    "CACHED_PRIMARY154": (

        FINAL / "cached_primary154_verification"
        / "cached_primary154_verification_report.json",

        "FULL_FUSION_V6_CACHED_PRIMARY154_VERIFIED"
    ),

    "LIVE_GPU_SMOKE": (

        FINAL / "live_gpu_verification"
        / "live_gpu_verification_report.json",

        "FULL_FUSION_V6_LIVE_GPU_SMOKE_VERIFIED"
    ),

    "LIVE_VALIDATION": (

        FINAL / "live_validation_verification"
        / "live_validation_verification_report.json",

        "FULL_FUSION_V6_LIVE_VALIDATION_REVIEW_REQUIRED"
    ),

    "LIVE_MISMATCH_AUDIT": (

        FINAL / "live_mismatch_audit"
        / "live_mismatch_audit_report.json",

        "FULL_FUSION_V6_LIVE_MISMATCH_AUDIT_COMPLETE"
    ),

    "COMPONENT_ABLATION": (

        ABLATION / "component_ablation"
        / "component_ablation_report.json",

        "FUSION_V6_COMPONENT_ABLATION_COMPLETE"
    ),

    "PIPELINE_ABLATION": (

        ABLATION / "pipeline_ablation"
        / "pipeline_ablation_report.json",

        "FUSION_V6_PIPELINE_ABLATION_COMPLETE"
    ),

    "RESULTS_ARCHIVE": (

        ARCHIVE / "archive_summary.json",

        "THESIS_RESEARCH_ARCHIVE_COMPLETE"
    ),

    "DOCUMENTATION_ARCHIVE": (

        ARCHIVE / "scientific_documentation"
        / "documentation_archive_summary.json",

        "THESIS_DOCUMENTATION_SOURCES_ARCHIVED"
    )
}

research_registry = {}
reports = {}

for name, (path, status) in required_reports.items():

    report = read_json(path)

    assert report["status"] == status, name

    research_registry[name] = entry(path)

    reports[name] = report

    print(f"{name:30s} : PASS")


# ==================================================
# 2. Verify engineering acceptance conditions.
# ==================================================

live = reports["LIVE_VALIDATION"]

audit = reports["LIVE_MISMATCH_AUDIT"]

assert live["completed_unique_images"] == 456

assert live["completed_reference_comparisons"] == 502

assert live["inference_errors"] == 0

assert live["all_images_processed"]

assert audit["failed_comparisons"] == 5

assert audit["passed_comparisons"] == 497

assert audit["case_level_outcome_changes"] == 0

assert not audit["original_tolerances_changed"]

assert not audit["fusion_algorithm_modified"]

assert not audit["model_weights_modified"]

assert not audit["protected_test_images_used"]

assert reports["PIPELINE_ABLATION"][
    "primary_variant"
] == "A05"

assert reports["PIPELINE_ABLATION"][
    "reference_control_passed"
]

print("Engineering acceptance conditions: PASS")


# ==================================================
# 3. Verify final Fusion configuration and code.
# ==================================================

config_path = verify(live["configuration"])

component_path = verify(live["component"])

config = read_json(config_path)

for name in [

    "CACHED_FULL348",

    "CACHED_PRIMARY154",

    "LIVE_GPU_SMOKE"

]:

    report = reports[name]

    verify(report["configuration"])

    verify(report["component"])

    assert report["configuration"]["sha256"] == (
        live["configuration"]["sha256"]
    )

    assert report["component"]["sha256"] == (
        live["component"]["sha256"]
    )


fusion = FusionV6(

    config_path=config_path,

    device="cuda:0",

    verify_hashes=True,

    load_models=False
)

fusion.close()

print("Full Fusion configuration integrity: PASS")


# ==================================================
# 4. Register all four frozen components.
# ==================================================

component_specs = {

    "CLASSIFIER": (

        "classifier_mix_v1",

        "classifier_mix_final.py",

        "classifier_mix"
    ),

    "DETECTOR": (

        "detector_mix_v1",

        "detector_mix_final.py",

        "detector_mix"
    ),

    "ANATOMY": (

        "anatomy_mix_v1",

        "anatomy_mix_final.py",

        "anatomy_mix"
    ),

    "GRADCAM": (

        "gradcam_mix_v1",

        "gradcam_mix_final.py",

        "gradcam_mix"
    )
}

component_registry = {}

for name, (directory, code, prefix) in (
    component_specs.items()
):

    folder = RESULTS / directory / "final_component"

    lock_reference = config["components"]["frozen_locks"][name]

    configuration_reference = config["components"]["configurations"][name]

    lock_path = verify(lock_reference)

    configuration_path = verify(configuration_reference)

    print(f"{name} lock SHA256: PASS")

    print(f"{name} configuration SHA256: PASS")

    code_path = EXP / code

    component_registry[name] = {

        "lock": entry(lock_path),

        "configuration": entry(configuration_path),

        "source_code": entry(code_path)
    }

    print(f"{name:30s} : FROZEN VERIFIED")


# ==================================================
# 5. Register algorithm implementation dependencies.
# ==================================================

dependency_names = [

    "fusion_v6_final.py",

    "build_final_zone_fusion_features.py",

    "evaluate_final_fusion_v6_zones.py",

    "fusion_v6_calibration.py",

    "classifier_mix_final.py",

    "detector_mix_final.py",

    "anatomy_mix_final.py",

    "gradcam_mix_final.py"
]

dependencies = {}

for name in dependency_names:

    path = EXP / name

    dependencies[name] = entry(path)

    ast.parse(
        path.read_text(encoding="utf-8-sig")
    )

print("Algorithm implementation dependencies: PASS")


# ==================================================
# 6. Register model weight files referenced by
#    frozen component configurations and locks.
# ==================================================

WEIGHT_EXTENSIONS = {

    ".pt",

    ".pth",

    ".ckpt",

    ".safetensors",

    ".onnx",

    ".pkl",

    ".joblib"
}

weight_registry = {}


def inspect_paths(obj, context, base_dir):

    if isinstance(obj, dict):

        for key, value in obj.items():

            inspect_paths(

                value,

                f"{context}.{key}",

                base_dir
            )

    elif isinstance(obj, list):

        for index, value in enumerate(obj):

            inspect_paths(

                value,

                f"{context}[{index}]",

                base_dir
            )

    elif isinstance(obj, str):

        candidate = Path(obj)

        if candidate.suffix.lower() not in (
            WEIGHT_EXTENSIONS
        ):
            return

        possibilities = (

            [candidate]

            if candidate.is_absolute()

            else [

                base_dir / candidate,

                EXP / candidate,

                EXP.parent / candidate
            ]
        )

        resolved = next(

            (
                path.resolve()

                for path in possibilities

                if path.is_file()
            ),

            None
        )

        if resolved is None:

            raise FileNotFoundError(

                f"Unresolved model artifact: "

                f"{context}: {obj}"
            )

        key = str(resolved)

        if key not in weight_registry:

            weight_registry[key] = {

                **entry(resolved),

                "references": []
            }

        weight_registry[key]["references"].append(
            context
        )


for name, component in component_registry.items():

    for kind in ["configuration", "lock"]:

        path = verify(component[kind])

        inspect_paths(

            read_json(path),

            f"{name}.{kind}",

            path.parent
        )

assert weight_registry, "No model artifacts found"

print(
    "Referenced model artifacts:",
    len(weight_registry)
)

print("Model artifact hashes: SAVED")


# ==================================================
# 7. Protect final evaluation datasets.
# ==================================================

prep_path = (

    FUSION / "validation_preparation"

    / "fusion_validation_preparation_report.json"
)

prep = read_json(prep_path)

protected_path = verify(
    prep["protected_test_registry"]
)

protected = pd.read_csv(
    protected_path,
    dtype=str
)

live_results = pd.read_csv(

    verify(live["outputs"]["image_results"]),

    dtype={"sha256": str}
)

assert len(live_results) == 456

assert not (

    set(live_results.sha256)

    & set(protected.sha256)
)

print("Protected TEST separation: PASS")

test_sets = {}

for name, group in protected.groupby("test_set"):

    test_sets[str(name)] = {

        "registry_rows": len(group),

        "unique_sha256": int(
            group.sha256.nunique()
        )
    }

print("\nPROTECTED TEST REGISTRY")

for name, data in test_sets.items():

    print(

        name,

        "| images:",

        data["unique_sha256"]
    )


# ==================================================
# 8. Record methodological limitations.
# ==================================================

limitations = [

    "Five of 502 cached/live comparisons exceeded "
    "predefined numeric tolerances.",

    "No individual diagnosis, anatomical zone, "
    "Hit50, evaluated Hit75 or strict end-to-end "
    "outcome changed in the cached/live audit.",

    "Exact root causes of the numeric differences "
    "have not been confirmed.",

    "VALID data have been used for model and "
    "algorithm selection.",

    "A05 is not demonstrably superior to every "
    "simpler ablation variant.",

    "The anatomical zone validation cohorts have "
    "source and class imbalance.",

    "Patient independence is not fully established "
    "for all historical datasets.",

    "Known historical training and evaluation "
    "overlaps must be disclosed for applicable models.",

    "The TEST515 visual duplicate must be included "
    "in the full evaluation and excluded in the "
    "supplementary TEST514 sensitivity analysis.",

    "No clinical validation has been completed."
]


# ==================================================
# 9. Save final freeze.
# ==================================================

lock = {

    "status": "FULL_FUSION_V6_FROZEN",

    "version": "6.0",

    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "primary_variant": "A05",

    "primary_pipeline": {

        "classifier": "MIX_B",

        "classifier_threshold": 0.56,

        "detector": "MIX_FULL_HYBRID",

        "anatomy": "MIX_E",

        "gradcam": "CAM_A",

        "zone": "Z08_FULL_EQUAL"
    },

    "comparison_classifier": {

        "method": "MIX_G",

        "threshold": 0.68
    },

    "engineering_acceptance": {

        "status": "ACCEPTED_WITH_DOCUMENTED_LIMITATIONS",

        "live_validation_images": 456,

        "inference_errors": 0,

        "reference_comparisons": 502,

        "passed_comparisons": 497,

        "failed_comparisons": 5,

        "case_level_outcome_changes": 0,

        "strict_numeric_reproduction_passed": False,

        "original_tolerances_changed": False,

        "root_cause_confirmed": False
    },

    "configuration": entry(config_path),

    "source_code": entry(component_path),

    "frozen_components": component_registry,

    "algorithm_dependencies": dependencies,

    "model_artifacts": weight_registry,

    "research_reports": research_registry,

    "protected_test_registry": entry(protected_path),

    "protected_test_sets": test_sets,

    "software_environment": {

        "torch": torch.__version__,

        "cuda": torch.version.cuda,

        "gpu": (

            torch.cuda.get_device_name(0)

            if torch.cuda.is_available()

            else None
        )
    },

    "validation_metrics": live["metrics"],

    "limitations": limitations,

    "new_model_training_allowed": False,

    "parameter_optimization_allowed": False,

    "test_based_model_selection_allowed": False,

    "new_protected_test_inference_performed": False,

    "clinical_validation_completed": False
}

save_json(LOCK, lock)

lock_digest = sha256_file(LOCK)

(FINAL / "fusion_v6_FROZEN.sha256").write_text(

    f"{lock_digest}  {LOCK.name}\n",

    encoding="utf-8"
)


# ==================================================
# Final integrity check.
# ==================================================

verify(lock["configuration"])

verify(lock["source_code"])

for component in component_registry.values():

    for item in component.values():

        verify(item)

for item in dependencies.values():

    verify(item)

for item in weight_registry.values():

    verify(item)

print("\nFINAL INTEGRITY CHECK: PASS")

print("\nFINAL SUMMARY")

print(json.dumps({

    "status": lock["status"],

    "version": lock["version"],

    "primary_variant": "A05",

    "frozen_components": len(component_registry),

    "algorithm_dependencies": len(dependencies),

    "model_artifacts": len(weight_registry),

    "research_reports": len(research_registry),

    "validation_images": 456,

    "numeric_reproduction_comparisons": 502,

    "numeric_reproduction_passed": 497,

    "numeric_reproduction_failed": 5,

    "case_level_outcome_changes": 0,

    "protected_test_sets": test_sets,

    "clinical_validation_completed": False,

    "lock_sha256": lock_digest,

    "frozen_lock": str(LOCK)

}, indent=2))


