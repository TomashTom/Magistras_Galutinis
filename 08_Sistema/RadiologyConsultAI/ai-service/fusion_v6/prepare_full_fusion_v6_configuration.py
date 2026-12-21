import json
import hashlib
from pathlib import Path

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"

OUT = FUSION / "final_component"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 75)
print("FUSION V6 - FINAL COMPONENT CONFIGURATION")
print("=" * 75)


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def sha256_file(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def entry(path):
    path = Path(path).resolve()

    return {
        "path": str(path),
        "sha256": sha256_file(path)
    }


def verify(item):
    path = Path(item["path"])
    assert sha256_file(path) == item["sha256"], path
    return path


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8"
    )


# ==================================================
# Verify frozen components.
# ==================================================

prep = read_json(
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

components = {}

for name, item in prep["frozen_components"].items():

    path = verify(item)
    lock = read_json(path)

    assert lock["status"] == "FROZEN"

    components[name.upper()] = item

    print(name.upper(), "FROZEN: PASS")

assert len(components) == 4


# ==================================================
# Verify component configurations.
# ==================================================

inference_prep_path = (
    FUSION / "final_zone_inference"
    / "inference_preparation_report.json"
)

inference_prep = read_json(inference_prep_path)

assert inference_prep["status"] == (
    "FINAL_ZONE_INFERENCE_PREPARED"
)

component_configs = inference_prep["configurations"]

for name, item in component_configs.items():
    verify(item)
    print(name, "CONFIGURATION: PASS")


# ==================================================
# Verify completed research.
# ==================================================

research_specs = {

    "diagnosis": (
        "diagnosis_nested/diagnosis_nested_report.json",
        "FUSION_V6_DIAGNOSIS_NESTED_COMPLETE"
    ),

    "localization": (
        "mathematical_nested/mathematical_nested_report.json",
        "FUSION_V6_MATHEMATICAL_NESTED_COMPLETE"
    ),

    "zone_evaluation": (
        "final_zone_evaluation/final_zone_evaluation_report.json",
        "FINAL_ZONE_METHOD_COMPARISON_COMPLETE"
    ),

    "zone_statistics": (
        "final_zone_statistics/zone_statistical_stability_report.json",
        "FINAL_ZONE_STATISTICAL_STABILITY_COMPLETE"
    ),

    "localization_bottleneck": (
        "localization_bottleneck_audit/localization_bottleneck_report.json",
        "FINAL_FUSION_V6_LOCALIZATION_BOTTLENECK_AUDIT_COMPLETE"
    ),

    "localization_transfer": (
        "localization_transfer/fixed_localization_evaluation/"
        "fixed_localization_evaluation_report.json",
        "FULL348_FIXED_LOCALIZATION_EVALUATION_COMPLETE"
    )
}

research = {}
research_reports = {}

for name, (relative_path, expected_status) in research_specs.items():

    path = FUSION / relative_path

    report = read_json(path)

    assert report["status"] == expected_status, (
        name, report["status"]
    )

    research[name] = report
    research_reports[name] = entry(path)

    print(name.upper(), "RESEARCH: PASS")


# ==================================================
# Verify selected classifier.
# ==================================================

classifier_config = read_json(
    verify(component_configs["CLASSIFIER"])
)

assert "MIX_B" in classifier_config["methods"]
assert "MIX_G" in classifier_config["methods"]

assert abs(
    classifier_config["methods"]["MIX_B"]["threshold"]
    - 0.56
) < 1e-8

assert abs(
    classifier_config["methods"]["MIX_G"]["threshold"]
    - 0.68
) < 1e-8


# ==================================================
# Restore exact selected zone configuration.
# ==================================================

zone_registry_path = verify(
    research["zone_evaluation"]["method_registry"]
)

zone_registry = read_json(zone_registry_path)

zone_definition = zone_registry["methods"]["Z08_FULL_EQUAL"]

assert len(zone_definition) == 3

print("Z08 zone definition: PASS")


# ==================================================
# Restore experimental localization alternative.
# ==================================================

localization_registry_path = verify(
    research["localization_transfer"]["method_registry"]
)

localization_registry = read_json(
    localization_registry_path
)

n1629 = localization_registry["configurations"]["N1629"]

assert n1629["detector"] == "EXPECTED_IOU"
assert n1629["cam"] == "CAM_EF"

print("N1629 alternative: PASS")


# ==================================================
# Prepare central Fusion configuration.
# ==================================================

config = {

    "version": "6.0",

    "status": "PREPARED_NOT_FROZEN",

    "default_pipeline": "FUSION_V6_STANDARD",

    "components": {

        "frozen_locks": components,

        "configurations": component_configs
    },

    "diagnosis": {

        "primary_method": "MIX_B",

        "threshold": 0.56,

        "alternative_method": "MIX_G",

        "alternative_threshold": 0.68,

        "binary_decision_source": "CLASSIFIER",

        "detector_override_enabled": False,

        "gradcam_override_enabled": False,

        "classifier_hard_execution_gate": False
    },

    "localization": {

        "primary_method": "MIX_FULL_HYBRID",

        "primary_candidate_selection": "TOP1",

        "experimental_reranking": {

            "enabled_by_default": False,

            "config_id": "N1629",

            "pool": "P08_HYBRID5_IND3",

            "configuration": n1629,

            "calibration_policy":
                localization_registry["calibration_policy"]
        },

        "oracle_selection_enabled": False
    },

    "anatomy": {

        "method": "MIX_E",

        "zone_order": [
            "Distal", "Proximal", "Shaft"
        ]
    },

    "gradcam": {

        "primary_method": "CAM_A",

        "alternative_method": "CAM_G",

        "use_anatomy": True,

        "execute_independently_of_diagnosis": True
    },

    "zone_fusion": {

        "primary_method": "Z08_FULL_EQUAL",

        "definition": zone_definition,

        "normalization":
            zone_registry["normalization"],

        "missing_evidence_policy":
            zone_registry["missing_evidence_policy"],

        "tie_policy":
            zone_registry["tie_policy"],

        "tie_tolerance":
            zone_registry["tie_tolerance"],

        "distance_scale": 0.05,

        "alternative_methods": [
            "Z07_OVERLAP_CAM_ENERGY",
            "Z02_OVERLAP",
            "Z01_CENTER"
        ]
    },

    "uncertainty": {

        "report_classifier_disagreement": True,

        "report_classifier_decision_margin": True,

        "report_detector_consensus": True,

        "report_anatomy_availability": True,

        "report_zone_margin": True,

        "report_gradcam_detector_agreement": True,

        "automatic_diagnostic_override": False,

        "new_uncertainty_thresholds_fitted": False
    },

    "output_policy": {

        "return_binary_diagnosis": True,

        "return_localization_evidence": True,

        "return_gradcam_evidence": True,

        "return_anatomical_zone_evidence": True,

        "negative_case_candidates_are_confirmed_fractures":
            False,

        "unconfirmed_candidates_marked_as_evidence":
            True,

        "clinical_validation_completed": False
    },

    "research_dependencies": research_reports,

    "protected_tests": {

        "registry": prep["protected_test_registry"],

        "used_for_configuration_selection": False,

        "evaluation_allowed_before_freeze": False
    },

    "selection_notes": {

        "diagnosis":
            "MIX_B retained after nested diagnosis evaluation.",

        "localization":
            "Hybrid Top-1 retained because fixed reranking "
            "did not show convincing transfer improvement.",

        "zone":
            "Z08 selected as a fixed equal-weight compromise.",

        "limitations":
            "Rare-zone localization remains limited. "
            "Medical expert verification and complete "
            "historical independence are not established."
    }
}

config_path = OUT / "fusion_v6_config.json"

save_json(config_path, config)


# ==================================================
# Final preparation report.
# ==================================================

report = {

    "status": "FULL_FUSION_V6_CONFIGURATION_PREPARED",

    "component_locks_verified": len(components),

    "research_reports_verified": len(research),

    "primary_classifier": "MIX_B",

    "classifier_threshold": 0.56,

    "primary_detector": "MIX_FULL_HYBRID",

    "primary_localization": "TOP1",

    "primary_anatomy": "MIX_E",

    "primary_gradcam": "CAM_A",

    "primary_zone_algorithm": "Z08_FULL_EQUAL",

    "experimental_localization": "N1629_P08",

    "classifier_hard_gate_applied": False,

    "automatic_diagnostic_override": False,

    "new_model_training": False,

    "new_parameter_optimization": False,

    "protected_test_images_used": False,

    "runtime_component_implemented": False,

    "runtime_reproduction_verified": False,

    "fusion_component_frozen": False,

    "configuration": entry(config_path)
}

save_json(
    OUT / "fusion_v6_preparation_report.json",
    report
)

print("\nFINAL SUMMARY")

print(json.dumps({
    key: value
    for key, value in report.items()
    if not isinstance(value, dict)
}, indent=2))

print("\nRESULTS:", OUT)

