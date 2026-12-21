import json
import hashlib
import time

from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent

GRAD = EXP / "results/gradcam_mix_v1"
VAL = GRAD / "validation_final"
HET = GRAD / "heterogeneous_analysis"
ANA = GRAD / "anatomy_integration"

CLS = EXP / "results/classifier_mix_v1"

FIXED = GRAD / "nested_cv/fixed_recipes"
NESTED = GRAD / "nested_cv/heterogeneous"

OUT = GRAD / "final_component"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

print("=" * 90)
print("GRAD-CAM MIX - FINAL CONFIGURATION PREPARATION")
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
# Frozen dependency verification.
# ==================================================

lock_path = VAL / "_FROZEN.json"

lock = read_json(lock_path)
lock_hash = sha256_file(lock_path)

assert lock["status"] == "FROZEN"

for name, dependency in lock["dependencies"].items():

    path = Path(dependency["path"])

    assert sha256_file(path) == dependency["sha256"]

    assert read_json(path)["status"] == "FROZEN"

    print(name.upper(), "dependency: PASS")


# ==================================================
# Research reports.
# ==================================================

report_paths = {

    "inference":
        GRAD / "inference/inference_report_positive.json",

    "candidate_preparation":
        HET / "candidate_preparation_report.json",

    "heterogeneous":
        HET / "weighted_consensus/heterogeneous_mix_analysis_report.json",

    "classifier_b":
        HET / "classifier_b_candidate_pool/classifier_b_candidate_pool_report.json",

    "anatomy_preparation":
        ANA / "anatomy_preparation_report.json",

    "cam_anatomy":
        ANA / "cam_distance_mix/cam_anatomy_mix_report.json",

    "pool_anatomy":
        ANA / "candidate_pool_anatomy/pool_anatomy_report.json",

    "historical":
        GRAD / "historical_comparison/historical_comparison_report.json",

    "ablation":
        GRAD / "final_ablation/final_ablation_report.json",

    "fixed_nested":
        FIXED / "fixed_recipe_nested_cv_report.json",

    "heterogeneous_nested":
        NESTED / "heterogeneous_nested_cv_report.json"
}

reports = {}

report_dependencies = {}

for name, path in report_paths.items():

    report = read_json(path)

    assert report["validation_lock_sha256"] == lock_hash

    assert report["test_images_used"] is False

    reports[name] = report

    report_dependencies[name] = {

        "path": str(path),

        "sha256": sha256_file(path),

        "status": report["status"]
    }

assert reports["heterogeneous_nested"]["status"] == (
    "GRADCAM_HETEROGENEOUS_NESTED_CV_COMPLETE"
)

assert reports["fixed_nested"]["status"] == (
    "GRADCAM_FIXED_RECIPE_NESTED_CV_COMPLETE"
)

assert reports["heterogeneous_nested"][
    "candidate_selection_refitted_in_every_split"
]

assert reports["heterogeneous_nested"][
    "outer_heldout_groups_excluded_from_inner_selection"
]

print("Research reports: PASS")


# ==================================================
# Validate nested OOF result files.
# ==================================================

for folder, key in [

    (FIXED, "fixed_nested"),

    (NESTED, "heterogeneous_nested")

]:

    path = folder / "outer_oof_case_metrics.csv"

    assert sha256_file(path) == (
        reports[key]["outer_oof_sha256"]
    )

print("Nested OOF artifacts: PASS")


# ==================================================
# Core implementation integrity.
# ==================================================

core_path = EXP / "gradcam_mix_core.py"

metrics_path = EXP / "gradcam_mix_metrics.py"

assert sha256_file(core_path) == (
    reports["inference"]["core_sha256"]
)

assert sha256_file(metrics_path) == (
    reports["inference"]["metrics_sha256"]
)


# ==================================================
# Frozen validation.
# ==================================================

entry = lock["cohorts"]["MODERN_COMMON"]

manifest = Path(entry["path"])

assert sha256_file(manifest) == entry["sha256"]

valid = pd.read_csv(
    manifest,
    dtype={"sha256": str}
)

assert len(valid) == 154

valid = valid[
    valid.label.eq(1)
].copy()

assert len(valid) == 46

assert valid.sha256.is_unique

DIGESTS = set(valid.sha256)

print("Refit images:", len(valid))


# ==================================================
# Fixed CAM candidate registry.
# ==================================================

candidate_path = (
    HET / "heterogeneous_candidate_case_metrics.csv"
)

assert sha256_file(candidate_path) == (

    reports["candidate_preparation"][
        "candidate_case_metrics_sha256"
    ]
)

cases = pd.read_csv(

    candidate_path,

    dtype={"sha256": str}
)

assert len(cases) == 133860

assert cases.candidate_id.nunique() == 2910

assert set(cases.sha256) == DIGESTS

assert not cases.duplicated([

    "candidate_id",

    "sha256"

]).any()

assert cases.groupby(

    "candidate_id"

).size().eq(46).all()


# ==================================================
# Refit candidate ranking.
# ==================================================

ranking = cases.groupby([

    "candidate_id",

    "candidate_model",

    "candidate_type",

    "architecture",

    "configuration"

]).agg(

    images=("sha256", "size"),

    training_top1=("top1_hit", "mean"),

    training_top3=("top3_hit", "mean"),

    training_top5=("top5_hit", "mean"),

    training_pixel_ap=("pixel_ap", "mean")

).reset_index()

ranking["training_balanced"] = (

    0.40 * ranking.training_top1

    + 0.30 * ranking.training_top3

    + 0.20 * ranking.training_top5

    + 0.10 * ranking.training_pixel_ap
)

assert len(ranking) == 2910

ranking.to_csv(

    OUT / "full_valid_candidate_ranking.csv",

    index=False,

    encoding="utf-8-sig"
)


def ranked_candidates(objective):

    field = "training_" + objective.lower()

    columns = list(dict.fromkeys([

        field,

        "training_top1",

        "training_top3",

        "training_pixel_ap",

        "candidate_id"
    ]))

    return ranking.sort_values(

        columns,

        ascending=[False] * (

            len(columns)-1

        ) + [True]
    )


def serialize_candidate(row):

    return {

        "candidate_id": str(row["candidate_id"]),

        "candidate_model": str(row["candidate_model"]),

        "candidate_type": str(row["candidate_type"]),

        "architecture": str(row["architecture"]),

        "configuration": str(row["configuration"]),

        "training_top1": float(row["training_top1"]),

        "training_top3": float(row["training_top3"]),

        "training_top5": float(row["training_top5"]),

        "training_pixel_ap":
            float(row["training_pixel_ap"]),

        "training_balanced":
            float(row["training_balanced"])
    }


architecture_refits = {}

for objective in [

    "TOP1",

    "BALANCED",

    "TOP3",

    "TOP5",

    "PIXEL_AP"
]:

    selected = ranked_candidates(

        objective

    ).drop_duplicates("architecture")

    assert len(selected) == 5

    architecture_refits[objective] = {

        row["architecture"]:

            serialize_candidate(row)

        for row in selected.to_dict("records")
    }


# ==================================================
# Exact Classifier MIX B members.
# ==================================================

B_MODELS = reports["classifier_b"][
    "classifier_b_exact_members"
]

assert len(B_MODELS) == 8

classifier_b_refits = {}

for objective in [

    "TOP1",

    "BALANCED",

    "TOP3",

    "TOP5",

    "PIXEL_AP"
]:

    ranked = ranked_candidates(objective)

    selected = ranked[

        ranked.candidate_type.eq("SINGLE_MODEL")

        & ranked.candidate_model.isin(B_MODELS)

    ].drop_duplicates("candidate_model")

    assert len(selected) == 8

    lookup = {

        row["candidate_model"]:

            serialize_candidate(row)

        for row in selected.to_dict("records")
    }

    classifier_b_refits[objective] = [

        lookup[model]

        for model in B_MODELS
    ]


# ==================================================
# Fixed method recipes.
# ==================================================

methods = {

    "CAM_A": {

        "family": "MODERN_MAP",

        "model_id": "V5_DenseNet_D",

        "cam_configuration":
            "GRADCAM__L2_L3_EQUAL",

        "anatomy_method":
            "ADD_INSIDE_W0.50",

        "output_type": "HEATMAP"
    },

    "CAM_B": {

        "family": "MODERN_MAP",

        "model_id": "V5_DenseNet_B",

        "cam_configuration":
            "L2__LAYERCAM",

        "anatomy_method":
            "SOFT_GAUSSIAN_A0.10",

        "output_type": "HEATMAP"
    },

    "CAM_F": {

        "family": "LEGACY_MAP",

        "model_id": "V5_DenseNet_D",

        "legacy_configuration":
            "Add_DB3_0.25_Distance_0.25",

        "output_type": "HEATMAP"
    },

    "CAM_G": {

        "family": "LEGACY_MAP",

        "model_id": "V5_DenseNet_D",

        "legacy_configuration":
            "Multiply_DB3_0.25_Distance_0.50",

        "output_type": "HEATMAP"
    }
}


# ==================================================
# Heterogeneous methods.
# ==================================================

C = "ConvNeXt-Tiny"

S = "Swin-Tiny"

D = "DenseNet161"

architectures = [C, S, D]

selected_members = [

    architecture_refits["TOP1"][architecture]

    for architecture in architectures
]

methods["CAM_C"] = {

    "family": "HETEROGENEOUS_MAP",

    "selection_objective": "TOP1",

    "architectures": architectures,

    "members": selected_members,

    "mix_algorithm": "EQUAL",

    "anatomy_method":
        "OUTSIDE_DECAY_S0.050",

    "output_type": "HEATMAP"
}

methods["CAM_D"] = {

    "family": "CANDIDATE_POOL",

    "selection_objective": "TOP1",

    "architectures": architectures,

    "members": selected_members,

    "peaks_per_map": 5,

    "peak_minimum_distance": 0.05,

    "ranker": "CONSENSUS",

    "consensus_activation_threshold": 0.40,

    "suppression_radius": 0.05,

    "maximum_candidates": 10,

    "anatomy_method":
        "OUTSIDE_DECAY_0.025",

    "output_type": "RANKED_POINTS"
}

methods["CAM_E"] = {

    "family": "EXACT_CLASSIFIER_B_MAP",

    "selection_objective": "TOP1",

    "members": classifier_b_refits["TOP1"],

    "mix_algorithm": "ANCHOR_0.50",

    "anatomy_method":
        "MULT_INSIDE_W0.90",

    "output_type": "HEATMAP"
}


# ==================================================
# Extract required base models.
# ==================================================

def member_models(member):

    model = member["candidate_model"]

    if member["candidate_type"] == "SINGLE_MODEL":

        return [model]

    if member["candidate_type"] == "MODEL_PAIR":

        result = model.split("__")

        assert len(result) == 2

        return result

    raise ValueError(member["candidate_type"])


def required_models(method):

    if "model_id" in method:

        return [method["model_id"]]

    result = []

    for member in method["members"]:

        result.extend(
            member_models(member)
        )

    assert len(result) == len(set(result))

    return sorted(result)


all_required = set()

for name, method in methods.items():

    model_ids = required_models(method)

    method["required_models"] = model_ids

    method["model_count"] = len(model_ids)

    all_required.update(model_ids)


# ==================================================
# Model inventory.
# ==================================================

inventory_path = (

    CLS / "inventory/classifier_model_inventory.csv"
)

inventory = pd.read_csv(

    inventory_path,

    dtype={"sha256": str}
)

assert len(inventory) == 37

assert inventory.model_id.is_unique

inventory = inventory.set_index("model_id")

prediction_path = (

    CLS / "inference_corrected"
    / "all_classifier_predictions.csv"
)

prediction_metadata = pd.read_csv(

    prediction_path,

    usecols=[

        "model_id",

        "image_size",

        "preprocessing"
    ]

).drop_duplicates()

model_registry = {}

for model_id in sorted(all_required):

    row = inventory.loc[model_id]

    weights_path = Path(row["weights"])

    assert weights_path.is_file()

    assert sha256_file(weights_path) == row["sha256"]

    metadata = prediction_metadata[

        prediction_metadata.model_id.eq(model_id)
    ]

    assert metadata.image_size.nunique() == 1

    assert metadata.preprocessing.nunique() == 1

    model_registry[model_id] = {

        "architecture": str(row["architecture"]),

        "weights": str(weights_path),

        "checkpoint_sha256": str(row["sha256"]),

        "state_dict_key": str(row["state_dict_key"]),

        "image_size": int(metadata.image_size.iloc[0]),

        "preprocessing": str(

            metadata.preprocessing.iloc[0]
        )
    }

print("\nCheckpoint verification: PASS")

print("Unique required base models:", len(model_registry))


# ==================================================
# Historical implementations.
# ==================================================

historical_sources = [

    "run_v4_v5_gradcam_layer_selection.py",

    "run_v4_v5_gradcam_improved.py",

    "run_v4_v5_gradcam_anatomy_fusion.py",

    "run_gradcam_distance_mix_v1.py"
]

historical_dependencies = {}

for filename in historical_sources:

    path = EXP / filename

    historical_dependencies[filename] = {

        "path": str(path),

        "sha256": sha256_file(path)
    }


# ==================================================
# Refit candidate inspection.
# ==================================================

print("\nFULL VALID ARCHITECTURE REFIT - TOP1")

for architecture in [C, S, D]:

    row = architecture_refits["TOP1"][architecture]

    print(

        f"{architecture:20s}"

        f" | {row['candidate_model']}"

        f" | {row['configuration']}"

        f" | Top1={row['training_top1']:.4f}"

        f" | Top5={row['training_top5']:.4f}"
    )

print("\nEXACT CLASSIFIER B REFIT - TOP1")

for row in classifier_b_refits["TOP1"]:

    print(

        f"{row['candidate_model']:25s}"

        f" | {row['configuration']}"

        f" | Top1={row['training_top1']:.4f}"
    )


# ==================================================
# Component configuration.
# ==================================================

config = {

    "component": "GRADCAM_MIX",

    "version": "1.0",

    "status": "PREPARED_NOT_FROZEN",

    "primary_validation": "MODERN_COMMON",

    "refit_positive_images": 46,

    "heatmap_resolution": [256, 256],

    "coordinate_frame": "ORIGINAL_IMAGE_NORMALIZED",

    "target_class": "FRACTURE_LOGIT",

    "anatomy_component": "MIX_E",

    "anatomy_missing_policy": "KEEP_RAW_CAM_OR_POOL",

    "classifier_hard_gate": False,

    "default_heatmap_method": "CAM_B",

    "default_candidate_pool_method": "CAM_D",

    "fast_heatmap_method": "CAM_A",

    "historical_comparator": "CAM_F",

    "methods": methods,

    "models": model_registry,

    "architecture_refits": architecture_refits,

    "classifier_b_refits": classifier_b_refits,

    "dependencies": lock["dependencies"],

    "validation_lock": {

        "path": str(lock_path),

        "sha256": lock_hash
    },

    "core_implementation": {

        "path": str(core_path),

        "sha256": sha256_file(core_path)
    },

    "metrics_implementation": {

        "path": str(metrics_path),

        "sha256": sha256_file(metrics_path)
    },

    "historical_implementations":
        historical_dependencies,

    "research_reports":
        report_dependencies,

    "candidate_registry": {

        "path": str(candidate_path),

        "sha256": sha256_file(candidate_path)
    },

    "model_inventory": {

        "path": str(inventory_path),

        "sha256": sha256_file(inventory_path)
    },

    "full_valid_refit": True,

    "refit_performance_verified": False,

    "runtime_implementation_verified": False,

    "negative_validation_verified": False,

    "independent_evaluation": False,

    "test_images_used": False
}

config_path = OUT / "gradcam_mix_config.json"

config_path.write_text(

    json.dumps(

        config,

        indent=2,

        allow_nan=False
    ),

    encoding="utf-8"
)


# ==================================================
# Model sharing and method complexity.
# ==================================================

method_summary = []

for name, method in methods.items():

    method_summary.append({

        "method": name,

        "family": method["family"],

        "output_type": method["output_type"],

        "model_count": method["model_count"],

        "required_models": ";".join(

            method["required_models"]
        )
    })

method_summary = pd.DataFrame(

    method_summary
)

method_summary.to_csv(

    OUT / "final_method_model_dependencies.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nFINAL METHOD MODEL REQUIREMENTS")

print(

    method_summary.to_string(index=False)
)

cam_c_models = set(

    methods["CAM_C"]["required_models"]
)

cam_d_models = set(

    methods["CAM_D"]["required_models"]
)

assert cam_c_models == cam_d_models

shared_ab = set(

    methods["CAM_A"]["required_models"]

) & set(

    methods["CAM_B"]["required_models"]
)

shared_legacy = set(

    methods["CAM_A"]["required_models"]

) & set(

    methods["CAM_F"]["required_models"]

) & set(

    methods["CAM_G"]["required_models"]
)


# ==================================================
# Final preparation report.
# ==================================================

report = {

    "status":

        "GRADCAM_FINAL_CONFIGURATION_PREPARED",

    "primary_cohort": "MODERN_COMMON",

    "refit_positive_images": 46,

    "fixed_candidate_configurations": 2910,

    "final_methods": list(methods),

    "final_method_count": len(methods),

    "unique_required_models": len(model_registry),

    "required_model_ids": sorted(model_registry),

    "cam_c_d_share_models": True,

    "cam_c_d_shared_models": sorted(cam_c_models),

    "cam_a_f_g_shared_models": sorted(shared_legacy),

    "cam_a_b_shared_models": sorted(shared_ab),

    "classifier_b_member_count": len(B_MODELS),

    "verified_research_reports": len(reports),

    "nested_oof_artifacts_verified": True,

    "checkpoint_hashes_verified": True,

    "default_heatmap_candidate": "CAM_B",

    "default_candidate_pool": "CAM_D",

    "fast_heatmap_candidate": "CAM_A",

    "cam_d_suppression_radius": 0.05,

    "cam_d_recipe_based_on_nested_search": True,

    "full_valid_refit_performance_verified": False,

    "runtime_implementation_verified": False,

    "negative_validation_verified": False,

    "model_weights_modified": False,

    "new_gpu_inference": False,

    "test_images_used": False,

    "gradcam_component_frozen": False,

    "validation_lock_sha256": lock_hash,

    "config_sha256": sha256_file(config_path),

    "runtime_seconds": time.perf_counter() - START
}

(OUT / "final_configuration_preparation_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

