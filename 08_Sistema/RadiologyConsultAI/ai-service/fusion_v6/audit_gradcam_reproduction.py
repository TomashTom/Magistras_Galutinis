import json
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent

FINAL = (
    EXP / "results/gradcam_mix_v1"
    / "final_component"
)

VALID = FINAL / "full_valid_verification"

OUT = FINAL / "reproduction_audit"

OUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("GRAD-CAM INDIVIDUAL REPRODUCTION AUDIT")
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
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(block)

    return h.hexdigest()


# ==================================================
# Verify completed full validation.
# ==================================================

report_path = (
    VALID / "full_valid_verification_report.json"
)

report = read_json(report_path)

assert report["status"] == (
    "GRADCAM_FULL_VALID_EXECUTION_COMPLETE"
)

assert report["test_images_used"] is False

source = (
    VALID / "individual_cam_reproduction.csv"
)

assert sha256_file(source) == (
    report["individual_reproduction_sha256"]
)

config_path = FINAL / "gradcam_mix_config.json"

assert sha256_file(config_path) == (
    report["config_sha256"]
)

config = read_json(config_path)

data = pd.read_csv(
    source,
    dtype={"sha256": str}
)

assert len(data) == 6900

assert not data.duplicated([
    "model_id",
    "sha256",
    "cam_configuration"
]).any()

assert data.reference_checksum_verified.all()

print("Input integrity: PASS")


# ==================================================
# Split CAM configurations.
# ==================================================

data["layer"] = (
    data.cam_configuration.str.split("__").str[0]
)

data["cam_method"] = (
    data.cam_configuration.str.split("__").str[1]
)

assert data.layer.isin([
    "L1", "L2", "L3"
]).all()

assert data.cam_method.isin([

    "GRADCAM",
    "GRADCAM_PLUS_PLUS",
    "LAYERCAM",
    "HIRESCAM",
    "EIGENCAM"

]).all()

data["difference_gt_001"] = (
    data.maximum_absolute_difference.gt(0.01)
)

data["difference_gt_01"] = (
    data.maximum_absolute_difference.gt(0.1)
)

data["difference_gt_05"] = (
    data.maximum_absolute_difference.gt(0.5)
)


# ==================================================
# Identify maps actually used by final recipes.
# ==================================================

LAYERS = ["L1", "L2", "L3"]

LAYER_MIXES = {

    "L1_L2_EQUAL": ["L1", "L2"],

    "L1_L3_EQUAL": ["L1", "L3"],

    "L2_L3_EQUAL": ["L2", "L3"],

    "ALL_EQUAL": LAYERS,

    "EARLY_FOCUS": LAYERS,

    "MIDDLE_FOCUS": LAYERS,

    "DEEP_FOCUS": LAYERS,

    "MAXIMUM": LAYERS,

    "GEOMETRIC": LAYERS
}

dependencies = []


def resolve_configuration(model_id, cfg, final_method):

    parts = cfg.split("__")

    if parts[0] in LAYERS:

        layer = parts[0]

        if parts[1] == "THREE_GRADIENT_METHODS":

            methods = [
                "GRADCAM",
                "LAYERCAM",
                "HIRESCAM"
            ]

        elif len(parts) == 2:

            methods = [parts[1]]

        elif (
            len(parts) == 4
            and parts[-1].startswith("A")
        ):

            methods = [
                parts[1], parts[2]
            ]

        else:

            raise ValueError(cfg)

        keys = [
            layer + "__" + m
            for m in methods
        ]

    else:

        assert len(parts) == 2, cfg

        method, mix = parts

        keys = [

            layer + "__" + method

            for layer in LAYER_MIXES[mix]
        ]

    for key in keys:

        dependencies.append({

            "final_method": final_method,

            "model_id": model_id,

            "cam_configuration": key
        })


for name, recipe in config["methods"].items():

    family = recipe["family"]

    if family == "LEGACY_MAP":

        # Legacy maps are produced by a different
        # padded-coordinate implementation.
        continue

    if family == "MODERN_MAP":

        resolve_configuration(

            recipe["model_id"],

            recipe["cam_configuration"],

            name
        )

        continue

    for member in recipe["members"]:

        cfg = member["configuration"]

        models = member["candidate_model"]

        if member["candidate_type"] == "MODEL_PAIR":

            cfg = cfg.rsplit("__", 1)[0]

            models = models.split("__")

        else:

            models = [models]

        for model_id in models:

            resolve_configuration(

                model_id,

                cfg,

                name
            )


dependencies = pd.DataFrame(
    dependencies
).drop_duplicates()

dependencies.to_csv(

    OUT / "final_recipe_map_dependencies.csv",

    index=False,

    encoding="utf-8-sig"
)

used = set(zip(

    dependencies.model_id,

    dependencies.cam_configuration
))

data["used_by_final_recipe"] = [

    (model, cfg) in used

    for model, cfg in zip(

        data.model_id,

        data.cam_configuration
    )
]

assert len(

    data[data.used_by_final_recipe]

) == 46 * len(used)


# ==================================================
# Aggregate by CAM method.
# ==================================================

def aggregate(frame, grouping):

    return frame.groupby(grouping).agg(

        maps=("sha256", "size"),

        exact_maps=("exact_equal", "sum"),

        maximum_difference=(

            "maximum_absolute_difference", "max"
        ),

        mean_difference=(

            "mean_absolute_difference", "mean"
        ),

        above_001=("difference_gt_001", "sum"),

        above_01=("difference_gt_01", "sum"),

        above_05=("difference_gt_05", "sum")

    ).reset_index()


summary = aggregate(

    data,

    ["cam_method"]
)

summary.to_csv(

    OUT / "reproduction_by_cam_method.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nREPRODUCTION BY CAM METHOD")

print(

    summary.round(8).to_string(index=False)
)


# ==================================================
# Model, method and layer analysis.
# ==================================================

detail = aggregate(

    data,

    [

        "model_id",

        "cam_configuration",

        "used_by_final_recipe"
    ]
)

detail = detail.sort_values(

    ["maximum_difference", "mean_difference"],

    ascending=False
)

detail.to_csv(

    OUT / "reproduction_by_model_and_layer.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nLARGEST MAP DIFFERENCES")

print(

    detail.head(20)

    .round(8)

    .to_string(index=False)
)


# ==================================================
# Final recipe dependency analysis.
# ==================================================

final_cases = dependencies.merge(

    data,

    on=[

        "model_id",

        "cam_configuration"
    ],

    validate="many_to_many"
)

assert len(final_cases) == (
    len(dependencies) * 46
)

final_summary = aggregate(

    final_cases,

    ["final_method"]
)

final_summary.to_csv(

    OUT / "final_recipe_reproduction_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nFINAL RECIPE MAP REPRODUCTION")

print(

    final_summary.round(8).to_string(index=False)
)


# ==================================================
# Used versus unused maps.
# ==================================================

usage = aggregate(

    data,

    ["used_by_final_recipe"]
)

usage.to_csv(

    OUT / "used_vs_unused_map_reproduction.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nUSED VS UNUSED MAPS")

print(

    usage.round(8).to_string(index=False)
)


# ==================================================
# Save severe cases.
# ==================================================

severe = data[

    data.maximum_absolute_difference.gt(0.1)

].copy()

severe = severe.sort_values(

    [

        "used_by_final_recipe",

        "maximum_absolute_difference",

        "mean_absolute_difference"
    ],

    ascending=False
)

severe.to_csv(

    OUT / "severe_reproduction_cases.csv",

    index=False,

    encoding="utf-8-sig"
)

severe_used = severe[

    severe.used_by_final_recipe
]

print("\nSEVERE DIFFERENCES IN USED MAPS")

if severe_used.empty:

    print("NONE")

else:

    print(

        severe_used[[

            "model_id",

            "cam_configuration",

            "maximum_absolute_difference",

            "mean_absolute_difference",

            "sha256"

        ]].head(15)

        .round(8)

        .to_string(index=False)
    )


# ==================================================
# Final report.
# ==================================================

used_data = data[
    data.used_by_final_recipe
]

unused_data = data[
    ~data.used_by_final_recipe
]

result = {

    "status":

        "GRADCAM_REPRODUCTION_AUDIT_COMPLETE",

    "individual_maps": len(data),

    "exact_maps": int(
        data.exact_equal.sum()
    ),

    "unique_map_dependencies": len(used),

    "used_maps": len(used_data),

    "unused_maps": len(unused_data),

    "used_exact_maps": int(
        used_data.exact_equal.sum()
    ),

    "used_maximum_difference": float(

        used_data.maximum_absolute_difference.max()
    ),

    "used_mean_difference": float(

        used_data.mean_absolute_difference.mean()
    ),

    "used_maps_difference_gt_001": int(

        used_data.difference_gt_001.sum()
    ),

    "used_maps_difference_gt_01": int(

        used_data.difference_gt_01.sum()
    ),

    "used_maps_difference_gt_05": int(

        used_data.difference_gt_05.sum()
    ),

    "unused_maps_difference_gt_01": int(

        unused_data.difference_gt_01.sum()
    ),

    "severe_cases": len(severe),

    "severe_used_cases": len(severe_used),

    "legacy_maps_audited_separately": False,

    "root_cause_confirmed": False,

    "engineering_acceptance_completed": False,

    "new_gpu_inference": False,

    "test_images_used": False,

    "gradcam_component_frozen": False,

    "config_sha256": sha256_file(config_path),

    "source_reproduction_sha256": sha256_file(source)
}

(OUT / "reproduction_audit_report.json").write_text(

    json.dumps(result, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(result, indent=2))

print("\nRESULTS:", OUT)

