import ast
import json
import hashlib
from pathlib import Path

import pandas as pd
import torch

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"
FUSION = RESULTS / "fusion_v6"

OUT = FUSION / "final_zone_inference"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("FUSION V6 - FINAL ZONE INFERENCE PREPARATION")
print("=" * 90)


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

    return {
        "path": str(Path(path).resolve()),
        "sha256": sha256_file(path)
    }


def verify(item):

    path = Path(item["path"])

    assert sha256_file(path) == item["sha256"], path

    return path


# ==================================================
# Verify final validation cohorts.
# ==================================================

cohort_path = (
    FUSION / "final_zone_validation"
    / "final_zone_validation_report.json"
)

cohort_report = read_json(cohort_path)

assert cohort_report["status"] == (
    "FUSION_V6_FINAL_ZONE_COHORTS_PREPARED"
)

assert cohort_report["test_images_used_for_evaluation"] is False

datasets = cohort_report["datasets"]

full = pd.read_csv(
    verify(datasets["FULL_ZONE_VALID_348"]),
    dtype={"sha256": str}
)

balanced = pd.read_csv(
    verify(datasets["BALANCED_ZONE_VALID_228"]),
    dtype={"sha256": str}
)

assert len(full) == 348
assert len(balanced) == 228

assert full.sha256.is_unique
assert balanced.sha256.is_unique

assert set(balanced.sha256) <= set(full.sha256)

print("FULL348 integrity: PASS")
print("BALANCED228 integrity: PASS")


# ==================================================
# Verify protected image separation.
# ==================================================

prep = read_json(
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

protected = pd.read_csv(
    verify(prep["protected_test_registry"]),
    dtype={"sha256": str}
)

assert not (
    set(full.sha256)
    & set(protected.sha256)
)

print("Protected TEST separation: PASS")


# ==================================================
# Verify frozen components.
# ==================================================

for name, item in prep["frozen_components"].items():

    lock = read_json(
        verify(item)
    )

    assert lock["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")


# ==================================================
# Inspect Python component interfaces.
#
# AST inspection does not execute the modules
# or load neural network weights.
# ==================================================

components = {

    "CLASSIFIER": (
        "classifier_mix_final.py",
        "ClassifierMIX"
    ),

    "DETECTOR": (
        "detector_mix_final.py",
        "DetectorMIX"
    ),

    "ANATOMY": (
        "anatomy_mix_final.py",
        "AnatomyMIX"
    ),

    "GRADCAM": (
        "gradcam_mix_final.py",
        "GradCAMMIX"
    )
}

interface_records = []

for name, (filename, class_name) in components.items():

    path = EXP / filename

    assert path.is_file(), path

    source = path.read_text(
        encoding="utf-8-sig"
    )

    tree = ast.parse(source)

    classes = [

        node

        for node in tree.body

        if isinstance(node, ast.ClassDef)

        and node.name == class_name
    ]

    assert len(classes) == 1, class_name

    print("\n" + "=" * 70)
    print("COMPONENT:", name)
    print("SCRIPT:", filename)
    print("CLASS:", class_name)

    for node in classes[0].body:

        if not isinstance(
            node, ast.FunctionDef
        ):
            continue

        relevant = (

            node.name == "__init__"

            or node.name.startswith("predict")

            or node.name.startswith("fuse")

            or node.name in [

                "close",
                "load_method",
                "build_candidate_pool"
            ]
        )

        if not relevant:
            continue

        signature = (

            node.name

            + "("

            + ast.unparse(node.args)

            + ")"
        )

        print(signature)

        interface_records.append({

            "component": name,

            "class": class_name,

            "method": node.name,

            "signature": signature,

            "script_sha256":
                sha256_file(path)
        })


# ==================================================
# Inspect frozen configuration structure.
# ==================================================

config_paths = {

    "CLASSIFIER":

        RESULTS / "classifier_mix_v1"
        / "final_component"
        / "classifier_mix_config.json",

    "DETECTOR":

        RESULTS / "detector_mix_v1"
        / "final_component"
        / "detector_mix_config.json",

    "ANATOMY":

        RESULTS / "anatomy_mix_v1"
        / "final_component"
        / "anatomy_mix_config.json",

    "GRADCAM":

        RESULTS / "gradcam_mix_v1"
        / "final_component"
        / "gradcam_mix_config.json"
}

config_registry = {}

print("\nFROZEN CONFIGURATION REGISTRY")

for name, path in config_paths.items():

    assert path.is_file(), path

    config = read_json(path)

    config_registry[name] = entry(path)

    print("\nCOMPONENT:", name)

    print("Configuration keys:", list(config.keys()))

    for key in [

        "default_method",

        "recommended_method",

        "default_mix",

        "selected_method",

        "zone_order",

        "class_names"

    ]:

        if key in config:

            print(key, ":", config[key])

    for key in [

        "methods",

        "models",

        "members",

        "model_registry"

    ]:

        if key not in config:
            continue

        value = config[key]

        if isinstance(value, dict):

            print(
                key,
                "keys:",
                list(value.keys())
            )

        elif isinstance(value, list):

            print(key, "items:", len(value))


# ==================================================
# GPU environment.
# ==================================================

print("\nGPU ENVIRONMENT")

print("PyTorch:", torch.__version__)

print("CUDA available:", torch.cuda.is_available())

print("CUDA version:", torch.version.cuda)

if torch.cuda.is_available():

    print("GPU:", torch.cuda.get_device_name(0))

    memory = torch.cuda.get_device_properties(
        0
    ).total_memory / 1024**3

    print("GPU memory GB:", round(memory, 2))

    free, total = torch.cuda.mem_get_info(0)

    print("Free GPU memory GB:", round(free/1024**3, 2))


# ==================================================
# Prepare inference-only manifest.
#
# No fracture labels, GT boxes or anatomical
# zone labels are supplied to model inference.
# ==================================================

inference = full[[

    "sha256",

    "image_path",

    "source",

    "cohort"

]].copy()

assert "gt_zone" not in inference.columns
assert "evaluation_boxes_json" not in inference.columns

for row in inference.itertuples(index=False):

    path = Path(row.image_path)

    assert path.is_file(), path

    assert sha256_file(path) == row.sha256, path

inference_path = OUT / "inference_manifest_348.csv"

inference.to_csv(

    inference_path,

    index=False,

    encoding="utf-8-sig"
)

print("\nINFERENCE MANIFEST")

print("Images:", len(inference))

print(inference.cohort.value_counts().to_string())

print("GT zones supplied to inference: NO")
print("GT boxes supplied to inference: NO")


# ==================================================
# Save interface and preparation reports.
# ==================================================

interfaces_path = OUT / "component_interfaces.csv"

pd.DataFrame(interface_records).to_csv(

    interfaces_path,

    index=False,

    encoding="utf-8-sig"
)

report = {

    "status":

        "FINAL_ZONE_INFERENCE_PREPARED",

    "inference_images": len(inference),

    "balanced_evaluation_images": len(balanced),

    "frozen_components_verified": 4,

    "component_interfaces_inspected":

        len(interface_records),

    "cuda_available":

        torch.cuda.is_available(),

    "gt_zones_supplied_to_models": False,

    "gt_boxes_supplied_to_models": False,

    "protected_test_images_used": False,

    "new_model_inference": False,

    "model_weights_modified": False,

    "inference_manifest":

        entry(inference_path),

    "component_interfaces":

        entry(interfaces_path),

    "cohort_report":

        entry(cohort_path),

    "configurations":

        config_registry
}

(OUT / "inference_preparation_report.json").write_text(

    json.dumps(

        report,

        indent=2,

        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in report.items()

    if not isinstance(value, dict)

}, indent=2))

print("\nRESULTS:", OUT)

