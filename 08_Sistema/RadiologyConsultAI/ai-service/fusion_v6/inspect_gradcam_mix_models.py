import ast
import json
import hashlib

from pathlib import Path

import pandas as pd
import torch
import torchvision

EXP = Path(__file__).resolve().parent

CLS = EXP / "results/classifier_mix_v1"
DET = EXP / "results/detector_mix_v1"
ANA = EXP / "results/anatomy_mix_v1"

OUT = EXP / "results/gradcam_mix_v1/inventory"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("HETEROGENEOUS GRAD-CAM MIX - MODEL INVENTORY")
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
# Verify frozen components.
# ==================================================

components = {
    "classifier": CLS,
    "detector": DET,
    "anatomy": ANA
}

component_locks = {}

for name, root in components.items():

    path = root / "final_component/_FROZEN.json"

    assert path.is_file(), str(path)

    lock = read_json(path)

    assert lock["status"] == "FROZEN"

    component_locks[name] = {
        "path": str(path),
        "sha256": sha256_file(path),
        "status": lock["status"]
    }

    print(f"{name.upper()} MIX: FROZEN | PASS")


# ==================================================
# Existing classifier inventory.
# ==================================================

inventory_path = (
    CLS / "inventory/classifier_model_inventory.csv"
)

inventory = pd.read_csv(inventory_path)

assert len(inventory) == 37
assert inventory.model_id.is_unique

print("\nCLASSIFIER INVENTORY")
print("Models:", len(inventory))

print("\nINVENTORY COLUMNS")
print(inventory.columns.tolist())

columns = [
    c for c in [
        "model_id",
        "group",
        "architecture",
        "image_size",
        "architecture_family",
        "imgsz"
    ]
    if c in inventory.columns
]

print(
    inventory[columns].to_string(index=False)
)

print("\nARCHITECTURE DISTRIBUTION")

if "architecture" in inventory.columns:

    print(
        inventory.architecture.value_counts()
        .to_string()
    )


# ==================================================
# Inspect model construction and preprocessing.
# ==================================================

source_path = EXP / "classifier_mix_models.py"

source = source_path.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

selected_functions = {
    "build_model",
    "load_model",
    "prepare_model_image"
}

print("\nCLASSIFIER MODEL IMPLEMENTATION")

for node in tree.body:

    if isinstance(node, ast.FunctionDef):

        if node.name in selected_functions:

            print("\n" + "=" * 70)
            print(node.name)
            print("=" * 70)

            print(
                ast.get_source_segment(
                    source, node
                )
            )


# ==================================================
# Inspect existing frozen classifier configuration.
# ==================================================

config_path = (
    CLS / "final_component/classifier_mix_config.json"
)

config = read_json(config_path)

print("\nCLASSIFIER CONFIGURATION KEYS")
print(list(config))

methods = config.get("methods", {})

if "MIX_B" in methods:

    print("\nFROZEN CLASSIFIER MIX B")

    print(
        json.dumps(
            methods["MIX_B"],
            indent=2
        )
    )


# ==================================================
# Existing Grad-CAM research artifacts.
# ==================================================

previous = {}

for name in [
    "gradcam_v4_v5_improved_v2",
    "gradcam_v4_v5_anatomy_fusion_v1",
    "gradcam_distance_mix_v1"
]:

    path = EXP / "results" / name

    previous[name] = {
        "exists": path.exists(),
        "path": str(path)
    }

print("\nPREVIOUS GRAD-CAM EXPERIMENTS")

for name, info in previous.items():

    print(
        f"{name:<42} "
        f"{'FOUND' if info['exists'] else 'MISSING'}"
    )


# ==================================================
# Save inventory report.
# ==================================================

report = {
    "status": "GRADCAM_MIX_INVENTORY_COMPLETE",
    "classifier_models": len(inventory),
    "frozen_components": component_locks,
    "classifier_inventory_sha256":
        sha256_file(inventory_path),
    "classifier_source_sha256":
        sha256_file(source_path),
    "previous_gradcam_experiments": previous,
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "gpu_available": torch.cuda.is_available(),
    "model_weights_modified": False,
    "new_model_training": False,
    "test_images_used": False
}

(OUT / "inventory_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

