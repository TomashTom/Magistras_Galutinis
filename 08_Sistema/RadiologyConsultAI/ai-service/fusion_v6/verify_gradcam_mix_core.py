import gc
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import torch

from PIL import Image

from classifier_mix_models import (

    load_model,

    prepare_model_image
)

from gradcam_mix_core import (

    HeterogeneousCAM,

    CAM_METHODS
)

EXP = Path(__file__).resolve().parent

CLS = EXP / "results/classifier_mix_v1"

GRAD = EXP / "results/gradcam_mix_v1"

VAL = GRAD / "validation_final"

OUT = GRAD / "core_verification"

OUT.mkdir(
    parents=True,
    exist_ok=True
)

print("=" * 90)

print("HETEROGENEOUS GRAD-CAM CORE VERIFICATION")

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


lock = read_json(
    VAL / "_FROZEN.json"
)

assert lock["status"] == "FROZEN"

assert lock["cam_jobs"] == 12417

assert lock["positive_cam_jobs"] == 5039

assert torch.cuda.is_available()

entry = lock["cohorts"][
    "MODERN_COMMON"
]

manifest_path = Path(entry["path"])

assert sha256_file(manifest_path) == (

    entry["sha256"]
)

valid = pd.read_csv(

    manifest_path,

    dtype={"sha256": str}
)

inventory_path = (

    CLS / "inventory/classifier_model_inventory.csv"
)

assert sha256_file(inventory_path) == (

    lock["classifier_inventory_sha256"]
)

inventory = pd.read_csv(inventory_path)

selected_ids = [

    "V5_DenseNet_D",

    "V5_ConvNeXtTiny",

    "V5_EfficientNetV2S",

    "V5_ResNet50",

    "V5_SwinTiny"
]

selected_models = inventory[

    inventory.model_id.isin(
        selected_ids
    )
].copy()

assert len(selected_models) == 5

assert selected_models.architecture.nunique() == 5

selected_cases = []

for source in [

    "BoneFract",

    "MURA",

    "PediaSHF"
]:

    frame = valid[

        valid.source.eq(source)

        & valid.label.eq(1)

    ].sort_values("sha256")

    assert len(frame)

    selected_cases.append(
        frame.head(1)
    )

selected_cases = pd.concat(

    selected_cases,

    ignore_index=True
)

assert len(selected_cases) == 3

records = []

layer_records = []

prediction_records = []


# ==================================================
# Inspect classifier config to obtain input size.
# ==================================================

def find_image_size(config):

    keys = [

        "image_size",

        "img_size",

        "imgsz",

        "input_size",

        "IMG_SIZE",

        "IMAGE_SIZE"
    ]

    for key in keys:

        if key in config:

            value = config[key]

            if isinstance(value, (int, float)):

                if int(value) in {
                    224, 256, 320, 384, 448, 512
                }:

                    return int(value)

            if isinstance(value, (list, tuple)):

                if len(value) == 2 and value[0] == value[1]:

                    return int(value[0])

    for value in config.values():

        if isinstance(value, dict):

            found = find_image_size(value)

            if found is not None:

                return found

    return None


def resolve_path(value):

    path = Path(value)

    if path.is_absolute():

        return path

    for root in [EXP, EXP.parent]:

        candidate = root / path

        if candidate.is_file():

            return candidate

    raise FileNotFoundError(path)


print("\nVALID CASES")

print(

    selected_cases[[

        "source",

        "label",

        "width",

        "height"

    ]].to_string(index=False)
)


# ==================================================
# Model-wise verification.
# ==================================================

for row in selected_models.itertuples(
    index=False
):

    cfg_path = resolve_path(
        row.config_path
    )

    cfg = read_json(cfg_path)

    size = find_image_size(cfg)

    assert size is not None, (

        row.model_id,

        cfg_path,

        "Unable to resolve model input size"
    )

    weights = resolve_path(
        row.weights
    )

    assert sha256_file(weights) == row.sha256

    gc.collect()

    torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats()

    model, state_hash = load_model(

        row.architecture,

        weights,

        device="cuda:0",

        state_dict_key=row.state_dict_key,

        expected_sha256=row.sha256
    )

    cam = HeterogeneousCAM(

        model=model,

        architecture=row.architecture,

        model_id=row.model_id,

        image_size=size
    )

    print("\n" + "=" * 70)

    print(
        row.model_id,
        "| input size:", size
    )

    print("=" * 70)

    try:

        for case in selected_cases.itertuples(
            index=False
        ):

            path = Path(case.image_path)

            assert sha256_file(path) == case.sha256

            with Image.open(path) as im:

                assert im.getexif().get(274, 1) == 1

                image = im.convert("RGB")

            assert image.size == (

                case.width,

                case.height
            )

            # Ordinary classifier inference.
            tensor = prepare_model_image(

                image,

                row.model_id,

                size
            ).unsqueeze(0).cuda()

            with torch.no_grad():

                baseline = float(

                    torch.sigmoid(

                        model(tensor)
                    ).reshape(-1)[0].cpu()
                )

            del tensor

            # CAM-enabled inference.
            result = cam.predict(

                image,

                output_size=(256, 256)
            )

            assert len(result["maps"]) == 15

            assert len(result["layer_info"]) == 3

            difference = abs(

                result["probability"]

                - baseline
            )

            prediction_records.append({

                "model_id": row.model_id,

                "sha256": case.sha256,

                "reference_probability":
                    baseline,

                "cam_probability":
                    result["probability"],

                "probability_difference":
                    difference,

                "gradient_ms":
                    result["gradient_ms"],

                "map_ms":
                    result["map_ms"],

                "total_ms":
                    result["total_ms"],

                "passed":
                    difference <= 1e-5
            })

            for layer, info in (

                result["layer_info"].items()
            ):

                layer_records.append({

                    "model_id": row.model_id,

                    "sha256": case.sha256,

                    "layer": layer,

                    "path": info["path"],

                    "shape": str(
                        info["shape_nchw"]
                    ),

                    "gradient_abs_mean":

                        info["gradient_abs_mean"],

                    "gradient_abs_max":

                        info["gradient_abs_max"]
                })

            for name, heatmap in (

                result["maps"].items()
            ):

                assert heatmap.shape == (
                    256, 256
                )

                assert np.isfinite(
                    heatmap
                ).all()

                assert heatmap.min() >= 0.0

                assert heatmap.max() <= 1.000001

                layer, method = name.split("__")

                records.append({

                    "model_id": row.model_id,

                    "architecture": row.architecture,

                    "sha256": case.sha256,

                    "source": case.source,

                    "layer": layer,

                    "method": method,

                    "minimum":
                        float(heatmap.min()),

                    "maximum":
                        float(heatmap.max()),

                    "mean":
                        float(heatmap.mean()),

                    "empty_map":
                        bool(heatmap.max() <= 1e-8),

                    "passed": True
                })

            print(

                f"{case.source:<10}"

                f" | maps=15"

                f" | p={result['probability']:.6f}"

                f" | delta={difference:.3e}"

                f" | CAM={result['total_ms']:.2f} ms"
            )

        print(

            "Peak allocated VRAM (MiB):",

            round(

                torch.cuda.max_memory_allocated()

                / 1024**2,

                2
            )
        )

    finally:

        cam.close()

        del cam, model

        gc.collect()

        torch.cuda.empty_cache()


# ==================================================
# Results.
# ==================================================

maps = pd.DataFrame(records)

layers = pd.DataFrame(layer_records)

predictions = pd.DataFrame(
    prediction_records
)

assert len(maps) == 225

assert len(layers) == 45

assert len(predictions) == 15

maps.to_csv(

    OUT / "cam_map_checks.csv",

    index=False,

    encoding="utf-8-sig"
)

layers.to_csv(

    OUT / "layer_checks.csv",

    index=False,

    encoding="utf-8-sig"
)

predictions.to_csv(

    OUT / "classifier_probability_checks.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nLAYER SHAPES")

print(

    layers[[
        "model_id",
        "layer",
        "path",
        "shape"
    ]].drop_duplicates().to_string(index=False)
)

print("\nCAM METHOD VERIFICATION")

print(

    maps.groupby(
        ["architecture", "method"]
    ).agg(

        maps=("passed", "size"),

        passed=("passed", "sum"),

        empty=("empty_map", "sum")

    ).reset_index().to_string(index=False)
)

print("\nCLASSIFIER PROBABILITY REPRODUCTION")

print(

    predictions.groupby("model_id").agg(

        checks=("passed", "size"),

        passed=("passed", "sum"),

        max_difference=(
            "probability_difference", "max"
        ),

        mean_cam_ms=(
            "total_ms", "mean"
        )

    ).reset_index().to_string(index=False)
)

passed = bool(

    maps.passed.all()

    and predictions.passed.all()
)

report = {

    "status":

        "GRADCAM_CORE_VERIFIED"

        if passed

        else "GRADCAM_CORE_REQUIRES_REVIEW",

    "architectures": 5,

    "models": 5,

    "images": 3,

    "model_image_checks": len(predictions),

    "probability_checks_passed":

        int(predictions.passed.sum()),

    "layer_checks": len(layers),

    "cam_maps": len(maps),

    "cam_map_checks_passed":

        int(maps.passed.sum()),

    "empty_maps":

        int(maps.empty_map.sum()),

    "maximum_probability_difference":

        float(
            predictions.probability_difference.max()
        ),

    "core_sha256":

        sha256_file(EXP / "gradcam_mix_core.py"),

    "validation_lock_sha256":

        sha256_file(VAL / "_FROZEN.json"),

    "new_model_training": False,

    "model_weights_modified": False,

    "test_images_used": False,

    "gradcam_component_frozen": False
}

(OUT / "core_verification_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

assert passed, "CAM core verification failed."

print("\nRESULTS:", OUT)

