import json
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image

from gradcam_mix_core import (
    preprocessing_geometry,
    restore_original_coordinates
)

from classifier_mix_models import (
    prepare_model_image
)

EXP = Path(__file__).resolve().parent

OUT = (
    EXP / "results/gradcam_mix_v1"
    / "geometry_verification"
)

OUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("GRAD-CAM GEOMETRY VERIFICATION")
print("=" * 90)


def sha256_file(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


dimensions = [
    (512, 512),
    (512, 420),
    (1252, 748),
    (748, 1252),
    (701, 503),
    (503, 701),
    (1920, 1080),
    (1080, 1920)
]

model_cases = [
    ("V5_DenseNet_D", 320),
    ("V5_DenseNet_B", 384),
    ("IND_DenseNet_V2A", 320),
    ("IND_DenseNet_V2B", 320)
]

points = [
    (0.15, 0.15),
    (0.85, 0.15),
    (0.50, 0.50),
    (0.15, 0.85),
    (0.85, 0.85)
]

records = []
preprocessing_records = []


# ==================================================
# Verify real preprocessing content boundaries.
# ==================================================

for width, height in dimensions:

    image = Image.new(
        "RGB",
        (width, height),
        color=(255, 255, 255)
    )

    for model_id, size in model_cases:

        geometry = preprocessing_geometry(
            image,
            model_id,
            size
        )

        tensor = prepare_model_image(
            image,
            model_id,
            size
        )

        assert tuple(tensor.shape) == (
            3, size, size
        )

        # Reverse ImageNet normalization.
        array = tensor.detach().cpu().numpy()

        mean = np.array(
            [0.485, 0.456, 0.406]
        )[:, None, None]

        std = np.array(
            [0.229, 0.224, 0.225]
        )[:, None, None]

        restored = array * std + mean

        mask = restored.mean(axis=0) > 0.5

        yy, xx = np.where(mask)

        assert len(xx) > 0

        actual = np.array([
            xx.min(),
            yy.min(),
            xx.max() + 1,
            yy.max() + 1
        ])

        expected = np.array([

            geometry["left"],

            geometry["top"],

            geometry["left"]
            + geometry["content_width"],

            geometry["top"]
            + geometry["content_height"]
        ])

        error = int(
            np.abs(actual - expected).max()
        )

        preprocessing_records.append({

            "model_id": model_id,
            "width": width,
            "height": height,
            "input_size": size,
            "geometry_mode": geometry["mode"],

            "boundary_error_pixels": error,

            "passed": error == 0
        })


# ==================================================
# Verify inverse coordinate transformation.
# ==================================================

for width, height in dimensions:

    image = Image.new(
        "RGB",
        (width, height)
    )

    for model_id, size in model_cases:

        geometry = preprocessing_geometry(
            image,
            model_id,
            size
        )

        yy, xx = np.mgrid[
            0:size,
            0:size
        ]

        for nx, ny in points:

            cx = (

                geometry["left"]

                + nx * geometry["content_width"]

                - 0.5
            )

            cy = (

                geometry["top"]

                + ny * geometry["content_height"]

                - 0.5
            )

            sigma = 3.0

            canvas = np.exp(

                -((xx - cx)**2 + (yy - cy)**2)

                / (2 * sigma**2)

            ).astype(np.float32)

            for resolution in [256, 512]:

                restored = restore_original_coordinates(

                    canvas,

                    geometry,

                    output_size=(
                        resolution,
                        resolution
                    )
                )

                py, px = np.unravel_index(

                    np.argmax(restored),

                    restored.shape
                )

                observed_x = (
                    px + 0.5
                ) / resolution

                observed_y = (
                    py + 0.5
                ) / resolution

                error = float(

                    np.hypot(
                        observed_x - nx,
                        observed_y - ny
                    )
                )

                records.append({

                    "model_id": model_id,

                    "width": width,

                    "height": height,

                    "input_size": size,

                    "geometry_mode":
                        geometry["mode"],

                    "output_resolution":
                        resolution,

                    "expected_x": nx,

                    "expected_y": ny,

                    "actual_x": observed_x,

                    "actual_y": observed_y,

                    "normalized_error": error,

                    "passed": error <= 0.01
                })


# ==================================================
# Results.
# ==================================================

results = pd.DataFrame(records)

preprocessing = pd.DataFrame(
    preprocessing_records
)

assert len(results) == 320

assert len(preprocessing) == 32

results.to_csv(

    OUT / "geometry_checks.csv",

    index=False,

    encoding="utf-8-sig"
)

preprocessing.to_csv(

    OUT / "preprocessing_geometry_checks.csv",

    index=False,

    encoding="utf-8-sig"
)

summary = results.groupby([

    "geometry_mode",

    "output_resolution"

]).agg(

    checks=("passed", "size"),

    passed=("passed", "sum"),

    mean_error=("normalized_error", "mean"),

    max_error=("normalized_error", "max")

).reset_index()

print("\nPREPROCESSING GEOMETRY SUMMARY")

print(

    preprocessing.groupby("geometry_mode").agg(

        checks=("passed", "size"),

        passed=("passed", "sum"),

        max_boundary_error_pixels=(
            "boundary_error_pixels", "max"
        )

    ).to_string()
)

print("\nGEOMETRY SUMMARY")

print(
    summary.round(8).to_string(index=False)
)

passed = bool(

    results.passed.all()

    and preprocessing.passed.all()
)

report = {

    "status":

        "GRADCAM_GEOMETRY_VERIFIED"

        if passed

        else "GRADCAM_GEOMETRY_REQUIRES_REVIEW",

    "synthetic_coordinate_checks":
        len(results),

    "coordinate_checks_passed":
        int(results.passed.sum()),

    "real_preprocessing_function_checks":
        len(preprocessing),

    "preprocessing_checks_passed":
        int(preprocessing.passed.sum()),

    "maximum_boundary_error_pixels":

        int(
            preprocessing.boundary_error_pixels.max()
        ),

    "maximum_normalized_error":

        float(
            results.normalized_error.max()
        ),

    "mean_normalized_error":

        float(
            results.normalized_error.mean()
        ),

    "synthetic_error_tolerance": 0.01,

    "core_sha256":

        sha256_file(
            EXP / "gradcam_mix_core.py"
        ),

    "classifier_preprocessing_sha256":

        sha256_file(
            EXP / "classifier_mix_models.py"
        ),

    "synthetic_images_only": True,

    "test_images_used": False,

    "core_modified": False
}

(OUT / "geometry_verification_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

assert passed, "Geometry verification requires review."

