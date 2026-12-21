import json
import hashlib

from pathlib import Path

import numpy as np

from gradcam_mix_metrics import (

    boxes_to_mask,

    coordinate_grid,

    evaluate_heatmap,

    xywh_to_xyxy
)

EXP = Path(__file__).resolve().parent

OUT = (
    EXP / "results/gradcam_mix_v1"
    / "metrics_verification"
)

OUT.mkdir(parents=True, exist_ok=True)

shape = (256, 256)

xx, yy = coordinate_grid(shape)

boxes = np.array([

    [0.40, 0.40, 0.60, 0.60]
])

mask = boxes_to_mask(
    boxes,
    shape
)


def gaussian(x, y, sigma=0.025):

    return np.exp(

        -((xx-x)**2 + (yy-y)**2)

        / (2*sigma**2)
    )


cases = {

    "CORRECT_PEAK":

        gaussian(0.50, 0.50),

    "INCORRECT_PEAK":

        gaussian(0.10, 0.10),

    "SECOND_PEAK_CORRECT":

        gaussian(0.10, 0.10)

        + 0.8 * gaussian(0.50, 0.50),

    "EMPTY_MAP":

        np.zeros(shape),

    "PERFECT_GT_MASK":

        mask.astype(float),

    "UNIFORM_MAP":

        np.ones(shape)
}

results = {}

for name, cam in cases.items():

    results[name] = evaluate_heatmap(

        cam,

        boxes,

        anatomy_mask=mask
    )

    print(

        f"{name:<25}"

        f" | Top1={results[name]['top1_hit']}"

        f" | Top3={results[name]['top3_hit']}"

        f" | Energy={results[name]['energy_inside_gt']:.6f}"

        f" | AP={results[name]['pixel_ap']:.6f}"
    )

assert results["CORRECT_PEAK"]["top1_hit"] == 1

assert results["CORRECT_PEAK"]["distance_to_gt"] == 0

assert results["INCORRECT_PEAK"]["top1_hit"] == 0

assert results["INCORRECT_PEAK"]["distance_to_gt"] > 0

assert results["SECOND_PEAK_CORRECT"]["top1_hit"] == 0

assert results["SECOND_PEAK_CORRECT"]["top3_hit"] == 1

assert results["EMPTY_MAP"]["empty_map"]

assert results["EMPTY_MAP"]["top5_hit"] == 0

assert results["PERFECT_GT_MASK"]["pixel_ap"] == 1

assert results["PERFECT_GT_MASK"]["energy_inside_gt"] == 1

assert np.isclose(

    results["UNIFORM_MAP"]["energy_enrichment"],

    1.0
)

assert np.isclose(

    results["UNIFORM_MAP"]["pixel_ap"],

    mask.mean()
)

converted = xywh_to_xyxy([

    [0.5, 0.5, 0.2, 0.2]
])

assert np.allclose(converted, boxes)

report = {

    "status": "GRADCAM_METRICS_VERIFIED",

    "synthetic_cases": len(cases),

    "all_assertions_passed": True,

    "heatmap_resolution": [256, 256],

    "peak_minimum_distance": 0.05,

    "empty_map_policy": "POINTING_MISS_AND_ZERO_ENERGY",

    "pixel_ap_annotation": "BBOX_RASTERIZED_MASK",

    "metrics_sha256": hashlib.sha256(

        (EXP / "gradcam_mix_metrics.py").read_bytes()

    ).hexdigest(),

    "test_images_used": False
}

(OUT / "metrics_verification_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

