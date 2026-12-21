import ast
import json
import time
import hashlib

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd

import torch

from PIL import Image, ImageOps

from torchvision import transforms

import run_v4_v5_gradcam_layer_selection as old
import run_v4_v5_gradcam_improved as improved
import run_v4_v5_gradcam_anatomy_fusion as af

from classifier_mix_models import ResizeWithPadding

from gradcam_mix_metrics import (
    evaluate_heatmap,
    xywh_to_xyxy,
    boxes_to_mask
)

EXP = Path(__file__).resolve().parent

GRAD = EXP / "results/gradcam_mix_v1"
VAL = GRAD / "validation_final"
ANA = GRAD / "anatomy_integration"

DET_ANA = (
    EXP / "results/detector_mix_v1"
    / "anatomy_integration/inference"
)

OUT = GRAD / "historical_comparison"

OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

SHAPE = (256, 256)
DEVICE = torch.device("cuda:0")

print("=" * 90)
print("HISTORICAL CAM - CONTROLLED COMPARISON")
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
# Frozen dependencies.
# ==================================================

lock_path = VAL / "_FROZEN.json"

lock = read_json(lock_path)
lock_hash = sha256_file(lock_path)

assert lock["status"] == "FROZEN"

for name, dependency in lock["dependencies"].items():

    assert sha256_file(
        Path(dependency["path"])
    ) == dependency["sha256"]

anatomy_report = read_json(
    ANA / "anatomy_preparation_report.json"
)

assert anatomy_report["validation_lock_sha256"] == lock_hash

assert anatomy_report["test_images_used"] is False

historical_hashes = {

    "run_v4_v5_gradcam_layer_selection.py":
        "8ae976c9c2f90791b930b2a66c0534771a5315499899add47e2b1436de4c5253",

    "run_v4_v5_gradcam_improved.py":
        "e85e274f63bdcd891fff11f0a9c131498f1dd2a4f3ac0ddd73584c555febcd38",

    "run_v4_v5_gradcam_anatomy_fusion.py":
        "0462d601ef08ace84b379c3eded03ef2ca11f891054385d6627af3f293b228d9",

    "run_gradcam_distance_mix_v1.py":
        "be5af12e77318b509db04d45cddd77a3e32249bcae790798dede7e7f3b172841"
}

for filename, expected in historical_hashes.items():

    assert sha256_file(
        EXP / filename
    ) == expected, filename

print("Frozen and historical dependencies: PASS")


# ==================================================
# Reuse original distance MIX functions.
# ==================================================

source_path = EXP / "run_gradcam_distance_mix_v1.py"

tree = ast.parse(
    source_path.read_text(encoding="utf-8-sig")
)

required = {

    "normalize",
    "distance_map",
    "make_variants",
    "LAYER_WEIGHTS",
    "DISTANCE_WEIGHTS"
}

nodes = []

for node in tree.body:

    if isinstance(node, ast.FunctionDef):

        if node.name in required:
            nodes.append(node)

    elif isinstance(node, ast.Assign):

        targets = {

            target.id

            for target in node.targets

            if isinstance(target, ast.Name)
        }

        if targets & required:
            nodes.append(node)

namespace = {

    "np": np,
    "cv2": cv2,
    "af": af
}

module = ast.Module(
    body=nodes,
    type_ignores=[]
)

exec(
    compile(module, str(source_path), "exec"),
    namespace
)

assert required <= set(namespace)

make_variants = namespace["make_variants"]

print("Original historical MIX implementation: PASS")


# ==================================================
# Primary validation cohort.
# ==================================================

entry = lock["cohorts"]["MODERN_COMMON"]

manifest = Path(entry["path"])

assert sha256_file(manifest) == entry["sha256"]

valid = pd.read_csv(
    manifest,
    dtype={"sha256": str}
)

valid = valid[valid.label.eq(1)].copy()

assert len(valid) == 46

assert valid.sha256.is_unique

assert torch.cuda.is_available()

print("Validation positives:", len(valid))

print("GPU:", torch.cuda.get_device_name(0))


# ==================================================
# Model identity verification.
# ==================================================

inventory = pd.read_csv(

    EXP / "results/classifier_mix_v1"
    / "inventory/classifier_model_inventory.csv"
)

MODELS = [

    (
        "v4",
        "DenseNet_V3F",
        "V4_DenseNet_F"
    ),

    (
        "v5",
        "DenseNet_V3D",
        "V5_DenseNet_D"
    )
]

for version, historical_name, model_id in MODELS:

    checkpoint = Path(
        old.checkpoint_path(
            version,
            historical_name
        )
    )

    row = inventory[
        inventory.model_id.eq(model_id)
    ]

    assert len(row) == 1

    assert sha256_file(checkpoint) == (
        row.iloc[0].sha256
    )

print("Historical checkpoint identity: PASS")


# ==================================================
# Verified Anatomy MIX E masks.
# ==================================================

def load_anatomy(digest, width, height, size):

    path = (
        DET_ANA / "masks"
        / f"{digest}.npz"
    )

    diag = read_json(

        DET_ANA / "diagnostics"
        / f"{digest}.json"
    )

    assert diag["sha256"] == digest
    assert diag["method"] == "MIX_E"

    assert diag["component_lock_sha256"] == (
        lock["dependencies"]["anatomy"]["sha256"]
    )

    assert sha256_file(path) == (
        diag["mask_file_sha256"]
    )

    with np.load(path, allow_pickle=False) as data:

        mask = data["union_mask"].astype(bool)

    assert mask.shape == (height, width)

    image = Image.fromarray(
        mask.astype(np.uint8) * 255
    )

    padded = ImageOps.pad(

        image,

        (size, size),

        method=Image.Resampling.NEAREST,

        color=0,

        centering=(0.5, 0.5)
    )

    original = image.resize(

        (256, 256),

        resample=Image.Resampling.NEAREST
    )

    return (

        np.asarray(padded) > 0,

        np.asarray(original) > 0
    )


# ==================================================
# Restore historical padded CAM coordinates.
# ==================================================

def restore_original(cam, width, height, size):

    marker = Image.new(
        "L", (width, height), 255
    )

    marker = ImageOps.pad(

        marker,

        (size, size),

        method=Image.Resampling.LANCZOS,

        color=0,

        centering=(0.5, 0.5)
    )

    bounds = marker.getbbox()

    assert bounds is not None

    x1, y1, x2, y2 = bounds

    crop = cam[y1:y2, x1:x2]

    assert crop.size > 0

    result = cv2.resize(

        crop.astype(np.float32),

        (256, 256),

        interpolation=cv2.INTER_LINEAR
    )

    assert np.isfinite(result).all()

    return np.maximum(result, 0)


# ==================================================
# Historical evaluation.
# ==================================================

records = []

checkpoint_records = []

for version, historical_name, model_id in MODELS:

    checkpoint = Path(
        old.checkpoint_path(
            version,
            historical_name
        )
    )

    config = read_json(

        old.config_path(
            version,
            historical_name
        )
    )

    size = int(config["image_size"])

    print("\nMODEL:", model_id)

    print("Historical image size:", size)

    model = old.load_network(
        checkpoint, DEVICE
    )

    model.eval()

    analyzer = improved.CAMMethods(model)

    preprocess = transforms.Compose([

        ResizeWithPadding(size),

        transforms.ToTensor(),

        transforms.Normalize(

            mean=[0.485, 0.456, 0.406],

            std=[0.229, 0.224, 0.225]
        )
    ])

    checkpoint_records.append({

        "model_id": model_id,

        "historical_name": historical_name,

        "image_size": size,

        "checkpoint_sha256":
            sha256_file(checkpoint)
    })

    try:

        for index, row in enumerate(

            valid.itertuples(index=False),

            1
        ):

            path = Path(row.image_path)

            assert sha256_file(path) == row.sha256

            with Image.open(path) as source:

                image = source.convert("RGB")

            width, height = image.size

            assert width == row.width
            assert height == row.height

            boxes_xywh = json.loads(
                row.evaluation_boxes_json
            )

            boxes_xyxy = xywh_to_xyxy(
                boxes_xywh
            )

            bbox_padded = old.bbox_mask(

                image,

                boxes_xywh,

                size
            )

            bbox_original = boxes_to_mask(

                boxes_xyxy,

                SHAPE
            )

            anatomy_padded, anatomy_original = (
                load_anatomy(

                    row.sha256,

                    width,

                    height,

                    size
                )
            )

            tensor = preprocess(image).unsqueeze(
                0
            ).to(DEVICE)

            maps, probability = analyzer.calculate(

                tensor,

                size
            )

            variants = make_variants(

                maps,

                anatomy_padded
            )

            assert len(variants) == 68

            radius = max(

                1,

                round(af.PEAK_RADIUS * size / 320)
            )

            for method, heatmap in variants.items():

                # Original historical metrics.

                historical = old.metrics(

                    heatmap,

                    bbox_padded
                )

                peaks = af.find_peaks(

                    heatmap,

                    count=5,

                    radius=radius
                )

                records.append({

                    "model_id": model_id,

                    "sha256": row.sha256,

                    "source": row.source,

                    "fold": int(row.cam_fold),

                    "patient_group":
                        row.global_patient_group,

                    "evaluation":
                        "LEGACY_PADDED",

                    "method": method,

                    "probability": probability,

                    "top1_hit":
                        af.top_k_hit(
                            peaks, bbox_padded, 1
                        ),

                    "top3_hit":
                        af.top_k_hit(
                            peaks, bbox_padded, 3
                        ),

                    "top5_hit":
                        af.top_k_hit(
                            peaks, bbox_padded, 5
                        ),

                    "energy_inside_gt":
                        historical["energy_inside"],

                    "empty_map":
                        historical["empty_cam"],

                    "pixel_ap": np.nan
                })

                # Same historical algorithm,
                # evaluated with new common metrics.

                restored = restore_original(

                    heatmap,

                    width,

                    height,

                    size
                )

                metrics = evaluate_heatmap(

                    restored,

                    boxes_xyxy,

                    gt_mask=bbox_original,

                    anatomy_mask=anatomy_original
                )

                records.append({

                    "model_id": model_id,

                    "sha256": row.sha256,

                    "source": row.source,

                    "fold": int(row.cam_fold),

                    "patient_group":
                        row.global_patient_group,

                    "evaluation":
                        "LEGACY_CONTROLLED",

                    "method": method,

                    "probability": probability,

                    **metrics
                })

            del tensor, maps, variants

            if index % 10 == 0 or index == len(valid):

                print(

                    f"  {index}/{len(valid)}",

                    flush=True
                )

    finally:

        analyzer.close()

        del analyzer, model

        torch.cuda.empty_cache()


# ==================================================
# Save all results.
# ==================================================

results = pd.DataFrame(records)

assert len(results) == 2 * 46 * 68 * 2

assert not results.duplicated([

    "model_id",

    "sha256",

    "evaluation",

    "method"

]).any()

case_path = OUT / "historical_case_metrics.csv"

results.to_csv(

    case_path,

    index=False,

    encoding="utf-8-sig"
)


def aggregate(frame):

    return frame.groupby([

        "model_id",

        "evaluation",

        "method"

    ]).agg(

        images=("sha256", "size"),

        top1=("top1_hit", "mean"),

        top3=("top3_hit", "mean"),

        top5=("top5_hit", "mean"),

        pixel_ap=("pixel_ap", "mean"),

        energy_inside=("energy_inside_gt", "mean"),

        empty_rate=("empty_map", "mean")

    ).reset_index()


summary = aggregate(results)

assert len(summary) == 272

assert summary.images.eq(46).all()

summary = summary.sort_values(

    ["top1", "top3", "pixel_ap"],

    ascending=False
)

summary.to_csv(

    OUT / "historical_all_rankings.csv",

    index=False,

    encoding="utf-8-sig"
)

cols = [

    "model_id",

    "method",

    "top1",

    "top3",

    "top5",

    "pixel_ap"
]

print("\nBEST LEGACY PADDED")

print(

    summary[
        summary.evaluation.eq("LEGACY_PADDED")
    ][cols].head(10)

    .round(6).to_string(index=False)
)

controlled = summary[

    summary.evaluation.eq("LEGACY_CONTROLLED")
]

print("\nBEST LEGACY CONTROLLED")

print(

    controlled[cols].head(10)

    .round(6).to_string(index=False)
)


# ==================================================
# Previously selected historical recipes.
# No new selection for these specific recipes.
# ==================================================

recipes = {

    "V4_DenseNet_F": [

        "Baseline_Standard",

        "Baseline_Soft_Anatomy",

        "Baseline_Distance_Only",

        "Add_DB3_0.00_Distance_0.50",

        "Multiply_DB3_0.25_Distance_0.50",

        "Add_DB3_0.50_Distance_0.50"
    ],

    "V5_DenseNet_D": [

        "Baseline_Standard",

        "Baseline_Soft_Anatomy",

        "Baseline_Distance_Only",

        "Add_DB3_0.00_Distance_0.50",

        "Multiply_DB3_0.25_Distance_0.50",

        "Add_DB3_0.50_Distance_0.50"
    ]
}

fixed_records = []

for model_id, methods in recipes.items():

    subset = controlled[

        controlled.model_id.eq(model_id)

        & controlled.method.isin(methods)
    ]

    assert len(subset) == len(methods)

    fixed_records.append(subset)

fixed = pd.concat(
    fixed_records,
    ignore_index=True
)

fixed.to_csv(

    OUT / "historical_fixed_recipe_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nHISTORICAL FIXED RECIPES - COMMON METRICS")

print(
    fixed[cols].round(6).to_string(index=False)
)


# ==================================================
# Restricted OOF historical recipe selection.
# ==================================================

controlled_cases = results[

    results.evaluation.eq("LEGACY_CONTROLLED")
]

oof_records = []

selection_records = []

for model_id, frame in controlled_cases.groupby(
    "model_id"
):

    for fold in sorted(frame.fold.unique()):

        train = frame[
            frame.fold.ne(fold)
        ]

        heldout = frame[
            frame.fold.eq(fold)
        ]

        assert not (

            set(train.patient_group)

            & set(heldout.patient_group)
        )

        scores = aggregate(train).sort_values(

            ["top1", "top3", "pixel_ap", "method"],

            ascending=[False, False, False, True]
        )

        chosen = scores.iloc[0].method

        prediction = heldout[

            heldout.method.eq(chosen)
        ]

        assert prediction.sha256.is_unique

        oof_records.append(prediction)

        selection_records.append({

            "model_id": model_id,

            "fold": int(fold),

            "selected_method": chosen
        })

oof = pd.concat(
    oof_records,
    ignore_index=True
)

assert len(oof) == 92

oof.to_csv(

    OUT / "historical_restricted_oof_cases.csv",

    index=False,

    encoding="utf-8-sig"
)

pd.DataFrame(selection_records).to_csv(

    OUT / "historical_restricted_oof_choices.csv",

    index=False,

    encoding="utf-8-sig"
)

oof_summary = oof.groupby("model_id").agg(

    images=("sha256", "size"),

    top1=("top1_hit", "mean"),

    top3=("top3_hit", "mean"),

    top5=("top5_hit", "mean"),

    pixel_ap=("pixel_ap", "mean")

).reset_index()

oof_summary.to_csv(

    OUT / "historical_restricted_oof_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nHISTORICAL RESTRICTED OOF")

print(
    oof_summary.round(6).to_string(index=False)
)


# ==================================================
# New CAM finalist comparison.
# ==================================================

new = pd.read_csv(

    GRAD / "final_ablation"
    / "final_cam_method_summary.csv"
)

new = new[

    new.method.isin([

        "ANATOMY_DISTANCE",

        "CAM_A",

        "CAM_B",

        "CAM_C",

        "CAM_D",

        "CAM_E",

        "CAM_A_RESTRICTED_OOF"
    ])
]

best_legacy = controlled.iloc[0]

comparison = pd.concat([

    pd.DataFrame([{

        "method":
            "LEGACY_CONTROLLED_BEST",

        "top1": best_legacy.top1,

        "top3": best_legacy.top3,

        "top5": best_legacy.top5,

        "pixel_ap": best_legacy.pixel_ap
    }]),

    new[[

        "method",

        "top1",

        "top3",

        "top5",

        "pixel_ap"
    ]]

], ignore_index=True)

comparison.to_csv(

    OUT / "historical_vs_new_comparison.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nHISTORICAL VS NEW CAM METHODS")

print(
    comparison.round(6).to_string(index=False)
)


# ==================================================
# Final report.
# ==================================================

report = {

    "status":
        "GRADCAM_HISTORICAL_CONTROLLED_COMPARISON_COMPLETE",

    "primary_cohort": "MODERN_COMMON",

    "positive_images": 46,

    "historical_models": checkpoint_records,

    "historical_methods_per_model": 68,

    "historical_gpu_inferences": 92,

    "evaluated_metric_records": len(results),

    "historical_algorithm_source_verified": True,

    "original_historical_anatomy_model_used": False,

    "anatomy_component": "MIX_E",

    "original_historical_metrics_preserved": True,

    "common_modern_metrics_evaluated": True,

    "best_legacy_model":
        str(best_legacy.model_id),

    "best_legacy_method":
        str(best_legacy.method),

    "best_legacy_top1":
        float(best_legacy.top1),

    "best_legacy_top3":
        float(best_legacy.top3),

    "best_legacy_top5":
        float(best_legacy.top5),

    "best_legacy_pixel_ap":
        float(best_legacy.pixel_ap),

    "restricted_oof_predictions": len(oof),

    "exact_original_experiment_reproduction": False,

    "independent_evaluation": False,

    "test_images_used": False,

    "model_weights_modified": False,

    "new_gpu_inference": True,

    "gradcam_component_frozen": False,

    "validation_lock_sha256": lock_hash,

    "case_metrics_sha256":
        sha256_file(case_path),

    "runtime_seconds":
        time.perf_counter() - START
}

(OUT / "historical_comparison_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

