import json
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.ndimage import gaussian_filter

from gradcam_mix_metrics import (
    evaluate_heatmap,
    xywh_to_xyxy,
    boxes_to_mask
)

EXP = Path(__file__).resolve().parent
GRAD = EXP / "results/gradcam_mix_v1"
VAL = GRAD / "validation_final"

ANA = (
    EXP / "results/detector_mix_v1"
    / "anatomy_integration/inference"
)

HET = GRAD / "heterogeneous_analysis"

OUT = GRAD / "anatomy_integration"
CACHE = OUT / "anatomy_features"

OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

SHAPE = (256, 256)
EPS = 1e-12

print("=" * 90)
print("GRAD-CAM MIX - ANATOMY INTEGRATION PREPARATION")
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


def normalize(array):

    array = np.maximum(
        np.asarray(array, dtype=np.float32), 0
    )

    lo = float(array.min())
    hi = float(array.max())

    if hi - lo <= EPS:
        return np.zeros_like(array)

    return (array - lo) / (hi - lo)


def resize_mask(mask):

    image = Image.fromarray(
        mask.astype(np.uint8) * 255
    )

    image = image.resize(
        (SHAPE[1], SHAPE[0]),
        resample=Image.Resampling.NEAREST
    )

    return np.asarray(image) > 0


# ==================================================
# Verify frozen dependencies.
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

anatomy_lock_hash = (
    lock["dependencies"]["anatomy"]["sha256"]
)

heterogeneous = read_json(
    HET / "weighted_consensus"
    / "heterogeneous_mix_analysis_report.json"
)

pool_report = read_json(
    HET / "classifier_b_candidate_pool"
    / "classifier_b_candidate_pool_report.json"
)

assert heterogeneous["status"] == (
    "GRADCAM_HETEROGENEOUS_MIX_ANALYSIS_COMPLETE"
)

assert pool_report["status"] == (
    "GRADCAM_CLASSIFIER_B_AND_CANDIDATE_POOL_COMPLETE"
)

for report in [heterogeneous, pool_report]:

    assert report["validation_lock_sha256"] == lock_hash
    assert report["test_images_used"] is False


# ==================================================
# Frozen primary cohort.
# ==================================================

entry = lock["cohorts"]["MODERN_COMMON"]

manifest = Path(entry["path"])

assert sha256_file(manifest) == entry["sha256"]

valid = pd.read_csv(
    manifest,
    dtype={"sha256": str}
)

assert len(valid) == 154
assert valid.sha256.is_unique
assert valid.label.eq(1).sum() == 46
assert valid.label.eq(0).sum() == 108

print("Primary validation: PASS")


# ==================================================
# Prepare anatomy features.
# ==================================================

records = []
baseline_records = []

for row in valid.itertuples(index=False):

    digest = row.sha256

    source_path = ANA / "masks" / f"{digest}.npz"

    diag_path = (
        ANA / "diagnostics" / f"{digest}.json"
    )

    diag = read_json(diag_path)

    assert diag["sha256"] == digest
    assert diag["method"] == "MIX_E"

    assert diag["component_lock_sha256"] == (
        anatomy_lock_hash
    )

    assert diag["coordinate_frame"] == (
        "RAW_IMAGE_PIXELS"
    )

    assert sha256_file(source_path) == (
        diag["mask_file_sha256"]
    )

    with np.load(
        source_path,
        allow_pickle=False
    ) as data:

        original_union = data["union_mask"].astype(bool)

        original_zones = data["masks"].astype(bool)

    assert original_union.shape == (
        row.height, row.width
    )

    assert original_zones.shape == (
        3, row.height, row.width
    )

    assert np.array_equal(
        original_zones.any(axis=0),
        original_union
    )

    union = resize_mask(original_union)

    zones = np.stack([
        resize_mask(mask)
        for mask in original_zones
    ])

    assert np.array_equal(
        zones.any(axis=0),
        union
    )

    available = bool(union.any())

    # Scale distances to the original image geometry,
    # expressed as a fraction of its diagonal.

    diagonal = np.hypot(
        row.width, row.height
    )

    sampling = (

        row.height / SHAPE[0] / diagonal,

        row.width / SHAPE[1] / diagonal
    )

    if available:

        # Padding ensures a defined boundary even if
        # the anatomy touches an image edge.

        padded = np.pad(
            union,
            1,
            constant_values=False
        )

        distance_inside = distance_transform_edt(
            padded,
            sampling=sampling
        )[1:-1, 1:-1]

        distance_outside = distance_transform_edt(
            ~union,
            sampling=sampling
        )

        inside_normalized = normalize(
            distance_inside
        )

        soft_anatomy = gaussian_filter(
            union.astype(np.float32),
            sigma=3.0
        )

        zone_distance = []

        for zone in zones:

            if zone.any():

                padded_zone = np.pad(
                    zone,
                    1,
                    constant_values=False
                )

                distance = distance_transform_edt(
                    padded_zone,
                    sampling=sampling
                )[1:-1, 1:-1]

                zone_distance.append(
                    normalize(distance)
                )

            else:

                zone_distance.append(
                    np.zeros(SHAPE, dtype=np.float32)
                )

        zone_distance = np.stack(zone_distance)

    else:

        distance_inside = np.zeros(SHAPE)
        distance_outside = np.zeros(SHAPE)

        inside_normalized = np.zeros(SHAPE)
        soft_anatomy = np.zeros(SHAPE)

        zone_distance = np.zeros(
            (3, *SHAPE),
            dtype=np.float32
        )

    features = {

        "union_mask": union,

        "zone_masks": zones,

        "distance_inside":
            distance_inside.astype(np.float32),

        "distance_outside":
            distance_outside.astype(np.float32),

        "distance_inside_normalized":
            inside_normalized.astype(np.float32),

        "soft_anatomy":
            soft_anatomy.astype(np.float32),

        "zone_distance_normalized":
            zone_distance.astype(np.float32)
    }

    assert all(
        np.isfinite(array).all()
        for array in features.values()
    )

    cache_path = CACHE / f"{digest}.npz"

    with cache_path.open("wb") as file:

        np.savez_compressed(
            file,
            **features
        )

    record = {

        "sha256": digest,

        "label": int(row.label),

        "source": row.source,

        "fold": int(row.cam_fold),

        "patient_group":
            row.global_patient_group,

        "width": row.width,

        "height": row.height,

        "anatomy_available": available,

        "union_area_fraction":
            float(union.mean()),

        "zones_present":
            int(zones.reshape(3, -1).any(axis=1).sum()),

        "source_mask_sha256":
            sha256_file(source_path),

        "feature_file_sha256":
            sha256_file(cache_path)
    }

    if int(row.label) == 1:

        boxes = xywh_to_xyxy(
            json.loads(row.evaluation_boxes_json)
        )

        assert len(boxes) > 0

        gt_mask = boxes_to_mask(
            boxes, SHAPE
        )

        gt_area = int(gt_mask.sum())

        assert gt_area > 0

        overlap = gt_mask & union

        coverage = float(
            overlap.sum() / gt_area
        )

        record["gt_anatomy_coverage"] = coverage

        record["gt_any_anatomy_overlap"] = bool(
            overlap.any()
        )

        baselines = {

            "UNIFORM_BASELINE":
                np.ones(SHAPE, dtype=np.float32),

            "ANATOMY_BINARY":
                union.astype(np.float32),

            "ANATOMY_SOFT":
                soft_anatomy,

            "ANATOMY_DISTANCE_INSIDE":
                inside_normalized,

            "ANATOMY_ZONE_DISTANCE_MAX":
                zone_distance.max(axis=0)
        }

        for sigma in [0.01, 0.025, 0.05]:

            if available:

                outside = np.exp(
                    -distance_outside / sigma
                )

            else:

                outside = np.zeros(SHAPE)

            baselines[
                f"ANATOMY_OUTSIDE_DECAY_{sigma:.3f}"
            ] = outside

        for method, heatmap in baselines.items():

            metrics = evaluate_heatmap(
                heatmap,
                boxes,
                anatomy_mask=union,
                gt_mask=gt_mask
            )

            baseline_records.append({

                "sha256": digest,

                "source": row.source,

                "fold": int(row.cam_fold),

                "patient_group":
                    row.global_patient_group,

                "method": method,

                **metrics
            })

    records.append(record)


# ==================================================
# Save feature metadata.
# ==================================================

audit = pd.DataFrame(records)

assert len(audit) == 154

audit_path = OUT / "anatomy_feature_manifest.csv"

audit.to_csv(
    audit_path,
    index=False,
    encoding="utf-8-sig"
)

positive = audit[audit.label.eq(1)].copy()

assert len(positive) == 46

print("\nANATOMY COVERAGE")

print(

    audit.groupby("label").agg(

        images=("sha256", "size"),

        anatomy_available=(
            "anatomy_available", "sum"
        ),

        mean_anatomy_area=(
            "union_area_fraction", "mean"
        )

    ).round(6).to_string()
)

print("\nFRACTURE BBOX COVERAGE")

print(

    positive.groupby("source").agg(

        images=("sha256", "size"),

        anatomy_available=(
            "anatomy_available", "sum"
        ),

        gt_overlap=(
            "gt_any_anatomy_overlap", "sum"
        ),

        mean_gt_coverage=(
            "gt_anatomy_coverage", "mean"
        ),

        minimum_gt_coverage=(
            "gt_anatomy_coverage", "min"
        )

    ).round(6).to_string()
)

low_coverage = positive[
    positive.gt_anatomy_coverage.lt(0.25)
].sort_values("gt_anatomy_coverage")

low_coverage.to_csv(

    OUT / "low_gt_anatomy_coverage_cases.csv",

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# Anatomy-only baseline evaluation.
# ==================================================

baseline = pd.DataFrame(baseline_records)

assert len(baseline) == 46 * 8

baseline_path = OUT / "anatomy_only_case_metrics.csv"

baseline.to_csv(
    baseline_path,
    index=False,
    encoding="utf-8-sig"
)

summary = baseline.groupby("method").agg(

    images=("sha256", "size"),

    top1=("top1_hit", "mean"),

    top3=("top3_hit", "mean"),

    top5=("top5_hit", "mean"),

    pixel_ap=("pixel_ap", "mean"),

    energy_inside=("energy_inside_gt", "mean"),

    empty_rate=("empty_map", "mean")

).reset_index().sort_values(

    ["top1", "top3", "pixel_ap"],

    ascending=False
)

summary.to_csv(

    OUT / "anatomy_only_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nANATOMY-ONLY CONTROL RESULTS")

print(summary.round(6).to_string(index=False))


# ==================================================
# Final summary.
# ==================================================

best = summary.iloc[0]

report = {

    "status": "GRADCAM_ANATOMY_FEATURES_PREPARED",

    "primary_cohort": "MODERN_COMMON",

    "images": len(audit),

    "positive_images": len(positive),

    "negative_images": int(audit.label.eq(0).sum()),

    "anatomy_available":
        int(audit.anatomy_available.sum()),

    "positive_anatomy_available":
        int(positive.anatomy_available.sum()),

    "positive_gt_anatomy_overlap":
        int(positive.gt_any_anatomy_overlap.sum()),

    "mean_gt_anatomy_coverage":
        float(positive.gt_anatomy_coverage.mean()),

    "zero_gt_anatomy_coverage":
        int(positive.gt_anatomy_coverage.eq(0).sum()),

    "low_gt_anatomy_coverage_below_025":
        len(low_coverage),

    "anatomy_only_configurations":
        len(summary),

    "anatomy_only_best_method":
        str(best.method),

    "anatomy_only_best_top1":
        float(best.top1),

    "anatomy_only_best_top3":
        float(best.top3),

    "anatomy_only_best_top5":
        float(best.top5),

    "anatomy_only_best_pixel_ap":
        float(best.pixel_ap),

    "distance_coordinate_system":
        "ORIGINAL_IMAGE_DIAGONAL_NORMALIZED",

    "cam_resolution": list(SHAPE),

    "feature_files": len(audit),

    "anatomy_model_weights_modified": False,

    "new_gpu_inference": False,

    "test_images_used": False,

    "gradcam_component_frozen": False,

    "anatomy_lock_sha256":
        anatomy_lock_hash,

    "validation_lock_sha256":
        lock_hash,

    "feature_manifest_sha256":
        sha256_file(audit_path),

    "baseline_case_metrics_sha256":
        sha256_file(baseline_path)
}

(OUT / "anatomy_preparation_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

