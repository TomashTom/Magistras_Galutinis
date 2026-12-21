import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.ndimage import distance_transform_edt
from PIL import Image

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"

OUT = FUSION / "zone_features"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

ZONES = ["Distal", "Proximal", "Shaft"]

CAM_METHODS = [
    "CAM_A", "CAM_B", "CAM_C",
    "CAM_D", "CAM_E", "CAM_F", "CAM_G"
]

MAP_METHODS = [
    "CAM_A", "CAM_B", "CAM_C",
    "CAM_E", "CAM_F", "CAM_G"
]

print("=" * 90)
print("FUSION V6 - ANATOMICAL ZONE FEATURE REGISTRY")
print("=" * 90)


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
    return {
        "path": str(Path(path).resolve()),
        "sha256": sha256_file(path)
    }


def verify(item):
    path = Path(item["path"])
    assert sha256_file(path) == item["sha256"], path
    return path


def load_csv(item):
    return pd.read_csv(
        verify(item),
        dtype={"sha256": str}
    )


# ==================================================
# Verify research dependencies.
# ==================================================

prep_path = (
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

image_path = (
    FUSION / "image_features"
    / "image_features_report.json"
)

manual_path = (
    FUSION / "manual_zone_annotations"
    / "manual_zone_annotation_report.json"
)

prep = read_json(prep_path)
image_report = read_json(image_path)
manual = read_json(manual_path)

assert prep["status"] == (
    "FUSION_V6_VALIDATION_PREPARED"
)

assert image_report["status"] == (
    "FUSION_V6_IMAGE_FEATURES_COMPLETE"
)

assert manual["status"] == (
    "MANUAL_ANNOTATION_COMPLETE"
)

assert manual["completed_tasks"] == 49
assert manual["test_images_used"] is False
assert prep["test_images_used"] is False
assert image_report["test_images_used"] is False

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")

print("Research integrity: PASS")


# ==================================================
# Load validated inputs.
# ==================================================

valid = load_csv(prep["validation_manifest"])

localization = load_csv(
    image_report["baseline_localization"]
)

annotations = load_csv(
    manual["annotation_file"]
)

tasks = load_csv(
    manual["task_registry"]
)

assert len(valid) == 154
assert len(localization) == 154

assert len(annotations) == 49
assert len(tasks) == 49

assert annotations.task_id.is_unique
assert tasks.task_id.is_unique

assert set(annotations.task_id) == set(tasks.task_id)

assert annotations.manual_zone.isin(ZONES).all()

assert annotations.sha256.nunique() == 46

positive = valid[
    valid.label.eq(1)
].copy()

assert len(positive) == 46

assert set(annotations.sha256) == set(positive.sha256)

assert annotations.groupby(
    "sha256"
).manual_zone.nunique().eq(1).all()

task_lookup = tasks.set_index("task_id")

for column in [
    "x1", "y1", "x2", "y2"
]:

    assert np.allclose(

        annotations[column].to_numpy(),

        task_lookup.loc[
            annotations.task_id, column
        ].to_numpy()
    )

assert annotations.sha256.tolist() == (
    task_lookup.loc[
        annotations.task_id, "sha256"
    ].tolist()
)

image_zones = annotations.groupby(
    "sha256"
).manual_zone.first()

print("Manual annotation integrity: PASS")
print("Annotated images:", len(image_zones))
print("Annotated fracture boxes:", len(annotations))

loc_lookup = localization.set_index("sha256")


# ==================================================
# Coordinate and mask helpers.
# ==================================================

def pixel_box(box, width, height):

    x1, y1, x2, y2 = map(float, box)

    assert np.isfinite(box).all()

    assert 0 <= x1 < x2 <= 1
    assert 0 <= y1 < y2 <= 1

    left = max(
        0, min(width-1, int(np.floor(x1*width)))
    )

    top = max(
        0, min(height-1, int(np.floor(y1*height)))
    )

    right = max(
        left+1, min(width, int(np.ceil(x2*width)))
    )

    bottom = max(
        top+1, min(height, int(np.ceil(y2*height)))
    )

    return left, top, right, bottom


def pixel_point(x, y, width, height):

    px = int(np.clip(
        np.floor(x*width), 0, width-1
    ))

    py = int(np.clip(
        np.floor(y*height), 0, height-1
    ))

    return px, py


def resize_mask(mask, width, height):

    return np.asarray(

        Image.fromarray(
            mask.astype(np.uint8)*255
        ).resize(

            (width, height),

            resample=Image.Resampling.NEAREST
        )

    ) > 0


# ==================================================
# Load and verify anatomy and CAM artifacts.
# ==================================================

def load_artifacts(image):

    anatomy_path = Path(image.anatomy_mask_path)
    diagnostics_path = Path(
        image.anatomy_diagnostics_path
    )

    heatmap_path = Path(image.heatmap_path)
    points_path = Path(image.points_path)

    for path, digest in [

        (anatomy_path, image.anatomy_mask_sha256),

        (
            diagnostics_path,
            image.anatomy_diagnostics_sha256
        ),

        (heatmap_path, image.heatmap_sha256),

        (points_path, image.points_sha256)
    ]:

        assert sha256_file(path) == digest, path

    diagnostics = read_json(diagnostics_path)

    order = [
        str(x).lower()
        for x in diagnostics["zone_order"]
    ]

    assert order == [
        x.lower() for x in ZONES
    ], order

    with np.load(
        anatomy_path,
        allow_pickle=False
    ) as archive:

        masks = archive["masks"].astype(bool)

    height = int(image.height)
    width = int(image.width)

    assert masks.shape == (
        3, height, width
    ), masks.shape

    distances = []

    for mask in masks:

        if mask.any():

            distance = distance_transform_edt(
                ~mask
            )

            distance = distance / np.hypot(
                width, height
            )

        else:

            distance = np.ones(
                (height, width),
                dtype=np.float32
            )

        distances.append(distance)

    maps = {}

    with np.load(
        heatmap_path,
        allow_pickle=False
    ) as archive:

        for method in MAP_METHODS:

            assert method in archive.files

            heatmap = archive[method].astype(
                np.float64
            )

            assert heatmap.ndim == 2

            assert np.isfinite(heatmap).all()

            maps[method] = np.maximum(
                heatmap, 0
            )

    point_data = read_json(points_path)

    assert point_data["sha256"] == image.sha256

    assert point_data["coordinate_frame"] == (
        "ORIGINAL_IMAGE_NORMALIZED"
    )

    points = {}

    for method in CAM_METHODS:

        points[method] = point_data[
            "methods"
        ][method]["points"]

    return masks, distances, maps, points


# ==================================================
# Detector BBox and anatomical masks.
# ==================================================

def geometry_features(box, masks, distances):

    _, height, width = masks.shape

    result = {}

    if box is None:

        for zone in ZONES:

            prefix = zone.lower()

            result.update({

                prefix+"_available": 0,

                prefix+"_center_inside": 0,

                prefix+"_bbox_fraction": 0.0,

                prefix+"_zone_coverage": 0.0,

                prefix+"_iou": 0.0,

                prefix+"_center_distance": 1.0,

                prefix+"_distance_support": 0.0,

                prefix+"_minimum_distance": 1.0
            })

        result["anatomy_available"] = int(
            masks.any()
        )

        result["bbox_available"] = 0

        result["anatomy_bbox_fraction"] = 0.0

        return result

    left, top, right, bottom = pixel_box(
        box, width, height
    )

    cx = (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2

    px, py = pixel_point(
        cx, cy, width, height
    )

    area = (right-left)*(bottom-top)

    union_mask = masks.any(axis=0)

    result["bbox_available"] = 1

    result["anatomy_available"] = int(
        union_mask.any()
    )

    result["anatomy_bbox_fraction"] = float(

        union_mask[top:bottom, left:right].sum()
        / area
    )

    for zone, mask, distance in zip(
        ZONES, masks, distances
    ):

        prefix = zone.lower()

        intersection = int(

            mask[top:bottom, left:right].sum()
        )

        mask_area = int(mask.sum())

        union = area + mask_area - intersection

        center_distance = float(
            distance[py, px]
        )

        result.update({

            prefix+"_available":
                int(mask_area > 0),

            prefix+"_center_inside":
                int(mask[py, px]),

            prefix+"_bbox_fraction":
                intersection / area,

            prefix+"_zone_coverage":
                intersection / max(mask_area, 1),

            prefix+"_iou":
                intersection / max(union, 1),

            prefix+"_center_distance":
                center_distance,

            prefix+"_distance_support":

                float(np.exp(
                    -center_distance/0.05
                )) if mask_area else 0.0,

            prefix+"_minimum_distance":

                float(
                    distance[
                        top:bottom,
                        left:right
                    ].min()
                )
        })

    return result


# ==================================================
# CAM energy and point evidence in each zone.
#
# Global CAM evidence is calculated independently
# from the selected BBox.
# Local evidence uses BBox intersection.
# ==================================================

def cam_features(box, masks, maps, points):

    _, height, width = masks.shape

    result = {}

    for method in CAM_METHODS:

        prefix = method.lower()

        method_points = points[method]

        for zone, mask in zip(ZONES, masks):

            key = prefix+"_"+zone.lower()

            point_hits = []

            for point in method_points:

                px, py = pixel_point(

                    float(point["x"]),

                    float(point["y"]),

                    width,
                    height
                )

                point_hits.append(
                    float(mask[py, px])
                )

            if point_hits:

                weights = 1.0 / np.arange(
                    1, len(point_hits)+1
                )

                rank_support = float(

                    np.dot(weights, point_hits)

                    / weights.sum()
                )

            else:

                rank_support = 0.0

            result[key+"_top1_inside"] = (

                point_hits[0]

                if point_hits else 0.0
            )

            result[key+"_top3_support"] = (

                float(np.mean(point_hits[:3]))

                if point_hits else 0.0
            )

            result[key+"_rank_support"] = (
                rank_support
            )

            if method not in maps:
                continue

            heatmap = maps[method]

            mh, mw = heatmap.shape

            zone_mask = resize_mask(
                mask, mw, mh
            )

            total = float(heatmap.sum())

            energy = float(
                heatmap[zone_mask].sum()
            )

            result[key+"_global_energy"] = (

                energy / total

                if total > 0 else 0.0
            )

            result[key+"_global_mean"] = (

                float(heatmap[zone_mask].mean())

                if zone_mask.any() else 0.0
            )

            local_energy = 0.0
            local_mean = 0.0

            if box is not None:

                x1, y1, x2, y2 = pixel_box(
                    box, mw, mh
                )

                patch = heatmap[
                    y1:y2, x1:x2
                ]

                patch_mask = zone_mask[
                    y1:y2, x1:x2
                ]

                patch_total = float(patch.sum())

                if patch_mask.any():

                    local_mean = float(
                        patch[patch_mask].mean()
                    )

                    if patch_total > 0:

                        local_energy = float(

                            patch[patch_mask].sum()

                            / patch_total
                        )

            result[key+"_local_energy"] = (
                local_energy
            )

            result[key+"_local_mean"] = (
                local_mean
            )

    return result


# ==================================================
# Generate image-level and lesion-level features.
#
# Predicted boxes and GT boxes are stored separately.
# ==================================================

predicted_records = []
oracle_records = []

for index, image in enumerate(

    positive.itertuples(index=False),

    1
):

    masks, distances, maps, points = load_artifacts(
        image
    )

    loc = loc_lookup.loc[image.sha256]

    if int(loc.localization_available):

        predicted_box = [

            float(loc.x1),
            float(loc.y1),
            float(loc.x2),
            float(loc.y2)
        ]

    else:

        predicted_box = None

    predicted_records.append({

        "sha256": image.sha256,

        **geometry_features(
            predicted_box, masks, distances
        ),

        **cam_features(
            predicted_box, masks, maps, points
        )
    })

    image_tasks = annotations[
        annotations.sha256.eq(image.sha256)
    ]

    for task in image_tasks.itertuples(index=False):

        box = [
            task.x1, task.y1,
            task.x2, task.y2
        ]

        oracle_records.append({

            "task_id": task.task_id,

            "sha256": image.sha256,

            **geometry_features(
                box, masks, distances
            ),

            **cam_features(
                box, masks, maps, points
            )
        })

    if index % 10 == 0 or index == len(positive):

        print(
            f"IMAGE {index}/{len(positive)}"
            f" | predicted={len(predicted_records)}"
            f" | GT-box controls={len(oracle_records)}",
            flush=True
        )


predicted = pd.DataFrame(predicted_records)
oracle = pd.DataFrame(oracle_records)

assert len(predicted) == 46
assert len(oracle) == 49

assert predicted.sha256.is_unique
assert oracle.task_id.is_unique

for frame in [predicted, oracle]:

    numeric = frame.drop(
        columns=["sha256", "task_id"],
        errors="ignore"
    )

    assert np.isfinite(
        numeric.to_numpy(dtype=float)
    ).all()

    assert not frame.isna().any().any()

    assert "manual_zone" not in frame.columns

predicted_path = OUT / "predicted_bbox_zone_features.csv"
oracle_path = OUT / "gt_bbox_zone_features.csv"

predicted.to_csv(
    predicted_path,
    index=False,
    encoding="utf-8-sig"
)

oracle.to_csv(
    oracle_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nZONE FEATURE INTEGRITY: PASS")
print("Predicted BBox image records:", len(predicted))
print("GT BBox control records:", len(oracle))
print("Numeric features:", len(predicted.columns)-1)


# ==================================================
# Fixed preliminary zone methods.
# No parameter optimization.
# ==================================================

METHODS = {

    "CENTER": "center_inside",

    "BBOX_OVERLAP": "bbox_fraction",

    "ZONE_COVERAGE": "zone_coverage",

    "IOU": "iou",

    "DISTANCE": "distance_support"
}


def zone_predictions(frame, suffix):

    columns = [
        z.lower()+"_"+suffix
        for z in ZONES
    ]

    scores = frame[columns].to_numpy(
        dtype=float
    )

    winner = scores.argmax(axis=1)

    maximum = scores.max(axis=1)

    ties = np.isclose(

        scores,

        maximum[:, None],

        atol=1e-12,
        rtol=0

    ).sum(axis=1) > 1

    result = np.asarray(
        ZONES,
        dtype=object
    )[winner].copy()

    unavailable = (

        frame.anatomy_available.eq(0).to_numpy()

        | frame.bbox_available.eq(0).to_numpy()

        | (maximum <= 0)

        | ties
    )

    result[unavailable] = "Uncertain"

    return result


# ==================================================
# Evaluation targets are attached only now.
# ==================================================

predicted_gt = predicted.sha256.map(image_zones)

oracle_gt = oracle.task_id.map(
    annotations.set_index("task_id").manual_zone
)

assert predicted_gt.notna().all()
assert oracle_gt.notna().all()

metrics = []
case_records = []

for cohort, frame, truth in [

    ("PREDICTED_BBOX", predicted, predicted_gt),

    ("GT_BBOX_CONTROL", oracle, oracle_gt)
]:

    for method, suffix in METHODS.items():

        prediction = zone_predictions(
            frame, suffix
        )

        truth_array = truth.to_numpy()

        correct = prediction == truth_array

        covered = prediction != "Uncertain"

        metrics.append({

            "cohort": cohort,

            "method": method,

            "samples": len(frame),

            "correct": int(correct.sum()),

            "accuracy": float(correct.mean()),

            "uncertain": int((~covered).sum()),

            "coverage": float(covered.mean()),

            "accuracy_when_assigned":

                float(correct[covered].mean())

                if covered.any() else None
        })

        for i in range(len(frame)):

            case_records.append({

                "cohort": cohort,

                "method": method,

                "sha256": frame.iloc[i].sha256,

                "task_id":

                    frame.iloc[i].get("task_id", ""),

                "gt_zone": truth_array[i],

                "predicted_zone": prediction[i],

                "correct": int(correct[i])
            })


metrics = pd.DataFrame(metrics)
cases = pd.DataFrame(case_records)

metrics_path = OUT / "preliminary_zone_metrics.csv"
cases_path = OUT / "preliminary_zone_case_results.csv"

metrics.to_csv(
    metrics_path,
    index=False,
    encoding="utf-8-sig"
)

cases.to_csv(
    cases_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nPRELIMINARY ZONE METHOD RESULTS")

print(
    metrics.round(6).to_string(index=False)
)

print("\nPREDICTED BBOX CONFUSION TABLES")

for method in METHODS:

    subset = cases[

        cases.cohort.eq("PREDICTED_BBOX")

        & cases.method.eq(method)
    ]

    print("\nMETHOD:", method)

    print(
        pd.crosstab(
            subset.gt_zone,
            subset.predicted_zone
        ).to_string()
    )


# ==================================================
# Save final report.
# ==================================================

report = {

    "status":
        "FUSION_V6_ZONE_FEATURES_COMPLETE",

    "positive_images": 46,

    "manual_fracture_annotations": 49,

    "predicted_bbox_records": len(predicted),

    "gt_bbox_control_records": len(oracle),

    "numeric_zone_features":
        len(predicted.columns)-1,

    "cam_methods": len(CAM_METHODS),

    "cam_heatmap_methods": len(MAP_METHODS),

    "anatomical_zones": ZONES,

    "preliminary_zone_methods": len(METHODS),

    "predicted_bbox_anatomy_available":
        int(predicted.anatomy_available.sum()),

    "manual_annotations_used": True,

    "medical_expert_verification_confirmed":
        manual["medical_expert_verification_confirmed"],

    "gt_zone_used_for_features": False,

    "gt_bbox_controls_separated": True,

    "missing_feature_values": 0,

    "zone_weights_optimized": False,

    "zone_thresholds_optimized": False,

    "zone_algorithm_selected": False,

    "new_gpu_inference": False,

    "model_weights_modified": False,

    "test_images_used": False,

    "independent_evaluation": False,

    "fusion_component_frozen": False,

    "predicted_bbox_features":
        entry(predicted_path),

    "gt_bbox_control_features":
        entry(oracle_path),

    "preliminary_metrics":
        entry(metrics_path),

    "preliminary_case_results":
        entry(cases_path),

    "manual_annotation_report":
        entry(manual_path),

    "preparation_report":
        entry(prep_path),

    "image_features_report":
        entry(image_path),

    "runtime_seconds":
        time.perf_counter()-START
}

(OUT / "zone_features_report.json").write_text(

    json.dumps(report, indent=2, allow_nan=False),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in report.items()

    if not isinstance(value, dict)

}, indent=2))

print("\nRESULTS:", OUT)

