import json
import hashlib
import time

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.ndimage import distance_transform_edt

EXP = Path(__file__).resolve().parent

FUSION = EXP / "results/fusion_v6"

PREP = FUSION / "validation_preparation"
REG = FUSION / "bbox_candidate_registry"

OUT = FUSION / "candidate_features"

OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

EPS = 1e-12
RESOLUTION = 256

CAM_METHODS = [
    "CAM_A", "CAM_B", "CAM_C",
    "CAM_D", "CAM_E", "CAM_F", "CAM_G"
]

HEATMAP_METHODS = [
    method for method in CAM_METHODS
    if method != "CAM_D"
]

print("=" * 90)
print("FUSION V6 - UNIVERSAL CANDIDATE FEATURES")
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


def file_entry(path):

    return {

        "path": str(Path(path).resolve()),

        "sha256": sha256_file(path)
    }


def verify_entry(entry):

    assert sha256_file(entry["path"]) == (
        entry["sha256"]
    ), entry["path"]

    return Path(entry["path"])


def verified_csv(entry):

    path = verify_entry(entry)

    return pd.read_csv(
        path,
        dtype={"sha256": str}
    )


# ==================================================
# Frozen upstream dependencies.
# ==================================================

prep_path = (
    PREP / "fusion_validation_preparation_report.json"
)

registry_path = (
    REG / "bbox_candidate_registry_report.json"
)

prep = read_json(prep_path)
registry = read_json(registry_path)

assert prep["status"] == (
    "FUSION_V6_VALIDATION_PREPARED"
)

assert registry["status"] == (
    "FUSION_V6_BBOX_CANDIDATE_REGISTRY_COMPLETE"
)

assert prep["test_images_used"] is False
assert registry["test_images_used"] is False

assert sha256_file(prep_path) == (
    registry["preparation_report"]["sha256"]
)

for name, entry in prep["frozen_components"].items():

    path = verify_entry(entry)

    assert read_json(path)["status"] == "FROZEN"

    print(
        f"{name.upper():15s} FROZEN: PASS"
    )


# ==================================================
# Load GT-independent candidate inputs.
#
# Evaluation targets are NOT loaded.
# ==================================================

valid_all = verified_csv(
    prep["validation_manifest"]
)

valid = valid_all[[

    "sha256",
    "width",
    "height",

    "heatmap_path",
    "heatmap_sha256",

    "points_path",
    "points_sha256",

    "anatomy_mask_path",
    "anatomy_mask_sha256"

]].copy()

del valid_all

candidates = verified_csv(
    registry["candidate_registry"]
)

assert len(valid) == 154
assert valid.sha256.is_unique

assert len(candidates) == 17039
assert candidates.candidate_id.is_unique

assert set(candidates.sha256) == set(valid.sha256)

assert candidates.box_area.gt(0).all()

assert "label" not in candidates.columns
assert "max_gt_iou" not in candidates.columns

INDIVIDUAL = prep["detector_individual_models"]

HYBRID = "MIX_FULL_HYBRID"

assert len(INDIVIDUAL) == 4

print("Candidate registry: PASS")

print("GT evaluation targets loaded: NO")


# ==================================================
# Geometry utilities.
# ==================================================

def safe_divide(a, b):

    return float(a / b) if b > EPS else 0.0


def area(box):

    return float(

        max(box[2]-box[0], 0)

        * max(box[3]-box[1], 0)
    )


def iou_against(box, boxes):

    boxes = np.asarray(
        boxes,
        dtype=np.float64
    ).reshape(-1, 4)

    if not len(boxes):

        return np.empty(
            0,
            dtype=np.float64
        )

    left = np.maximum(
        box[0],
        boxes[:, 0]
    )

    top = np.maximum(
        box[1],
        boxes[:, 1]
    )

    right = np.minimum(
        box[2],
        boxes[:, 2]
    )

    bottom = np.minimum(
        box[3],
        boxes[:, 3]
    )

    intersection = (

        np.maximum(right-left, 0)

        * np.maximum(bottom-top, 0)
    )

    other_area = (

        (boxes[:, 2]-boxes[:, 0])

        * (boxes[:, 3]-boxes[:, 1])
    )

    union = (

        area(box)

        + other_area

        - intersection
    )

    return np.divide(

        intersection,

        union,

        out=np.zeros_like(intersection),

        where=union > EPS
    )


def pixel_bounds(box, height, width):

    # Pixel centers must fall inside the BBox.

    x1 = int(
        np.ceil(box[0] * width - 0.5)
    )

    y1 = int(
        np.ceil(box[1] * height - 0.5)
    )

    x2 = int(
        np.floor(box[2] * width - 0.5)
    ) + 1

    y2 = int(
        np.floor(box[3] * height - 0.5)
    ) + 1

    x1 = int(np.clip(x1, 0, width))
    x2 = int(np.clip(x2, 0, width))

    y1 = int(np.clip(y1, 0, height))
    y2 = int(np.clip(y2, 0, height))

    return x1, y1, x2, y2


def integral_image(array):

    result = np.asarray(
        array,
        dtype=np.float64
    )

    result = result.cumsum(axis=0).cumsum(axis=1)

    return np.pad(
        result,
        ((1, 0), (1, 0))
    )


def integral_sum(integral, bounds):

    x1, y1, x2, y2 = bounds

    if x2 <= x1 or y2 <= y1:

        return 0.0

    value = (

        integral[y2, x2]

        - integral[y1, x2]

        - integral[y2, x1]

        + integral[y1, x1]
    )

    return float(max(value, 0))


# ==================================================
# CAM point geometry.
# ==================================================

def point_features(points, box, width, height):

    result = {

        "points_available": int(len(points) > 0),

        "point_count": len(points),

        "top1_inside": 0,

        "top3_support": 0.0,

        "top5_support": 0.0,

        "all_point_support": 0.0,

        "rank_support": 0.0,

        "first_inside_reciprocal_rank": 0.0,

        "top1_distance": 1.0,

        "minimum_point_distance": 1.0,

        "top1_center_distance": 1.0
    }

    if not points:

        return result

    xy = np.asarray([

        [float(p["x"]), float(p["y"])]

        for p in points

    ], dtype=np.float64)

    assert np.isfinite(xy).all()

    assert (
        (xy >= 0)
        & (xy <= 1)
    ).all()

    inside = (

        (xy[:, 0] >= box[0])

        & (xy[:, 0] <= box[2])

        & (xy[:, 1] >= box[1])

        & (xy[:, 1] <= box[3])
    )

    ranks = np.arange(
        1, len(points)+1,
        dtype=np.float64
    )

    weights = 1.0 / ranks

    # Physical image aspect ratio is preserved.
    # Distances are normalized by image diagonal.

    diagonal = np.hypot(
        width, height
    )

    dx = np.maximum(

        np.maximum(
            box[0] - xy[:, 0],
            0
        ),

        xy[:, 0] - box[2]
    ) * width

    dy = np.maximum(

        np.maximum(
            box[1] - xy[:, 1],
            0
        ),

        xy[:, 1] - box[3]
    ) * height

    distance = np.hypot(
        dx, dy
    ) / diagonal

    center_x = (
        box[0]+box[2]
    ) / 2

    center_y = (
        box[1]+box[3]
    ) / 2

    top1_center_distance = np.hypot(

        (xy[0, 0]-center_x) * width,

        (xy[0, 1]-center_y) * height

    ) / diagonal

    hits = np.flatnonzero(inside)

    result.update({

        "top1_inside":

            int(inside[0]),

        "top3_support":

            float(inside[:3].mean()),

        "top5_support":

            float(inside[:5].mean()),

        "all_point_support":

            float(inside.mean()),

        "rank_support":

            float(
                weights[inside].sum()
                / weights.sum()
            ),

        "first_inside_reciprocal_rank":

            float(1/(hits[0]+1))
            if len(hits)
            else 0.0,

        "top1_distance":

            float(distance[0]),

        "minimum_point_distance":

            float(distance.min()),

        "top1_center_distance":

            float(top1_center_distance)
    })

    return result


# ==================================================
# Heatmap features.
# ==================================================

def prepare_heatmap(cam):

    cam = np.asarray(
        cam,
        dtype=np.float64
    )

    assert cam.shape == (
        RESOLUTION,
        RESOLUTION
    )

    assert np.isfinite(cam).all()

    assert cam.min() >= -1e-7
    assert cam.max() <= 1.000001

    cam = np.clip(
        cam, 0, 1
    )

    return {

        "map": cam,

        "integral": integral_image(cam),

        "total": float(cam.sum()),

        "maximum": float(cam.max())
    }


def heatmap_features(prepared, box):

    cam = prepared["map"]

    bounds = pixel_bounds(

        box,

        RESOLUTION,

        RESOLUTION
    )

    x1, y1, x2, y2 = bounds

    patch = cam[y1:y2, x1:x2]

    result = {

        "map_available":

            int(prepared["total"] > EPS),

        "bbox_pixels":

            int(patch.size),

        "energy": 0.0,

        "mean": 0.0,

        "peak": 0.0,

        "peak_relative": 0.0,

        "enrichment": 0.0,

        "log_enrichment": 0.0,

        "high_activation_fraction": 0.0
    }

    if not patch.size:

        return result

    inside_sum = integral_sum(

        prepared["integral"],

        bounds
    )

    energy = safe_divide(

        inside_sum,

        prepared["total"]
    )

    raster_area = (

        patch.size

        / (RESOLUTION**2)
    )

    enrichment = safe_divide(

        energy,

        raster_area
    )

    peak = float(patch.max())

    result.update({

        "energy":

            float(np.clip(energy, 0, 1)),

        "mean":

            float(patch.mean()),

        "peak": peak,

        "peak_relative":

            safe_divide(

                peak,

                prepared["maximum"]
            ),

        "enrichment": enrichment,

        "log_enrichment":

            float(np.log1p(enrichment)),

        "high_activation_fraction":

            float((patch >= 0.5).mean())
    })

    return result


# ==================================================
# Anatomy features.
#
# Original image resolution.
# Zone order: Distal, Proximal, Shaft.
# ==================================================

ZONE_NAMES = [

    "distal",

    "proximal",

    "shaft"
]


def prepare_anatomy(path, height, width):

    with np.load(

        path,
        allow_pickle=False

    ) as data:

        masks = data["masks"].astype(bool)

        union = data["union_mask"].astype(bool)

    assert masks.shape == (
        3, height, width
    )

    assert union.shape == (
        height, width
    )

    assert np.array_equal(

        masks.any(axis=0),

        union
    )

    available = bool(union.any())

    if available:

        diagonal = np.hypot(
            width,
            height
        )

        distance = distance_transform_edt(

            ~union

        ) / diagonal

    else:

        distance = None

    return {

        "available": available,

        "union": union,

        "union_integral":

            integral_image(union),

        "union_area":

            int(union.sum()),

        "zone_integrals": [

            integral_image(mask)

            for mask in masks
        ],

        "zone_areas": [

            int(mask.sum())

            for mask in masks
        ],

        "distance": distance
    }


def anatomy_features(
    prepared,
    box,
    height,
    width
):

    bounds = pixel_bounds(
        box,
        height,
        width
    )

    x1, y1, x2, y2 = bounds

    pixels = (

        max(x2-x1, 0)

        * max(y2-y1, 0)
    )

    result = {

        "anatomy_available":

            int(prepared["available"]),

        "anatomy_bbox_fraction": 0.0,

        "anatomy_coverage": 0.0,

        "anatomy_iou": 0.0,

        "anatomy_center_inside": 0,

        "anatomy_center_distance": 1.0,

        "anatomy_minimum_distance": 1.0
    }

    for name in ZONE_NAMES:

        result[
            f"zone_{name}_available"
        ] = 0

        result[
            f"zone_{name}_bbox_fraction"
        ] = 0.0

        result[
            f"zone_{name}_coverage"
        ] = 0.0

        result[
            f"zone_{name}_iou"
        ] = 0.0

        result[
            f"zone_{name}_anatomy_support"
        ] = 0.0

    if not prepared["available"]:

        return result

    intersection = integral_sum(

        prepared["union_integral"],

        bounds
    )

    union_area = (

        pixels

        + prepared["union_area"]

        - intersection
    )

    cx = min(

        width-1,

        max(
            0,
            int((box[0]+box[2])/2*width)
        )
    )

    cy = min(

        height-1,

        max(
            0,
            int((box[1]+box[3])/2*height)
        )
    )

    distance = prepared["distance"]

    patch = distance[y1:y2, x1:x2]

    result.update({

        "anatomy_bbox_fraction":

            safe_divide(intersection, pixels),

        "anatomy_coverage":

            safe_divide(

                intersection,

                prepared["union_area"]
            ),

        "anatomy_iou":

            safe_divide(intersection, union_area),

        "anatomy_center_inside":

            int(prepared["union"][cy, cx]),

        "anatomy_center_distance":

            float(distance[cy, cx]),

        "anatomy_minimum_distance":

            float(patch.min())

            if patch.size

            else float(distance[cy, cx])
    })

    for index, name in enumerate(ZONE_NAMES):

        zone_area = prepared[
            "zone_areas"
        ][index]

        overlap = integral_sum(

            prepared["zone_integrals"][index],

            bounds
        )

        result.update({

            f"zone_{name}_available":

                int(zone_area > 0),

            f"zone_{name}_bbox_fraction":

                safe_divide(overlap, pixels),

            f"zone_{name}_coverage":

                safe_divide(overlap, zone_area),

            f"zone_{name}_iou":

                safe_divide(

                    overlap,

                    pixels+zone_area-overlap
                ),

            f"zone_{name}_anatomy_support":

                safe_divide(overlap, intersection)
        })

    return result


# ==================================================
# Detector consensus.
#
# Independent detectors count as four sources.
# Fused outputs do not count as additional
# independent detector votes.
# ==================================================

BOX_COLS = [
    "x1", "y1", "x2", "y2"
]


def prepare_detector_groups(frame):

    groups = {}

    for model, subset in frame.groupby(
        "source_model"
    ):

        subset = subset.sort_values(
            "source_rank"
        )

        groups[model] = {

            "boxes":

                subset[BOX_COLS].to_numpy(
                    dtype=np.float64
                ),

            "scores":

                subset.detector_score.to_numpy(
                    dtype=np.float64
                ),

            "ranks":

                subset.source_rank.to_numpy(
                    dtype=np.int64
                )
        }

    return groups


def detector_features(
    candidate,
    box,
    groups
):

    model = candidate.source_model

    source = groups[model]

    count = len(source["boxes"])

    rank = int(candidate.source_rank)

    score = float(
        candidate.detector_score
    )

    source_max = float(
        source["scores"].max()
    )

    result = {

        "detector_score": score,

        "source_rank": rank,

        "source_count": count,

        "source_reciprocal_rank":

            1.0/rank,

        "source_relative_rank":

            1.0-(rank-1)/max(count-1, 1),

        "source_score_ratio":

            safe_divide(score, source_max),

        "source_top_score": source_max,

        "source_is_fused":

            int(candidate.prediction_type == "FUSED"),

        "source_is_hybrid":

            int(model == HYBRID)
    }

    support50 = []
    support75 = []
    best_overlaps = []

    for other in INDIVIDUAL:

        if other in groups:

            entry = groups[other]

            overlaps = iou_against(

                box,

                entry["boxes"]
            )

        else:

            entry = None

            overlaps = np.empty(0)

        # A candidate cannot vote for itself.

        if other == model and len(overlaps):

            overlaps = overlaps.copy()

            overlaps[
                entry["ranks"] == rank
            ] = 0.0

        maximum = (

            float(overlaps.max())

            if len(overlaps)

            else 0.0
        )

        top3 = (

            float(overlaps[:3].max())

            if len(overlaps)

            else 0.0
        )

        prefix = (
            "det_" + other
        )

        result.update({

            prefix+"_max_iou": maximum,

            prefix+"_top3_max_iou": top3,

            prefix+"_support50":

                int(maximum >= 0.50),

            prefix+"_support75":

                int(maximum >= 0.75)
        })

        # Cross-detector consensus excludes the
        # candidate's entire originating detector.

        if other != model:

            support50.append(
                int(maximum >= 0.50)
            )

            support75.append(
                int(maximum >= 0.75)
            )

            best_overlaps.append(maximum)

    result.update({

        "detector_consensus50_count":

            int(sum(support50)),

        "detector_consensus75_count":

            int(sum(support75)),

        "detector_consensus50_fraction":

            float(np.mean(support50)),

        "detector_consensus75_fraction":

            float(np.mean(support75)),

        "detector_consensus_mean_iou":

            float(np.mean(best_overlaps)),

        "detector_consensus_max_iou":

            float(max(best_overlaps)),

        "detector_consensus_sources":

            len(best_overlaps)
    })

    return result


# ==================================================
# Process every image and candidate.
# ==================================================

records = []

artifact_checks = 0
cam_checks = 0
anatomy_checks = 0

candidate_groups = {

    digest: frame

    for digest, frame

    in candidates.groupby("sha256")
}

for index, image in enumerate(

    valid.itertuples(index=False),

    1
):

    digest = image.sha256

    height = int(image.height)
    width = int(image.width)

    # Verify original frozen prediction artifacts.

    assert sha256_file(image.heatmap_path) == (
        image.heatmap_sha256
    )

    assert sha256_file(image.points_path) == (
        image.points_sha256
    )

    assert sha256_file(image.anatomy_mask_path) == (
        image.anatomy_mask_sha256
    )

    artifact_checks += 3

    payload = read_json(
        image.points_path
    )

    assert payload["sha256"] == digest

    assert payload["coordinate_frame"] == (
        "ORIGINAL_IMAGE_NORMALIZED"
    )

    assert set(payload["methods"]) == (
        set(CAM_METHODS)
    )

    points = {

        method:

            payload["methods"][method]["points"]

        for method in CAM_METHODS
    }

    with np.load(

        image.heatmap_path,

        allow_pickle=False

    ) as data:

        heatmaps = {

            method:

                prepare_heatmap(data[method])

            for method in HEATMAP_METHODS
        }

    cam_checks += len(heatmaps)

    anatomy = prepare_anatomy(

        image.anatomy_mask_path,

        height,

        width
    )

    anatomy_checks += 1

    frame = candidate_groups[digest]

    detector_groups = prepare_detector_groups(
        frame
    )

    for candidate in frame.itertuples(index=False):

        box = np.asarray([

            candidate.x1,
            candidate.y1,
            candidate.x2,
            candidate.y2

        ], dtype=np.float64)

        bw = box[2]-box[0]
        bh = box[3]-box[1]

        assert bw > 0
        assert bh > 0

        record = {

            "candidate_id":

                candidate.candidate_id,

            "sha256": digest,

            "source_model":

                candidate.source_model,

            "prediction_type":

                candidate.prediction_type,

            "x1": float(box[0]),

            "y1": float(box[1]),

            "x2": float(box[2]),

            "y2": float(box[3]),

            "box_width": float(bw),

            "box_height": float(bh),

            "box_area": area(box),

            "box_aspect_ratio":

                float(
                    bw*width / (bh*height)
                ),

            "box_center_x":

                float((box[0]+box[2])/2),

            "box_center_y":

                float((box[1]+box[3])/2)
        }

        # Detector scores and independent votes.

        record.update(

            detector_features(

                candidate,

                box,

                detector_groups
            )
        )

        # Anatomy agreement.

        record.update(

            anatomy_features(

                anatomy,

                box,

                height,

                width
            )
        )

        # Individual CAM features.

        point_results = {}
        map_results = {}

        for method in CAM_METHODS:

            prefix = method.lower() + "_"

            pf = point_features(

                points[method],

                box,

                width,

                height
            )

            point_results[method] = pf

            record.update({

                prefix+key: value

                for key, value in pf.items()
            })

            if method in HEATMAP_METHODS:

                hf = heatmap_features(

                    heatmaps[method],

                    box
                )

                map_results[method] = hf

                record.update({

                    prefix+key: value

                    for key, value in hf.items()
                })

        # CAM agreement descriptors.
        #
        # They are not independent probability votes.

        valid_points = [

            value

            for value in point_results.values()

            if value["points_available"]
        ]

        valid_maps = [

            value

            for value in map_results.values()

            if value["map_available"]
        ]

        record["cam_available_point_methods"] = (
            len(valid_points)
        )

        record["cam_available_heatmaps"] = (
            len(valid_maps)
        )

        for key in [

            "top1_inside",

            "top3_support",

            "top5_support",

            "rank_support",

            "first_inside_reciprocal_rank"

        ]:

            values = [

                float(value[key])

                for value in valid_points
            ]

            record[f"cam_consensus_{key}_mean"] = (

                float(np.mean(values))

                if values else 0.0
            )

            record[f"cam_consensus_{key}_max"] = (

                float(max(values))

                if values else 0.0
            )

        for key in [

            "energy",

            "mean",

            "peak",

            "log_enrichment"

        ]:

            values = [

                float(value[key])

                for value in valid_maps
            ]

            record[f"cam_consensus_{key}_mean"] = (

                float(np.mean(values))

                if values else 0.0
            )

            record[f"cam_consensus_{key}_median"] = (

                float(np.median(values))

                if values else 0.0
            )

            record[f"cam_consensus_{key}_max"] = (

                float(max(values))

                if values else 0.0
            )

            record[f"cam_consensus_{key}_std"] = (

                float(np.std(values))

                if values else 0.0
            )

        records.append(record)

    if (

        index == 1

        or index % 20 == 0

        or index == len(valid)
    ):

        print(

            f"IMAGE {index:03d}/{len(valid)}"

            f" | candidates={len(frame)}"

            f" | total_features={len(records)}",

            flush=True
        )


# ==================================================
# Feature integrity.
# ==================================================

features = pd.DataFrame(records)

assert len(features) == len(candidates)

assert features.candidate_id.is_unique

assert set(features.candidate_id) == (
    set(candidates.candidate_id)
)

assert artifact_checks == 154 * 3

assert cam_checks == 154 * 6

assert anatomy_checks == 154

assert not features.isna().any().any()

numeric = features.select_dtypes(
    include=[np.number]
)

assert np.isfinite(
    numeric.to_numpy()
).all()

FORBIDDEN = {

    "label",

    "gt_zone",

    "gt_fracture",

    "evaluation_boxes_json",

    "max_gt_iou",

    "target_iou50",

    "target_iou75",

    "patient_group",

    "global_patient_group",

    "source",

    "fold",

    "cam_fold"
}

assert not (
    FORBIDDEN & set(features.columns)
)

for column in features.columns:

    assert not column.startswith(
        ("gt_", "target_", "oracle_")
    )

# Metadata must never be treated as model inputs.

metadata_columns = [

    "candidate_id",

    "sha256",

    "source_model",

    "prediction_type"
]

feature_columns = [

    column

    for column in features.columns

    if column not in metadata_columns
]

assert set(feature_columns) == (
    set(numeric.columns)
)

features_path = OUT / "candidate_features.csv"

features.to_csv(

    features_path,

    index=False,

    encoding="utf-8-sig"
)

print("\nFeature integrity: PASS")
print("GT leakage column audit: PASS")
print("Missing values:", int(features.isna().sum().sum()))

print(
    "Nonfinite values:",
    int((~np.isfinite(numeric.to_numpy())).sum())
)


# ==================================================
# Feature catalog.
# ==================================================

catalog = []

for column in feature_columns:

    if column.startswith(
        ("cam_a_", "cam_b_", "cam_c_",
         "cam_d_", "cam_e_", "cam_f_", "cam_g_")
    ):

        group = "INDIVIDUAL_CAM"

    elif column.startswith("cam_"):

        group = "CAM_CONSENSUS"

    elif column.startswith(
        ("anatomy_", "zone_")
    ):

        group = "ANATOMY"

    elif column.startswith(
        ("det_", "detector_consensus_")
    ):

        group = "DETECTOR_CONSENSUS"

    elif column.startswith("box_") or column in BOX_COLS:

        group = "GEOMETRY"

    else:

        group = "DETECTOR"

    values = features[column]

    catalog.append({

        "feature": column,

        "group": group,

        "minimum":

            float(values.min()),

        "maximum":

            float(values.max()),

        "mean":

            float(values.mean()),

        "std":

            float(values.std()),

        "unique_values":

            int(values.nunique()),

        "constant":

            bool(values.nunique() <= 1)
    })

catalog = pd.DataFrame(catalog)

catalog_path = OUT / "feature_catalog.csv"

catalog.to_csv(

    catalog_path,

    index=False,

    encoding="utf-8-sig"
)

print("\nFEATURE GROUP SUMMARY")

group_summary = catalog.groupby("group").agg(

    features=("feature", "size"),

    constant_features=("constant", "sum")

).reset_index()

print(group_summary.to_string(index=False))


# ==================================================
# Descriptive feature diagnostics only.
#
# No target association or optimization.
# ==================================================

diagnostic_columns = [

    "detector_score",

    "detector_consensus50_fraction",

    "detector_consensus75_fraction",

    "anatomy_bbox_fraction",

    "anatomy_iou",

    "cam_a_energy",

    "cam_b_energy",

    "cam_c_energy",

    "cam_d_rank_support",

    "cam_e_energy",

    "cam_f_energy",

    "cam_g_energy",

    "cam_consensus_rank_support_mean"
]

diagnostics = features[

    diagnostic_columns

].describe().T

diagnostics.to_csv(

    OUT / "feature_distribution_diagnostics.csv",

    encoding="utf-8-sig"
)

print("\nFEATURE DISTRIBUTION DIAGNOSTICS")

print(

    diagnostics[[

        "mean",

        "std",

        "min",

        "50%",

        "max"

    ]].round(5).to_string()
)


# ==================================================
# Final schema.
# ==================================================

schema_path = OUT / "feature_schema.json"

schema = {

    "version": "1.0",

    "metadata_columns": metadata_columns,

    "numeric_feature_columns": feature_columns,

    "ground_truth_columns_allowed": False,

    "source_dataset_used_as_feature": False,

    "patient_identity_used_as_feature": False,

    "fold_used_as_feature": False,

    "image_identity_used_as_feature": False,

    "feature_selection_applied": False,

    "normalization_fitted": False,

    "detector_calibration_fitted": False,

    "missing_anatomy_policy":

        "AVAILABILITY_FLAG_AND_ZERO_SUPPORT",

    "missing_cam_policy":

        "AVAILABILITY_FLAG_AND_ZERO_SUPPORT",

    "point_distance_coordinate_system":

        "ORIGINAL_IMAGE_DIAGONAL_NORMALIZED",

    "cam_resolution":

        [RESOLUTION, RESOLUTION]
}

schema_path.write_text(

    json.dumps(schema, indent=2),

    encoding="utf-8"
)


# ==================================================
# Final report.
# ==================================================

report = {

    "status":

        "FUSION_V6_CANDIDATE_FEATURES_COMPLETE",

    "validation_images": len(valid),

    "candidate_records": len(features),

    "numeric_features": len(feature_columns),

    "metadata_columns": len(metadata_columns),

    "feature_groups":

        group_summary.to_dict("records"),

    "constant_features":

        int(catalog.constant.sum()),

    "missing_values": 0,

    "nonfinite_values": 0,

    "verified_prediction_artifacts":

        artifact_checks,

    "verified_heatmaps": cam_checks,

    "verified_anatomy_images":

        anatomy_checks,

    "ground_truth_targets_loaded": False,

    "ground_truth_used_for_features": False,

    "classifier_hard_gate_applied": False,

    "cross_model_raw_confidence_aggregation": False,

    "detector_calibration_applied": False,

    "feature_selection_applied": False,

    "fusion_weights_optimized": False,

    "candidate_reranking_applied": False,

    "candidate_boxes_modified": False,

    "new_gpu_inference": False,

    "model_weights_modified": False,

    "test_images_used": False,

    "independent_evaluation": False,

    "fusion_algorithm_selected": False,

    "fusion_component_frozen": False,

    "candidate_registry_report":

        file_entry(registry_path),

    "validation_preparation_report":

        file_entry(prep_path),

    "candidate_features":

        file_entry(features_path),

    "feature_catalog":

        file_entry(catalog_path),

    "feature_schema":

        file_entry(schema_path),

    "runtime_seconds":

        time.perf_counter()-START
}

(OUT / "candidate_features_report.json").write_text(

    json.dumps(

        report,

        indent=2,

        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

