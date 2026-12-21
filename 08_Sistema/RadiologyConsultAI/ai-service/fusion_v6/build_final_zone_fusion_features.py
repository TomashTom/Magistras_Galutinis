import json
import hashlib
import time
import re
from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image
from scipy.ndimage import distance_transform_edt

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"

BASE = FUSION / "final_zone_inference"

OUT = FUSION / "final_zone_features"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

ZONES = ["Distal", "Proximal", "Shaft"]

CAM_METHODS = [
    "CAM_A", "CAM_B", "CAM_C", "CAM_D",
    "CAM_E", "CAM_F", "CAM_G"
]

MAP_METHODS = [
    m for m in CAM_METHODS if m != "CAM_D"
]

DETECTOR_MODELS = [
    "YOLO11s_V5_C",
    "YOLO26s_V5_C",
    "YOLOv8s_V5_C",
    "FasterRCNN_V5_A"
]

DETECTOR_METHODS = [
    "MIX_FULL_HYBRID",
    "MIX_FULL_PRE",
    "MIX_FULL_RAW",
    "MIX_FULL_NO_ANATOMY",
    "MIX_FAST"
]

print("=" * 90)
print("FUSION V6 - FINAL ZONE FEATURE INTEGRATION")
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


def verify_file(path, digest):

    path = Path(path)

    assert sha256_file(path) == digest, path

    return path


# ==================================================
# Verify frozen components and validation cohorts.
# ==================================================

prep = read_json(
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")

cohort_path = (
    FUSION / "final_zone_validation"
    / "final_zone_validation_report.json"
)

cohort_report = read_json(cohort_path)

full = pd.read_csv(
    verify(
        cohort_report["datasets"]["FULL_ZONE_VALID_348"]
    ),
    keep_default_na=False
)

balanced = pd.read_csv(
    verify(
        cohort_report["datasets"]["BALANCED_ZONE_VALID_228"]
    ),
    keep_default_na=False
)

lesions = pd.read_csv(
    verify(
        cohort_report["datasets"]["ALL_FRACTURE_ANNOTATIONS"]
    ),
    keep_default_na=False
)

assert len(full) == 348
assert len(balanced) == 228
assert len(lesions) == 351

assert full.sha256.is_unique

assert set(balanced.sha256) <= set(full.sha256)

protected = pd.read_csv(
    verify(prep["protected_test_registry"]),
    dtype=str
)

assert not (
    set(full.sha256)
    & set(protected.sha256)
)

print("Validation cohorts: PASS")
print("Protected TEST separation: PASS")


# ==================================================
# Verify inference registries.
# ==================================================

registries = {}
inference_reports = {}

for component in [
    "anatomy",
    "detector",
    "gradcam",
    "classifier"
]:

    path = (
        BASE / component
        / f"{component}_inference_report.json"
    )

    report = read_json(path)

    expected_status = (
        f"FINAL_ZONE_{component.upper()}_INFERENCE_COMPLETE"
    )

    assert report["status"] == expected_status

    assert report["inference_errors"] == 0

    frame = pd.read_csv(
        verify(report["prediction_manifest"]),
        keep_default_na=False
    )

    assert set(frame.sha256) == set(full.sha256)

    expected = 696 if component == "classifier" else 348

    assert len(frame) == expected

    registries[component] = frame

    inference_reports[component] = entry(path)

    print(component.upper(), "INFERENCE: PASS")

anat = registries["anatomy"].set_index("sha256")

det = registries["detector"].set_index("sha256")

cam = registries["gradcam"].set_index("sha256")

cls = registries["classifier"].set_index(
    ["sha256", "method"]
)


# ==================================================
# Supplement known MURA patient identifiers.
# ==================================================

master = pd.read_csv(

    EXP / "data/registry_v3/unified_master_registry_v3.csv",

    dtype=str,
    keep_default_na=False,
    low_memory=False
)

master_patients = {}

for row in master.itertuples(index=False):

    if row.canonical_source != "MURA":
        continue

    tokens = set(
        re.findall(
            r"patient\d+",
            (
                str(row.patient_id)
                + " "
                + str(row.canonical_raw_ref)
            ).lower()
        )
    )

    if len(tokens) == 1:

        master_patients[row.sha256] = next(
            iter(tokens)
        )

resolved = 0

for i, row in full.iterrows():

    if row.source != "MURA":
        continue

    token = master_patients.get(row.sha256)

    if not token:

        tokens = set(
            re.findall(
                r"patient\d+",
                (
                    str(row.image_path)
                    + " "
                    + str(row.patient_group)
                ).lower()
            )
        )

        if len(tokens) == 1:
            token = next(iter(tokens))

    if token:

        full.loc[i, "evaluation_group"] = (
            "MURA:" + token
        )

        resolved += 1

print("\nPATIENT GROUP AUDIT")

print("MURA images:", int(full.source.eq("MURA").sum()))
print("Resolved MURA patient IDs:", resolved)
print("Evaluation groups:", full.evaluation_group.nunique())


# ==================================================
# Mathematical helper functions.
# ==================================================

def xywh_to_xyxy(box):

    cx, cy, w, h = map(float, box)

    return np.asarray([

        cx-w/2,
        cy-h/2,
        cx+w/2,
        cy+h/2

    ], dtype=float)


def iou(a, b):

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = (
        max(0.0, x2-x1)
        * max(0.0, y2-y1)
    )

    area_a = (
        max(0.0, a[2]-a[0])
        * max(0.0, a[3]-a[1])
    )

    area_b = (
        max(0.0, b[2]-b[0])
        * max(0.0, b[3]-b[1])
    )

    union = area_a + area_b - inter

    return float(inter/union) if union > 0 else 0.0


def best_iou(box, targets):

    if box is None or not len(targets):
        return 0.0

    return max(iou(box, gt) for gt in targets)


def point_in_box(point, box):

    x = float(point["x"])
    y = float(point["y"])

    return (
        box[0] <= x <= box[2]
        and box[1] <= y <= box[3]
    )


def point_in_mask(point, mask):

    h, w = mask.shape

    x = min(
        w-1,
        max(0, int(float(point["x"])*w))
    )

    y = min(
        h-1,
        max(0, int(float(point["y"])*h))
    )

    return bool(mask[y, x])


def bbox_pixels(box, height, width):

    if box is None:
        return None

    x1 = int(np.floor(box[0]*width))
    y1 = int(np.floor(box[1]*height))

    x2 = int(np.ceil(box[2]*width))
    y2 = int(np.ceil(box[3]*height))

    x1 = max(0, min(width-1, x1))
    y1 = max(0, min(height-1, y1))

    x2 = max(x1+1, min(width, x2))
    y2 = max(y1+1, min(height, y2))

    return x1, y1, x2, y2


def geometry_features(box, mask, distance_map):

    h, w = mask.shape

    if box is None or not mask.any():

        return {

            "available": int(mask.any()),
            "center_inside": 0.0,
            "bbox_fraction": 0.0,
            "zone_coverage": 0.0,
            "iou": 0.0,
            "center_distance": 1.0,
            "distance_support": 0.0,
            "minimum_distance": 1.0
        }

    x1,y1,x2,y2 = bbox_pixels(box,h,w)

    intersection = int(
        mask[y1:y2,x1:x2].sum()
    )

    area = (x2-x1)*(y2-y1)

    zone_area = int(mask.sum())

    cx = min(
        w-1,
        max(0,int((box[0]+box[2])*w/2))
    )

    cy = min(
        h-1,
        max(0,int((box[1]+box[3])*h/2))
    )

    diagonal = np.hypot(w,h)

    distance = float(
        distance_map[cy,cx]/diagonal
    )

    minimum = float(
        distance_map[y1:y2,x1:x2].min()
        /diagonal
    )

    return {

        "available": 1,

        "center_inside":
            float(mask[cy,cx]),

        "bbox_fraction":
            intersection/max(area,1),

        "zone_coverage":
            intersection/max(zone_area,1),

        "iou":
            intersection/max(
                area+zone_area-intersection,1
            ),

        "center_distance":
            distance,

        "distance_support":
            float(np.exp(-distance/0.05)),

        "minimum_distance":
            minimum
    }


def map_features(heatmap, mask, box):

    if heatmap is None:

        return {

            "global_energy": 0.0,
            "global_mean": 0.0,
            "local_energy": 0.0,
            "local_mean": 0.0
        }

    heatmap = np.maximum(
        heatmap.astype(float),0
    )

    h,w = heatmap.shape

    resized = np.asarray(

        Image.fromarray(
            mask.astype(np.uint8)*255
        ).resize(
            (w,h),
            Image.Resampling.NEAREST
        )

    ) > 0

    global_total = float(heatmap.sum())

    global_energy = (

        float(heatmap[resized].sum())
        /global_total

        if global_total > 0
        else 0.0
    )

    global_mean = (

        float(heatmap[resized].mean())

        if resized.any()
        else 0.0
    )

    local_energy = 0.0
    local_mean = 0.0

    if box is not None:

        x1,y1,x2,y2 = bbox_pixels(box,h,w)

        local_map = heatmap[y1:y2,x1:x2]

        local_mask = resized[y1:y2,x1:x2]

        total = float(local_map.sum())

        if total > 0:

            local_energy = (
                float(local_map[local_mask].sum())
                /total
            )

        if local_mask.any():

            local_mean = float(
                local_map[local_mask].mean()
            )

    return {

        "global_energy": global_energy,
        "global_mean": global_mean,
        "local_energy": local_energy,
        "local_mean": local_mean
    }


# ==================================================
# Build zone feature row.
#
# The function uses only supplied localization
# candidates, masks and Grad-CAM outputs.
# ==================================================

def zone_features(
    bbox,
    masks,
    distances,
    union,
    points,
    heatmaps
):

    out = {

        "bbox_available":
            int(bbox is not None),

        "anatomy_available":
            int(union.any()),

        "anatomy_bbox_fraction":0.0
    }

    if bbox is not None:

        h,w = union.shape

        x1,y1,x2,y2 = bbox_pixels(
            bbox,h,w
        )

        out["anatomy_bbox_fraction"] = float(
            union[y1:y2,x1:x2].mean()
        )

    for j, zone in enumerate(ZONES):

        prefix = zone.lower()

        geom = geometry_features(
            bbox,
            masks[j],
            distances[j]
        )

        for key,value in geom.items():

            out[f"{prefix}_{key}"] = value

        for method in CAM_METHODS:

            method_points = points[method]

            cp = f"{method.lower()}_{prefix}"

            hits = [
                point_in_mask(p,masks[j])
                for p in method_points
            ]

            out[f"{cp}_top1_inside"] = (
                float(hits[0]) if hits else 0.0
            )

            out[f"{cp}_top3_support"] = (
                float(np.mean(hits[:3]))
                if hits else 0.0
            )

            weights = np.asarray([
                1/(i+1)
                for i in range(len(hits))
            ])

            out[f"{cp}_rank_support"] = (

                float(
                    np.dot(weights,hits)/weights.sum()
                )

                if len(hits)
                else 0.0
            )

            if method in MAP_METHODS:

                mf = map_features(
                    heatmaps[method],
                    masks[j],
                    bbox
                )

                for key,value in mf.items():

                    out[f"{cp}_{key}"] = value

    return out


# ==================================================
# Load lesion-level GT boxes.
# ==================================================

gt_lookup = {}

for digest, frame in lesions.groupby("sha256"):

    gt_lookup[digest] = [

        {

            "task_id": row.task_id,

            "zone": row.manual_zone,

            "box": np.asarray([

                row.x1,row.y1,row.x2,row.y2

            ],dtype=float)
        }

        for row in frame.itertuples(index=False)
    ]


# ==================================================
# Integrate all inference outputs.
# ==================================================

image_records = []
predicted_zone_records = []
oracle_zone_records = []

detector_records = []
detector_lesion_records = []

cam_records = []
cam_lesion_records = []

anatomy_records = []

for i,row in enumerate(
    full.itertuples(index=False),1
):

    digest = row.sha256

    targets = [

        item["box"]

        for item in gt_lookup[digest]
    ]

    # Verify and load anatomy.

    ar = anat.loc[digest]

    mask_path = verify_file(
        ar.mask_path,
        ar.mask_sha256
    )

    with np.load(
        mask_path,
        allow_pickle=False
    ) as archive:

        masks = archive["masks"].copy()

        union = archive["union_mask"].copy()

    assert masks.shape[0] == 3

    assert np.array_equal(
        union,
        masks.any(axis=0)
    )

    distances = [

        distance_transform_edt(~mask)

        if mask.any()
        else None

        for mask in masks
    ]

    # Verify and load detector outputs.

    dr = det.loc[digest]

    detection = read_json(
        verify_file(
            dr.prediction_path,
            dr.prediction_sha256
        )
    )

    assert detection["sha256"] == digest

    assert detection["anatomy_mask_sha256"] == (
        ar.mask_sha256
    )

    # Verify and load Grad-CAM outputs.

    cr = cam.loc[digest]

    points_record = read_json(
        verify_file(
            cr.points_path,
            cr.points_sha256
        )
    )

    assert points_record["sha256"] == digest

    assert points_record["anatomy_mask_sha256"] == (
        ar.mask_sha256
    )

    points = {

        method:

            points_record["methods"][method]["points"]

        for method in CAM_METHODS
    }

    with np.load(

        verify_file(
            cr.heatmap_path,
            cr.heatmap_sha256
        ),

        allow_pickle=False

    ) as archive:

        heatmaps = {

            method: archive[method].copy()

            for method in MAP_METHODS
        }

    # Classifier outputs.

    classifier = {}

    for method in ["MIX_B","MIX_G"]:

        rr = cls.loc[(digest,method)]

        record = read_json(
            verify_file(
                rr.prediction_path,
                rr.prediction_sha256
            )
        )

        classifier[method] = record["prediction"]

    meta = {

        "sha256":digest,

        "source":row.source,

        "cohort":row.cohort,

        "evaluation_group":
            row.evaluation_group,

        "gt_zone":
            row.gt_zone,

        "selected_balanced":
            digest in set(balanced.sha256)
    }

    # --------------------------------------------------
    # Individual and fused detector evaluation.
    # --------------------------------------------------

    hybrid_bbox = None
    hybrid_iou = 0.0

    for group in ["individual","fused"]:

        for method,prediction in detection[group].items():

            boxes = np.asarray(
                prediction["boxes"],
                dtype=float
            ).reshape(-1,4)

            scores = np.asarray(
                prediction["scores"],
                dtype=float
            )

            order = np.argsort(
                -scores,
                kind="stable"
            )

            boxes = boxes[order]
            scores = scores[order]

            top_bbox = boxes[0] if len(boxes) else None

            top_iou = best_iou(
                top_bbox,
                targets
            )

            all_ious = [
                best_iou(box,targets)
                for box in boxes
            ]

            detector_records.append({

                **meta,

                "method":method,

                "prediction_type":group.upper(),

                "bbox_count":len(boxes),

                "top1_iou":top_iou,

                "top1_hit50":int(top_iou>=0.50),

                "top1_hit75":int(top_iou>=0.75),

                "top3_best_iou":
                    max(all_ious[:3],default=0.0),

                "top5_best_iou":
                    max(all_ious[:5],default=0.0),

                "all_best_iou":
                    max(all_ious,default=0.0),

                "top1_score":
                    float(scores[0])
                    if len(scores) else 0.0
            })

            for lesion in gt_lookup[digest]:

                lesion_iou = (

                    iou(top_bbox,lesion["box"])

                    if top_bbox is not None
                    else 0.0
                )

                detector_lesion_records.append({

                    **meta,

                    "task_id":lesion["task_id"],

                    "method":method,

                    "top1_iou":lesion_iou,

                    "top1_hit50":
                        int(lesion_iou>=0.50),

                    "top1_hit75":
                        int(lesion_iou>=0.75)
                })

            if method == "MIX_FULL_HYBRID":

                hybrid_bbox = top_bbox
                hybrid_iou = top_iou

    # --------------------------------------------------
    # Grad-CAM localization evaluation.
    # --------------------------------------------------

    for method in CAM_METHODS:

        pp = points[method]

        hits = [

            any(
                point_in_box(p,gt)
                for gt in targets
            )

            for p in pp
        ]

        cam_records.append({

            **meta,

            "method":method,

            "point_count":len(pp),

            "top1_hit":
                int(any(hits[:1])),

            "top3_hit":
                int(any(hits[:3])),

            "top5_hit":
                int(any(hits[:5]))
        })

        for lesion in gt_lookup[digest]:

            lesion_hits = [

                point_in_box(p,lesion["box"])

                for p in pp
            ]

            cam_lesion_records.append({

                **meta,

                "task_id":lesion["task_id"],

                "method":method,

                "top1_hit":
                    int(any(lesion_hits[:1])),

                "top3_hit":
                    int(any(lesion_hits[:3])),

                "top5_hit":
                    int(any(lesion_hits[:5]))
            })

    # --------------------------------------------------
    # Actual predicted localization zone features.
    # --------------------------------------------------

    features = zone_features(

        hybrid_bbox,

        masks,

        distances,

        union,

        points,

        heatmaps
    )

    predicted_zone_records.append({

        **meta,

        "localization_method":
            "MIX_FULL_HYBRID_TOP1",

        **features,

        "evaluation_top1_iou":
            hybrid_iou
    })

    # --------------------------------------------------
    # GT BBox control: one row for each lesion.
    #
    # These are oracle-control features, not inputs
    # to the deployable Fusion V6 pipeline.
    # --------------------------------------------------

    for lesion in gt_lookup[digest]:

        oracle = zone_features(

            lesion["box"],

            masks,

            distances,

            union,

            points,

            heatmaps
        )

        oracle_zone_records.append({

            **meta,

            "task_id":lesion["task_id"],

            "gt_zone":lesion["zone"],

            "localization_method":
                "GT_BBOX_ORACLE_CONTROL",

            **oracle
        })

        prefix = lesion["zone"].lower()

        anatomy_records.append({

            **meta,

            "task_id":lesion["task_id"],

            "gt_zone":lesion["zone"],

            "gt_zone_mask_present":
                oracle[f"{prefix}_available"],

            "gt_bbox_center_inside_zone":
                oracle[f"{prefix}_center_inside"],

            "gt_bbox_zone_fraction":
                oracle[f"{prefix}_bbox_fraction"],

            "gt_bbox_anatomy_fraction":
                oracle["anatomy_bbox_fraction"]
        })

    # --------------------------------------------------
    # Image-level classifier and complementary evidence.
    # --------------------------------------------------

    b = classifier["MIX_B"]
    g = classifier["MIX_G"]

    image_records.append({

        **meta,

        "cls_b_score":
            float(b["fracture_probability"]),

        "cls_b_decision":
            int(b["fracture_detected"]),

        "cls_b_disagreement":
            float(b["model_disagreement"]),

        "cls_g_score":
            float(g["fracture_probability"]),

        "cls_g_decision":
            int(g["fracture_detected"]),

        "cls_g_disagreement":
            float(g["model_disagreement"]),

        "anatomy_available":
            int(union.any()),

        "hybrid_bbox_available":
            int(hybrid_bbox is not None),

        "hybrid_top1_iou":
            hybrid_iou,

        "hybrid_hit50":
            int(hybrid_iou>=0.50),

        "hybrid_hit75":
            int(hybrid_iou>=0.75),

        "cam_a_top1_hit":
            int(any(
                point_in_box(p,gt)
                for p in points["CAM_A"][:1]
                for gt in targets
            )),

        "cam_f_top1_hit":
            int(any(
                point_in_box(p,gt)
                for p in points["CAM_F"][:1]
                for gt in targets
            )),

        "cam_g_top1_hit":
            int(any(
                point_in_box(p,gt)
                for p in points["CAM_G"][:1]
                for gt in targets
            ))
    })

    if i % 25 == 0 or i == len(full):

        print(
            f"IMAGE {i}/{len(full)}"
            f" | predicted_features={len(predicted_zone_records)}"
            f" | oracle_features={len(oracle_zone_records)}",
            flush=True
        )


# ==================================================
# Assemble and verify feature tables.
# ==================================================

images = pd.DataFrame(image_records)

predicted = pd.DataFrame(predicted_zone_records)

oracle = pd.DataFrame(oracle_zone_records)

detectors = pd.DataFrame(detector_records)

detector_lesions = pd.DataFrame(
    detector_lesion_records
)

cams = pd.DataFrame(cam_records)

cam_lesions = pd.DataFrame(
    cam_lesion_records
)

anatomy = pd.DataFrame(anatomy_records)

assert len(images) == 348
assert len(predicted) == 348
assert len(oracle) == 351

assert len(detectors) == 348*9
assert len(cams) == 348*7

assert len(detector_lesions) == 351*9
assert len(cam_lesions) == 351*7

assert len(anatomy) == 351

for frame in [

    images,predicted,oracle,
    detectors,cams,anatomy

]:

    numeric = frame.select_dtypes(
        include=[np.number]
    )

    assert np.isfinite(
        numeric.to_numpy()
    ).all()

print("\nFEATURE INTEGRITY: PASS")


# ==================================================
# Preliminary component metrics.
# ==================================================

print("\nDETECTOR LOCALIZATION - FULL348")

det_summary = detectors.groupby("method").agg(

    mean_iou=("top1_iou","mean"),

    median_iou=("top1_iou","median"),

    hit50=("top1_hit50","mean"),

    hit75=("top1_hit75","mean"),

    oracle_best_iou=("all_best_iou","mean")

)

print(
    det_summary.round(5)
    .sort_values("mean_iou",ascending=False)
    .to_string()
)

print("\nGRADCAM LOCALIZATION - FULL348")

cam_summary = cams.groupby("method").agg(

    top1=("top1_hit","mean"),

    top3=("top3_hit","mean"),

    top5=("top5_hit","mean")
)

print(
    cam_summary.round(5)
    .sort_values("top1",ascending=False)
    .to_string()
)

print("\nANATOMY GT ZONE COVERAGE - 351 LESIONS")

anatomy_summary = anatomy.groupby("gt_zone").agg(

    lesions=("task_id","size"),

    mask_present=("gt_zone_mask_present","mean"),

    center_inside=("gt_bbox_center_inside_zone","mean"),

    mean_bbox_overlap=("gt_bbox_zone_fraction","mean")
)

print(
    anatomy_summary.round(5).to_string()
)


# ==================================================
# Classifier false-negative complementary analysis.
# ==================================================

print("\nCLASSIFIER FALSE NEGATIVES BY ZONE")

fn_records = []

for method,prefix in [
    ("MIX_B","cls_b"),
    ("MIX_G","cls_g")
]:

    for zone,frame in images.groupby("gt_zone"):

        fn = frame[
            frame[f"{prefix}_decision"].eq(0)
        ]

        fn_records.append({

            "method":method,

            "zone":zone,

            "images":len(frame),

            "false_negatives":len(fn),

            "sensitivity":

                1-len(fn)/len(frame),

            "fn_detector_hit50":

                int(fn.hybrid_hit50.sum()),

            "fn_cam_a_top1_hit":

                int(fn.cam_a_top1_hit.sum()),

            "fn_cam_f_top1_hit":

                int(fn.cam_f_top1_hit.sum()),

            "fn_cam_g_top1_hit":

                int(fn.cam_g_top1_hit.sum())
        })

fn_summary = pd.DataFrame(fn_records)

print(
    fn_summary.round(5).to_string(index=False)
)

print("\nNEW_UNUSED116 CLASSIFIER COMPLEMENTARITY")

new = images[
    images.cohort.eq("NEW_UNUSED")
]

for prefix in ["cls_b","cls_g"]:

    fn = new[
        new[f"{prefix}_decision"].eq(0)
    ]

    print(

        prefix,

        "| FN:",len(fn),

        "| detector Hit50:",
        int(fn.hybrid_hit50.sum()),

        "| CAM_A Top1:",
        int(fn.cam_a_top1_hit.sum()),

        "| CAM_F Top1:",
        int(fn.cam_f_top1_hit.sum()),

        "| CAM_G Top1:",
        int(fn.cam_g_top1_hit.sum())
    )


# ==================================================
# Save artifacts.
# ==================================================

tables = {

    "image_level_features":images,

    "predicted_bbox_zone_features":predicted,

    "gt_bbox_control_features":oracle,

    "detector_image_metrics":detectors,

    "detector_lesion_metrics":detector_lesions,

    "gradcam_image_metrics":cams,

    "gradcam_lesion_metrics":cam_lesions,

    "anatomy_gt_zone_coverage":anatomy,

    "detector_summary":det_summary.reset_index(),

    "gradcam_summary":cam_summary.reset_index(),

    "anatomy_summary":anatomy_summary.reset_index(),

    "classifier_fn_summary":fn_summary
}

files = {}

for name,frame in tables.items():

    path = OUT / f"{name}.csv"

    frame.to_csv(

        path,
        index=False,
        encoding="utf-8-sig"
    )

    files[name] = entry(path)


# ==================================================
# Final summary.
# ==================================================

report = {

    "status":

        "FINAL_ZONE_FUSION_FEATURES_COMPLETE",

    "images":len(images),

    "predicted_bbox_feature_rows":len(predicted),

    "predicted_bbox_feature_columns":
        len(predicted.columns),

    "gt_bbox_control_rows":len(oracle),

    "gt_bbox_control_columns":
        len(oracle.columns),

    "detector_image_metric_rows":len(detectors),

    "detector_lesion_metric_rows":
        len(detector_lesions),

    "gradcam_image_metric_rows":len(cams),

    "gradcam_lesion_metric_rows":len(cam_lesions),

    "anatomy_lesion_metric_rows":len(anatomy),

    "resolved_mura_patient_images":resolved,

    "evaluation_groups":
        int(images.evaluation_group.nunique()),

    "classifier_b_false_negatives":

        int(images.cls_b_decision.eq(0).sum()),

    "classifier_g_false_negatives":

        int(images.cls_g_decision.eq(0).sum()),

    "numeric_features_finite":True,

    "primary_localization_method":

        "MIX_FULL_HYBRID_TOP1",

    "gt_bbox_oracle_stored_separately":True,

    "model_inference_repeated":False,

    "model_weights_modified":False,

    "classifier_thresholds_optimized":False,

    "zone_algorithm_optimized":False,

    "protected_test_images_used":False,

    "medical_expert_verification_confirmed":False,

    "complete_model_eligibility_verified":False,

    "cohort_report":entry(cohort_path),

    "inference_reports":inference_reports,

    "files":files,

    "runtime_seconds":time.perf_counter()-START
}

(OUT / "final_zone_features_report.json").write_text(

    json.dumps(
        report,
        indent=2,
        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key:value

    for key,value in report.items()

    if not isinstance(value,dict)

},indent=2))

print("\nRESULTS:",OUT)

