import ast
import gc
import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from gradcam_mix_metrics import (
    evaluate_heatmap,
    extract_peaks,
    point_inside_boxes,
    distance_to_boxes,
    distance_to_centers,
    boxes_to_mask
)

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"

FUSION = RESULTS / "fusion_v6"
FINAL = FUSION / "final_component"

TEST = FUSION / "final_test_evaluation/TEST_EXTENSION/TEST_EXTENSION289"

EVAL = TEST / "gradcam_evaluation"
PREP = TEST / "gradcam_preparation"
DET = TEST / "detector_mix_cached_evaluation"

OUT = TEST / "gradcam_final_metrics"
CACHE = OUT / "case_metrics"

for path in [OUT, CACHE]:
    path.mkdir(parents=True, exist_ok=True)

PRIMARY = "CAM_A"

N_BOOTSTRAP = 5000
SEED = 20261217

START = time.perf_counter()

FROZEN_METHODS = [
    "CAM_A", "CAM_B", "CAM_C", "CAM_D",
    "CAM_E", "CAM_F", "CAM_G"
]

RAW_METHODS = {
    "CAM_A_RAW": "CAM_A",
    "CAM_B_RAW": "CAM_B",
    "CAM_C_RAW": "CAM_C",
    "CAM_D_RAW": "CAM_D",
    "CAM_E_RAW": "CAM_E"
}

CONTROL_METHODS = [
    "UNIFORM",
    "ANATOMY_DISTANCE",
    "ANATOMY_SOFT"
]

print("=" * 75)
print("TEST289 - FINAL GRAD-CAM LOCALIZATION METRICS")
print("=" * 75)


def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def entry(path):

    path = Path(path).resolve()

    return {
        "path": str(path),
        "sha256": sha(path)
    }


def verify(item):

    path = Path(item["path"])

    assert path.is_file(), path
    assert sha(path) == item["sha256"], path

    return path


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def save_json(path, data):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(

        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ),

        encoding="utf-8"
    )

    temporary.replace(path)


def save_csv(frame, name):

    path = OUT / f"{name}.csv"

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    frame.to_csv(
        temporary,
        index=False,
        encoding="utf-8-sig"
    )

    temporary.replace(path)

    return entry(path)


def unpack(value, archive):

    if isinstance(value, dict):

        if "__npz_array__" in value:

            return archive[value["__npz_array__"]]

        return {
            k: unpack(v, archive)
            for k, v in value.items()
        }

    if isinstance(value, list):

        return [
            unpack(v, archive)
            for v in value
        ]

    return value


# ==================================================
# 1. Verify complete Fusion V6 freeze.
# ==================================================

lock_path = FINAL / "fusion_v6_FROZEN.json"
lock = read_json(lock_path)

assert lock["status"] == "FULL_FUSION_V6_FROZEN"


def verify_frozen():

    assert sha(lock_path) == (

        FINAL / "fusion_v6_FROZEN.sha256"

    ).read_text(
        encoding="utf-8-sig"
    ).split()[0]

    verify(lock["configuration"])
    verify(lock["source_code"])

    for component in lock["frozen_components"].values():

        for item in component.values():

            verify(item)

    for item in lock["algorithm_dependencies"].values():

        verify(item)

    for item in lock["model_artifacts"].values():

        verify(item)


verify_frozen()

print("Full Fusion V6 FROZEN: PASS")


# ==================================================
# 2. Verify completed Grad-CAM inference.
# ==================================================

report_path = EVAL / "gradcam_inference_report.json"
report = read_json(report_path)

assert report["status"] == (
    "TEST289_GRADCAM_INFERENCE_COMPLETE"
)

assert report["individual_heatmaps"] == 43350
assert report["frozen_method_results"] == 2023

assert not report["parameter_optimization"]
assert not report["test_based_model_selection"]

for item in report["outputs"].values():

    verify(item)

manifest_path = verify(
    report["evaluation_manifest"]
)

manifest = pd.read_csv(
    manifest_path,
    keep_default_na=False
).sort_values("sha256").reset_index(drop=True)

cache_registry = pd.read_csv(

    verify(
        report["outputs"]["cache_registry"]
    ),

    keep_default_na=False
)

assert len(manifest) == 289
assert len(cache_registry) == 289

assert manifest.sha256.is_unique
assert cache_registry.sha256.is_unique

assert manifest.label.sum() == 63

assert manifest.bbox_count.sum() == 66

manifest = manifest.merge(

    cache_registry,

    on="sha256",

    how="left",

    validate="one_to_one"
)

prep = read_json(
    PREP / "test289_gradcam_preparation_report.json"
)

assert prep["status"] == "TEST289_GRADCAM_INPUTS_READY"

assert prep["test515_schema_compatible"]

assert prep["manifest_sha256"] == sha(manifest_path)

assert prep["fusion_lock_sha256"] == sha(lock_path)

original_manifest_path = (
    FUSION / "final_test_evaluation/TEST_EXTENSION"
    / "TEST_EXTENSION289_preparation"
    / "TEST_EXTENSION289_preliminary_manifest.csv"
)

original_manifest = pd.read_csv(
    original_manifest_path,
    keep_default_na=False
)

assert len(original_manifest) == 289
assert original_manifest.sha256.is_unique

assert set(manifest.sha256) == set(
    original_manifest.sha256
)

assert set(manifest.sha256) == set(
    cache_registry.sha256
)

protected = pd.read_csv(
    verify(lock["protected_test_registry"]),
    dtype=str
)

protected_ids = set(
    original_manifest.sha256
)

assert set(manifest.sha256) == protected_ids

print("TEST289 dataset identity: PASS")

print("Completed Grad-CAM inference: PASS")
print("Existing heatmap cache files: 289")


# ==================================================
# 3. Verify original metric implementation.
# ==================================================

metric_path = EXP / "gradcam_mix_metrics.py"

cam_config_path = verify(

    lock["frozen_components"]["GRADCAM"]["configuration"]
)

cam_config = read_json(cam_config_path)

MODEL_IDS = list(cam_config["models"])

assert len(MODEL_IDS) == 10

metric_contract = {

    "metric_source_sha256": sha(metric_path),

    "inference_report_sha256": sha(report_path),

    "manifest_sha256": sha(manifest_path),

    "frozen_lock_sha256": sha(lock_path),

    "evaluation_script_sha256": sha(Path(__file__)),

    "peak_minimum_distance": 0.05
}

print("Original Grad-CAM metric module: LOADED")


# ==================================================
# 4. Load previously measured detector outputs.
# ==================================================

detector_report_path = DET / "reconstruction_report.json"

detector_report = read_json(detector_report_path)

detector_candidates_path = DET / "candidate_predictions.csv"

detector_cases_path = DET / "case_predictions.csv"

detector_candidates = pd.read_csv(
    detector_candidates_path
)

detector_cases = pd.read_csv(
    detector_cases_path
)

detector_input_hashes = {
    detector_report_path: sha(detector_report_path),
    detector_candidates_path: sha(detector_candidates_path),
    detector_cases_path: sha(detector_cases_path)
}

primary_detector = detector_cases[
    detector_cases.method.eq("MIX_FULL_HYBRID")
].copy().set_index("sha256")

assert len(primary_detector) == 289
assert primary_detector.index.is_unique

assert set(primary_detector.index) == set(
    manifest.sha256
)

assert primary_detector.provenance.eq(
    "CACHED_COMPONENT_RECONSTRUCTION"
).all()

primary_candidates = detector_candidates[
    detector_candidates.method.eq("MIX_FULL_HYBRID")
].sort_values(["sha256", "rank"])

assert len(primary_candidates) == 2707

assert set(primary_candidates.sha256).issubset(
    set(manifest.sha256)
)

assert not primary_candidates.duplicated(
    ["sha256", "rank"]
).any()

detector_boxes = {
    digest:
        group[["x1", "y1", "x2", "y2"]]
        .to_numpy(dtype=float)
    for digest, group in primary_candidates.groupby("sha256")
}

for digest, record in primary_detector.iterrows():

    assert int(record.candidate_count) == len(
        detector_boxes.get(
            digest,
            np.empty((0, 4))
        )
    )

gt_records = []

for row in manifest.itertuples(index=False):

    boxes = json.loads(row.gt_boxes_xywh)

    assert len(boxes) == int(row.bbox_count)

    for cx, cy, w, h in boxes:

        assert w > 0 and h > 0

        gt_records.append({
            "sha256": row.sha256,
            "x1": cx - w / 2,
            "y1": cy - h / 2,
            "x2": cx + w / 2,
            "y2": cy + h / 2
        })

gt_frame = pd.DataFrame(gt_records)

assert len(gt_frame) == 66
assert gt_frame.sha256.nunique() == 63

ground_truth = {
    digest:
        group[["x1", "y1", "x2", "y2"]]
        .to_numpy(dtype=float)
    for digest, group in gt_frame.groupby("sha256")
}

positive_ids = set(
    manifest.loc[
        manifest.label.eq(1),
        "sha256"
    ]
)

assert set(ground_truth) == positive_ids

assert primary_detector.loc[
    list(positive_ids),
    "top1_hit50"
].astype(float).sum() == 34

print("Ground truth boxes: 66")
print("Reconstructed HYBRID candidates: 2707")
print("Detector Hit@50 reproduction: PASS")

print("Existing detector outputs: PASS")


# ==================================================
# 5. Original point-based metric implementation.
# ==================================================

def evaluate_points(points, boxes):

    hits = [

        point_inside_boxes(

            (float(p["x"]), float(p["y"])),

            boxes
        )

        for p in points
    ]

    return {

        "top1_hit": int(any(hits[:1])),

        "top3_hit": int(any(hits[:3])),

        "top5_hit": int(any(hits[:5])),

        "top10_hit": int(any(hits[:10])),

        "pool_oracle_hit": int(any(hits)),

        "candidate_count": len(points)
    }


def point_in_anatomy(point, mask):

    if point is None or not mask.any():

        return np.nan

    height, width = mask.shape

    x = min(
        width-1,
        max(0, int(point[0]*width))
    )

    y = min(
        height-1,
        max(0, int(point[1]*height))
    )

    return int(mask[y, x])


def evaluate_map(heatmap, boxes, anatomy, gt_mask):

    heatmap = np.asarray(heatmap)

    assert heatmap.shape == (256, 256)

    assert np.isfinite(heatmap).all()

    assert heatmap.min() >= 0

    measured = evaluate_heatmap(

        heatmap,

        boxes,

        anatomy_mask=anatomy,

        minimum_peak_distance=0.05,

        gt_mask=gt_mask
    )

    points = extract_peaks(

        heatmap,

        k=5,

        minimum_distance=0.05
    )

    return measured, points


# ==================================================
# 6. Case-level metrics.
# ==================================================

def measure_case(
    row,
    name,
    family,
    heatmap,
    points,
    boxes,
    anatomy,
    gt_mask,
    det_boxes
):

    is_positive = bool(row.label)

    if heatmap is not None:

        measured, extracted_points = evaluate_map(

            heatmap,
            boxes,
            anatomy,
            gt_mask
        )

        if points is None:

            points = extracted_points

        else:

            # Frozen saved points must reproduce
            # original heatmap metric coordinates.

            assert len(points) == len(extracted_points)

            for a, b in zip(points, extracted_points):

                assert abs(a["x"] - b["x"]) < 1e-10
                assert abs(a["y"] - b["y"]) < 1e-10

        measured["top10_hit"] = np.nan

        measured["pool_oracle_hit"] = np.nan

        measured["candidate_count"] = len(points)

    else:

        assert points is not None

        measured = evaluate_points(
            points,
            boxes
        )

        measured.update({

            "empty_map": np.nan,

            "peak_count": len(points),

            "energy_inside_gt": np.nan,

            "gt_area_fraction":
                float(gt_mask.mean()),

            "energy_enrichment": np.nan,

            "pixel_ap": np.nan,

            "anatomy_energy": np.nan,

            "map_mean": np.nan,

            "map_max": np.nan,

            "anatomy_available": bool(anatomy.any())
        })

    point = (

        (
            float(points[0]["x"]),
            float(points[0]["y"])
        )

        if points else None
    )

    measured["peak_x"] = (
        point[0] if point else np.nan
    )

    measured["peak_y"] = (
        point[1] if point else np.nan
    )

    measured["distance_to_gt"] = (
        distance_to_boxes(point, boxes)
    )

    measured["distance_to_gt_center"] = (
        distance_to_centers(point, boxes)
    )

    detector_top1 = det_boxes[:1]

    agreement = evaluate_points(

        points,

        detector_top1
    )

    detector_record = primary_detector.loc[row.sha256]

    if not is_positive:

        for field in [

            "top1_hit",
            "top3_hit",
            "top5_hit",
            "top10_hit",
            "pool_oracle_hit",
            "energy_inside_gt",
            "energy_enrichment",
            "distance_to_gt",
            "distance_to_gt_center",
            "pixel_ap"
        ]:

            measured[field] = np.nan

    result = {

        "sha256": row.sha256,

        "label": int(row.label),

        "source": row.source,

        "patient_group": row.patient_group,

        "method": name,

        "family": family,

        "heatmap_available":
            heatmap is not None,

        "classifier_prediction":
            int(row.classifier_prediction),

        "classifier_false_negative":
            bool(row.classifier_false_negative),

        "detector_top1_iou":
            detector_record.top1_iou,

        "detector_top1_hit50":
            detector_record.top1_hit50,

        "detector_candidate_count":
            int(detector_record.candidate_count),

        "cam_detector_top1_agreement":
            agreement["top1_hit"]
            if len(detector_top1) else np.nan,

        "cam_detector_top3_agreement":
            agreement["top3_hit"]
            if len(detector_top1) else np.nan,

        "cam_detector_top5_agreement":
            agreement["top5_hit"]
            if len(detector_top1) else np.nan,

        "top1_inside_anatomy":
            point_in_anatomy(point, anatomy),

        **measured
    }

    return result


# ==================================================
# 7. Resume-safe cached metric evaluation.
# ==================================================

all_frames = []

new_cases = 0
cached_cases = 0

expected_methods = None

for index, row in enumerate(

    manifest.itertuples(index=False), 1
):

    case_path = CACHE / f"{row.sha256}.csv"

    metadata_path = CACHE / f"{row.sha256}.json"

    frame = None

    if case_path.exists() and metadata_path.exists():

        try:

            saved = read_json(metadata_path)

            assert saved["metric_contract"] == metric_contract

            assert saved["sha256"] == row.sha256

            assert saved["array_sha256"] == row.array_sha256

            assert saved["csv_sha256"] == sha(case_path)

            frame = pd.read_csv(case_path)

            assert len(frame) == 165

            assert frame.method.is_unique

            assert frame.sha256.eq(row.sha256).all()

            cached_cases += 1

        except Exception:

            frame = None

    if frame is None:

        assert sha(row.metadata_path) == row.metadata_sha256

        assert sha(row.array_path) == row.array_sha256

        metadata = read_json(row.metadata_path)

        assert metadata["sha256"] == row.sha256

        assert metadata["array_sha256"] == row.array_sha256

        assert metadata["label"] == row.label

        boxes = ground_truth.get(

            row.sha256,

            np.empty((0, 4))
        )

        assert len(boxes) == row.bbox_count

        det_boxes = detector_boxes.get(

            row.sha256,

            np.empty((0, 4))
        )

        gt_mask = boxes_to_mask(

            boxes,

            (256, 256)
        )

        records = []

        with np.load(

            row.array_path,

            allow_pickle=False

        ) as archive:

            anatomy = unpack(

                metadata["anatomy_features"],

                archive
            )

            union = anatomy["union_mask"].astype(bool)

            assert union.shape == (256, 256)

            assert bool(union.any()) == bool(
                row.anatomy_available
            )

            # --------------------------------------
            # 150 individual model/layer/CAM variants
            # --------------------------------------

            for model_id in MODEL_IDS:

                maps = metadata["individual"][
                    model_id
                ]["maps"]

                assert len(maps) == 15

                for configuration, reference in maps.items():

                    heatmap = unpack(
                        reference,
                        archive
                    )

                    name = (
                        model_id + "|||" + configuration
                    )

                    measured = measure_case(

                        row,

                        name,

                        "INDIVIDUAL_MAP",

                        heatmap,

                        None,

                        boxes,

                        union,

                        gt_mask,

                        det_boxes
                    )

                    measured["model_id"] = model_id

                    measured["cam_algorithm"] = (
                        configuration.split("__", 1)[1]
                    )

                    measured["layer"] = (
                        configuration.split("__", 1)[0]
                    )

                    records.append(measured)

            # --------------------------------------
            # Seven original frozen methods
            # --------------------------------------

            methods = unpack(

                metadata["methods"],

                archive
            )

            for method in FROZEN_METHODS:

                original = methods[method]

                records.append(

                    measure_case(

                        row,

                        method,

                        "FROZEN_CAM_METHOD",

                        original["heatmap"],

                        original["points"],

                        boxes,

                        union,

                        gt_mask,

                        det_boxes
                    )
                )

            # --------------------------------------
            # Direct raw-before-anatomy controls
            # --------------------------------------

            for name, method in RAW_METHODS.items():

                original = methods[method]

                if method == "CAM_D":

                    heatmap = None

                    points = original["raw_points"]

                else:

                    heatmap = original["raw_heatmap"]

                    assert heatmap is not None

                    points = None

                records.append(

                    measure_case(

                        row,

                        name,

                        "RAW_ANATOMY_ABLATION",

                        heatmap,

                        points,

                        boxes,

                        union,

                        gt_mask,

                        det_boxes
                    )
                )

            # --------------------------------------
            # Anatomy-only and uniform controls
            # --------------------------------------

            controls = {

                "UNIFORM":

                    np.ones(
                        (256, 256),
                        dtype=np.float32
                    ),

                "ANATOMY_DISTANCE":

                    anatomy["distance_inside_normalized"],

                "ANATOMY_SOFT":

                    anatomy["soft_anatomy"]
            }

            for name, heatmap in controls.items():

                records.append(

                    measure_case(

                        row,

                        name,

                        "ANATOMY_CONTROL",

                        heatmap,

                        None,

                        boxes,

                        union,

                        gt_mask,

                        det_boxes
                    )
                )

        frame = pd.DataFrame(records)

        assert len(frame) == 165

        assert frame.method.is_unique

        temporary = case_path.with_suffix(".csv.tmp")

        frame.to_csv(

            temporary,

            index=False,

            encoding="utf-8-sig"
        )

        temporary.replace(case_path)

        save_json(

            metadata_path,

            {

                "sha256": row.sha256,

                "metric_contract": metric_contract,

                "array_sha256": row.array_sha256,

                "csv_sha256": sha(case_path),

                "methods": len(frame)
            }
        )

        new_cases += 1

    current_methods = set(frame.method)

    if expected_methods is None:

        expected_methods = current_methods

    else:

        assert current_methods == expected_methods

    all_frames.append(frame)

    if index % 25 == 0 or index == 289:

        print(

            f"IMAGE {index}/289"

            f" | new={new_cases}"

            f" | cached={cached_cases}"

            f" | metric_rows={index*165}",

            flush=True
        )

    gc.collect()


# ==================================================
# 8. Combine all measured methods.
# ==================================================

cases = pd.concat(

    all_frames,

    ignore_index=True
)

assert len(cases) == 289*165

assert cases.method.nunique() == 165

assert not cases.duplicated([

    "sha256", "method"

]).any()

assert cases.groupby("method").size().eq(289).all()

outputs = {

    "all_case_metrics":

        save_csv(cases, "all_gradcam_case_metrics")
}

print("\nALL CASE METRICS COMPLETE")
print("Methods:", cases.method.nunique())
print("Case metric rows:", len(cases))


# ==================================================
# 9. TEST289 / TEST514 summary.
# ==================================================

METRIC_COLUMNS = [

    "top1_hit",

    "top3_hit",

    "top5_hit",

    "top10_hit",

    "pool_oracle_hit",

    "energy_inside_gt",

    "energy_enrichment",

    "pixel_ap",

    "distance_to_gt",

    "distance_to_gt_center",

    "anatomy_energy",

    "empty_map",

    "top1_inside_anatomy",

    "cam_detector_top1_agreement",

    "cam_detector_top3_agreement",

    "cam_detector_top5_agreement",

    "candidate_count"
]


def summarize(group):

    positive = group[group.label.eq(1)]

    negative = group[group.label.eq(0)]

    result = {

        "images": len(group),

        "positive_images": len(positive),

        "negative_images": len(negative),

        "heatmap_images":
            int(group.heatmap_available.sum())
    }

    for metric in METRIC_COLUMNS:

        result[metric] = positive[metric].mean()

        result[metric + "_valid_n"] = int(

            positive[metric].notna().sum()
        )

    for metric in [

        "anatomy_energy",

        "empty_map",

        "top1_inside_anatomy",

        "candidate_count",

        "cam_detector_top1_agreement"
    ]:

        result["negative_" + metric] = (

            negative[metric].mean()
        )

        result["negative_" + metric + "_valid_n"] = int(

            negative[metric].notna().sum()
        )

    return result


summary_records = []
source_records = []

for dataset, subset in [("TEST289", cases)]:

    for (method, family), group in subset.groupby(

        ["method", "family"]
    ):

        summary_records.append({

            "dataset": dataset,

            "method": method,

            "family": family,

            **summarize(group)
        })

        for source, source_group in group.groupby("source"):

            source_records.append({

                "dataset": dataset,

                "method": method,

                "family": family,

                "source": source,

                **summarize(source_group)
            })

summary = pd.DataFrame(summary_records)

source_summary = pd.DataFrame(source_records)

assert len(summary) == 165

outputs["method_summary"] = save_csv(

    summary,

    "all_165_gradcam_method_summary"
)

outputs["source_specific_summary"] = save_csv(

    source_summary,

    "source_specific_gradcam_summary"
)

full = summary[summary.dataset.eq("TEST289")]

selected = full[

    full.family.ne("INDIVIDUAL_MAP")
]

print("\nTEST289 - FROZEN, RAW AND ANATOMY CONTROL METHODS")

print(

    selected[[

        "method",

        "top1_hit",

        "top3_hit",

        "top5_hit",

        "top10_hit",

        "pixel_ap",

        "energy_inside_gt",

        "distance_to_gt"

    ]].sort_values(

        "top1_hit",

        ascending=False

    ).round(5).to_string(index=False)
)


# ==================================================
# 10. Individual algorithm and layer comparison.
#
# Descriptive comparison only.
# No selection of new frozen methods.
# ==================================================

individual = cases[

    cases.family.eq("INDIVIDUAL_MAP")

    & cases.label.eq(1)
].copy()

algorithm_summary = individual.groupby(

    "cam_algorithm"

).agg(

    image_map_rows=("sha256", "count"),

    top1=("top1_hit", "mean"),

    top3=("top3_hit", "mean"),

    top5=("top5_hit", "mean"),

    pixel_ap=("pixel_ap", "mean"),

    energy_inside_gt=("energy_inside_gt", "mean"),

    anatomy_energy=("anatomy_energy", "mean"),

    empty_rate=("empty_map", "mean")

).reset_index()

layer_summary = individual.groupby(

    ["cam_algorithm", "layer"]

).agg(

    image_map_rows=("sha256", "count"),

    top1=("top1_hit", "mean"),

    top3=("top3_hit", "mean"),

    top5=("top5_hit", "mean"),

    pixel_ap=("pixel_ap", "mean"),

    energy_inside_gt=("energy_inside_gt", "mean")

).reset_index()

model_summary = individual.groupby(

    "model_id"

).agg(

    image_map_rows=("sha256", "count"),

    top1=("top1_hit", "mean"),

    top3=("top3_hit", "mean"),

    top5=("top5_hit", "mean"),

    pixel_ap=("pixel_ap", "mean"),

    energy_inside_gt=("energy_inside_gt", "mean")

).reset_index()

outputs["individual_algorithm_summary"] = save_csv(

    algorithm_summary,

    "individual_cam_algorithm_summary"
)

outputs["individual_layer_summary"] = save_csv(

    layer_summary,

    "individual_cam_layer_summary"
)

outputs["individual_model_summary"] = save_csv(

    model_summary,

    "individual_cam_model_summary"
)

print("\nTEST289 - INDIVIDUAL CAM ALGORITHMS")

print(

    algorithm_summary.round(5).to_string(index=False)
)


# ==================================================
# 11. Direct anatomy ablation.
# ==================================================

ablation_records = []

for dataset in ["TEST289"]:

    indexed = summary[

        summary.dataset.eq(dataset)

    ].set_index("method")

    for raw, corrected in RAW_METHODS.items():

        for metric in [

            "top1_hit",

            "top3_hit",

            "top5_hit",

            "pixel_ap",

            "energy_inside_gt",

            "distance_to_gt"
        ]:

            a = indexed.loc[raw, metric]

            b = indexed.loc[corrected, metric]

            ablation_records.append({

                "dataset": dataset,

                "raw_method": raw,

                "corrected_method": corrected,

                "metric": metric,

                "raw_value": a,

                "corrected_value": b,

                "corrected_minus_raw": b-a
            })

ablation = pd.DataFrame(ablation_records)

outputs["direct_anatomy_ablation"] = save_csv(

    ablation,

    "direct_anatomy_correction_ablation"
)

print("\nTEST289 - DIRECT ANATOMY EFFECT TOP1")

print(

    ablation[

        ablation.dataset.eq("TEST289")

        & ablation.metric.eq("top1_hit")

    ].round(5).to_string(index=False)
)


# ==================================================
# 12. CAM and detector complementarity.
# ==================================================

positive = cases[

    cases.label.eq(1)

    & cases.method.isin(FROZEN_METHODS)

].copy()

positive["both_hit"] = (

    positive.top1_hit.eq(1)

    & positive.detector_top1_hit50.eq(1)
)

positive["cam_only_hit"] = (

    positive.top1_hit.eq(1)

    & positive.detector_top1_hit50.eq(0)
)

positive["detector_only_hit"] = (

    positive.top1_hit.eq(0)

    & positive.detector_top1_hit50.eq(1)
)

positive["neither_hit"] = (

    positive.top1_hit.eq(0)

    & positive.detector_top1_hit50.eq(0)
)

complementarity = positive.groupby("method").agg(

    images=("sha256", "count"),

    both_hit=("both_hit", "sum"),

    cam_only_hit=("cam_only_hit", "sum"),

    detector_only_hit=("detector_only_hit", "sum"),

    neither_hit=("neither_hit", "sum")

).reset_index()

assert (

    complementarity.both_hit

    + complementarity.cam_only_hit

    + complementarity.detector_only_hit

    + complementarity.neither_hit

).eq(63).all()

outputs["cam_detector_complementarity"] = save_csv(

    complementarity,

    "cam_detector_complementarity"
)

outputs["cam_detector_case_analysis"] = save_csv(

    positive,

    "cam_detector_case_analysis"
)

print("\nCAM - DETECTOR COMPLEMENTARITY")

print(complementarity.to_string(index=False))


# ==================================================
# 13. Classifier false-negative complementarity.
# ==================================================

fn = positive[

    positive.classifier_false_negative

].copy()

assert len(fn) == int(manifest.classifier_false_negative.sum()) * len(FROZEN_METHODS)

fn_summary = fn.groupby("method").agg(

    classifier_false_negatives=("sha256", "count"),

    cam_top1_hits=("top1_hit", "sum"),

    cam_top3_hits=("top3_hit", "sum"),

    cam_top5_hits=("top5_hit", "sum"),

    detector_top1_hits=("detector_top1_hit50", "sum"),

    both_hit=("both_hit", "sum"),

    cam_only_hit=("cam_only_hit", "sum"),

    detector_only_hit=("detector_only_hit", "sum"),

    neither_hit=("neither_hit", "sum"),

    mean_energy_inside_gt=("energy_inside_gt", "mean")

).reset_index()

outputs["classifier_fn_cases"] = save_csv(

    fn,

    "gradcam_classifier_false_negative_cases"
)

outputs["classifier_fn_summary"] = save_csv(

    fn_summary,

    "gradcam_classifier_fn_complementarity"
)

print("\nMIX_B FALSE NEGATIVES - CAM COMPLEMENTARITY")

print(fn_summary.round(5).to_string(index=False))


# ==================================================
# 14. TEST514 sensitivity analysis not applicable.

# 15. Paired patient-group bootstrap.
# ==================================================

positive_manifest = manifest[

    manifest.label.eq(1)

].copy().reset_index(drop=True)

assert len(positive_manifest) == 63

digests = positive_manifest.sha256.tolist()

patients = positive_manifest.patient_group.astype(str)

unknown = patients.str.strip().str.lower().isin([

    "", "unknown", "none", "nan", "n/a"
])

group_ids = np.where(

    unknown,

    "UNKNOWN_IMAGE:" + positive_manifest.sha256,

    positive_manifest.source.astype(str) + ":" + patients
)

BOOT_METRICS = [

    "top1_hit",

    "top3_hit",

    "top5_hit",

    "pixel_ap",

    "energy_inside_gt"
]

COMPARISONS = [

    ("CAM_A", "CAM_B"),

    ("CAM_A", "CAM_C"),

    ("CAM_A", "CAM_D"),

    ("CAM_A", "CAM_E"),

    ("CAM_A", "CAM_F"),

    ("CAM_A", "CAM_G"),

    ("CAM_A", "CAM_A_RAW"),

    ("CAM_A", "ANATOMY_DISTANCE"),

    ("CAM_A", "ANATOMY_SOFT"),

    ("CAM_A", "UNIFORM"),

    ("CAM_B", "CAM_B_RAW"),

    ("CAM_C", "CAM_C_RAW"),

    ("CAM_D", "CAM_D_RAW"),

    ("CAM_E", "CAM_E_RAW")
]

bootstrap_methods = sorted({

    method

    for pair in COMPARISONS

    for method in pair
})

bootstrap_data = {}

for method in bootstrap_methods:

    frame = cases[

        cases.method.eq(method)

        & cases.label.eq(1)

    ].set_index("sha256").loc[digests]

    bootstrap_data[method] = {

        metric: frame[metric].to_numpy(dtype=float)

        for metric in BOOT_METRICS
    }

populations = {
    "TEST289_ALL_POSITIVE":
        np.ones(len(digests), dtype=bool),

    "TEST289_KNOWN_PATIENTS":
        ~unknown.to_numpy()
}

bootstrap_records = []

for pop_index, (population, mask) in enumerate(

    populations.items()
):

    print("\nBOOTSTRAP POPULATION:", population)

    indices = np.flatnonzero(mask)

    groups = sorted(

        set(group_ids[indices])
    )

    group_index = {

        group: i

        for i, group in enumerate(groups)
    }

    positions = np.asarray([

        group_index[group_ids[i]]

        for i in indices

    ], dtype=np.int64)

    rng = np.random.default_rng(

        SEED + pop_index
    )

    n_groups = len(groups)

    assert n_groups > 0

    sampled = rng.integers(

        0,

        n_groups,

        size=(N_BOOTSTRAP, n_groups)
    )

    counts = np.zeros(

        (N_BOOTSTRAP, len(digests)),

        dtype=np.int16
    )

    for iteration in range(N_BOOTSTRAP):

        multiplicity = np.bincount(

            sampled[iteration],

            minlength=n_groups
        )

        counts[iteration, indices] = (

            multiplicity[positions]
        )

    np.savez_compressed(

        OUT / f"bootstrap_counts_{population}.npz",

        counts=counts,

        sha256=np.asarray(digests),

        groups=np.asarray(group_ids, dtype=str)
    )

    for primary, comparator in COMPARISONS:

        for metric in BOOT_METRICS:

            a = bootstrap_data[primary][metric]

            b = bootstrap_data[comparator][metric]

            valid = (

                mask

                & np.isfinite(a)

                & np.isfinite(b)
            )

            if not valid.any():

                continue

            differences = np.where(

                valid,

                a-b,

                0.0
            )

            denominator = counts @ valid.astype(float)

            numerator = counts @ differences

            sampled_delta = np.divide(

                numerator,

                denominator,

                out=np.full(N_BOOTSTRAP, np.nan),

                where=denominator>0
            )

            finite = sampled_delta[

                np.isfinite(sampled_delta)
            ]

            if not len(finite):

                continue

            lower, upper = np.quantile(

                finite,

                [0.025, 0.975]
            )

            point = float(

                (a[valid]-b[valid]).mean()
            )

            bootstrap_records.append({

                "population": population,

                "primary": primary,

                "comparator": comparator,

                "metric": metric,

                "paired_images": int(valid.sum()),

                "patient_or_image_groups": n_groups,

                "bootstrap_iterations": len(finite),

                "difference": point,

                "ci95_lower": float(lower),

                "ci95_upper": float(upper),

                "bootstrap_positive_fraction":

                    float((finite>0).mean()),

                "ci_excludes_zero":

                    bool(lower>0 or upper<0)
            })

bootstrap = pd.DataFrame(bootstrap_records)

outputs["paired_bootstrap"] = save_csv(

    bootstrap,

    "paired_gradcam_patient_bootstrap"
)

for path in OUT.glob("bootstrap_counts_*.npz"):

    outputs[path.stem] = entry(path)

print("\nCAM_A - PAIRED BOOTSTRAP TOP1")

print(

    bootstrap[

        bootstrap.population.eq("TEST289_ALL_POSITIVE")

        & bootstrap.primary.eq(PRIMARY)

        & bootstrap.metric.eq("top1_hit")

    ][[

        "comparator",

        "paired_images",

        "difference",

        "ci95_lower",

        "ci95_upper",

        "ci_excludes_zero"

    ]].round(5).to_string(index=False)
)


# ==================================================
# 16. Missing anatomy analysis.
# ==================================================

missing_anatomy = cases[

    cases.method.isin(FROZEN_METHODS)

    & cases.anatomy_available.eq(False)
]

outputs["missing_anatomy_cases"] = save_csv(

    missing_anatomy,

    "missing_anatomy_gradcam_cases"
)


# ==================================================
# 17. Final integrity verification.
# ==================================================

verify_frozen()

for item in report["outputs"].values():

    verify(item)

for path, expected_hash in detector_input_hashes.items():

    assert sha(path) == expected_hash, path

print("Reconstructed detector inputs unchanged: PASS")

print("\nPOST-TEST FROZEN INTEGRITY: PASS")

final_report = {

    "status":

        "TEST289_FINAL_GRADCAM_METRICS_COMPLETE",

    "test289_images": 289,

    "positive_images": 63,

    "negative_images": 226,

    "ground_truth_boxes": 66,

    "individual_models": 10,

    "individual_cam_configurations": 150,

    "frozen_cam_methods": 7,

    "direct_raw_ablation_methods": 5,

    "anatomy_control_methods": 3,

    "total_methods": 165,

    "individual_heatmaps_reused": 43350,

    "case_metric_rows": len(cases),

    "new_cases_evaluated": new_cases,

    "verified_cached_cases": cached_cases,

    "method_summary_rows": len(summary),

    "source_summary_rows": len(source_summary),

    "bootstrap_iterations": N_BOOTSTRAP,

    "bootstrap_populations": len(populations),

    "bootstrap_comparison_rows": len(bootstrap),

    "positive_images_unknown_patient_identity":

        int(unknown.sum()),

    "classifier_false_negatives": 13,

    "primary_method": PRIMARY,

    "pixel_ap_ground_truth":

        "BOUNDING_BOX_REGION_NOT_PIXEL_FRACTURE_MASK",

    "distance_units":

        "NORMALIZED_IMAGE_COORDINATES",

    "candidate_pool_heatmap_metrics_applied": False,

    "multiple_comparison_adjustment": False,

    "automatic_diagnostic_override": False,

    "all_2910_candidate_configurations_reoptimized": False,

    "new_gpu_inference": False,

    "new_model_training": False,

    "parameter_optimization": False,

    "test_based_model_selection": False,

    "frozen_integrity_verified": True,

    "original_results_modified": False,

    "detector_prediction_provenance":
        "CACHED_COMPONENT_RECONSTRUCTION",

    "detector_predictions_identical_to_live":
        False,

    "detector_input_files": {
        str(path): expected_hash
        for path, expected_hash
        in detector_input_hashes.items()
    },

    "ground_truth_source":
        "VERIFIED_TEST289_GRADCAM_MANIFEST",

    "metric_source": entry(metric_path),

    "original_inference_report": entry(report_path),

    "fusion_frozen_lock": entry(lock_path),

    "outputs": outputs,

    "runtime_seconds": time.perf_counter()-START
}

save_json(

    OUT / "final_gradcam_metrics_report.json",

    final_report
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in final_report.items()

    if not isinstance(value, dict)

}, indent=2))

print("\nRESULTS:", OUT)

