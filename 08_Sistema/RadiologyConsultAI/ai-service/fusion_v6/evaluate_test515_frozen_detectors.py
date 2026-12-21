import gc
import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from detector_mix_final import DetectorMIX
from anatomy_mix_final import AnatomyMIX

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"
FUSION = RESULTS / "fusion_v6"
FINAL = FUSION / "final_component"

TEST = FUSION / "final_test_evaluation/TEST515"

PREP = TEST / "detector_preparation"

OUT = TEST / "detector_evaluation"
CACHE = OUT / "case_predictions"
ANATOMY = OUT / "anatomy_cache"

for path in [OUT, CACHE, ANATOMY]:
    path.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()
DEVICE = "cuda:0"

print("=" * 75)
print("TEST515 - FROZEN DETECTOR AND ANATOMY MIX EVALUATION")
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


def json_safe(value):

    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())

    if isinstance(value, np.generic):
        return json_safe(value.item())

    if isinstance(value, torch.Tensor):
        return json_safe(
            value.detach().cpu().numpy()
        )

    if isinstance(value, dict):
        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (tuple, list)):
        return [json_safe(v) for v in value]

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, float):
        return value if np.isfinite(value) else None

    return value


def save_json(path, data):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            json_safe(data),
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


# ==================================================
# 1. Verify complete Fusion V6 freeze.
# ==================================================

lock_path = FINAL / "fusion_v6_FROZEN.json"
lock = read_json(lock_path)

assert lock["status"] == "FULL_FUSION_V6_FROZEN"

assert sha(lock_path) == (
    FINAL / "fusion_v6_FROZEN.sha256"
).read_text(encoding="utf-8-sig").split()[0]


def verify_frozen():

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
# 2. Verify TEST515 detection annotations.
# ==================================================

prep_path = PREP / "test515_detector_preparation_report.json"

prep = read_json(prep_path)

assert prep["status"] == "TEST515_DETECTOR_INPUTS_READY"

assert prep["annotation_differences"] == 0

assert prep["all_original_image_bytes_match"]

manifest_path = verify(prep["v5_manifest"])

manifest = pd.read_csv(
    manifest_path,
    keep_default_na=False
)

assert len(manifest) == 515
assert manifest.sha256.is_unique

assert manifest.label.sum() == 255
assert manifest.bbox_count.sum() == 260

assert manifest.label.eq(0).sum() == 260

assert set(manifest.sha256) == set(

    pd.read_csv(
        verify(prep["v4_manifest"])
    ).sha256
)

protected = pd.read_csv(
    verify(lock["protected_test_registry"]),
    dtype=str
)

protected_ids = set(

    protected.loc[
        protected.test_set.eq("TEST515"),
        "sha256"
    ]
)

assert set(manifest.sha256) == protected_ids

for row in manifest.itertuples(index=False):

    assert sha(row.image_path) == row.image_file_sha256
    assert sha(row.label_path) == row.label_sha256
    assert row.image_file_sha256 == row.sha256

DUPLICATE_SHA = prep["known_duplicate_sha256"]

print("TEST515 images and annotations: PASS")

print("Ground-truth bounding boxes:", 260)


# ==================================================
# 3. Load classifier predictions for complementarity.
# ==================================================

classifier_report_path = (

    TEST / "classifier_evaluation_complete"
    / "complete_classifier_evaluation_report.json"
)

classifier_report = read_json(
    classifier_report_path
)

assert classifier_report["status"] == (
    "TEST515_ALL_CLASSIFIERS_EVALUATION_COMPLETE"
)

classifier_predictions = pd.read_csv(

    verify(
        classifier_report["outputs"]["all_predictions"]
    )
)

primary_classifier = classifier_predictions[

    classifier_predictions.model_id.eq("MIX_B")

].set_index("sha256")

assert len(primary_classifier) == 515

assert primary_classifier.sha256.is_unique if "sha256" in primary_classifier.columns else primary_classifier.index.is_unique

assert set(primary_classifier.index) == protected_ids

classifier_fn = set(

    primary_classifier[
        primary_classifier.label.eq(1)
        & primary_classifier.prediction.eq(0)
    ].index
)

assert len(classifier_fn) == 20

print("MIX_B cached classifier predictions: PASS")
print("MIX_B false negatives:", len(classifier_fn))


# ==================================================
# 4. Load original frozen components.
# ==================================================

detector_config_path = verify(

    lock["frozen_components"]["DETECTOR"]["configuration"]
)

anatomy_config_path = verify(

    lock["frozen_components"]["ANATOMY"]["configuration"]
)

detector_config = read_json(detector_config_path)

MODEL_IDS = list(detector_config["models"])
METHOD_IDS = list(detector_config["methods"])

ALL_METHODS = MODEL_IDS + METHOD_IDS

assert len(MODEL_IDS) == 4
assert len(METHOD_IDS) == 5

assert detector_config["default_method"] == (
    "MIX_FULL_HYBRID"
)

assert torch.cuda.is_available()

torch.cuda.init()
torch.cuda.set_device(0)

probe = torch.zeros(1, device=DEVICE)
torch.cuda.synchronize()

del probe
torch.cuda.empty_cache()

torch.cuda.reset_peak_memory_stats(
    torch.device(DEVICE)
)

print("\nGPU:", torch.cuda.get_device_name(0))

detector = DetectorMIX(

    method="MIX_FULL_HYBRID",

    device=DEVICE,

    verify_hashes=True,

    config_path=detector_config_path
)

anatomy = AnatomyMIX(

    config_path=anatomy_config_path,

    device=0,

    verify_hashes=True
)

print("Frozen individual detectors:", MODEL_IDS)
print("Frozen MIX methods:", METHOD_IDS)

# Cache identity includes the original frozen configuration,
# source scripts, manifest and inference environment.

cache_identity = {

    "fusion_lock_sha256": sha(lock_path),

    "manifest_sha256": sha(manifest_path),

    "detector_config_sha256":
        sha(detector_config_path),

    "anatomy_config_sha256":
        sha(anatomy_config_path),

    "evaluation_script_sha256":
        sha(Path(__file__)),

    "torch_version": torch.__version__,

    "cuda_version": torch.version.cuda,

    "gpu": torch.cuda.get_device_name(0)
}


# ==================================================
# 5. Warm-up using VALID only.
# ==================================================

validation_prep = read_json(

    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

valid = pd.read_csv(

    verify(validation_prep["validation_manifest"])
)

warmup_path = valid.iloc[0].image_path

assert sha(warmup_path) == valid.iloc[0].sha256

assert valid.iloc[0].sha256 not in set(
    protected.sha256
)

warmup_anatomy = anatomy.predict(

    str(warmup_path),

    method="MIX_E"
)

warmup_detector = detector.predict_individual(

    str(warmup_path),

    members=MODEL_IDS
)

for method in METHOD_IDS:

    detector.fuse_cached(

        warmup_detector,

        warmup_anatomy["image_shape"],

        method=method,

        anatomy_result=warmup_anatomy,

        return_individual=False,

        return_cluster_members=False
    )

del warmup_anatomy, warmup_detector

print("VALID-only GPU warm-up: PASS")

torch.cuda.reset_peak_memory_stats(
    torch.device(DEVICE)
)


# ==================================================
# 6. Bounding-box helper functions.
# ==================================================

def xywh_to_xyxy(boxes):

    boxes = np.asarray(
        boxes, dtype=np.float64
    ).reshape(-1,4)

    result = boxes.copy()

    if len(boxes):

        result[:,0] = boxes[:,0] - boxes[:,2]/2
        result[:,1] = boxes[:,1] - boxes[:,3]/2
        result[:,2] = boxes[:,0] + boxes[:,2]/2
        result[:,3] = boxes[:,1] + boxes[:,3]/2

    return np.clip(result, 0, 1)


def iou_matrix(a,b):

    a = np.asarray(a,dtype=float).reshape(-1,4)
    b = np.asarray(b,dtype=float).reshape(-1,4)

    if not len(a) or not len(b):

        return np.zeros((len(a),len(b)))

    left_top = np.maximum(
        a[:,None,:2],
        b[None,:,:2]
    )

    right_bottom = np.minimum(
        a[:,None,2:],
        b[None,:,2:]
    )

    dimensions = np.maximum(
        right_bottom-left_top,0
    )

    intersection = (
        dimensions[:,:,0]
        * dimensions[:,:,1]
    )

    area_a = np.prod(
        np.maximum(a[:,2:]-a[:,:2],0),
        axis=1
    )

    area_b = np.prod(
        np.maximum(b[:,2:]-b[:,:2],0),
        axis=1
    )

    union = (
        area_a[:,None]
        + area_b[None,:]
        - intersection
    )

    return np.divide(

        intersection,

        union,

        out=np.zeros_like(intersection),

        where=union>0
    )


def extract_prediction(data):

    boxes = np.asarray(
        data["boxes"],
        dtype=np.float64
    ).reshape(-1,4)

    scores = np.asarray(
        data["scores"],
        dtype=np.float64
    ).reshape(-1)

    assert len(boxes) == len(scores)

    assert np.isfinite(boxes).all()
    assert np.isfinite(scores).all()

    assert ((scores >= 0) & (scores <= 1)).all()

    if len(boxes):

        assert (boxes[:,2:] >= boxes[:,:2]).all()

        assert (
            (boxes >= -1e-6)
            & (boxes <= 1+1e-6)
        ).all()

    order = np.argsort(
        -scores,
        kind="stable"
    )

    return {

        "boxes": np.clip(
            boxes[order],0,1
        ).tolist(),

        "scores": scores[order].tolist()
    }


# ==================================================
# 7. Resume-safe case cache.
# ==================================================

def load_cached(row):

    path = CACHE / f"{row.sha256}.json"

    mask_path = ANATOMY / f"{row.sha256}.npz"

    if not path.exists() or not mask_path.exists():
        return None

    try:

        data = read_json(path)

        assert data["cache_identity"] == cache_identity

        assert data["sha256"] == row.sha256

        assert data["label_sha256"] == row.label_sha256

        assert data["anatomy_sha256"] == sha(mask_path)

        assert set(data["predictions"]) == set(ALL_METHODS)

        assert data["image_shape"] == [
            int(row.height),int(row.width)
        ]

        for prediction in data["predictions"].values():
            extract_prediction(prediction)

        return data

    except Exception as exc:

        print(
            "Cache regeneration required:",
            row.sha256[:12],
            repr(exc)
        )

        return None


# ==================================================
# 8. TEST515 inference.
# ==================================================

case_results = []

new_cases = 0
cached_cases = 0

for index,row in enumerate(
    manifest.itertuples(index=False),1
):

    existing = load_cached(row)

    if existing is not None:

        case_results.append(existing)
        cached_cases += 1

    else:

        start_case = time.perf_counter()

        image_path = str(row.image_path)

        # Anatomy is evaluated independently of
        # the classifier decision.

        torch.cuda.synchronize()

        t0 = time.perf_counter()

        anatomy_result = anatomy.predict(

            image_path,

            method="MIX_E",

            return_individual=False
        )

        torch.cuda.synchronize()

        anatomy_ms = (
            time.perf_counter()-t0
        )*1000

        masks = np.asarray(
            anatomy_result["masks"],
            dtype=bool
        )

        assert masks.shape == (
            3,int(row.height),int(row.width)
        )

        mask_path = ANATOMY / f"{row.sha256}.npz"

        temporary = ANATOMY / f"{row.sha256}.tmp.npz"

        np.savez_compressed(

            temporary,

            masks=masks.astype(np.uint8),

            union_mask=masks.any(axis=0).astype(np.uint8),

            image_shape=np.asarray(
                masks.shape[1:],
                dtype=np.int32
            )
        )

        temporary.replace(mask_path)

        individual = detector.predict_individual(

            image_path,

            members=MODEL_IDS
        )

        assert set(individual) == set(MODEL_IDS)

        predictions = {}

        for model_id,data in individual.items():

            prediction = extract_prediction(data)

            prediction.update({

                "method_type": "INDIVIDUAL",

                "inference_ms":
                    float(data["inference_ms"]),

                "fusion_ms": 0.0,

                "anatomy_ms": 0.0
            })

            predictions[model_id] = prediction

        for method in METHOD_IDS:

            result = detector.fuse_cached(

                individual,

                (int(row.height),int(row.width)),

                method=method,

                anatomy_result=anatomy_result,

                return_individual=False,

                return_cluster_members=True
            )

            prediction = extract_prediction(
                result["fused_predictions"]
            )

            cfg = detector_config["methods"][method]

            member_ms = sum(

                float(individual[m]["inference_ms"])

                for m in cfg["members"]
            )

            uses_anatomy = bool(

                cfg["pre_anatomy"]

                or cfg["post_anatomy"]
            )

            prediction.update({

                "method_type": "FROZEN_MIX",

                "inference_ms": member_ms,

                "fusion_ms":
                    float(result["fusion_ms"]),

                "anatomy_ms":
                    anatomy_ms if uses_anatomy else 0.0,

                "clusters":
                    result["fused_predictions"].get(
                        "clusters",[]
                    )
            })

            predictions[method] = prediction

        assert len(predictions) == 9

        gt = xywh_to_xyxy(
            json.loads(row.gt_boxes_xywh)
        )

        assert len(gt) == row.bbox_count

        classifier = primary_classifier.loc[row.sha256]

        data = {

            "cache_identity": cache_identity,

            "sha256": row.sha256,

            "label_sha256": row.label_sha256,

            "anatomy_sha256": sha(mask_path),

            "image_shape": [
                int(row.height),int(row.width)
            ],

            "label": int(row.label),

            "source": row.source,

            "patient_group": row.patient_group,

            "ground_truth_boxes": gt.tolist(),

            "classifier_prediction":
                int(classifier.prediction),

            "classifier_probability":
                float(classifier.probability),

            "anatomy_available":
                bool(anatomy_result["anatomy_available"]),

            "anatomy_ms": anatomy_ms,

            "predictions": predictions,

            "case_total_ms":
                (time.perf_counter()-start_case)*1000
        }

        save_json(

            CACHE / f"{row.sha256}.json",

            data
        )

        case_results.append(data)
        new_cases += 1

        del anatomy_result, masks, individual

    if index % 25 == 0 or index == 515:

        print(

            f"IMAGE {index}/515"

            f" | new={new_cases}"

            f" | cached={cached_cases}"

            f" | methods=9",

            flush=True
        )

assert len(case_results) == 515

print("\nINFERENCE COMPLETE")

print("New cases:", new_cases)
print("Cached cases:", cached_cases)


# ==================================================
# 9. Save candidate and case-level predictions.
# ==================================================

case_records = []
candidate_records = []
ground_truth_records = []

for case in case_results:

    gt = np.asarray(
        case["ground_truth_boxes"],
        dtype=float
    ).reshape(-1,4)

    for gt_index,box in enumerate(gt):

        ground_truth_records.append({

            "sha256": case["sha256"],

            "gt_index": gt_index,

            "source": case["source"],

            "x1": box[0],
            "y1": box[1],
            "x2": box[2],
            "y2": box[3]
        })

    for method,prediction in case["predictions"].items():

        boxes = np.asarray(
            prediction["boxes"],
            dtype=float
        ).reshape(-1,4)

        scores = np.asarray(
            prediction["scores"],
            dtype=float
        )

        overlaps = iou_matrix(boxes,gt)

        is_positive = bool(case["label"])

        def top_k_iou(k):

            if not is_positive:
                return np.nan

            if not overlaps.size:
                return 0.0

            return float(overlaps[:k].max())

        top1 = top_k_iou(1)
        top3 = top_k_iou(3)
        top5 = top_k_iou(5)
        oracle = top_k_iou(len(boxes))

        case_records.append({

            "sha256": case["sha256"],

            "method": method,

            "method_type":
                prediction["method_type"],

            "label": case["label"],

            "source": case["source"],

            "patient_group":
                case["patient_group"],

            "gt_bbox_count": len(gt),

            "candidate_count": len(boxes),

            "maximum_score":
                float(scores.max()) if len(scores) else 0.0,

            "top1_iou": top1,

            "top3_oracle_iou": top3,

            "top5_oracle_iou": top5,

            "all_candidate_oracle_iou": oracle,

            "top1_hit50":
                int(top1>=0.5) if is_positive else np.nan,

            "top1_hit75":
                int(top1>=0.75) if is_positive else np.nan,

            "top3_hit50":
                int(top3>=0.5) if is_positive else np.nan,

            "top5_hit50":
                int(top5>=0.5) if is_positive else np.nan,

            "oracle_hit50":
                int(oracle>=0.5) if is_positive else np.nan,

            "classifier_prediction":
                case["classifier_prediction"],

            "classifier_probability":
                case["classifier_probability"],

            "anatomy_available":
                case["anatomy_available"],

            "inference_ms":
                prediction["inference_ms"],

            "fusion_ms":
                prediction["fusion_ms"],

            "anatomy_ms":
                prediction["anatomy_ms"],

            "estimated_total_component_ms": (

                prediction["inference_ms"]

                + prediction["fusion_ms"]

                + prediction["anatomy_ms"]
            )
        })

        for rank,(box,score) in enumerate(
            zip(boxes,scores),1
        ):

            candidate_records.append({

                "sha256": case["sha256"],

                "method": method,

                "rank": rank,

                "label": case["label"],

                "source": case["source"],

                "score": float(score),

                "x1": box[0],
                "y1": box[1],
                "x2": box[2],
                "y2": box[3],

                "max_gt_iou": (

                    float(overlaps[rank-1].max())

                    if len(gt) else np.nan
                )
            })

cases = pd.DataFrame(case_records)

candidates = pd.DataFrame(candidate_records)

ground_truth = pd.DataFrame(ground_truth_records)

assert len(cases) == 4635
assert len(ground_truth) == 260

assert not cases.duplicated([
    "sha256","method"
]).any()

outputs = {

    "case_predictions":
        save_csv(cases,"case_predictions"),

    "candidate_predictions":
        save_csv(candidates,"candidate_predictions"),

    "ground_truth":
        save_csv(ground_truth,"ground_truth_boxes")
}


# ==================================================
# 10. Preliminary localization metrics.
#
# AP and per-lesion one-to-one matching will be
# evaluated using the shared detector metric module.
# ==================================================

summary_records = []

for dataset,subset in [

    ("TEST515",cases),

    (
        "TEST514",

        cases[cases.sha256.ne(DUPLICATE_SHA)]
    )
]:

    for method,group in subset.groupby("method"):

        positive = group[group.label.eq(1)]
        negative = group[group.label.eq(0)]

        summary_records.append({

            "dataset": dataset,

            "method": method,

            "images": len(group),

            "positive_images": len(positive),

            "negative_images": len(negative),

            "gt_boxes": int(group.gt_bbox_count.sum()),

            "mean_top1_iou":
                positive.top1_iou.mean(),

            "top1_hit50":
                positive.top1_hit50.mean(),

            "top1_hit75":
                positive.top1_hit75.mean(),

            "top3_hit50":
                positive.top3_hit50.mean(),

            "top5_hit50":
                positive.top5_hit50.mean(),

            "oracle_hit50":
                positive.oracle_hit50.mean(),

            "mean_oracle_iou":
                positive.all_candidate_oracle_iou.mean(),

            "negative_candidate_presence":
                negative.candidate_count.gt(0).mean(),

            "mean_candidate_count":
                group.candidate_count.mean(),

            "mean_component_ms":
                group.estimated_total_component_ms.mean()
        })

summary = pd.DataFrame(summary_records)

outputs["preliminary_summary"] = save_csv(

    summary,

    "preliminary_localization_summary"
)

print("\nTEST515 - PRELIMINARY LOCALIZATION RESULTS")

print(

    summary[summary.dataset.eq("TEST515")][[

        "method",

        "mean_top1_iou",

        "top1_hit50",

        "top1_hit75",

        "top3_hit50",

        "top5_hit50",

        "oracle_hit50",

        "mean_component_ms"

    ]].sort_values(

        "mean_top1_iou",ascending=False

    ).round(5).to_string(index=False)
)


# ==================================================
# 11. Classifier false-negative complementarity.
#
# This measures localization evidence only.
# No automatic diagnosis override is performed.
# ==================================================

fn_cases = cases[

    cases.sha256.isin(classifier_fn)
]

fn_summary = fn_cases.groupby("method").agg(

    classifier_false_negatives=("sha256","count"),

    mean_top1_iou=("top1_iou","mean"),

    localized_top1_hit50=("top1_hit50","sum"),

    localized_top1_hit75=("top1_hit75","sum"),

    localized_top3_hit50=("top3_hit50","sum"),

    localized_top5_hit50=("top5_hit50","sum"),

    localized_oracle_hit50=("oracle_hit50","sum")

).reset_index()

outputs["classifier_fn_cases"] = save_csv(

    fn_cases,

    "classifier_false_negative_cases"
)

outputs["classifier_fn_summary"] = save_csv(

    fn_summary,

    "classifier_false_negative_complementarity"
)

print("\nMIX_B FALSE NEGATIVES - DETECTOR COMPLEMENTARITY")

print(

    fn_summary.round(5).to_string(index=False)
)


# ==================================================
# 12. Cache registry and final verification.
# ==================================================

cache_records = []

for row in manifest.itertuples(index=False):

    prediction_path = CACHE / f"{row.sha256}.json"

    anatomy_path = ANATOMY / f"{row.sha256}.npz"

    cache_records.append({

        "sha256": row.sha256,

        "prediction_path": str(prediction_path),

        "prediction_sha256": sha(prediction_path),

        "anatomy_path": str(anatomy_path),

        "anatomy_sha256": sha(anatomy_path)
    })

outputs["cache_registry"] = save_csv(

    pd.DataFrame(cache_records),

    "inference_cache_registry"
)

verify_frozen()

print("\nPOST-TEST FROZEN INTEGRITY: PASS")

report = {

    "status": "TEST515_FROZEN_DETECTOR_INFERENCE_COMPLETE",

    "test515_images": 515,

    "test514_images": 514,

    "positive_images": 255,

    "negative_images": 260,

    "ground_truth_boxes": 260,

    "individual_detectors": 4,

    "frozen_mix_methods": 5,

    "total_methods": 9,

    "case_prediction_rows": len(cases),

    "candidate_prediction_rows": len(candidates),

    "anatomy_cache_files": 515,

    "new_cases_evaluated": new_cases,

    "verified_cached_cases": cached_cases,

    "classifier_false_negatives": 20,

    "primary_method": "MIX_FULL_HYBRID",

    "primary_anatomy_method": "MIX_E",

    "classifier_hard_gate_applied": False,

    "automatic_diagnostic_override": False,

    "historical_detectors_evaluated": False,

    "full_ap_evaluation_completed": False,

    "test514_reinference_performed": False,

    "model_training": False,

    "parameter_optimization": False,

    "test_based_model_selection": False,

    "frozen_integrity_verified": True,

    "peak_gpu_allocated_gb":
        torch.cuda.max_memory_allocated(0)/1024**3,

    "peak_gpu_reserved_gb":
        torch.cuda.max_memory_reserved(0)/1024**3,

    "fusion_frozen_lock": entry(lock_path),

    "detection_manifest": entry(manifest_path),

    "outputs": outputs,

    "runtime_seconds": time.perf_counter()-START
}

save_json(

    OUT / "frozen_detector_inference_report.json",

    report
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key:value

    for key,value in report.items()

    if not isinstance(value,dict)

},indent=2))

print("\nRESULTS:",OUT)

detector.close()

if hasattr(anatomy,"close"):
    anatomy.close()

gc.collect()
torch.cuda.empty_cache()

