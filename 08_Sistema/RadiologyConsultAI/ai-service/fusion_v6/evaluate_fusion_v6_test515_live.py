import ast
import argparse
import hashlib
import json
import os
import time

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score,
    balanced_accuracy_score, matthews_corrcoef,
    roc_auc_score, average_precision_score,
    brier_score_loss
)

import fusion_v6_final as runtime

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"
FUSION = RESULTS / "fusion_v6"
FINAL = FUSION / "final_component"

TEST = FUSION / "final_test_evaluation/TEST515"
PREP = TEST / "end_to_end_preparation"
OUT = TEST / "live_evaluation"

CACHE = OUT / "case_predictions"
ARRAYS = OUT / "case_arrays"

DEVICE = "cuda:0"

ZONES = ["Proximal", "Shaft", "Distal"]
FINAL_CLASSES = ["No fracture"] + ZONES

parser = argparse.ArgumentParser()

mode = parser.add_mutually_exclusive_group(required=True)
mode.add_argument("--prepare", action="store_true")
mode.add_argument("--run-exploratory", action="store_true")

args = parser.parse_args()
START = time.perf_counter()

# ==================================================
# 1. REUSE ORIGINAL TEST212 FUNCTIONS
# ==================================================

original_script = EXP / "evaluate_fusion_v6_test212_live.py"

tree = ast.parse(
    original_script.read_text(encoding="utf-8-sig")
)

required = {
    "sha", "entry", "verify",
    "read_json", "save_json",
    "verify_frozen", "validate_result",
    "binary_metrics"
}

nodes = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in required
]

assert {node.name for node in nodes} == required

exec(
    compile(
        ast.Module(body=nodes, type_ignores=[]),
        str(original_script),
        "exec"
    ),
    globals()
)

print("=" * 80)
print("TEST515 - FULL FUSION V6 END-TO-END")
print("=" * 80)

print("Original TEST212 functions reused:", len(nodes))

# ==================================================
# 2. VERIFY FROZEN FUSION
# ==================================================

lock_path = FINAL / "fusion_v6_FROZEN.json"
lock = read_json(lock_path)

assert lock["status"] == "FULL_FUSION_V6_FROZEN"

assert sha(lock_path) == (
    "8f3071e3c20c5986842101ad81cd50c7d"
    "3102152d73abb6ad9c2adc6422937d1"
)

verify_frozen()

config_path = verify(lock["configuration"])
runtime_path = verify(lock["source_code"])

assert sha(Path(runtime.__file__)) == sha(runtime_path)

assert sha(config_path) == (
    "7dc52f5eac67b828adc1a1645bf71869c"
    "058cf982e41c3a48c4161b0d8adbdd4"
)

config = read_json(config_path)

assert config["version"] == "6.0"
assert config["diagnosis"]["primary_method"] == "MIX_B"
assert config["diagnosis"]["threshold"] == 0.56

assert config["localization"]["primary_method"] == "MIX_FULL_HYBRID"
assert config["anatomy"]["method"] == "MIX_E"
assert config["gradcam"]["primary_method"] == "CAM_A"
assert config["zone_fusion"]["primary_method"] == "Z08_FULL_EQUAL"

assert not config["diagnosis"]["detector_override_enabled"]
assert not config["diagnosis"]["gradcam_override_enabled"]
assert not config["diagnosis"]["classifier_hard_execution_gate"]

print("Frozen Fusion V6: PASS")

# ==================================================
# 3. VERIFY TEST515 MANIFEST
# ==================================================

manifest_path = PREP / "test515_end_to_end_manifest.csv"
bbox_path = PREP / "test515_lesion_annotations.csv"
prep_path = PREP / "preparation_report.json"

preparation = read_json(prep_path)

assert preparation["status"] == "READY_FOR_PROTOCOL_FREEZE"
assert not preparation["orientation_issues"]

assert sha(manifest_path) == preparation["output_manifest_sha256"]
assert sha(bbox_path) == preparation["lesion_annotations_sha256"]

for path, expected_hash in preparation["input_artifacts"].items():
    assert sha(Path(path)) == expected_hash

manifest = pd.read_csv(
    manifest_path,
    keep_default_na=False
).sort_values("sha256").reset_index(drop=True)

assert len(manifest) == 515
assert manifest.sha256.is_unique
assert manifest.label.eq(1).sum() == 255
assert manifest.label.eq(0).sum() == 260
assert manifest.bbox_count.sum() == 260
assert manifest.exif_orientation.eq(1).all()

manifest["excluded_from_TEST514"] = (
    manifest.excluded_from_TEST514.astype(str)
    .str.lower().isin(["true", "1"])
)

assert manifest.excluded_from_TEST514.sum() == 1

manifest["zone_gt_available"] = (
    manifest.zone_gt_available.astype(str)
    .str.lower().isin(["true", "1"])
)

assert not manifest.loc[
    manifest.label.eq(1), "zone_gt_available"
].any()

image_artifacts = []
label_artifacts = []

for row in manifest.itertuples(index=False):

    assert sha(Path(row.image_path)) == row.sha256
    assert sha(Path(row.original_image_path)) == row.sha256
    assert sha(Path(row.label_path)) == row.label_sha256

    image_artifacts.append({
        "path": str(row.image_path),
        "sha256": row.sha256
    })

    label_artifacts.append({
        "path": str(row.label_path),
        "sha256": row.label_sha256
    })

print("TEST515 images and annotations: PASS")

protected = pd.read_csv(
    verify(lock["protected_test_registry"]),
    dtype=str,
    keep_default_na=False
)

protected_overlap = len(
    set(manifest.sha256) & set(protected.sha256)
)

print("Protected registry membership:", protected_overlap)

# TEST515 is a historical protected evaluation set.
# Membership itself is not a training-overlap finding.

# ==================================================
# 4. FREEZE EVALUATION PROTOCOL
# ==================================================

protocol_path = TEST / "TEST515_END_TO_END_PROTOCOL.json"
protocol_hash_path = TEST / "TEST515_END_TO_END_PROTOCOL.sha256"

protocol_data = {
    "status": "EXPLORATORY_PROTOCOL_FROZEN",
    "dataset": "TEST515",
    "evaluation_type": "RETROSPECTIVE_END_TO_END",
    "images": 515,
    "positive_images": 255,
    "negative_images": 260,
    "fracture_boxes": 260,

    "fusion_lock": entry(lock_path),
    "configuration": entry(config_path),
    "runtime": entry(runtime_path),
    "original_evaluation_script": entry(original_script),
    "evaluation_script": entry(Path(__file__)),
    "evaluation_manifest": entry(manifest_path),
    "fracture_annotations": entry(bbox_path),
    "preparation_report": entry(prep_path),

    "image_artifacts": image_artifacts,
    "label_artifacts": label_artifacts,

    "classifier": "MIX_B",
    "classification_threshold": 0.56,
    "detector": "MIX_FULL_HYBRID",
    "anatomy": "MIX_E",
    "gradcam": "CAM_A",
    "zone_fusion": "Z08_FULL_EQUAL",

    "bbox_evaluation": "TOP1_MAX_IOU_OVER_GT_BOXES",
    "iou_thresholds": [0.5, 0.75],
    "missing_bbox_iou": 0.0,

    "positive_zone_ground_truth_verified": 0,
    "automatic_zone_annotations_used_as_gt": False,

    "test514_subset_predefined": True,
    "complete_independence_verified": False,
    "clinical_validation_completed": False,

    "new_model_training_allowed": False,
    "parameter_optimization_allowed": False,
    "test_based_model_selection_allowed": False,

    "limitations": [
        "Historical component evaluation results are already known.",
        "Complete patient and transformed duplicate independence is not established.",
        "Positive anatomical zone annotations are not independently verified.",
        "Localization is evaluated against existing dataset annotations.",
        "Results are retrospective, not clinical validation."
    ]
}

if args.prepare:

    if protocol_path.exists():

        existing = read_json(protocol_path)
        existing.pop("created_utc", None)

        assert existing == protocol_data

        assert sha(protocol_path) == (
            protocol_hash_path.read_text(
                encoding="utf-8-sig"
            ).split()[0]
        )

    else:

        protocol_data["created_utc"] = (
            datetime.now(timezone.utc).isoformat()
        )

        save_json(protocol_path, protocol_data)

        protocol_hash_path.write_text(
            sha(protocol_path) + "\n",
            encoding="utf-8"
        )

    verify_frozen()

    print("\nTEST515 PROTOCOL FROZEN: PASS")

    print(json.dumps({
        "status": "TEST515_PROTOCOL_FROZEN",
        "images": 515,
        "positive_images": 255,
        "negative_images": 260,
        "lesions": 260,
        "protocol_sha256": sha(protocol_path),
        "model_inference_performed": False,
        "fusion_configuration_modified": False
    }, indent=2))

    raise SystemExit(0)

assert protocol_path.is_file()
assert protocol_hash_path.is_file()

assert sha(protocol_path) == (
    protocol_hash_path.read_text(
        encoding="utf-8-sig"
    ).split()[0]
)

existing = read_json(protocol_path)
existing.pop("created_utc", None)

assert existing == protocol_data

print("Evaluation protocol: PASS")

# ==================================================
# 5. INITIALIZE EXACT ORIGINAL RUNTIME
# ==================================================

OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
ARRAYS.mkdir(parents=True, exist_ok=True)

assert torch.cuda.is_available()

torch.cuda.init()
torch.cuda.set_device(0)

print("\nGPU:", torch.cuda.get_device_name(0))

initialization_start = time.perf_counter()

fusion = runtime.FusionV6(
    config_path=config_path,
    device=DEVICE,
    verify_hashes=True,
    load_models=True
)

torch.cuda.synchronize()

initialization_ms = (
    time.perf_counter() - initialization_start
) * 1000

print("Full Fusion V6 initialized: PASS")

# ==================================================
# 6. VALID-ONLY WARM-UP
# ==================================================

validation_prep = read_json(
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

valid = pd.read_csv(
    verify(validation_prep["validation_manifest"]),
    keep_default_na=False
)

eligible = valid[
    ~valid.sha256.isin(
        set(protected.sha256) | set(manifest.sha256)
    )
]

assert len(eligible) > 0

warmup = eligible.iloc[0]

assert sha(Path(warmup.image_path)) == warmup.sha256

warmup_start = time.perf_counter()

warmup_result = fusion.predict(
    str(warmup.image_path),
    return_arrays=True
)

torch.cuda.synchronize()

validate_result(warmup_result)

warmup_ms = (
    time.perf_counter() - warmup_start
) * 1000

del warmup_result

torch.cuda.reset_peak_memory_stats(0)

print("VALID-only warm-up: PASS")

cache_identity = {
    "protocol_sha256": sha(protocol_path),
    "fusion_lock_sha256": sha(lock_path),
    "configuration_sha256": sha(config_path),
    "runtime_sha256": sha(runtime_path),
    "manifest_sha256": sha(manifest_path),
    "evaluation_script_sha256": sha(Path(__file__)),
    "torch_version": str(torch.__version__),
    "cuda_version": str(torch.version.cuda),
    "gpu": torch.cuda.get_device_name(0),
    "inference_mode": "LIVE_FULL_FUSION_V6_PREDICT"
}

# ==================================================
# 7. LOCALIZATION METRICS
# ==================================================

def bbox_iou(a, b):

    if a is None:
        return 0.0

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2-x1) * max(0, y2-y1)

    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])

    union = area_a + area_b - intersection

    return float(intersection / union) if union > 0 else 0.0

def point_inside(point, boxes):

    x = float(point["x"])
    y = float(point["y"])

    assert 0 <= x <= 1
    assert 0 <= y <= 1

    return any(
        b["xyxy"][0] <= x <= b["xyxy"][2]
        and b["xyxy"][1] <= y <= b["xyxy"][3]
        for b in boxes
    )

# ==================================================
# 8. ACTUAL LIVE INFERENCE
# ==================================================

records = []
lesions = []

new_cases = 0
cached_cases = 0

print("\nSTARTING TEST515 END-TO-END INFERENCE")

for index, row in enumerate(
    manifest.itertuples(index=False), 1
):

    assert sha(Path(row.image_path)) == row.sha256

    metadata_path = CACHE / f"{row.sha256}.json"
    arrays_path = ARRAYS / f"{row.sha256}.npz"

    if metadata_path.exists():

        data = read_json(metadata_path)

        assert data["cache_identity"] == cache_identity
        assert data["sha256"] == row.sha256
        assert data["test_id"] == row.test_id
        assert data["arrays_sha256"] == sha(arrays_path)

        result = data["prediction"]

        validate_result(result)

        wall_ms = float(data["wall_ms"])

        cached_cases += 1

    else:

        torch.cuda.synchronize()

        case_start = time.perf_counter()

        # Only the image is passed to the frozen runtime.

        result = fusion.predict(
            str(row.image_path),
            return_arrays=True
        )

        torch.cuda.synchronize()

        wall_ms = (
            time.perf_counter() - case_start
        ) * 1000

        validate_result(result)

        arrays = result.pop("arrays")

        masks = np.asarray(
            arrays["anatomy_masks"], dtype=bool
        )

        union = np.asarray(
            arrays["anatomy_union"], dtype=bool
        )

        assert masks.ndim == 3
        assert masks.shape[0] == 3
        assert union.shape == masks.shape[1:]
        assert np.array_equal(masks.any(axis=0), union)

        assert bool(union.any()) == bool(
            result["anatomy_available"]
        )

        stored = {
            "anatomy_masks": masks,
            "anatomy_union": union
        }

        heatmap = arrays["gradcam_heatmap"]

        if heatmap is not None:

            heatmap = np.asarray(heatmap)

            assert heatmap.shape == (256, 256)
            assert np.isfinite(heatmap).all()

            stored["gradcam_heatmap"] = heatmap

        temporary = ARRAYS / f"{row.sha256}.tmp.npz"

        np.savez_compressed(temporary, **stored)
        temporary.replace(arrays_path)

        data = {
            "cache_identity": cache_identity,
            "test_id": row.test_id,
            "sha256": row.sha256,
            "image_path": str(row.image_path),
            "inference_source": "LIVE_FULL_FUSION_V6_PREDICT",
            "wall_ms": wall_ms,
            "arrays_path": str(arrays_path),
            "arrays_sha256": sha(arrays_path),
            "prediction": result
        }

        save_json(metadata_path, data)

        new_cases += 1

    # Ground truth is used only after inference.

    detected = bool(result["fractureDetected"])
    zone = result["detected_zone"]

    final_class = (
        "No fracture" if not detected
        else zone if zone in ZONES
        else "Undetermined"
    )

    bbox = result["bbox"]

    gt_boxes = json.loads(row.boxes_json)

    lesion_ious = [
        bbox_iou(bbox, box["xyxy"])
        for box in gt_boxes
    ]

    best_iou = max(lesion_ious) if lesion_ious else np.nan

    for lesion_id, iou in enumerate(lesion_ious, 1):

        lesions.append({
            "test_id": row.test_id,
            "sha256": row.sha256,
            "source": row.source,
            "lesion_id": lesion_id,
            "top1_iou": iou,
            "hit50": iou >= 0.5,
            "hit75": iou >= 0.75,
            "diagnosis_positive": detected,
            "end_to_end_hit50": detected and iou >= 0.5
        })

    points = result["gradcam_points"]

    if row.label:

        cam_hits = [
            point_inside(point, gt_boxes)
            for point in points[:5]
        ]

        cam_top1 = any(cam_hits[:1])
        cam_top3 = any(cam_hits[:3])
        cam_top5 = any(cam_hits[:5])

    else:

        cam_top1 = np.nan
        cam_top3 = np.nan
        cam_top5 = np.nan

    timing = result["timing"]

    records.append({
        "test_id": row.test_id,
        "sha256": row.sha256,
        "image_path": row.image_path,
        "source": row.source,
        "patient_group": row.patient_group,
        "patient_identity_known": bool(row.patient_group),

        "excluded_from_TEST514": row.excluded_from_TEST514,

        "gt_fracture": int(row.label),
        "gt_zone": row.gt_zone,
        "zone_gt_available": row.zone_gt_available,

        "candidate_zone": row.candidate_zone,
        "candidate_zone_method": row.candidate_zone_method,
        "candidate_zone_status": row.candidate_zone_status,

        "pred_fracture": int(detected),
        "fracture_probability": result["fracture_probability"],
        "classification_threshold": result["classification_threshold"],
        "classification_margin": result["classification_margin"],

        "pred_zone": zone,
        "zone_evidence": result["zone_evidence"],
        "pred_final_class": final_class,

        "binary_correct": detected == bool(row.label),

        "final_class_correct": (
            final_class == row.gt_zone
            if row.zone_gt_available else np.nan
        ),

        "localization_available": result["localization_available"],
        "detection_confidence": result["detection_confidence"],
        "detector_candidate_count": result["detector_candidate_count"],

        "bbox_x1": bbox[0] if bbox else None,
        "bbox_y1": bbox[1] if bbox else None,
        "bbox_x2": bbox[2] if bbox else None,
        "bbox_y2": bbox[3] if bbox else None,

        "gt_bbox_count": len(gt_boxes),
        "top1_iou": best_iou,

        "hit50": best_iou >= 0.5 if row.label else np.nan,
        "hit75": best_iou >= 0.75 if row.label else np.nan,

        "end_to_end_hit50": (
            detected and best_iou >= 0.5
            if row.label else np.nan
        ),

        "end_to_end_hit75": (
            detected and best_iou >= 0.75
            if row.label else np.nan
        ),

        "complete_positive_success": np.nan,

        "gradcam_gt_top1_hit": cam_top1,
        "gradcam_gt_top3_hit": cam_top3,
        "gradcam_gt_top5_hit": cam_top5,

        "anatomy_available": result["anatomy_available"],
        "gradcam_available": result["gradcam_available"],
        "gradcam_candidate_count": len(points),

        "zone_confidence": result["zone_confidence"],
        "zone_margin": result["zone_margin"],

        "zone_distal_score": result["zone_scores"]["Distal"],
        "zone_proximal_score": result["zone_scores"]["Proximal"],
        "zone_shaft_score": result["zone_scores"]["Shaft"],

        "model_disagreement": result["model_disagreement"],
        "localization_evidence_status": result["localization_evidence_status"],

        "classifier_hard_gate_applied": result["classifier_hard_gate_applied"],
        "automatic_diagnostic_override": result["automatic_diagnostic_override"],

        "classifier_ms": timing["classifier_ms"],
        "anatomy_ms": timing["anatomy_ms"],
        "detector_ms": timing["detector_ms"],
        "gradcam_ms": timing["gradcam_ms"],
        "fusion_ms": timing["fusion_ms"],
        "pipeline_total_ms": timing["total_ms"],
        "wall_ms": wall_ms,

        "inference_source": data["inference_source"]
    })

    if index % 10 == 0 or index == len(manifest):

        correct = sum(
            r["binary_correct"] for r in records
        )

        print(
            f"IMAGE {index}/515 "
            f"| new={new_cases} "
            f"| cached={cached_cases} "
            f"| correct={correct} "
            f"| wall_ms={wall_ms:.1f}"
        )

# ==================================================
# 9. EVALUATION METRICS
# ==================================================

cases = pd.DataFrame(records)
lesion_df = pd.DataFrame(lesions)

assert len(cases) == 515
assert cases.sha256.is_unique
assert len(lesion_df) == 260

assert not cases.classifier_hard_gate_applied.any()
assert not cases.automatic_diagnostic_override.any()

subset514 = cases[
    ~cases.excluded_from_TEST514
].copy()

assert len(subset514) == 514

def localization_metrics(frame):

    p = frame[frame.gt_fracture.eq(1)]

    result = {
        "positive_images": len(p)
    }

    for col in [
        "top1_iou",
        "hit50",
        "hit75",
        "end_to_end_hit50",
        "end_to_end_hit75",
        "gradcam_gt_top1_hit",
        "gradcam_gt_top3_hit",
        "gradcam_gt_top5_hit"
    ]:

        result[col] = (
            float(p[col].mean())
            if len(p) else None
        )

    result["verified_positive_zone_images"] = int(
        p.zone_gt_available.sum()
    )

    result["positive_zone_accuracy"] = None
    result["four_class_accuracy"] = None
    result["complete_positive_success"] = None

    return result

comparison = []

for name, frame in [
    ("TEST515", cases),
    ("TEST514", subset514)
]:

    binary = binary_metrics(frame)
    localization = localization_metrics(frame)

    print("\n" + "=" * 70)
    print(name, "- BINARY CLASSIFICATION")
    print("=" * 70)

    print(json.dumps(binary, indent=2, default=str))

    print("\nLOCALIZATION AND GRAD-CAM")
    print(json.dumps(localization, indent=2))

    comparison.append({
        "dataset": name,
        "images": len(frame),
        **binary,
        **localization
    })

    cm = pd.crosstab(
        frame.gt_fracture,
        frame.pred_fracture
    ).reindex(
        index=[0, 1],
        columns=[0, 1],
        fill_value=0
    )

    print("\nBINARY CONFUSION MATRIX")
    print(cm.to_string())

    cm.to_csv(
        OUT / f"{name.lower()}_binary_confusion_matrix.csv"
    )

comparison_df = pd.DataFrame(comparison)

source_rows = []

for name, subset in cases.groupby("source"):

    source_rows.append({
        "source": name,
        "images": len(subset),
        **binary_metrics(subset),
        **localization_metrics(subset)
    })

source_df = pd.DataFrame(source_rows)

print("\nSOURCE-SPECIFIC RESULTS")
print(source_df.to_string(index=False))

timing_columns = [
    "classifier_ms",
    "anatomy_ms",
    "detector_ms",
    "gradcam_ms",
    "fusion_ms",
    "pipeline_total_ms",
    "wall_ms"
]

timing_df = pd.DataFrame({
    "mean": cases[timing_columns].mean(),
    "median": cases[timing_columns].median(),
    "p95": cases[timing_columns].quantile(0.95),
    "max": cases[timing_columns].max()
})

print("\nSYSTEM PERFORMANCE")
print(timing_df.round(3).to_string())

# ==================================================
# 10. SAVE SCIENTIFIC RESULTS
# ==================================================

cases.to_csv(
    OUT / "case_predictions.csv", index=False
)

subset514.to_csv(
    OUT / "test514_case_predictions.csv", index=False
)

lesion_df.to_csv(
    OUT / "lesion_localization_metrics.csv", index=False
)

comparison_df.to_csv(
    OUT / "test515_test514_metrics_comparison.csv",
    index=False
)

source_df.to_csv(
    OUT / "source_specific_metrics.csv", index=False
)

timing_df.to_csv(
    OUT / "system_performance.csv"
)

cases[
    cases.gt_fracture.eq(1)
    & cases.pred_fracture.eq(0)
].to_csv(
    OUT / "false_negatives.csv", index=False
)

cases[
    cases.gt_fracture.eq(0)
    & cases.pred_fracture.eq(1)
].to_csv(
    OUT / "false_positives.csv", index=False
)

# ==================================================
# 11. POST-TEST INTEGRITY
# ==================================================

verify_frozen()

assert sha(protocol_path) == cache_identity["protocol_sha256"]

for row in manifest.itertuples(index=False):

    assert sha(Path(row.image_path)) == row.sha256
    assert sha(Path(row.original_image_path)) == row.sha256
    assert sha(Path(row.label_path)) == row.label_sha256

for path, expected_hash in preparation["input_artifacts"].items():

    assert sha(Path(path)) == expected_hash

assert sha(manifest_path) == preparation["output_manifest_sha256"]
assert sha(bbox_path) == preparation["lesion_annotations_sha256"]

summary = {
    "status": "TEST515_RETROSPECTIVE_END_TO_END_COMPLETE",

    "images": 515,
    "positive_images": 255,
    "negative_images": 260,
    "lesions": 260,

    "new_live_inference_cases": new_cases,
    "verified_cached_cases": cached_cases,

    "all_cases_evaluated_end_to_end": True,

    "test515_binary_metrics": binary_metrics(cases),
    "test515_localization_metrics": localization_metrics(cases),

    "test514_binary_metrics": binary_metrics(subset514),
    "test514_localization_metrics": localization_metrics(subset514),

    "test514_additional_inference": False,

    "initialization_ms": initialization_ms,
    "valid_warmup_ms": warmup_ms,

    "peak_gpu_allocated_gib":
        torch.cuda.max_memory_allocated() / 1024**3,

    "peak_gpu_reserved_gib":
        torch.cuda.max_memory_reserved() / 1024**3,

    "unknown_patient_identities": int(
        (~cases.patient_identity_known).sum()
    ),

    "verified_positive_zone_annotations": 0,

    "clinical_validation_completed": False,
    "complete_independence_verified": False,

    "ground_truth_passed_to_inference": False,
    "model_training": False,
    "parameter_optimization": False,
    "test_based_model_selection": False,

    "classifier_hard_gate_applied": False,
    "automatic_diagnostic_override": False,

    "frozen_integrity_verified": True,
    "original_datasets_modified": False,

    "protocol_sha256": sha(protocol_path),

    "runtime_seconds": time.perf_counter() - START
}

save_json(
    OUT / "evaluation_report.json",
    summary
)

print("\nPOST-TEST FROZEN INTEGRITY: PASS")

print("\nFINAL SUMMARY")
print(json.dumps(summary, indent=2, default=str))

print("\nRESULTS:", OUT)

print("=" * 80)
print("TEST515 END-TO-END EVALUATION COMPLETE")
print("=" * 80)
