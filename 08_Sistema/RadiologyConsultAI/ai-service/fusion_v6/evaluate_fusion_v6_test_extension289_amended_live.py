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

ROOT = FUSION / "final_test_evaluation/TEST_EXTENSION"
PREP = ROOT / "TEST_EXTENSION289_preparation"
TEST = ROOT / "TEST_EXTENSION289"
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

source = original_script.read_text(encoding="utf-8-sig")
tree = ast.parse(source)

required = {
    "sha",
    "entry",
    "verify",
    "read_json",
    "save_json",
    "verify_frozen",
    "validate_result",
    "binary_metrics"
}

nodes = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in required
]

assert {node.name for node in nodes} == required

module = ast.Module(body=nodes, type_ignores=[])

exec(
    compile(module, str(original_script), "exec"),
    globals()
)

print("=" * 75)
print("TEST_EXTENSION289 - FULL FUSION V6")
print("=" * 75)

print("Original TEST212 functions reused:", len(nodes))

# ==================================================
# 2. VERIFY FROZEN FUSION V6
# ==================================================

lock_path = FINAL / "fusion_v6_FROZEN.json"
lock = read_json(lock_path)

assert lock["status"] == "FULL_FUSION_V6_FROZEN"

verify_frozen()

config_path = verify(lock["configuration"])
runtime_path = verify(lock["source_code"])

assert sha(Path(runtime.__file__)) == sha(runtime_path)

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

print("Full Fusion V6 FROZEN: PASS")

# ==================================================
# 3. VERIFY EXTENSION REGISTRY
# ==================================================

manifest_path = PREP / "TEST_EXTENSION289_preliminary_manifest.csv"
bbox_path = PREP / "fracture_bbox_annotations.csv"

manifest = pd.read_csv(
    manifest_path,
    keep_default_na=False
).sort_values("sha256").reset_index(drop=True)

assert len(manifest) == 289
assert manifest.sha256.is_unique
assert manifest.label.eq(1).sum() == 63
assert manifest.label.eq(0).sum() == 226
assert manifest.bbox_count.sum() == 66

protected = pd.read_csv(
    verify(lock["protected_test_registry"]),
    dtype=str,
    keep_default_na=False
)

assert not (
    set(manifest.sha256)
    & set(protected.sha256)
)

print("Protected TEST separation: PASS")

manifest["test_id"] = manifest.review_id
manifest["gt_zone"] = manifest.gt_class

image_artifacts = []
label_artifacts = []

for row in manifest.itertuples(index=False):

    assert sha(row.image_path) == row.sha256

    image_artifacts.append({
        "sha256": row.sha256,
        "path": str(row.image_path)
    })

    label_artifacts.append({
        "path": str(row.label_path),
        "sha256": sha(row.label_path)
    })

print("Image integrity: PASS")
print("Annotation integrity: PASS")

TEST.mkdir(parents=True, exist_ok=True)

protocol_path = TEST / "TEST_EXTENSION289_AMENDED_PROTOCOL.json"
protocol_hash_path = TEST / "TEST_EXTENSION289_AMENDED_PROTOCOL.sha256"

# ==================================================
# 4. FREEZE EXPLORATORY EVALUATION PROTOCOL
# ==================================================

amendment_path = TEST / "exif_orientation_amendment.json"
amendment = read_json(amendment_path)

verify(amendment["original_protocol"])
verify(amendment["original_evaluation_script"])
verify(amendment["original_image"])
canonical_path = verify(amendment["canonical_image"])

preserved = amendment["preserved_predictions"]

for item in preserved.values():
    verify(item["metadata"])
    verify(item["arrays"])

assert len(preserved) == 259

protocol_data = {
    "status": "EXPLORATORY_PROTOCOL_FROZEN",
    "dataset": "TEST_EXTENSION289",
    "evaluation_type": "EXPLORATORY_MANUAL_ANNOTATION",
    "images": 289,
    "positive_images": 63,
    "negative_images": 226,
    "fracture_boxes": 66,

    "fusion_lock": entry(lock_path),
    "configuration": entry(config_path),
    "runtime": entry(runtime_path),
    "original_evaluation_script": entry(original_script),
    "evaluation_script": entry(Path(__file__)),
    "evaluation_manifest": entry(manifest_path),
    "fracture_annotations": entry(bbox_path),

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

    "expert_verified_images": 0,
    "unknown_patient_identities": 243,
    "clinical_validation_completed": False,
    "complete_patient_independence_verified": False,

    "historical_test212_results_known_before_extension": True,
    "new_model_training_allowed": False,
    "parameter_optimization_allowed": False,
    "test_based_model_selection_allowed": False,

    "limitations": [
        "Annotations are manually reviewed but not expert verified.",
        "FracAtlas patient identities are unavailable.",
        "Visual duplicate screening cannot establish absolute independence.",
        "Extension was constructed after original TEST212 evaluation.",
        "Results are exploratory, not clinical validation."
    ]
}

protocol_data["technical_amendment"] = entry(amendment_path)

if args.prepare:

    if protocol_path.exists():

        existing = read_json(protocol_path)
        existing.pop("created_utc", None)

        assert existing == protocol_data, (
            "Existing protocol differs. Do not overwrite."
        )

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

    print("\nEXPLORATORY PROTOCOL FROZEN: PASS")

    print(json.dumps({
        "status": "TEST_EXTENSION289_EXPLORATORY_PROTOCOL_FROZEN",
        "images": 289,
        "protocol_sha256": sha(protocol_path),
        "expert_verified_images": 0,
        "clinical_validation_completed": False,
        "new_model_inference": False,
        "test212_modified": False
    }, indent=2))

    print("\nRESULTS:", TEST)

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

print("Exploratory evaluation protocol: PASS")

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

warmup = valid.iloc[0]

assert warmup.sha256 not in set(protected.sha256)
assert warmup.sha256 not in set(manifest.sha256)
assert sha(warmup.image_path) == warmup.sha256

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
# 7. IOU EVALUATION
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

# ==================================================
# 8. ACTUAL LIVE INFERENCE
# ==================================================

records = []
lesions = []
new_cases = 0
cached_cases = 0

print("\nSTARTING END-TO-END INFERENCE")

for index, row in enumerate(
    manifest.itertuples(index=False), 1
):

    assert sha(row.image_path) == row.sha256

    metadata_path = CACHE / f"{row.sha256}.json"
    arrays_path = ARRAYS / f"{row.sha256}.npz"

    if metadata_path.exists():

        data = read_json(metadata_path)

        if row.sha256 in preserved:

            prior = preserved[row.sha256]

            assert sha(metadata_path) == prior["metadata"]["sha256"]
            assert sha(arrays_path) == prior["arrays"]["sha256"]

            assert data["cache_identity"] == prior["cache_identity"]

        else:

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

        # Exact same runtime call as original TEST212.
        # No ground truth is passed to the model.

        inference_path = (
            canonical_path
            if row.review_id == amendment["affected_review_id"]
            else row.image_path
        )

        result = fusion.predict(
            str(inference_path),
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
            "inference_image_path": str(inference_path),
            "inference_image_sha256": sha(inference_path),
            "canonicalized_input": (
                row.review_id == amendment["affected_review_id"]
            ),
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

    for lesion_id, (box, iou) in enumerate(
        zip(gt_boxes, lesion_ious), 1
    ):

        lesions.append({
            "sha256": row.sha256,
            "lesion_id": lesion_id,
            "source": row.source,
            "gt_zone": box["zone"],
            "top1_iou": iou,
            "hit50": iou >= 0.5,
            "hit75": iou >= 0.75
        })

    timing = result["timing"]

    records.append({
        "test_id": row.test_id,
        "sha256": row.sha256,
        "image_path": row.image_path,
        "source": row.source,
        "patient_group": row.patient_group,
        "patient_identity_known": row.patient_identity_known,

        "gt_fracture": int(row.label),
        "gt_zone": row.gt_zone,
        "pred_fracture": int(detected),
        "fracture_probability": result["fracture_probability"],
        "classification_threshold": result["classification_threshold"],
        "classification_margin": result["classification_margin"],

        "pred_zone": zone,
        "zone_evidence": result["zone_evidence"],
        "pred_final_class": final_class,

        "binary_correct": detected == bool(row.label),
        "final_class_correct": final_class == row.gt_zone,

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

        "complete_positive_success": (
            detected
            and final_class == row.gt_zone
            and best_iou >= 0.5
        ) if row.label else np.nan,

        "anatomy_available": result["anatomy_available"],
        "gradcam_available": result["gradcam_available"],
        "gradcam_candidate_count": len(result["gradcam_points"]),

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
            f"IMAGE {index}/289 "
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

assert len(cases) == 289
assert cases.sha256.is_unique
assert len(lesion_df) == 66

metrics = binary_metrics(cases)

positive = cases[cases.gt_fracture.eq(1)]
negative = cases[cases.gt_fracture.eq(0)]

zone_metrics = {
    "four_class_accuracy": float(
        cases.final_class_correct.mean()
    ),

    "four_class_macro_f1": float(
        f1_score(
            cases.gt_zone,
            cases.pred_final_class,
            labels=FINAL_CLASSES,
            average="macro",
            zero_division=0
        )
    ),

    "positive_zone_end_to_end_accuracy": float(
        positive.final_class_correct.mean()
    ),

    "positive_zone_evidence_accuracy": float(
        positive.zone_evidence.eq(positive.gt_zone).mean()
    ),

    "positive_mean_iou": float(
        positive.top1_iou.mean()
    ),

    "positive_hit50": float(
        positive.hit50.mean()
    ),

    "positive_hit75": float(
        positive.hit75.mean()
    ),

    "positive_complete_success": float(
        positive.complete_positive_success.mean()
    ),

    "strict_end_to_end_success": float(
        (
            positive.complete_positive_success.sum()
            + negative.pred_fracture.eq(0).sum()
        ) / len(cases)
    )
}

print("\nBINARY CLASSIFICATION")
print(json.dumps(metrics, indent=2, default=str))

print("\nEND-TO-END AND LOCALIZATION METRICS")
print(json.dumps(zone_metrics, indent=2))

binary_cm = pd.crosstab(
    cases.gt_fracture,
    cases.pred_fracture
).reindex(
    index=[0, 1],
    columns=[0, 1],
    fill_value=0
)

zone_cm = pd.crosstab(
    cases.gt_zone,
    cases.pred_final_class
).reindex(
    index=FINAL_CLASSES,
    columns=FINAL_CLASSES + ["Undetermined"],
    fill_value=0
)

print("\nBINARY CONFUSION MATRIX")
print(binary_cm.to_string())

print("\nFOUR-CLASS CONFUSION MATRIX")
print(zone_cm.to_string())

source_rows = []

for name, subset in cases.groupby("source"):

    p = subset[subset.gt_fracture.eq(1)]

    result = binary_metrics(subset)

    result["source"] = name
    result["images"] = len(subset)
    result["positive_mean_iou"] = float(p.top1_iou.mean())
    result["positive_hit50"] = float(p.hit50.mean())
    result["four_class_accuracy"] = float(
        subset.final_class_correct.mean()
    )

    source_rows.append(result)

source_df = pd.DataFrame(source_rows)

print("\nSOURCE-SPECIFIC RESULTS")
print(source_df.to_string(index=False))

zone_df = positive.groupby("gt_zone").agg(
    images=("sha256", "size"),
    sensitivity=("pred_fracture", "mean"),
    mean_iou=("top1_iou", "mean"),
    hit50=("hit50", "mean"),
    hit75=("hit75", "mean"),
    final_zone_accuracy=("final_class_correct", "mean"),
    complete_positive_success=("complete_positive_success", "mean")
).reset_index()

print("\nANATOMICAL ZONE RESULTS")
print(zone_df.to_string(index=False))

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

lesion_df.to_csv(
    OUT / "lesion_localization_metrics.csv", index=False
)

binary_cm.to_csv(
    OUT / "binary_confusion_matrix.csv"
)

zone_cm.to_csv(
    OUT / "four_class_confusion_matrix.csv"
)

source_df.to_csv(
    OUT / "source_specific_metrics.csv", index=False
)

zone_df.to_csv(
    OUT / "anatomical_zone_metrics.csv", index=False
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

verify_frozen()

assert sha(protocol_path) == cache_identity["protocol_sha256"]
verify(amendment["canonical_image"])

for row in manifest.itertuples(index=False):
    assert sha(row.image_path) == row.sha256

for item in label_artifacts:
    assert sha(item["path"]) == item["sha256"]

print("\nPOST-TEST FROZEN INTEGRITY: PASS")

summary = {
    "status": "TEST_EXTENSION289_EXPLORATORY_EVALUATION_COMPLETE",
    "images": len(cases),
    "positive_images": len(positive),
    "negative_images": len(negative),

    "new_live_inference_cases": new_cases,
    "verified_cached_cases": cached_cases,
    "all_cases_evaluated_end_to_end": True,

    "binary_metrics": metrics,
    "end_to_end_metrics": zone_metrics,

    "initialization_ms": initialization_ms,
    "valid_warmup_ms": warmup_ms,

    "peak_gpu_allocated_gib":
        torch.cuda.max_memory_allocated() / 1024**3,

    "peak_gpu_reserved_gib":
        torch.cuda.max_memory_reserved() / 1024**3,

    "clinical_validation_completed": False,
    "expert_verified_images": 0,
    "unknown_patient_identities": 243,

    "ground_truth_passed_to_inference": False,
    "model_training": False,
    "parameter_optimization": False,
    "test_based_model_selection": False,

    "classifier_hard_gate_applied": False,
    "automatic_diagnostic_override": False,

    "frozen_integrity_verified": True,
    "original_test212_modified": False,
    "technical_exif_amendment_applied": True,
    "canonicalized_images": 1,
    "preserved_original_live_predictions": len(preserved),

    "protocol_sha256": sha(protocol_path),

    "runtime_seconds": time.perf_counter() - START
}

save_json(
    OUT / "evaluation_report.json",
    summary
)

print("\nFINAL SUMMARY")
print(json.dumps(summary, indent=2, default=str))
print("\nRESULTS:", OUT)

