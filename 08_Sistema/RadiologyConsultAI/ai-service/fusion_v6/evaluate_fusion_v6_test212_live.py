import gc
import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)

import fusion_v6_final as runtime

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"
FUSION = RESULTS / "fusion_v6"
FINAL = FUSION / "final_component"

TEST = FUSION / "final_test_evaluation/TEST212"
PREP = TEST / "preparation"

OUT = TEST / "live_evaluation"
CACHE = OUT / "case_predictions"
ARRAYS = OUT / "case_arrays"

for path in [OUT, CACHE, ARRAYS]:
    path.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda:0"

ZONES = ["Proximal", "Shaft", "Distal"]

FINAL_CLASSES = [
    "No fracture",
    "Proximal",
    "Shaft",
    "Distal"
]

START = time.perf_counter()

print("=" * 75)
print("TEST212 - FULL FUSION V6 LIVE END-TO-END EVALUATION")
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
            runtime.json_safe(data),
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
# 1. Full Fusion V6 integrity.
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

    verify(lock["protected_test_registry"])


verify_frozen()

config_path = verify(lock["configuration"])
runtime_path = verify(lock["source_code"])

assert sha(Path(runtime.__file__)) == sha(runtime_path)

config = read_json(config_path)

assert config["version"] == "6.0"

assert config["diagnosis"]["primary_method"] == "MIX_B"

assert config["diagnosis"]["threshold"] == 0.56

assert config["localization"]["primary_method"] == (
    "MIX_FULL_HYBRID"
)

assert config["anatomy"]["method"] == "MIX_E"

assert config["gradcam"]["primary_method"] == "CAM_A"

assert config["zone_fusion"]["primary_method"] == (
    "Z08_FULL_EQUAL"
)

assert not config["diagnosis"]["detector_override_enabled"]

assert not config["diagnosis"]["gradcam_override_enabled"]

assert not config["diagnosis"]["classifier_hard_execution_gate"]

print("Full Fusion V6 FROZEN: PASS")


# ==================================================
# 2. Verify prepared TEST212 inputs.
# ==================================================

prep_path = PREP / "test212_preparation_report.json"

prep = read_json(prep_path)

assert prep["status"] == (
    "TEST212_FULL_FUSION_V6_INPUTS_PREPARED"
)

assert prep["protected_identity_match"]

assert prep["verified_original_images"] == 212

for item in prep["outputs"].values():

    verify(item)

manifest_path = verify(

    prep["outputs"]["evaluation_manifest"]
)

manifest = pd.read_csv(

    manifest_path,

    keep_default_na=False

).sort_values("test_id").reset_index(drop=True)

assert len(manifest) == 212

assert manifest.sha256.is_unique

assert manifest.test_id.is_unique

assert manifest.label.sum() == 106

assert manifest.label.eq(0).sum() == 106

assert set(manifest.gt_zone) == set(FINAL_CLASSES)

protected = pd.read_csv(

    verify(lock["protected_test_registry"]),

    dtype=str,

    keep_default_na=False
)

protected_ids = set(

    protected.loc[

        protected.test_set.eq("TEST212"),

        "sha256"
    ]
)

assert protected_ids == set(manifest.sha256)

for row in manifest.itertuples(index=False):

    assert sha(row.resolved_image_path) == row.sha256

print("TEST212 original images: PASS")

print("Positive images:", int(manifest.label.sum()))
print("Negative images:", int(manifest.label.eq(0).sum()))


# ==================================================
# 3. GPU initialization.
# ==================================================

assert torch.cuda.is_available()

torch.cuda.init()
torch.cuda.set_device(0)

probe = torch.zeros(1, device=DEVICE)

torch.cuda.synchronize()

del probe
torch.cuda.empty_cache()

torch.cuda.reset_peak_memory_stats(0)

print("\nGPU:", torch.cuda.get_device_name(0))

print("Loading Full Fusion V6...")

initialization_start = time.perf_counter()

fusion = runtime.FusionV6(

    config_path=config_path,

    device=DEVICE,

    verify_hashes=True,

    load_models=True
)

torch.cuda.synchronize()

initialization_ms = (

    time.perf_counter()-initialization_start

)*1000

print("Full Fusion V6 initialized: PASS")

print(
    "Initialization ms:",
    round(initialization_ms, 3)
)


# ==================================================
# 4. VALID-only warm-up.
#
# TEST images are not used for warm-up.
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

assert sha(warmup.image_path) == warmup.sha256

torch.cuda.synchronize()

warmup_start = time.perf_counter()

warmup_result = fusion.predict(

    str(warmup.image_path),

    return_arrays=True
)

torch.cuda.synchronize()

warmup_ms = (

    time.perf_counter()-warmup_start

)*1000

assert warmup_result["version"] == "6.0"

assert warmup_result["classifier_method"] == "MIX_B"

assert warmup_result["detector_method"] == (
    "MIX_FULL_HYBRID"
)

assert warmup_result["gradcam_method"] == "CAM_A"

assert warmup_result["anatomy_method"] == "MIX_E"

assert warmup_result["zone_method"] == "Z08_FULL_EQUAL"

del warmup_result

gc.collect()

torch.cuda.synchronize()

torch.cuda.reset_peak_memory_stats(0)

print("VALID-only warm-up: PASS")

print("Warm-up ms:", round(warmup_ms, 3))


# ==================================================
# 5. Resume-safe evaluation identity.
# ==================================================

cache_identity = {

    "fusion_lock_sha256": sha(lock_path),

    "configuration_sha256": sha(config_path),

    "runtime_sha256": sha(runtime_path),

    "manifest_sha256": sha(manifest_path),

    "evaluation_script_sha256": sha(Path(__file__)),

    "torch_version": torch.__version__,

    "cuda_version": torch.version.cuda,

    "gpu": torch.cuda.get_device_name(0),

    "inference_mode": "LIVE_FULL_FUSION_V6_PREDICT"
}


def load_cached(row):

    metadata_path = CACHE / f"{row.sha256}.json"

    arrays_path = ARRAYS / f"{row.sha256}.npz"

    if not metadata_path.exists():

        return None

    if not arrays_path.exists():

        return None

    try:

        data = read_json(metadata_path)

        assert data["cache_identity"] == cache_identity

        assert data["sha256"] == row.sha256

        assert data["test_id"] == row.test_id

        assert data["arrays_sha256"] == sha(arrays_path)

        assert data["inference_source"] == (
            "LIVE_FULL_FUSION_V6_PREDICT"
        )

        return data

    except Exception as exc:

        print(

            "Invalid case cache:",

            row.test_id,

            repr(exc)
        )

        return None


# ==================================================
# 6. Validate actual end-to-end output.
# ==================================================

def validate_result(result):

    assert result["version"] == "6.0"

    assert result["pipeline"] == "FUSION_V6_STANDARD"

    assert result["classifier_method"] == "MIX_B"

    assert result["detector_method"] == (
        "MIX_FULL_HYBRID"
    )

    assert result["anatomy_method"] == "MIX_E"

    assert result["gradcam_method"] == "CAM_A"

    assert result["zone_method"] == "Z08_FULL_EQUAL"

    assert result["classification_threshold"] == 0.56

    probability = float(

        result["fracture_probability"]
    )

    assert np.isfinite(probability)

    assert 0 <= probability <= 1

    assert bool(result["fractureDetected"]) == (

        probability >= 0.56
    )

    assert not result["automatic_diagnostic_override"]

    assert not result["classifier_hard_gate_applied"]

    assert not result["clinical_validation_completed"]

    if result["bbox"] is not None:

        box = np.asarray(

            result["bbox"],

            dtype=float
        )

        assert box.shape == (4,)

        assert np.isfinite(box).all()

        assert (box >= 0).all()

        assert (box <= 1).all()

        assert box[2] > box[0]

        assert box[3] > box[1]

    assert bool(result["localization_available"]) == (

        result["bbox"] is not None
    )

    if not result["fractureDetected"]:

        assert result["detected_zone"] is None

    required_timings = [

        "classifier_ms",

        "anatomy_ms",

        "detector_ms",

        "gradcam_ms",

        "fusion_ms",

        "total_ms"
    ]

    for name in required_timings:

        value = float(result["timing"][name])

        assert np.isfinite(value)

        assert value >= 0


# ==================================================
# 7. Actual end-to-end evaluation.
#
# Each uncached image enters the SAME FusionV6.predict
# method intended for RadiologyConsultAI.
#
# Ground truth is not passed to the inference method.
# ==================================================

records = []

new_cases = 0

cached_cases = 0

print("\nSTARTING LIVE END-TO-END INFERENCE")

try:

    for index,row in enumerate(

        manifest.itertuples(index=False),1
    ):

        data = load_cached(row)

        if data is not None:

            cached_cases += 1

        else:

            assert sha(
                row.resolved_image_path
            ) == row.sha256

            torch.cuda.synchronize()

            case_start = time.perf_counter()

            # ======================================
            # Entire frozen pipeline: ONE function.
            # ======================================

            result = fusion.predict(

                str(row.resolved_image_path),

                return_arrays=True
            )

            torch.cuda.synchronize()

            wall_ms = (

                time.perf_counter()-case_start

            )*1000

            validate_result(result)

            arrays = result.pop("arrays")

            masks = np.asarray(

                arrays["anatomy_masks"],

                dtype=bool
            )

            union = np.asarray(

                arrays["anatomy_union"],

                dtype=bool
            )

            assert masks.ndim == 3

            assert masks.shape[0] == 3

            assert union.shape == masks.shape[1:]

            assert np.array_equal(

                masks.any(axis=0),

                union
            )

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

                assert heatmap.shape == (256,256)

                assert np.isfinite(heatmap).all()

                stored["gradcam_heatmap"] = heatmap

            arrays_path = ARRAYS / f"{row.sha256}.npz"

            temporary = ARRAYS / f"{row.sha256}.tmp.npz"

            np.savez_compressed(

                temporary,

                **stored
            )

            temporary.replace(arrays_path)

            data = {

                "cache_identity": cache_identity,

                "test_id": row.test_id,

                "sha256": row.sha256,

                "image_path": row.resolved_image_path,

                "inference_source":

                    "LIVE_FULL_FUSION_V6_PREDICT",

                "wall_ms": wall_ms,

                "arrays_path": str(arrays_path),

                "arrays_sha256": sha(arrays_path),

                "prediction": result
            }

            data = runtime.json_safe(data)

            save_json(

                CACHE / f"{row.sha256}.json",

                data
            )

            new_cases += 1

            del result
            del arrays
            del masks
            del union
            del stored

        result = data["prediction"]

        detected = bool(

            result["fractureDetected"]
        )

        zone = result["detected_zone"]

        if not detected:

            final_class = "No fracture"

        elif zone in ZONES:

            final_class = zone

        else:

            final_class = "Undetermined"

        bbox = result["bbox"]

        timing = result["timing"]

        record = {

            "test_id": row.test_id,

            "sha256": row.sha256,

            "image_path": row.resolved_image_path,

            "source": row.source,

            "mura_patient_id": row.mura_patient_id,

            "selection_group": row.selection_group,

            "gt_fracture": int(row.label),

            "gt_zone": row.gt_zone,

            "pred_fracture": int(detected),

            "fracture_probability":

                result["fracture_probability"],

            "classification_threshold":

                result["classification_threshold"],

            "classification_margin":

                result["classification_margin"],

            "pred_zone": zone,

            "zone_evidence":

                result["zone_evidence"],

            "pred_final_class": final_class,

            "binary_correct":

                detected == bool(row.label),

            "final_class_correct":

                final_class == row.gt_zone,

            "localization_available":

                result["localization_available"],

            "detection_confidence":

                result["detection_confidence"],

            "detector_candidate_count":

                result["detector_candidate_count"],

            "bbox_x1": bbox[0] if bbox else None,

            "bbox_y1": bbox[1] if bbox else None,

            "bbox_x2": bbox[2] if bbox else None,

            "bbox_y2": bbox[3] if bbox else None,

            "anatomy_available":

                result["anatomy_available"],

            "gradcam_available":

                result["gradcam_available"],

            "gradcam_candidate_count":

                len(result["gradcam_points"]),

            "zone_confidence":

                result["zone_confidence"],

            "zone_margin":

                result["zone_margin"],

            "zone_distal_score":

                result["zone_scores"]["Distal"],

            "zone_proximal_score":

                result["zone_scores"]["Proximal"],

            "zone_shaft_score":

                result["zone_scores"]["Shaft"],

            "model_disagreement":

                result["model_disagreement"],

            "localization_evidence_status":

                result["localization_evidence_status"],

            "classifier_hard_gate_applied":

                result["classifier_hard_gate_applied"],

            "automatic_diagnostic_override":

                result["automatic_diagnostic_override"],

            "classifier_ms": timing["classifier_ms"],

            "anatomy_ms": timing["anatomy_ms"],

            "detector_ms": timing["detector_ms"],

            "gradcam_ms": timing["gradcam_ms"],

            "fusion_ms": timing["fusion_ms"],

            "pipeline_total_ms": timing["total_ms"],

            "wall_ms": data["wall_ms"],

            "inference_source": data["inference_source"]
        }

        records.append(record)

        if index % 10 == 0 or index == 212:

            correct = sum(

                int(r["binary_correct"])

                for r in records
            )

            print(

                f"IMAGE {index}/212"

                f" | new={new_cases}"

                f" | cached={cached_cases}"

                f" | correct={correct}"

                f" | wall_ms={data['wall_ms']:.1f}",

                flush=True
            )

        if index % 20 == 0:

            gc.collect()

finally:

    peak_allocated = (

        torch.cuda.max_memory_allocated(0)/1024**3
    )

    peak_reserved = (

        torch.cuda.max_memory_reserved(0)/1024**3
    )

    fusion.close()

    gc.collect()

    torch.cuda.empty_cache()


# ==================================================
# 8. Verify complete end-to-end predictions.
# ==================================================

cases = pd.DataFrame(records)

assert len(cases) == 212

assert cases.sha256.is_unique

assert cases.test_id.is_unique

assert set(cases.sha256) == protected_ids

assert not cases.classifier_hard_gate_applied.any()

assert not cases.automatic_diagnostic_override.any()

assert cases.inference_source.eq(

    "LIVE_FULL_FUSION_V6_PREDICT"

).all()

outputs = {

    "per_image_predictions":

        save_csv(

            cases,

            "fusion_v6_test212_per_image"
        )
}

print("\nALL 212 END-TO-END PREDICTIONS: COMPLETE")


# ==================================================
# 9. Binary classification metrics.
# ==================================================

def binary_metrics(frame):

    y = frame.gt_fracture.to_numpy(dtype=int)

    p = frame.pred_fracture.to_numpy(dtype=int)

    probability = frame.fracture_probability.to_numpy(

        dtype=float
    )

    tn,fp,fn,tp = confusion_matrix(

        y,p,

        labels=[0,1]

    ).ravel()

    has_both_classes = len(np.unique(y)) == 2

    return {

        "images": len(frame),

        "positive": int(y.sum()),

        "negative": int((y==0).sum()),

        "tp": int(tp),

        "tn": int(tn),

        "fp": int(fp),

        "fn": int(fn),

        "accuracy":

            accuracy_score(y,p),

        "sensitivity":

            float(tp/(tp+fn)) if tp+fn else np.nan,

        "specificity":

            float(tn/(tn+fp)) if tn+fp else np.nan,

        "precision":

            precision_score(y,p,zero_division=0),

        "f1":

            f1_score(y,p,zero_division=0),

        "macro_f1":

            f1_score(

                y,p,

                labels=[0,1],

                average="macro",

                zero_division=0
            ),

        "balanced_accuracy":

            balanced_accuracy_score(y,p)

            if has_both_classes else np.nan,

        "mcc":

            matthews_corrcoef(y,p)

            if has_both_classes else np.nan,

        "roc_auc":

            roc_auc_score(y,probability)

            if has_both_classes else np.nan,

        "pr_auc_average_precision":

            average_precision_score(y,probability)

            if has_both_classes else np.nan,

        "brier_score":

            brier_score_loss(y,probability)
    }


binary = binary_metrics(cases)

outputs["binary_metrics"] = save_csv(

    pd.DataFrame([binary]),

    "fusion_v6_binary_metrics"
)

print("\nFULL FUSION V6 - BINARY CLASSIFICATION")

for name,value in binary.items():

    if isinstance(value,(float,np.floating)):

        print(f"{name}: {value:.6f}")

    else:

        print(f"{name}: {value}")


# ==================================================
# 10. Binary confusion matrix.
# ==================================================

binary_cm = confusion_matrix(

    cases.gt_fracture,

    cases.pred_fracture,

    labels=[0,1]
)

binary_cm = pd.DataFrame(

    binary_cm,

    index=["GT_No_fracture","GT_Fracture"],

    columns=["Pred_No_fracture","Pred_Fracture"]

).reset_index(names="ground_truth")

outputs["binary_confusion_matrix"] = save_csv(

    binary_cm,

    "fusion_v6_binary_confusion_matrix"
)

print("\nBINARY CONFUSION MATRIX")

print(binary_cm.to_string(index=False))


# ==================================================
# 11. Anatomical zone and final system classification.
#
# Undetermined predictions remain errors in the
# unconditional four-class evaluation.
# ==================================================

positive = cases[cases.gt_fracture.eq(1)].copy()

detected_positive = positive[

    positive.pred_fracture.eq(1)
]

determined_positive = positive[

    positive.pred_fracture.eq(1)

    & positive.pred_zone.isin(ZONES)
]

zone_correct = positive.pred_final_class.eq(

    positive.gt_zone
)

final_correct = cases.pred_final_class.eq(

    cases.gt_zone
)

zone_summary = {

    "positive_images": len(positive),

    "correct_binary_positive":

        len(detected_positive),

    "determined_positive_zones":

        len(determined_positive),

    "correct_final_positive_zones":

        int(zone_correct.sum()),

    "positive_zone_end_to_end_accuracy":

        float(zone_correct.mean()),

    "zone_accuracy_among_detected_positives":

        float(

            detected_positive.pred_zone.eq(

                detected_positive.gt_zone

            ).mean()

        ) if len(detected_positive) else np.nan,

    "zone_accuracy_when_determined":

        float(

            determined_positive.pred_zone.eq(

                determined_positive.gt_zone

            ).mean()

        ) if len(determined_positive) else np.nan,

    "zone_coverage_among_all_positives":

        len(determined_positive)/len(positive),

    "four_class_accuracy":

        float(final_correct.mean()),

    "four_class_macro_f1":

        f1_score(

            cases.gt_zone,

            cases.pred_final_class,

            labels=FINAL_CLASSES,

            average="macro",

            zero_division=0
        ),

    "undetermined_final_predictions":

        int(cases.pred_final_class.eq("Undetermined").sum())
}

outputs["zone_summary"] = save_csv(

    pd.DataFrame([zone_summary]),

    "fusion_v6_zone_and_four_class_metrics"
)

print("\nFULL FUSION V6 - FINAL ZONE METRICS")

for name,value in zone_summary.items():

    if isinstance(value,(float,np.floating)):

        print(f"{name}: {value:.6f}")

    else:

        print(f"{name}: {value}")


# ==================================================
# 12. Four-class confusion matrix.
# ==================================================

pred_columns = FINAL_CLASSES + ["Undetermined"]

final_cm = pd.crosstab(

    cases.gt_zone,

    cases.pred_final_class

).reindex(

    index=FINAL_CLASSES,

    columns=pred_columns,

    fill_value=0

).reset_index(names="ground_truth")

outputs["final_confusion_matrix"] = save_csv(

    final_cm,

    "fusion_v6_four_class_confusion_matrix"
)

print("\nFOUR-CLASS CONFUSION MATRIX")

print(final_cm.to_string(index=False))


# ==================================================
# 13. Per-zone metrics.
# ==================================================

zone_records = []

for zone in ZONES:

    frame = positive[positive.gt_zone.eq(zone)]

    detected = frame.pred_fracture.eq(1)

    correct = frame.pred_final_class.eq(zone)

    evidence_correct = frame.zone_evidence.eq(zone)

    zone_records.append({

        "zone": zone,

        "images": len(frame),

        "fractures_detected":

            int(detected.sum()),

        "fracture_sensitivity":

            float(detected.mean()),

        "correct_final_zone":

            int(correct.sum()),

        "end_to_end_zone_recall":

            float(correct.mean()),

        "correct_zone_evidence":

            int(evidence_correct.sum()),

        "zone_evidence_accuracy":

            float(evidence_correct.mean())
    })

per_zone = pd.DataFrame(zone_records)

outputs["per_zone_metrics"] = save_csv(

    per_zone,

    "fusion_v6_per_zone_metrics"
)

print("\nANATOMICAL ZONE RESULTS")

print(per_zone.round(5).to_string(index=False))


# ==================================================
# 14. Source-specific metrics.
# ==================================================

source_records = []

for source, frame in cases.groupby("source"):

    source_records.append({

        "source": source,

        **binary_metrics(frame),

        "four_class_accuracy":

            float(frame.final_class_correct.mean())
    })

source_summary = pd.DataFrame(source_records)

outputs["source_specific_metrics"] = save_csv(

    source_summary,

    "fusion_v6_source_specific_metrics"
)

print("\nSOURCE-SPECIFIC RESULTS")

print(

    source_summary[[

        "source",

        "images",

        "positive",

        "negative",

        "accuracy",

        "sensitivity",

        "specificity",

        "four_class_accuracy"

    ]].round(5).to_string(index=False)
)


# ==================================================
# 15. Preliminary error analysis.
# ==================================================

errors = cases[

    ~cases.binary_correct

    | ~cases.final_class_correct
].copy()

false_negative = cases[

    cases.gt_fracture.eq(1)

    & cases.pred_fracture.eq(0)

].copy()

false_positive = cases[

    cases.gt_fracture.eq(0)

    & cases.pred_fracture.eq(1)

].copy()

outputs["all_errors"] = save_csv(

    errors,

    "fusion_v6_all_errors"
)

outputs["false_negatives"] = save_csv(

    false_negative,

    "fusion_v6_false_negatives"
)

outputs["false_positives"] = save_csv(

    false_positive,

    "fusion_v6_false_positives"
)

print("\nCLASSIFICATION ERROR SUMMARY")

print("False negatives:", len(false_negative))

print("False positives:", len(false_positive))

print(

    "False negatives with detector candidates:",

    int(false_negative.localization_available.sum())
)

print(

    "False negatives with CAM points:",

    int(false_negative.gradcam_available.sum())
)

print(

    "False negatives with correct zone evidence:",

    int(

        false_negative.zone_evidence.eq(

            false_negative.gt_zone

        ).sum()
    )
)


# ==================================================
# 16. System performance.
# ==================================================

performance_records = []

for field in [

    "classifier_ms",

    "anatomy_ms",

    "detector_ms",

    "gradcam_ms",

    "fusion_ms",

    "pipeline_total_ms",

    "wall_ms"
]:

    values = cases[field].to_numpy(dtype=float)

    performance_records.append({

        "component": field,

        "images": len(values),

        "mean_ms": float(values.mean()),

        "median_ms": float(np.median(values)),

        "p95_ms": float(np.quantile(values,0.95)),

        "min_ms": float(values.min()),

        "max_ms": float(values.max())
    })

performance = pd.DataFrame(performance_records)

outputs["performance_summary"] = save_csv(

    performance,

    "fusion_v6_performance_summary"
)

print("\nFULL FUSION V6 - SYSTEM PERFORMANCE")

print(performance.round(3).to_string(index=False))


# ==================================================
# 17. Complete output archive registry.
# ==================================================

cache_records = []

for row in manifest.itertuples(index=False):

    metadata_path = CACHE / f"{row.sha256}.json"

    arrays_path = ARRAYS / f"{row.sha256}.npz"

    metadata = read_json(metadata_path)

    assert metadata["sha256"] == row.sha256

    assert metadata["arrays_sha256"] == sha(arrays_path)

    cache_records.append({

        "test_id": row.test_id,

        "sha256": row.sha256,

        "metadata_path": str(metadata_path),

        "metadata_sha256": sha(metadata_path),

        "arrays_path": str(arrays_path),

        "arrays_sha256": sha(arrays_path),

        "arrays_size_bytes": arrays_path.stat().st_size
    })

cache_registry = pd.DataFrame(cache_records)

assert len(cache_registry) == 212

outputs["cache_registry"] = save_csv(

    cache_registry,

    "fusion_v6_test212_cache_registry"
)


# ==================================================
# 18. Final integrity checks.
# ==================================================

verify_frozen()

for item in prep["outputs"].values():

    verify(item)

for row in manifest.itertuples(index=False):

    assert sha(row.resolved_image_path) == row.sha256

print("\nPOST-TEST FROZEN INTEGRITY: PASS")


# ==================================================
# 19. Final report.
# ==================================================

report = {

    "status":

        "TEST212_FULL_FUSION_V6_LIVE_EVALUATION_COMPLETE",

    "system_version": "6.0",

    "pipeline": "FUSION_V6_STANDARD",

    "test212_images": 212,

    "positive_images": 106,

    "negative_images": 106,

    "new_live_inference_cases": new_cases,

    "verified_previous_live_cases": cached_cases,

    "all_cases_evaluated_end_to_end": True,

    "classifier_method": "MIX_B",

    "classification_threshold": 0.56,

    "anatomy_method": "MIX_E",

    "detector_method": "MIX_FULL_HYBRID",

    "gradcam_method": "CAM_A",

    "zone_method": "Z08_FULL_EQUAL",

    "automatic_diagnostic_override": False,

    "classifier_hard_gate_applied": False,

    "previous_component_predictions_used": False,

    "ground_truth_passed_to_inference": False,

    "clinical_validation_completed": False,

    "model_training": False,

    "parameter_optimization": False,

    "test_based_model_selection": False,

    "bbox_localization_evaluation_completed": False,

    "bbox_annotation_provenance_finalized": False,

    "historical_exposure_audit_finalized": False,

    "fusion_v2_paired_comparison_completed": False,

    "frozen_integrity_verified": True,

    "anatomy_available_images":

        int(cases.anatomy_available.sum()),

    "localization_available_images":

        int(cases.localization_available.sum()),

    "gradcam_available_images":

        int(cases.gradcam_available.sum()),

    "saved_prediction_files": 212,

    "saved_array_files": 212,

    "initialization_ms": initialization_ms,

    "valid_warmup_ms": warmup_ms,

    "peak_gpu_allocated_gib": peak_allocated,

    "peak_gpu_reserved_gib": peak_reserved,

    "gpu_peak_scope":

        "CURRENT_PROCESS_AFTER_WARMUP",

    "array_cache_size_mib":

        float(

            cache_registry.arrays_size_bytes.sum()

            /1024**2
        ),

    "binary_metrics": binary,

    "zone_metrics": zone_summary,

    "fusion_frozen_lock": entry(lock_path),

    "fusion_configuration": entry(config_path),

    "fusion_runtime": entry(runtime_path),

    "evaluation_manifest": entry(manifest_path),

    "outputs": outputs,

    "runtime_seconds":

        time.perf_counter()-START
}

save_json(

    OUT / "fusion_v6_test212_live_report.json",

    report
)

print("\nFINAL SUMMARY")

print(

    json.dumps(

        runtime.json_safe({

            key:value

            for key,value in report.items()

            if not isinstance(value,dict)
        }),

        indent=2,

        allow_nan=False
    )
)

print("\nRESULTS:",OUT)

