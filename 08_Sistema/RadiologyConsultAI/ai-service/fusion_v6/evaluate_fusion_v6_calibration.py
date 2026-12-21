import json
import hashlib
import time

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (

    roc_auc_score,

    average_precision_score
)

from fusion_v6_calibration import (

    fit_for_split,

    fit_detector_calibrators,

    transform_detector_candidates,

    image_balanced_weights
)

EXP = Path(__file__).resolve().parent

FUSION = EXP / "results/fusion_v6"

PREP = FUSION / "validation_preparation"

REG = FUSION / "bbox_candidate_registry"

FEAT = FUSION / "candidate_features"

OUT = FUSION / "detector_calibration"

OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

print("=" * 90)
print("FUSION V6 - GROUPED OOF DETECTOR CALIBRATION")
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

            lambda: f.read(1024 * 1024),

            b""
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

    return pd.read_csv(

        verify_entry(entry),

        dtype={"sha256": str}
    )


# ==================================================
# Verify preparation and frozen components.
# ==================================================

prep_path = (
    PREP / "fusion_validation_preparation_report.json"
)

registry_path = (
    REG / "bbox_candidate_registry_report.json"
)

features_path = (
    FEAT / "candidate_features_report.json"
)

prep = read_json(prep_path)

registry = read_json(registry_path)

features = read_json(features_path)

assert prep["status"] == (
    "FUSION_V6_VALIDATION_PREPARED"
)

assert registry["status"] == (
    "FUSION_V6_BBOX_CANDIDATE_REGISTRY_COMPLETE"
)

assert features["status"] == (
    "FUSION_V6_CANDIDATE_FEATURES_COMPLETE"
)

for report in [prep, registry, features]:

    assert report["test_images_used"] is False

for name, entry in prep["frozen_components"].items():

    lock = read_json(
        verify_entry(entry)
    )

    assert lock["status"] == "FROZEN"

print("Frozen components: PASS")

assert sha256_file(registry_path) == (

    features["candidate_registry_report"]["sha256"]
)

assert sha256_file(prep_path) == (

    registry["preparation_report"]["sha256"]
)

verify_entry(
    features["candidate_features"]
)

print("Fusion artifacts: PASS")


# ==================================================
# Load individual detector predictions only.
#
# Fused scores are not individual detector
# confidence scores.
# ==================================================

valid = verified_csv(

    prep["validation_manifest"]
)

candidates = verified_csv(

    registry["candidate_registry"]
)

targets = verified_csv(

    registry["evaluation_targets"]
)

assert len(valid) == 154

assert len(candidates) == 17039

assert len(targets) == 17039

assert candidates.candidate_id.is_unique

assert targets.candidate_id.is_unique

data = candidates[

    candidates.prediction_type.eq("INDIVIDUAL")

].copy()

assert len(data) == 11230

data = data.merge(

    targets[[

        "candidate_id",

        "sha256",

        "label",

        "max_gt_iou",

        "target_iou50",

        "target_iou75"
    ]],

    on=["candidate_id", "sha256"],

    validate="one_to_one"
)

data = data.merge(

    valid[[

        "sha256",

        "global_patient_group",

        "cam_fold"
    ]],

    on="sha256",

    validate="many_to_one"
)

data = data.rename(

    columns={

        "global_patient_group":
            "patient_group",

        "cam_fold":
            "fold"
    }
)

assert len(data) == 11230

assert data.source_model.nunique() == 4

assert data.fold.nunique() == 5

assert data.max_gt_iou.between(
    0, 1
).all()

assert data.detector_score.between(
    0, 1
).all()

assert data.groupby(

    "patient_group"

).fold.nunique().eq(1).all()

print("Individual calibration records:", len(data))

print("Patient-group separation: PASS")


# ==================================================
# Generate grouped OOF calibration.
# ==================================================

oof_parts = []

fit_audit = []

fold_calibrators = {}

folds = sorted(
    valid.cam_fold.unique()
)

for fold in folds:

    training_digests = set(

        valid.loc[

            valid.cam_fold.ne(fold),

            "sha256"
        ]
    )

    heldout_digests = set(

        valid.loc[

            valid.cam_fold.eq(fold),

            "sha256"
        ]
    )

    training_groups = set(

        valid.loc[

            valid.cam_fold.ne(fold),

            "global_patient_group"
        ]
    )

    heldout_groups = set(

        valid.loc[

            valid.cam_fold.eq(fold),

            "global_patient_group"
        ]
    )

    assert not (

        training_groups

        & heldout_groups
    )

    calibrators, predictions = fit_for_split(

        data,

        training_digests,

        heldout_digests
    )

    assert len(calibrators) == 4

    predictions["fold"] = int(fold)

    oof_parts.append(predictions)

    fold_calibrators[str(fold)] = calibrators

    fit_audit.append({

        "fold": int(fold),

        "training_images":

            len(training_digests),

        "heldout_images":

            len(heldout_digests),

        "training_groups":

            len(training_groups),

        "heldout_groups":

            len(heldout_groups),

        "training_boxes":

            int(

                data.sha256.isin(

                    training_digests

                ).sum()
            ),

        "heldout_boxes":

            len(predictions),

        "patient_group_overlap": 0
    })

    print(

        f"FOLD {fold}"

        f" | train_images={len(training_digests)}"

        f" | heldout_images={len(heldout_digests)}"

        f" | heldout_boxes={len(predictions)}"

        " | group_overlap=0"
    )

oof = pd.concat(

    oof_parts,

    ignore_index=True
)

assert len(oof) == len(data)

assert oof.candidate_id.is_unique

assert set(oof.candidate_id) == (

    set(data.candidate_id)
)

oof = oof.sort_values(

    "candidate_id"

).reset_index(drop=True)

oof_path = OUT / "individual_oof_calibrated_features.csv"

oof.to_csv(

    oof_path,

    index=False,

    encoding="utf-8-sig"
)

audit_path = OUT / "calibration_fit_audit.csv"

pd.DataFrame(fit_audit).to_csv(

    audit_path,

    index=False,

    encoding="utf-8-sig"
)

fold_path = OUT / "fold_calibrators.json"

fold_path.write_text(

    json.dumps(

        fold_calibrators,

        indent=2,

        allow_nan=False
    ),

    encoding="utf-8"
)


# ==================================================
# Evaluation targets are attached only here.
# ==================================================

evaluation = oof.merge(

    data[[

        "candidate_id",

        "max_gt_iou",

        "target_iou50",

        "target_iou75"
    ]],

    on="candidate_id",

    validate="one_to_one"
)

assert len(evaluation) == 11230


def probability_metrics(y, p, weights):

    y = np.asarray(
        y,
        dtype=np.float64
    )

    p = np.clip(

        np.asarray(p, dtype=np.float64),

        1e-6,

        1-1e-6
    )

    brier = np.average(

        (y-p)**2,

        weights=weights
    )

    logloss = np.average(

        -(

            y*np.log(p)

            + (1-y)*np.log1p(-p)
        ),

        weights=weights
    )

    if np.unique(y).size == 2:

        auc = roc_auc_score(

            y,

            p,

            sample_weight=weights
        )

        ap = average_precision_score(

            y,

            p,

            sample_weight=weights
        )

    else:

        auc = np.nan
        ap = np.nan

    return {

        "brier": float(brier),

        "log_loss": float(logloss),

        "roc_auc": float(auc),

        "average_precision": float(ap)
    }


# ==================================================
# Calibration performance.
# Every image receives equal total weight per model.
# ==================================================

binary_records = []

iou_records = []

for model, frame in evaluation.groupby(
    "source_model"
):

    weights = image_balanced_weights(frame)

    for target, methods in [

        (

            "target_iou50",

            [

                "detector_score",

                "beta50",

                "raw_beta50"
            ]
        ),

        (

            "target_iou75",

            [

                "detector_score",

                "platt75"
            ]
        )
    ]:

        for method in methods:

            metrics = probability_metrics(

                frame[target],

                frame[method],

                weights
            )

            binary_records.append({

                "model": model,

                "target": target,

                "method": method,

                "boxes": len(frame),

                "images": frame.sha256.nunique(),

                **metrics
            })

    actual = frame.max_gt_iou.to_numpy()

    for method in [

        "detector_score",

        "expected_iou"
    ]:

        predicted = frame[method].to_numpy()

        mae = np.average(

            np.abs(actual-predicted),

            weights=weights
        )

        rmse = np.sqrt(

            np.average(

                (actual-predicted)**2,

                weights=weights
            )
        )

        iou_records.append({

            "model": model,

            "method": method,

            "mae": float(mae),

            "rmse": float(rmse)
        })

binary = pd.DataFrame(binary_records)

iou = pd.DataFrame(iou_records)

binary_path = OUT / "binary_calibration_metrics.csv"

iou_path = OUT / "expected_iou_metrics.csv"

binary.to_csv(

    binary_path,

    index=False,

    encoding="utf-8-sig"
)

iou.to_csv(

    iou_path,

    index=False,

    encoding="utf-8-sig"
)

print("\nOOF IOU50 CALIBRATION")

print(

    binary[

        binary.target.eq("target_iou50")

    ][[

        "model",

        "method",

        "brier",

        "log_loss",

        "roc_auc",

        "average_precision"

    ]].round(6).to_string(index=False)
)

print("\nOOF IOU75 CALIBRATION")

print(

    binary[

        binary.target.eq("target_iou75")

    ][[

        "model",

        "method",

        "brier",

        "log_loss",

        "roc_auc",

        "average_precision"

    ]].round(6).to_string(index=False)
)

print("\nOOF EXPECTED IOU CALIBRATION")

print(

    iou.round(6).to_string(index=False)
)


# ==================================================
# Mean performance across four detectors.
# ==================================================

mean_binary = binary.groupby([

    "target",

    "method"

]).agg(

    mean_brier=("brier", "mean"),

    mean_log_loss=("log_loss", "mean"),

    mean_auc=("roc_auc", "mean"),

    mean_ap=("average_precision", "mean")

).reset_index()

mean_iou = iou.groupby(

    "method"

).agg(

    mean_mae=("mae", "mean"),

    mean_rmse=("rmse", "mean")

).reset_index()

print("\nMEAN CALIBRATION PERFORMANCE")

print(

    mean_binary.round(6).to_string(index=False)
)

print(

    mean_iou.round(6).to_string(index=False)
)


# ==================================================
# Full VALID refit.
#
# Saved for future practical integration only.
# Not used as OOF evaluation inputs.
# ==================================================

final_calibrators = fit_detector_calibrators(data)

assert len(final_calibrators) == 4

full_path = OUT / "fusion_calibrators_full_valid.json"

full_path.write_text(

    json.dumps(

        final_calibrators,

        indent=2,

        allow_nan=False
    ),

    encoding="utf-8"
)


# ==================================================
# Monotonicity audit.
# Diagnostic only; no parameter selection.
# ==================================================

grid = np.linspace(

    1e-6,

    1-1e-6,

    1000
)

from fusion_v6_calibration import predict_calibrator

monotonicity = []

for fold, model_params in fold_calibrators.items():

    for model, methods in model_params.items():

        for method, params in methods.items():

            values = predict_calibrator(

                params,

                grid
            )

            monotonicity.append({

                "fold": fold,

                "model": model,

                "method": method,

                "minimum": float(values.min()),

                "maximum": float(values.max()),

                "nondecreasing": bool(

                    (np.diff(values) >= -1e-10).all()
                )
            })

monotonicity = pd.DataFrame(monotonicity)

monotonicity_path = (

    OUT / "calibrator_monotonicity_audit.csv"
)

monotonicity.to_csv(

    monotonicity_path,

    index=False,

    encoding="utf-8-sig"
)

print("\nCALIBRATOR MONOTONICITY")

print(

    monotonicity.groupby("method").agg(

        calibrators=("model", "size"),

        nondecreasing=("nondecreasing", "sum")

    ).to_string()
)


# ==================================================
# Final report.
# ==================================================

report = {

    "status":

        "FUSION_V6_GROUPED_OOF_CALIBRATION_COMPLETE",

    "validation_images": len(valid),

    "individual_detector_candidates": len(data),

    "individual_detectors": 4,

    "outer_folds": len(folds),

    "calibrators_per_fold": 12,

    "oof_calibrators": 60,

    "oof_prediction_records": len(oof),

    "full_valid_refit_calibrators": 12,

    "monotonic_calibrators":

        int(monotonicity.nondecreasing.sum()),

    "total_monotonicity_checks":

        len(monotonicity),

    "patient_group_overlap": 0,

    "image_balanced_sample_weights": True,

    "live_gpu_candidates_used": True,

    "historical_calibrator_predictions_used": False,

    "fused_candidates_calibrated": False,

    "full_valid_refit_used_for_oof": False,

    "oof_features_allowed_as_direct_nested_inputs":

        False,

    "nested_split_refitting_required": True,

    "upstream_historical_valid_exposure": True,

    "calibration_hyperparameters_optimized": False,

    "fusion_weights_optimized": False,

    "candidate_reranking_applied": False,

    "new_gpu_inference": False,

    "model_weights_modified": False,

    "test_images_used": False,

    "independent_evaluation": False,

    "fusion_algorithm_selected": False,

    "fusion_component_frozen": False,

    "oof_features":

        file_entry(oof_path),

    "fit_audit":

        file_entry(audit_path),

    "fold_calibrators":

        file_entry(fold_path),

    "full_valid_calibrators":

        file_entry(full_path),

    "binary_calibration_metrics":

        file_entry(binary_path),

    "expected_iou_metrics":

        file_entry(iou_path),

    "monotonicity_audit":

        file_entry(monotonicity_path),

    "calibration_module":

        file_entry(EXP / "fusion_v6_calibration.py"),

    "candidate_registry_report":

        file_entry(registry_path),

    "candidate_features_report":

        file_entry(features_path),

    "runtime_seconds":

        time.perf_counter()-START
}

(OUT / "detector_calibration_report.json").write_text(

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

