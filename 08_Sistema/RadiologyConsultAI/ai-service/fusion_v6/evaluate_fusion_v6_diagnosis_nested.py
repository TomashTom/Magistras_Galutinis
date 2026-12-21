import json
import hashlib
import time

from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    brier_score_loss
)

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"

OUT = FUSION / "diagnosis_nested"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()
SEED = 20261216

print("=" * 90)
print("FUSION V6 - FRACTURE DIAGNOSIS NESTED CV")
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
# Verify frozen components and previous stages.
# ==================================================

prep_path = (
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

image_path = (
    FUSION / "image_features"
    / "image_features_report.json"
)

math_path = (
    FUSION / "mathematical_nested"
    / "mathematical_nested_report.json"
)

prep = read_json(prep_path)
image_report = read_json(image_path)
math_report = read_json(math_path)

assert prep["status"] == (
    "FUSION_V6_VALIDATION_PREPARED"
)

assert image_report["status"] == (
    "FUSION_V6_IMAGE_FEATURES_COMPLETE"
)

assert math_report["status"] == (
    "FUSION_V6_MATHEMATICAL_NESTED_COMPLETE"
)

for report in [prep, image_report, math_report]:
    assert report["test_images_used"] is False

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")

assert sha256_file(prep_path) == (
    image_report["preparation_report"]["sha256"]
)

verify(image_report["classifier_config"])
verify(image_report["classifier_lock"])

print("Research integrity: PASS")


# ==================================================
# Load image-level features.
# ==================================================

features = load_csv(
    image_report["image_features"]
)

metadata = load_csv(
    image_report["evaluation_metadata"]
)

assert len(features) == 154
assert len(metadata) == 154

assert features.sha256.is_unique
assert metadata.sha256.is_unique

assert "label" not in features
assert "source" not in features

assert not features.isna().any().any()

data = features.merge(
    metadata,
    on="sha256",
    validate="one_to_one"
)

assert len(data) == 154

assert data.label.eq(1).sum() == 46
assert data.label.eq(0).sum() == 108

assert data.groupby(
    "global_patient_group"
).cam_fold.nunique().eq(1).all()

folds = sorted(data.cam_fold.unique())

assert len(folds) == 5

print("Image features: PASS")
print("Patient-group separation: PASS")


# ==================================================
# Fixed compact feature definitions.
# No selection from the full 122-feature registry.
# ==================================================

FEATURE_SETS = {

    "CLS": [
        "cls_b_score",
        "cls_g_score"
    ],

    "CLS_DET": [
        "cls_b_score",
        "cls_g_score",
        "loc_detector_score"
    ],

    "CLS_DET_CONSENSUS": [
        "cls_b_score",
        "cls_g_score",
        "loc_detector_score",
        "loc_consensus"
    ],

    "CLS_DET_CAM": [
        "cls_b_score",
        "cls_g_score",
        "loc_detector_score",
        "loc_cam_grouped"
    ],

    "FULL": [
        "cls_b_score",
        "cls_g_score",
        "loc_detector_score",
        "loc_cam_grouped",
        "loc_anatomy_support"
    ],

    "FULL_UNCERTAINTY": [
        "cls_b_score",
        "cls_g_score",
        "loc_detector_score",
        "loc_cam_grouped",
        "loc_anatomy_support",
        "cls_disagreement"
    ]
}

FORBIDDEN = {

    "sha256",
    "label",
    "source",
    "cam_fold",
    "global_patient_group",
    "gt_fracture",
    "gt_zone"
}

for columns in FEATURE_SETS.values():

    assert not (set(columns) & FORBIDDEN)
    assert set(columns) <= set(features.columns)
    assert len(columns) <= 6


# ==================================================
# Small predefined diagnostic search space.
# ==================================================

configs = []


def add_config(family, **kwargs):

    configs.append({
        "family": family,
        **kwargs
    })


# Frozen baseline comparison.

add_config(
    "BASELINE_B",
    kind="BASELINE_B",
    threshold=0.56
)

add_config(
    "BASELINE_G",
    kind="BASELINE_G",
    threshold=0.68
)


# Detector diagnostic threshold selection.
# Thresholds are selected in inner CV.

for threshold in [
    0.20,
    0.35,
    0.50,
    0.65
]:

    add_config(
        "DETECTOR_ONLY",
        kind="DETECTOR",
        threshold=threshold
    )


# Classifier B/G combination.

for weight_b, threshold in product(

    [0.25, 0.50, 0.75],

    [0.45, 0.55, 0.65]
):

    add_config(
        "CLASSIFIER_MIX",
        kind="WEIGHTED",
        wb=weight_b,
        wg=1-weight_b,
        wd=0.0,
        wc=0.0,
        wa=0.0,
        threshold=threshold
    )


# Classifier and detector.

for classifier_weight, threshold in product(

    [0.70, 0.85],

    [0.40, 0.50, 0.60]
):

    add_config(
        "CLASSIFIER_DETECTOR",
        kind="WEIGHTED",
        wb=classifier_weight/2,
        wg=classifier_weight/2,
        wd=1-classifier_weight,
        wc=0.0,
        wa=0.0,
        threshold=threshold
    )


# Classifier, detector and CAM.

for weights, threshold in product(

    [
        (0.70, 0.20, 0.10),
        (0.80, 0.15, 0.05)
    ],

    [0.40, 0.50, 0.60]
):

    classifier_weight, wd, wc = weights

    add_config(
        "CLASSIFIER_DETECTOR_CAM",
        kind="WEIGHTED",
        wb=classifier_weight/2,
        wg=classifier_weight/2,
        wd=wd,
        wc=wc,
        wa=0.0,
        threshold=threshold
    )


# Full four-component Fusion.

for weights, threshold in product(

    [
        (0.70, 0.15, 0.10, 0.05),
        (0.80, 0.10, 0.05, 0.05)
    ],

    [0.40, 0.50, 0.60]
):

    classifier_weight, wd, wc, wa = weights

    add_config(
        "FULL_FUSION",
        kind="WEIGHTED",
        wb=classifier_weight/2,
        wg=classifier_weight/2,
        wd=wd,
        wc=wc,
        wa=wa,
        threshold=threshold
    )


# Conservative classifier correction.
#
# Adjust the classifier score only inside
# a predefined uncertainty band.
#
# Other components are not hard gates.

for band, strength, support in product(

    [0.10, 0.20],

    [0.10, 0.25],

    ["CLASSIFIER", "DETECTOR", "JOINT"]
):

    add_config(
        "CONSERVATIVE",
        kind="CONSERVATIVE",
        band=band,
        strength=strength,
        support=support,
        threshold=0.56
    )


# Regularized logistic Fusion.

for feature_set, strength, threshold in product(

    FEATURE_SETS,

    [0.01, 0.10],

    [0.35, 0.50, 0.65]
):

    add_config(
        "LOGISTIC",
        kind="LOGISTIC",
        feature_set=feature_set,
        regularization_c=strength,
        threshold=threshold
    )


for i, cfg in enumerate(configs, 1):

    cfg["config_id"] = f"F{i:03d}"


config_frame = pd.DataFrame(configs)

config_path = OUT / "diagnosis_configuration_registry.json"

config_path.write_text(

    json.dumps({

        "configurations": configs,

        "feature_sets": FEATURE_SETS,

        "selection_objective": {

            "f1": 0.50,

            "balanced_accuracy": 0.50
        }

    }, indent=2),

    encoding="utf-8"
)

print("\nEXPERIMENT DESIGN")
print("Configurations:", len(configs))
print("Feature sets:", len(FEATURE_SETS))
print("Maximum logistic features:", 6)
print("Outer folds:", 5)
print("Inner folds per outer:", 4)


# ==================================================
# Evaluation metrics.
# ==================================================

def metrics(y, scores, decisions):

    y = np.asarray(y, dtype=int)

    scores = np.asarray(scores, dtype=float)

    pred = np.asarray(decisions, dtype=int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1]
    ).ravel()

    sensitivity = tp / max(tp+fn, 1)

    specificity = tn / max(tn+fp, 1)

    f1 = f1_score(
        y, pred,
        zero_division=0
    )

    ba = balanced_accuracy_score(
        y, pred
    )

    return {

        "accuracy":
            float(accuracy_score(y, pred)),

        "balanced_accuracy":
            float(ba),

        "sensitivity":
            float(sensitivity),

        "specificity":
            float(specificity),

        "precision":
            float(precision_score(
                y, pred,
                zero_division=0
            )),

        "f1":
            float(f1),

        "roc_auc":
            float(roc_auc_score(y, scores))
            if np.unique(y).size == 2
            else np.nan,

        "average_precision":
            float(average_precision_score(y, scores))
            if np.unique(y).size == 2
            else np.nan,

        "mcc":
            float(matthews_corrcoef(y, pred)),

        "brier":
            float(brier_score_loss(
                y,
                np.clip(scores, 0, 1)
            )),

        "objective":
            float(0.5*f1 + 0.5*ba),

        "tp": int(tp),

        "tn": int(tn),

        "fp": int(fp),

        "fn": int(fn)
    }


# ==================================================
# Image-level detector calibration.
#
# Fit only on the current training split.
#
# This maps the detector image score to a
# fracture-classification score, not BBox IoU.
# ==================================================

def logit_transform(values):

    p = np.clip(
        np.asarray(values, dtype=float),
        1e-6,
        1-1e-6
    )

    return (
        np.log(p) - np.log1p(-p)
    ).reshape(-1, 1)


def fit_detector_calibration(training):

    X = logit_transform(
        training.loc_detector_score
    )

    y = training.label.to_numpy()

    assert np.unique(y).size == 2

    model = LogisticRegression(
        C=0.1,
        solver="lbfgs",
        max_iter=1000,
        random_state=SEED
    )

    model.fit(X, y)

    return model


def detector_probability(frame, model):

    X = logit_transform(
        frame.loc_detector_score
    )

    return model.predict_proba(X)[:, 1]


# ==================================================
# Split preparation.
# ==================================================

split_cache = {}
split_audit = []


def prepare_split(train_folds, heldout_fold):

    train_folds = tuple(sorted(train_folds))

    key = (
        train_folds,
        int(heldout_fold)
    )

    if key in split_cache:
        return split_cache[key]

    training = data[
        data.cam_fold.isin(train_folds)
    ].copy()

    heldout = data[
        data.cam_fold.eq(heldout_fold)
    ].copy()

    assert not (
        set(training.sha256)
        & set(heldout.sha256)
    )

    assert not (

        set(training.global_patient_group)

        & set(heldout.global_patient_group)
    )

    detector_calibrator = fit_detector_calibration(
        training
    )

    heldout["det_calibrated"] = detector_probability(
        heldout,
        detector_calibrator
    )

    # Logistic rankers use the original image
    # features, avoiding in-sample fitted detector
    # calibration as a training feature.

    split_cache[key] = (
        training,
        heldout
    )

    split_audit.append({

        "training_folds":
            ";".join(map(str, train_folds)),

        "heldout_fold":
            int(heldout_fold),

        "training_images":
            len(training),

        "heldout_images":
            len(heldout),

        "training_positive":
            int(training.label.eq(1).sum()),

        "heldout_positive":
            int(heldout.label.eq(1).sum()),

        "patient_group_overlap": 0
    })

    return training, heldout


# ==================================================
# Diagnostic scoring.
# ==================================================

def predict_config(training, heldout, cfg):

    kind = cfg["kind"]

    b = heldout.cls_b_score.to_numpy()

    g = heldout.cls_g_score.to_numpy()

    d = heldout.det_calibrated.to_numpy()

    c = heldout.loc_cam_grouped.to_numpy()

    a = heldout.loc_anatomy_support.to_numpy()

    if kind == "BASELINE_B":

        scores = b

    elif kind == "BASELINE_G":

        scores = g

    elif kind == "DETECTOR":

        scores = d

    elif kind == "WEIGHTED":

        weights = [
            cfg["wb"],
            cfg["wg"],
            cfg["wd"],
            cfg["wc"],
            cfg["wa"]
        ]

        assert np.isclose(sum(weights), 1.0)

        scores = (

            cfg["wb"]*b

            + cfg["wg"]*g

            + cfg["wd"]*d

            + cfg["wc"]*c

            + cfg["wa"]*a
        )

    elif kind == "CONSERVATIVE":

        if cfg["support"] == "CLASSIFIER":

            support = g

        elif cfg["support"] == "DETECTOR":

            support = d

        else:

            support = (
                0.50*g
                + 0.35*d
                + 0.15*c
            )

        uncertain = (
            np.abs(b-0.56) <= cfg["band"]
        )

        corrected = (

            (1-cfg["strength"])*b

            + cfg["strength"]*support
        )

        scores = np.where(
            uncertain,
            corrected,
            b
        )

    elif kind == "LOGISTIC":

        columns = FEATURE_SETS[
            cfg["feature_set"]
        ]

        X_train = training[columns].to_numpy(
            dtype=float
        )

        X_test = heldout[columns].to_numpy(
            dtype=float
        )

        y_train = training.label.to_numpy()

        scaler = StandardScaler()

        X_train = scaler.fit_transform(
            X_train
        )

        X_test = scaler.transform(
            X_test
        )

        model = LogisticRegression(

            C=cfg["regularization_c"],

            solver="lbfgs",

            max_iter=1000,

            random_state=SEED
        )

        model.fit(
            X_train,
            y_train
        )

        scores = model.predict_proba(
            X_test
        )[:, 1]

    else:
        raise ValueError(kind)

    scores = np.clip(
        scores,
        0.0,
        1.0
    )

    assert np.isfinite(scores).all()

    prediction = (
        scores >= cfg["threshold"]
    ).astype(int)

    return pd.DataFrame({

        "sha256":
            heldout.sha256.to_numpy(),

        "label":
            heldout.label.to_numpy(),

        "score":
            scores,

        "prediction":
            prediction,

        "baseline_b_prediction":
            heldout.cls_b_decision.to_numpy(),

        "baseline_g_prediction":
            heldout.cls_g_decision.to_numpy()
    })


# ==================================================
# Nested CV.
# ==================================================

FAMILIES = [

    "BASELINE_B",

    "BASELINE_G",

    "DETECTOR_ONLY",

    "CLASSIFIER_MIX",

    "CLASSIFIER_DETECTOR",

    "CLASSIFIER_DETECTOR_CAM",

    "FULL_FUSION",

    "CONSERVATIVE",

    "LOGISTIC",

    "ALL"
]

inner_records = []
outer_records = []
selections = []

for outer_fold in folds:

    remaining = [
        f for f in folds
        if f != outer_fold
    ]

    print("\nOUTER FOLD", outer_fold)

    ranking_records = []

    for cfg in configs:

        pieces = []

        for inner_fold in remaining:

            training_folds = [

                f for f in remaining

                if f != inner_fold
            ]

            training, heldout = prepare_split(

                training_folds,

                inner_fold
            )

            predictions = predict_config(

                training,

                heldout,

                cfg
            )

            pieces.append(predictions)

        combined = pd.concat(
            pieces,
            ignore_index=True
        )

        assert combined.sha256.is_unique

        result = metrics(

            combined.label,

            combined.score,

            combined.prediction
        )

        record = {

            "outer_fold": int(outer_fold),

            **cfg,

            **result
        }

        ranking_records.append(record)

        inner_records.append(record)

    ranking = pd.DataFrame(
        ranking_records
    )

    # Prefer simpler methods among exact ties.

    complexity = {

        "BASELINE_B": 0,
        "BASELINE_G": 0,
        "DETECTOR_ONLY": 1,
        "CLASSIFIER_MIX": 2,
        "CLASSIFIER_DETECTOR": 3,
        "CONSERVATIVE": 3,
        "CLASSIFIER_DETECTOR_CAM": 4,
        "FULL_FUSION": 5,
        "LOGISTIC": 6
    }

    ranking["complexity"] = ranking.family.map(
        complexity
    )

    ranking = ranking.sort_values(

        [
            "objective",
            "fn",
            "fp",
            "complexity",
            "config_id"
        ],

        ascending=[
            False,
            True,
            True,
            True,
            True
        ]
    )

    training, heldout = prepare_split(

        remaining,

        outer_fold
    )

    for family in FAMILIES:

        if family == "ALL":

            eligible = ranking

        else:

            eligible = ranking[
                ranking.family.eq(family)
            ]

        best = eligible.iloc[0]

        cfg = next(

            item for item in configs

            if item["config_id"] == best.config_id
        )

        predicted = predict_config(

            training,

            heldout,

            cfg
        )

        predicted["selection_family"] = family
        predicted["outer_fold"] = int(outer_fold)
        predicted["config_id"] = cfg["config_id"]
        predicted["threshold"] = cfg["threshold"]

        outer_records.append(predicted)

        selections.append({

            "outer_fold": int(outer_fold),

            "selection_family": family,

            **cfg,

            "inner_objective":
                float(best.objective)
        })

        fn = int((

            predicted.label.eq(1)

            & predicted.prediction.eq(0)

        ).sum())

        fp = int((

            predicted.label.eq(0)

            & predicted.prediction.eq(1)

        ).sum())

        print(

            f"  {family:26s}"

            f" | {cfg['config_id']}"

            f" | FN={fn}"

            f" | FP={fp}",

            flush=True
        )


# ==================================================
# Evaluate outer heldout predictions.
# ==================================================

outer = pd.concat(

    outer_records,

    ignore_index=True
)

assert len(outer) == (
    len(data)*len(FAMILIES)
)

assert not outer.duplicated([

    "selection_family",

    "sha256"

]).any()

outer = outer.merge(

    metadata[[

        "sha256",

        "source",

        "global_patient_group"

    ]],

    on="sha256",

    validate="many_to_one"
)

summary_records = []

for family, frame in outer.groupby(
    "selection_family"
):

    result = metrics(

        frame.label,

        frame.score,

        frame.prediction
    )

    baseline_correct = (
        frame.baseline_b_prediction == frame.label
    )

    fusion_correct = (
        frame.prediction == frame.label
    )

    summary_records.append({

        "selection_family": family,

        "images": len(frame),

        **result,

        "rescued_errors":

            int((

                ~baseline_correct

                & fusion_correct

            ).sum()),

        "introduced_errors":

            int((

                baseline_correct

                & ~fusion_correct

            ).sum()),

        "changed_decisions":

            int((

                frame.prediction

                != frame.baseline_b_prediction

            ).sum())
    })

summary = pd.DataFrame(
    summary_records
)

summary = summary.sort_values(
    "objective",
    ascending=False
)

baseline_b = summary[
    summary.selection_family.eq("BASELINE_B")
].iloc[0]

baseline_g = summary[
    summary.selection_family.eq("BASELINE_G")
].iloc[0]

assert baseline_b.fn == 1
assert baseline_b.fp == 1

assert baseline_g.fn == 1
assert baseline_g.fp == 1


# ==================================================
# Source-specific diagnostic results.
# ==================================================

source_records = []

for (family, source), frame in outer.groupby([

    "selection_family",

    "source"
]):

    source_records.append({

        "selection_family": family,

        "source": source,

        "images": len(frame),

        "positive":
            int(frame.label.eq(1).sum()),

        "negative":
            int(frame.label.eq(0).sum()),

        "accuracy":
            float(
                (frame.prediction == frame.label).mean()
            ),

        "fn":
            int((

                frame.label.eq(1)

                & frame.prediction.eq(0)

            ).sum()),

        "fp":
            int((

                frame.label.eq(0)

                & frame.prediction.eq(1)

            ).sum())
    })

source_summary = pd.DataFrame(
    source_records
)


# ==================================================
# Baseline classifier complementarity.
# ==================================================

b_correct = (
    data.cls_b_decision == data.label
)

g_correct = (
    data.cls_g_decision == data.label
)

complementarity = {

    "both_correct":
        int((b_correct & g_correct).sum()),

    "both_wrong":
        int((~b_correct & ~g_correct).sum()),

    "only_b_correct":
        int((b_correct & ~g_correct).sum()),

    "only_g_correct":
        int((~b_correct & g_correct).sum()),

    "different_decisions":
        int((
            data.cls_b_decision
            != data.cls_g_decision
        ).sum())
}

print("\nCLASSIFIER COMPLEMENTARITY")

print(json.dumps(
    complementarity,
    indent=2
))


# ==================================================
# Error audit.
# ==================================================

errors = outer[
    outer.prediction.ne(outer.label)
].copy()

errors["error_type"] = np.where(

    errors.label.eq(1),

    "FN",

    "FP"
)


# ==================================================
# Fold-specific classification metrics.
# ==================================================

fold_records = []

for (family, fold), frame in outer.groupby([

    "selection_family",

    "outer_fold"
]):

    result = metrics(

        frame.label,

        frame.score,

        frame.prediction
    )

    fold_records.append({

        "selection_family": family,

        "outer_fold": int(fold),

        "images": len(frame),

        **result
    })

fold_summary = pd.DataFrame(
    fold_records
)


# ==================================================
# Save artifacts.
# ==================================================

files = {}

for name, frame in [

    ("inner_configuration_metrics",
        pd.DataFrame(inner_records)),

    ("outer_predictions",
        outer),

    ("diagnosis_nested_summary",
        summary),

    ("selected_configurations",
        pd.DataFrame(selections)),

    ("source_specific_metrics",
        source_summary),

    ("fold_specific_metrics",
        fold_summary),

    ("error_audit",
        errors),

    ("split_calibration_audit",
        pd.DataFrame(split_audit))

]:

    path = OUT / f"{name}.csv"

    frame.to_csv(

        path,

        index=False,

        encoding="utf-8-sig"
    )

    files[name] = entry(path)

complementarity_path = (

    OUT / "classifier_complementarity.json"
)

complementarity_path.write_text(

    json.dumps(
        complementarity,
        indent=2
    ),

    encoding="utf-8"
)

print("\nDIAGNOSIS NESTED CV RESULTS")

columns = [

    "selection_family",

    "accuracy",

    "sensitivity",

    "specificity",

    "f1",

    "roc_auc",

    "average_precision",

    "mcc",

    "fp",

    "fn",

    "rescued_errors",

    "introduced_errors"
]

print(

    summary[columns]

    .round(6)

    .to_string(index=False)
)

print("\nSELECTED CONFIGURATIONS")

selected = pd.DataFrame(selections)

print(

    selected[[
        "outer_fold",
        "selection_family",
        "config_id",
        "family",
        "threshold"
    ]].to_string(index=False)
)

print("\nSOURCE SPECIFIC RESULTS - MAIN METHODS")

print(

    source_summary[

        source_summary.selection_family.isin([

            "BASELINE_B",

            "BASELINE_G",

            "CLASSIFIER_DETECTOR",

            "FULL_FUSION",

            "ALL"
        ])

    ].round(6).to_string(index=False)
)


# ==================================================
# Final report.
# ==================================================

report = {

    "status":
        "FUSION_V6_DIAGNOSIS_NESTED_COMPLETE",

    "validation_images": len(data),

    "positive_images": 46,

    "negative_images": 108,

    "patient_identity_groups":
        int(data.global_patient_group.nunique()),

    "outer_folds": len(folds),

    "inner_folds_per_outer": 4,

    "configurations": len(configs),

    "selection_families": FAMILIES,

    "maximum_logistic_features": 6,

    "inner_configuration_evaluations":
        len(inner_records),

    "outer_prediction_records":
        len(outer),

    "unique_calibration_splits":
        len(split_audit),

    "patient_group_overlap": 0,

    "detector_calibration_training_only": True,

    "logistic_preprocessing_training_only": True,

    "diagnosis_threshold_selection_inner_only": True,

    "outer_targets_used_for_selection": False,

    "classifier_hard_gate_applied": False,

    "anatomy_hard_gate_applied": False,

    "localization_method":
        "MIX_FULL_HYBRID_TOP1",

    "upstream_historical_valid_exposure": True,

    "search_space_informed_by_previous_valid_results": True,

    "new_gpu_inference": False,

    "model_weights_modified": False,

    "test_images_used": False,

    "independent_evaluation": False,

    "fusion_algorithm_selected": False,

    "fusion_component_frozen": False,

    "configuration_registry":
        entry(config_path),

    "classifier_complementarity":
        entry(complementarity_path),

    "image_features_report":
        entry(image_path),

    "mathematical_nested_report":
        entry(math_path),

    "results": files,

    "runtime_seconds":
        time.perf_counter()-START
}

(OUT / "diagnosis_nested_report.json").write_text(

    json.dumps(

        report,

        indent=2,

        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in report.items()

    if not isinstance(value, dict)

}, indent=2))

print("\nRESULTS:", OUT)

