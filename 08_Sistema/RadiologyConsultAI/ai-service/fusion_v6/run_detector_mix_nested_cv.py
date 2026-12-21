import ast
import json
import time
import hashlib

from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EXP = Path(__file__).resolve().parent

DET = EXP / "results/detector_mix_v1"
ANA = DET / "anatomy_integration"

OUT = ANA / "nested_cv"
OUT.mkdir(parents=True, exist_ok=True)

EPS = 1e-6

started = time.perf_counter()

print("=" * 90)
print("DETECTOR MIX - RESTRICTED NESTED CV")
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


# ==================================================
# Verify frozen validation
# ==================================================

lock_path = (
    ANA / "validation_final"
    / "_FROZEN.json"
)

lock = read_json(lock_path)

assert lock["status"] == "FROZEN"

lock_hash = sha256_file(lock_path)

group = lock["primary_group"]
entry = lock["groups"][group]

valid_path = Path(entry["path"])

assert sha256_file(valid_path) == (
    entry["sha256"]
)

valid = pd.read_csv(
    valid_path,
    dtype={"sha256": str}
).sort_values(
    "sha256"
).reset_index(drop=True)

assert len(valid) == 154
assert valid.sha256.is_unique

assert valid.label.astype(int).sum() == 46

assert (
    valid.groupby("patient_group")
    .fold.nunique().max() == 1
)

eligible = set(valid.sha256)

folds = sorted(
    valid.fold.unique()
)

assert len(folds) == 5

print("Frozen validation: PASS")
print("Images:", len(valid))
print("Positive:", valid.label.astype(int).sum())
print("Patient groups:", valid.patient_group.nunique())


# ==================================================
# Reuse verified ablation implementation.
#
# Stop before candidate preparation and evaluation.
# ==================================================

source_path = (
    EXP / "run_detector_mix_ablation.py"
)

source = source_path.read_text(
    encoding="utf-8-sig"
)

marker = (
    "# Candidate preparation and ablation settings"
)

assert marker in source

prefix = source.split(marker, 1)[0]

prefix = prefix.replace(
    'OUT = ANA / "ablation_analysis"',
    'OUT = ANA / "nested_cv"'
)

prefix = prefix.replace(
    '"anatomy_integration/ablation_analysis"',
    '"anatomy_integration/nested_cv"'
)

ns = {
    "__file__": str(source_path),
    "__name__": "nested_cv_base"
}

exec(
    compile(
        prefix,
        str(source_path),
        "exec"
    ),
    ns
)

MEMBERS = list(ns["MEMBERS"])

base_ns = ns["ns"]

candidate_cache = base_ns[
    "candidate_cache"
]

fuse_anatomy = base_ns[
    "fuse_anatomy"
]

evaluate = base_ns["evaluate"]

raw_lookup = ns["raw_lookup"]

get_raw_score = ns[
    "get_raw_score"
]

post_rescore = ns[
    "post_rescore"
]

architecture = base_ns[
    "architecture"
]

expected = ns["expected"]

assert len(MEMBERS) == 4

assert set(candidate_cache) == eligible

print("\nCandidate implementation: PASS")


# ==================================================
# Load raw calibration records
#
# Only eligible VALID images are retained.
# Previously fitted calibrators are not used.
# ==================================================

calibration_path = (
    DET / "confidence_calibration"
    / "box_calibration_dataset.csv"
)

data = pd.read_csv(
    calibration_path,
    dtype={"sha256": str}
)

data = data[
    data.sha256.isin(eligible)
    & data.model_id.isin(MEMBERS)
].copy()

assert set(data.sha256) <= eligible

required_columns = {
    "model_id",
    "sha256",
    "raw_confidence",
    "actual_iou",
    "iou50"
}

assert required_columns <= set(
    data.columns
)

assert np.isfinite(
    data.raw_confidence
).all()

assert np.isfinite(
    data.actual_iou
).all()

print("Calibration records:", len(data))


# ==================================================
# Raw candidate cache
#
# Copy only raw confidence, geometry and anatomy.
# Discard all previous OOF calibrated values
# and previously fitted model weights.
# ==================================================

raw_candidates = {}

for digest in sorted(eligible):

    rows = []

    for candidate in candidate_cache[digest]:

        raw = get_raw_score(
            digest,
            candidate
        )

        item = {
            key: value

            for key, value in candidate.items()

            if key not in {
                "base_score",
                "coordinate_score",
                "model_weight"
            }
        }

        item["raw_confidence"] = raw

        rows.append(item)

    raw_candidates[digest] = rows

print(
    "Raw admitted candidates:",
    sum(
        len(v)
        for v in raw_candidates.values()
    )
)


# ==================================================
# Calibration functions
# ==================================================

def beta_features(scores):

    p = np.clip(
        np.asarray(scores, dtype=float),
        EPS,
        1 - EPS
    )

    return np.column_stack([
        np.log(p),
        -np.log1p(-p)
    ])


def image_weights(frame):

    counts = (
        frame.groupby("sha256")
        .sha256.transform("size")
        .to_numpy(dtype=float)
    )

    weights = 1.0 / counts

    return weights / weights.mean()


def fit_calibrators(train_sha):

    train_sha = set(train_sha)

    fitted = {}

    for model in MEMBERS:

        frame = data[
            data.model_id.eq(model)
            & data.sha256.isin(train_sha)
        ].copy()

        assert len(frame) > 0

        assert set(frame.sha256) <= train_sha

        raw = frame.raw_confidence.to_numpy(
            dtype=float
        )

        binary = frame.iou50.to_numpy(
            dtype=int
        )

        actual_iou = frame.actual_iou.to_numpy(
            dtype=float
        )

        weights = image_weights(frame)

        if len(np.unique(binary)) < 2:

            beta = {
                "type": "CONSTANT",

                "value": float(
                    np.average(
                        binary,
                        weights=weights
                    )
                )
            }

        else:

            estimator = LogisticRegression(
                C=1.0,
                max_iter=1000
            )

            estimator.fit(
                beta_features(raw),
                binary,
                sample_weight=weights
            )

            beta = {
                "type": "BETA",
                "model": estimator
            }

        iso = IsotonicRegression(
            y_min=0.0,
            y_max=1.0,
            out_of_bounds="clip"
        )

        iso.fit(
            raw,
            actual_iou,
            sample_weight=weights
        )

        fitted[model] = {
            "beta": beta,
            "expected_iou": iso,

            "training_boxes": len(frame),

            "training_images":
                frame.sha256.nunique()
        }

    return fitted


def predict_beta(calibrator, scores):

    scores = np.asarray(
        scores,
        dtype=float
    )

    if calibrator["type"] == "CONSTANT":

        return np.full(
            len(scores),
            calibrator["value"]
        )

    return calibrator[
        "model"
    ].predict_proba(
        beta_features(scores)
    )[:, 1]


# ==================================================
# Candidate definitions
#
# Fixed shortlist; no additional grid search.
# ==================================================

CONFIGS = {

    "FULL_HYBRID": {
        "members": MEMBERS.copy(),
        "pre": True,
        "post": True,
        "beta": True
    },

    "FULL_PRE_ANATOMY": {
        "members": MEMBERS.copy(),
        "pre": True,
        "post": False,
        "beta": True
    },

    "FULL_NO_ANATOMY": {
        "members": MEMBERS.copy(),
        "pre": False,
        "post": False,
        "beta": True
    },

    "FULL_RAW_CONFIDENCE": {
        "members": MEMBERS.copy(),
        "pre": True,
        "post": True,
        "beta": False
    },

    "FAST_MIX": {
        "members": [
            "YOLO11s_V5_C",
            "YOLOv8s_V5_C"
        ],
        "pre": True,
        "post": True,
        "beta": True
    },

    "INDIVIDUAL_YOLO11": {
        "members": [
            "YOLO11s_V5_C"
        ],
        "individual": True
    }
}

assert len(CONFIGS) == 6

for name, config in CONFIGS.items():

    assert set(config["members"]) <= set(
        MEMBERS
    )

    families = [
        architecture[m]

        for m in config["members"]
    ]

    # Each candidate has at most one model
    # per architecture. Architecture balancing
    # therefore gives equal model weights.

    assert len(families) == len(
        set(families)
    )


# ==================================================
# Predict candidate configurations
# ==================================================

def individual_prediction(digest):

    item = raw_lookup.get(
        ("YOLO11s_V5_C", digest)
    )

    if item is None:

        return (
            np.empty((0, 4)),
            np.empty(0)
        )

    order = np.argsort(
        -item["scores"],
        kind="stable"
    )

    return (
        item["boxes"][order].copy(),
        item["scores"][order].copy()
    )


def calibrated_candidates(
    digest,
    fitted
):

    rows = []

    for candidate in raw_candidates[digest]:

        c = candidate.copy()

        model = MEMBERS[
            c["model_index"]
        ]

        raw = float(
            c["raw_confidence"]
        )

        beta = float(
            predict_beta(
                fitted[model]["beta"],
                [raw]
            )[0]
        )

        expected_iou = float(
            fitted[model][
                "expected_iou"
            ].predict([raw])[0]
        )

        c["raw_beta_50"] = (
            0.5 * raw + 0.5 * beta
        )

        c["expected_iou"] = (
            expected_iou
        )

        rows.append(c)

    return rows


def predict_all(
    heldout_sha,
    fitted
):

    output = {
        name: {}

        for name in CONFIGS
    }

    base_ns["CONSENSUS"] = 1.5

    for digest in sorted(heldout_sha):

        candidates = calibrated_candidates(
            digest,
            fitted
        )

        for name, config in CONFIGS.items():

            if config.get(
                "individual", False
            ):

                output[name][digest] = (
                    individual_prediction(digest)
                )

                continue

            members = config["members"]

            selected = []

            for candidate in candidates:

                model = MEMBERS[
                    candidate["model_index"]
                ]

                if model not in members:
                    continue

                c = candidate.copy()

                c["model_weight"] = (
                    1.0 / len(members)
                )

                c["base_score"] = (
                    c["raw_beta_50"]

                    if config["beta"]

                    else c["raw_confidence"]
                )

                c["coordinate_score"] = (
                    c["expected_iou"]
                )

                selected.append(c)

            boxes, scores = fuse_anatomy(
                selected,

                (
                    "P1_RANKING"
                    if config["pre"]

                    else "P0_BASELINE"
                ),

                "ANATOMY_IOU_X2",

                0.75
                if config["pre"]
                else 0.0,

                "LOGIT",

                0.15
            )

            if config["post"]:

                boxes, scores = post_rescore(
                    digest,
                    boxes,
                    scores
                )

            output[name][digest] = (
                boxes,
                scores
            )

    return output


# ==================================================
# Fold helpers and leakage checks
# ==================================================

fold_sha = {
    fold: set(
        valid.loc[
            valid.fold.eq(fold),
            "sha256"
        ]
    )

    for fold in folds
}

patient_map = valid.set_index(
    "sha256"
).patient_group.to_dict()


def verify_split(
    train_sha,
    heldout_sha,
    forbidden_sha=None
):

    assert not (
        train_sha & heldout_sha
    )

    train_patients = {
        patient_map[d]

        for d in train_sha
    }

    heldout_patients = {
        patient_map[d]

        for d in heldout_sha
    }

    assert not (
        train_patients
        & heldout_patients
    )

    if forbidden_sha is not None:

        assert not (
            train_sha & forbidden_sha
        )

        assert not (
            heldout_sha & forbidden_sha
        )

        forbidden_patients = {
            patient_map[d]

            for d in forbidden_sha
        }

        assert not (
            train_patients
            & forbidden_patients
        )

        assert not (
            heldout_patients
            & forbidden_patients
        )


# ==================================================
# Outer-fold reproduction against previous results
#
# Verify newly implemented calibrator fitting
# before running inner CV.
# ==================================================

ablation = pd.read_csv(
    ANA / "ablation_analysis"
    / "all_ablation_results.csv"
)

REFERENCE_METHODS = {
    "FULL_HYBRID":
        "A0_FULL_HYBRID",

    "FULL_PRE_ANATOMY":
        "A3_NO_POST_ANATOMY",

    "FULL_NO_ANATOMY":
        "A1_NO_ANATOMY",

    "FULL_RAW_CONFIDENCE":
        "A4_NO_BETA_CALIBRATION",

    "FAST_MIX":
        "A13_TWO_MODELS",

    "INDIVIDUAL_YOLO11":
        "A18_INDIVIDUAL_YOLO11s_V5_C"
}

outer_cache = {}

fixed_oof = {
    name: {}

    for name in CONFIGS
}

calibration_fit_records = []

print("\nOUTER CALIBRATION REPRODUCTION")

for outer in folds:

    outer_test = fold_sha[outer]

    outer_train = eligible - outer_test

    verify_split(
        outer_train,
        outer_test
    )

    fitted = fit_calibrators(
        outer_train
    )

    predictions = predict_all(
        outer_test,
        fitted
    )

    outer_cache[outer] = predictions

    for name in CONFIGS:

        assert not (
            set(fixed_oof[name])
            & set(predictions[name])
        )

        fixed_oof[name].update(
            predictions[name]
        )

    for model, info in fitted.items():

        calibration_fit_records.append({
            "stage": "OUTER",
            "outer_fold": int(outer),
            "inner_fold": None,
            "model": model,
            "training_boxes":
                info["training_boxes"],
            "training_images":
                info["training_images"]
        })

    print(
        f"Outer {outer}: "
        f"train={len(outer_train)} "
        f"| heldout={len(outer_test)}"
    )

reproduction = []

for name, predictions in fixed_oof.items():

    assert set(predictions) == eligible

    metrics = evaluate(predictions)

    previous = ablation.loc[
        ablation.method.eq(
            REFERENCE_METHODS[name]
        )
    ].iloc[0]

    delta = abs(
        metrics["mAP50_95"]
        - previous.mAP50_95
    )

    reproduction.append({
        "method": name,

        "expected":
            float(previous.mAP50_95),

        "actual":
            float(metrics["mAP50_95"]),

        "absolute_difference":
            float(delta)
    })

reproduction = pd.DataFrame(
    reproduction
)

reproduction.to_csv(
    OUT / "outer_reproduction.csv",
    index=False,
    encoding="utf-8-sig"
)

print(
    reproduction.to_string(
        index=False
    )
)

max_difference = float(
    reproduction.absolute_difference.max()
)

assert max_difference <= 1e-6, (
    "Calibration reproduction mismatch. "
    "Review original calibrator implementation "
    "before proceeding with Nested CV."
)

print("Outer reproduction: PASS")


# ==================================================
# Nested candidate selection
# ==================================================

inner_records = []
outer_records = []
selection_records = []

selected_oof = {}

print("\nNESTED CANDIDATE SELECTION")

for outer in folds:

    outer_test = fold_sha[outer]

    outer_train = eligible - outer_test

    inner_folds = [
        f for f in folds

        if f != outer
    ]

    inner_oof = {
        name: {}

        for name in CONFIGS
    }

    for inner in inner_folds:

        inner_test = fold_sha[inner]

        inner_train = (
            outer_train - inner_test
        )

        verify_split(
            inner_train,
            inner_test,
            forbidden_sha=outer_test
        )

        fitted = fit_calibrators(
            inner_train
        )

        predictions = predict_all(
            inner_test,
            fitted
        )

        for name in CONFIGS:

            assert not (
                set(inner_oof[name])
                & set(predictions[name])
            )

            inner_oof[name].update(
                predictions[name]
            )

        for model, info in fitted.items():

            calibration_fit_records.append({
                "stage": "INNER",

                "outer_fold": int(outer),

                "inner_fold": int(inner),

                "model": model,

                "training_boxes":
                    info["training_boxes"],

                "training_images":
                    info["training_images"]
            })

    current_inner = []

    for name, predictions in (
        inner_oof.items()
    ):

        assert set(predictions) == outer_train

        assert not (
            set(predictions) & outer_test
        )

        metrics = evaluate(
            predictions
        )

        row = {
            "outer_fold": int(outer),

            "method": name,

            "inner_images":
                len(outer_train),

            **metrics
        }

        inner_records.append(row)

        current_inner.append(row)

    frame = pd.DataFrame(
        current_inner
    ).sort_values(
        [
            "mAP50_95",
            "mean_top1_iou",
            "method"
        ],

        ascending=[
            False,
            False,
            True
        ]
    )

    winner = frame.iloc[0]

    selected_method = str(
        winner.method
    )

    outer_predictions = outer_cache[
        outer
    ]

    for name, predictions in (
        outer_predictions.items()
    ):

        metrics = evaluate(
            predictions
        )

        outer_records.append({
            "outer_fold": int(outer),

            "method": name,

            "selected_by_inner_cv":
                name == selected_method,

            "outer_images":
                len(outer_test),

            **metrics
        })

    selected_predictions = (
        outer_predictions[selected_method]
    )

    assert not (
        set(selected_oof)
        & set(selected_predictions)
    )

    selected_oof.update(
        selected_predictions
    )

    selected_metrics = evaluate(
        selected_predictions
    )

    selection_records.append({
        "outer_fold": int(outer),

        "selected_method":
            selected_method,

        "inner_mAP50_95":
            float(winner.mAP50_95),

        "outer_mAP50_95":
            float(
                selected_metrics["mAP50_95"]
            ),

        "outer_top1_iou":
            float(
                selected_metrics[
                    "mean_top1_iou"
                ]
            )
    })

    print(
        f"Outer {outer}: "
        f"selected={selected_method}"
        f" | inner mAP="
        f"{winner.mAP50_95:.5f}"
        f" | outer mAP="
        f"{selected_metrics['mAP50_95']:.5f}",
        flush=True
    )

assert set(selected_oof) == eligible

assert len(calibration_fit_records) == (
    25 * len(MEMBERS)
)


# ==================================================
# Save inner and outer results
# ==================================================

inner_results = pd.DataFrame(
    inner_records
)

outer_results = pd.DataFrame(
    outer_records
)

selections = pd.DataFrame(
    selection_records
)

inner_results.to_csv(
    OUT / "inner_candidate_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

outer_results.to_csv(
    OUT / "outer_candidate_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

selections.to_csv(
    OUT / "nested_selections.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    calibration_fit_records
).to_csv(
    OUT / "calibration_fit_audit.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Pooled outer OOF comparison
# ==================================================

pooled_records = []

all_predictions = {
    **fixed_oof,

    "NESTED_SELECTED":
        selected_oof
}

for name, predictions in (
    all_predictions.items()
):

    metrics = evaluate(
        predictions
    )

    pooled_records.append({
        "method": name,
        **metrics
    })

pooled = pd.DataFrame(
    pooled_records
).sort_values(
    "mAP50_95",
    ascending=False
)

pooled.to_csv(
    OUT / "pooled_outer_oof_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Per-fold descriptive stability
# ==================================================

stability = (
    outer_results.groupby("method")
    .agg(
        mean_fold_mAP50_95=(
            "mAP50_95", "mean"
        ),

        std_fold_mAP50_95=(
            "mAP50_95", "std"
        ),

        min_fold_mAP50_95=(
            "mAP50_95", "min"
        ),

        max_fold_mAP50_95=(
            "mAP50_95", "max"
        ),

        mean_fold_top1_iou=(
            "mean_top1_iou", "mean"
        )
    )
    .reset_index()
)

stability.to_csv(
    OUT / "outer_fold_stability.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Save prediction records
# ==================================================

PRED = OUT / "predictions"
PRED.mkdir(exist_ok=True)

fold_map = valid.set_index(
    "sha256"
).fold.to_dict()

for name, predictions in (
    all_predictions.items()
):

    with (
        PRED / f"{name}.jsonl"
    ).open(
        "w", encoding="utf-8"
    ) as f:

        for digest, (boxes, scores) in (
            predictions.items()
        ):

            f.write(
                json.dumps({
                    "sha256": digest,

                    "fold": int(
                        fold_map[digest]
                    ),

                    "boxes": boxes.tolist(),

                    "scores": scores.tolist(),

                    "coordinate_frame":
                        "NORMALIZED_XYXY"
                }) + "\n"
            )


# ==================================================
# Terminal summary
# ==================================================

print("\nNESTED SELECTIONS")

print(
    selections.round(5)
    .to_string(index=False)
)

print("\nOUTER FOLD MAP50-95")

print(
    outer_results.pivot(
        index="outer_fold",
        columns="method",
        values="mAP50_95"
    ).round(5).to_string()
)

print("\nPOOLED OUTER OOF RESULTS")

print(
    pooled[[
        "method",
        "mAP50",
        "mAP75",
        "mAP50_95",
        "mean_top1_iou",
        "mean_oracle_iou"
    ]].round(5).to_string(index=False)
)

print("\nFOLD STABILITY")

print(
    stability.round(5)
    .to_string(index=False)
)

selection_counts = dict(
    Counter(
        selections.selected_method
    )
)

print("\nSELECTION COUNTS")

print(
    json.dumps(
        selection_counts,
        indent=2
    )
)

nested = pooled.loc[
    pooled.method.eq(
        "NESTED_SELECTED"
    )
].iloc[0]

best_fixed = pooled.loc[
    pooled.method.ne(
        "NESTED_SELECTED"
    )
].iloc[0]

report = {
    "status":
        "RESTRICTED_NESTED_CV_COMPLETE",

    "group": group,

    "images": len(valid),

    "positive_images":
        int(valid.label.astype(int).sum()),

    "outer_folds": len(folds),

    "inner_folds_per_outer": 4,

    "candidate_count": len(CONFIGS),

    "inner_calibration_splits": 20,

    "outer_calibration_splits": 5,

    "individual_model_calibration_fits":
        len(calibration_fit_records),

    "selection_counts":
        selection_counts,

    "nested_selected_metrics":
        json.loads(nested.to_json()),

    "best_fixed_candidate":
        json.loads(best_fixed.to_json()),

    "outer_reproduction_pass": True,

    "maximum_reproduction_difference":
        max_difference,

    "inner_calibrators_refitted": True,

    "outer_calibrators_refitted": True,

    "known_patient_group_separation":
        True,

    "outer_labels_used_for_inner_selection":
        False,

    "candidate_parameters_retuned": False,

    "historical_candidate_selection_on_valid":
        True,

    "entire_historical_search_nested":
        False,

    "test_images_used": False,

    "new_gpu_inference": False,

    "new_neural_network_training": False,

    "final_component_frozen": False,

    "validation_lock_sha256":
        lock_hash,

    "runtime_seconds":
        time.perf_counter() - started
}

(OUT / "nested_cv_report.json").write_text(
    json.dumps(
        report,
        indent=2
    ),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(
    json.dumps(
        report,
        indent=2
    )
)

print("\nRESULTS:", OUT)

