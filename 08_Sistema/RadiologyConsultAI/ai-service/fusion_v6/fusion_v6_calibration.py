import numpy as np
import pandas as pd

from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

EPS = 1e-6

CALIBRATION_METHODS = [
    "BETA50",
    "PLATT75",
    "EXPECTED_IOU"
]


# ==================================================
# Score transformations.
# ==================================================

def clip_scores(scores, epsilon=EPS):

    scores = np.asarray(
        scores,
        dtype=np.float64
    ).reshape(-1)

    assert np.isfinite(scores).all()

    return np.clip(
        scores,
        epsilon,
        1-epsilon
    )


def beta_features(scores):

    p = clip_scores(scores)

    return np.column_stack([

        np.log(p),

        -np.log1p(-p)
    ])


def platt_features(scores):

    p = clip_scores(scores)

    return (

        np.log(p)

        - np.log1p(-p)

    ).reshape(-1, 1)


# ==================================================
# Equal total weight per image.
#
# Avoid Faster R-CNN or images with many candidates
# dominating the calibration objective.
# ==================================================

def image_balanced_weights(frame):

    counts = frame.groupby(

        "sha256"

    )["sha256"].transform("size")

    weights = (

        1.0 / counts.to_numpy(
            dtype=np.float64
        )
    )

    weights *= len(weights) / weights.sum()

    assert np.isfinite(weights).all()

    assert (weights > 0).all()

    return weights


# ==================================================
# Fit a single calibration model.
# ==================================================

def fit_calibrator(
    scores,
    targets,
    method,
    weights=None
):

    scores = clip_scores(scores)

    targets = np.asarray(
        targets,
        dtype=np.float64
    ).reshape(-1)

    assert len(scores) == len(targets)

    assert len(scores) > 0

    assert np.isfinite(targets).all()

    if weights is None:

        weights = np.ones(
            len(scores),
            dtype=np.float64
        )

    else:

        weights = np.asarray(
            weights,
            dtype=np.float64
        )

    assert len(weights) == len(scores)

    # Handle training splits with only one
    # target value without accessing heldout data.

    if np.unique(targets).size < 2:

        return {

            "type": "CONSTANT",

            "value": float(
                np.average(
                    targets,
                    weights=weights
                )
            )
        }

    if method == "BETA50":

        x = beta_features(scores)

        model = LogisticRegression(

            C=1.0,

            solver="lbfgs",

            max_iter=2000,

            random_state=20261216
        )

        model.fit(

            x,

            targets.astype(int),

            sample_weight=weights
        )

        return {

            "type": "BETA",

            "coef":

                model.coef_[0].tolist(),

            "intercept":

                float(model.intercept_[0]),

            "clip_epsilon": EPS
        }

    if method == "PLATT75":

        x = platt_features(scores)

        model = LogisticRegression(

            C=1.0,

            solver="lbfgs",

            max_iter=2000,

            random_state=20261216
        )

        model.fit(

            x,

            targets.astype(int),

            sample_weight=weights
        )

        return {

            "type": "PLATT",

            "coef":

                model.coef_[0].tolist(),

            "intercept":

                float(model.intercept_[0]),

            "clip_epsilon": EPS
        }

    if method == "EXPECTED_IOU":

        model = IsotonicRegression(

            y_min=0.0,

            y_max=1.0,

            increasing=True,

            out_of_bounds="clip"
        )

        model.fit(

            scores,

            targets,

            sample_weight=weights
        )

        return {

            "type": "ISOTONIC",

            "x_thresholds":

                model.X_thresholds_.tolist(),

            "y_thresholds":

                model.y_thresholds_.tolist(),

            "out_of_bounds": "clip"
        }

    raise ValueError(method)


# ==================================================
# Apply serialized Fusion calibrator.
# ==================================================

def predict_calibrator(calibrator, scores):

    scores = np.asarray(

        scores,

        dtype=np.float64

    ).reshape(-1)

    kind = calibrator["type"]

    epsilon = calibrator.get(
        "clip_epsilon",
        EPS
    )

    p = clip_scores(scores, epsilon)

    if kind == "CONSTANT":

        output = np.full(

            len(scores),

            calibrator["value"],

            dtype=np.float64
        )

    elif kind == "BETA":

        x = np.column_stack([

            np.log(p),

            -np.log1p(-p)
        ])

        coef = np.asarray(
            calibrator["coef"]
        )

        output = expit(

            x @ coef

            + calibrator["intercept"]
        )

    elif kind == "PLATT":

        x = (

            np.log(p)

            - np.log1p(-p)
        )

        output = expit(

            x * calibrator["coef"][0]

            + calibrator["intercept"]
        )

    elif kind == "ISOTONIC":

        output = np.interp(

            p,

            calibrator["x_thresholds"],

            calibrator["y_thresholds"]
        )

    else:

        raise ValueError(kind)

    assert np.isfinite(output).all()

    return np.clip(
        output,
        0,
        1
    )


# ==================================================
# Fit detector-specific calibrators.
#
# This function receives training data ONLY.
# ==================================================

def fit_detector_calibrators(training_frame):

    required = {

        "sha256",

        "source_model",

        "detector_score",

        "max_gt_iou",

        "target_iou50",

        "target_iou75"
    }

    assert required <= set(
        training_frame.columns
    )

    output = {}

    for model, frame in training_frame.groupby(
        "source_model"
    ):

        weights = image_balanced_weights(
            frame
        )

        output[model] = {

            "BETA50":

                fit_calibrator(

                    frame.detector_score,

                    frame.target_iou50,

                    "BETA50",

                    weights
                ),

            "PLATT75":

                fit_calibrator(

                    frame.detector_score,

                    frame.target_iou75,

                    "PLATT75",

                    weights
                ),

            "EXPECTED_IOU":

                fit_calibrator(

                    frame.detector_score,

                    frame.max_gt_iou,

                    "EXPECTED_IOU",

                    weights
                )
        }

    return output


# ==================================================
# Generate GT-independent calibrated features.
# ==================================================

def transform_detector_candidates(
    frame,
    calibrators
):

    result = frame[[

        "candidate_id",

        "sha256",

        "source_model",

        "detector_score"

    ]].copy()

    for column in [

        "beta50",

        "platt75",

        "expected_iou",

        "raw_beta50"

    ]:

        result[column] = np.nan

    for model, subset in result.groupby(
        "source_model"
    ):

        assert model in calibrators

        params = calibrators[model]

        idx = subset.index

        raw = subset.detector_score.to_numpy()

        beta = predict_calibrator(

            params["BETA50"],

            raw
        )

        platt = predict_calibrator(

            params["PLATT75"],

            raw
        )

        expected = predict_calibrator(

            params["EXPECTED_IOU"],

            raw
        )

        result.loc[idx, "beta50"] = beta

        result.loc[idx, "platt75"] = platt

        result.loc[idx, "expected_iou"] = expected

        result.loc[idx, "raw_beta50"] = (

            0.5 * raw

            + 0.5 * beta
        )

    assert not result.isna().any().any()

    return result


# ==================================================
# Strict train / heldout separation.
# Reusable for both outer and inner CV splits.
# ==================================================

def fit_for_split(
    data,
    training_digests,
    heldout_digests
):

    training_digests = set(training_digests)

    heldout_digests = set(heldout_digests)

    assert not (

        training_digests

        & heldout_digests
    )

    training = data[

        data.sha256.isin(training_digests)

    ].copy()

    heldout = data[

        data.sha256.isin(heldout_digests)

    ].copy()

    if "patient_group" in data.columns:

        assert not (

            set(training.patient_group)

            & set(heldout.patient_group)
        )

    assert len(training) > 0
    assert len(heldout) > 0

    calibrators = fit_detector_calibrators(
        training
    )

    predictions = transform_detector_candidates(

        heldout,

        calibrators
    )

    return calibrators, predictions

