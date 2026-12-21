import json
import hashlib
import time

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

from sklearn.isotonic import IsotonicRegression

from scipy.special import logit

EXP = Path(__file__).resolve().parent

DET = EXP / "results/detector_mix_v1"
ANA = DET / "anatomy_integration"

OUT = DET / "final_component"
OUT.mkdir(parents=True, exist_ok=True)

EPS = 1e-6

started = time.perf_counter()

print("=" * 90)
print("DETECTOR MIX - FINAL CALIBRATION AND CONFIGURATION")
print("=" * 90)


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def write_json(path, value):

    Path(path).write_text(

        json.dumps(
            value,
            indent=2,
            allow_nan=False
        ),

        encoding="utf-8"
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


# ==================================================
# Verify frozen validation and previous stages.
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

assert sha256_file(valid_path) == entry["sha256"]

valid = pd.read_csv(
    valid_path,
    dtype={"sha256": str}
)

assert len(valid) == 154

assert valid.sha256.is_unique

assert valid.label.astype(int).sum() == 46

assert (

    valid.groupby("patient_group")
    .fold.nunique().max()

) == 1

eligible = set(valid.sha256)

required_reports = {

    "nested_cv":

        ANA / "nested_cv"
        / "nested_cv_report.json",

    "dual_scoring":

        ANA / "dual_scoring"
        / "dual_scoring_report.json",

    "adaptive_consensus":

        ANA / "adaptive_consensus"
        / "adaptive_consensus_report.json",

    "final_error_analysis":

        ANA / "final_error_analysis"
        / "final_error_analysis_report.json"
}

expected_statuses = {

    "nested_cv":
        "RESTRICTED_NESTED_CV_COMPLETE",

    "dual_scoring":
        "DUAL_SCORING_COMPLETE",

    "adaptive_consensus":
        "ADAPTIVE_CONSENSUS_COMPLETE",

    "final_error_analysis":
        "DETECTOR_FINAL_ERROR_ANALYSIS_COMPLETE"
}

for name, path in required_reports.items():

    report = read_json(path)

    assert report["status"] == (
        expected_statuses[name]
    )

    assert report[
        "validation_lock_sha256"
    ] == lock_hash

    assert not report["test_images_used"]

print("Frozen validation: PASS")

print("Previous research stages: PASS")

print("Images:", len(valid))

print("Positive:", int(valid.label.sum()))


# ==================================================
# Verify anatomy component.
# ==================================================

anatomy_dir = (

    EXP / "results/anatomy_mix_v1"
    / "final_component"
)

anatomy_lock_path = (

    anatomy_dir / "_FROZEN.json"
)

anatomy_config_path = (

    anatomy_dir / "anatomy_mix_config.json"
)

assert anatomy_lock_path.is_file()

assert anatomy_config_path.is_file()

anatomy_lock_hash = sha256_file(
    anatomy_lock_path
)

assert anatomy_lock_hash == (

    lock["anatomy_component_lock_sha256"]
)

print("Frozen Anatomy MIX: PASS")


# ==================================================
# Model registry.
# ==================================================

registry_path = (

    DET / "registry"
    / "detector_model_registry.csv"
)

registry = pd.read_csv(
    registry_path,
    dtype={"checkpoint_sha256": str}
)

MEMBERS = [

    "YOLO11s_V5_C",

    "YOLO26s_V5_C",

    "YOLOv8s_V5_C",

    "FasterRCNN_V5_A"
]

assert registry.model_id.is_unique

registry = registry.set_index(
    "model_id"
)

model_configs = {}

for model_id in MEMBERS:

    row = registry.loc[model_id]

    weights_path = Path(
        row.weights_path
    )

    if not weights_path.is_absolute():

        weights_path = EXP / weights_path

    assert weights_path.is_file()

    digest = sha256_file(
        weights_path
    )

    assert digest == row.checkpoint_sha256

    model_configs[model_id] = {

        "model_id": model_id,

        "architecture_family":
            str(row.architecture_family),

        "weights_path":
            str(weights_path.resolve()),

        "checkpoint_sha256":
            digest,

        "state_dict_sha256":
            str(row.state_dict_sha256),

        "checkpoint_state_key":
            str(row.checkpoint_state_key),

        "imgsz":
            (None if pd.isna(row.imgsz) else int(row.imgsz))
    }

    print(

        f"{model_id}: "
        f"checkpoint PASS"
        f" | imgsz={row.imgsz}"
    )


# ==================================================
# Recover original inference configurations.
# ==================================================

for model_id in MEMBERS:

    path = (

        DET / "inference"
        / "model_predictions"
        / f"{model_id}.jsonl"
    )

    assert path.is_file()

    configurations = {}

    count = 0

    with path.open(
        encoding="utf-8-sig"
    ) as f:

        for line in f:

            row = json.loads(line)

            config = row["config"]

            assert config["model_id"] == model_id

            assert config[
                "checkpoint_sha256"
            ] == model_configs[model_id][
                "checkpoint_sha256"
            ]

            key = json.dumps(
                config,
                sort_keys=True
            )

            configurations[key] = config

            count += 1

    assert len(configurations) == 1, (

        model_id,
        len(configurations)
    )

    model_configs[model_id][
        "original_inference_config"
    ] = next(
        iter(configurations.values())
    )

    model_configs[model_id][
        "cached_prediction_records"
    ] = count

    print(

        f"{model_id}: "
        f"inference configuration PASS"
    )


# ==================================================
# Load only eligible validation calibration data.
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

    data.model_id.isin(MEMBERS)

    & data.sha256.isin(eligible)

].copy()

assert len(data) == 11230

assert set(data.sha256) <= eligible

assert data.raw_confidence.between(
    0, 1
).all()

assert data.actual_iou.between(
    0, 1
).all()

print("\nCalibration records:", len(data))


def image_weights(frame):

    counts = (

        frame.groupby("sha256")
        .sha256.transform("size")
        .to_numpy(dtype=float)
    )

    weights = 1.0 / counts

    return weights / weights.mean()


def beta_features(scores):

    p = np.clip(

        np.asarray(
            scores,
            dtype=float
        ),

        EPS,

        1 - EPS
    )

    return np.column_stack([

        np.log(p),

        -np.log1p(-p)
    ])


def platt_features(scores):

    p = np.clip(

        np.asarray(
            scores,
            dtype=float
        ),

        EPS,

        1 - EPS
    )

    return logit(p).reshape(-1, 1)


def fit_binary(
    raw,
    target,
    weights,
    method
):

    if len(np.unique(target)) < 2:

        return {

            "type": "CONSTANT",

            "value":

                float(
                    np.average(
                        target,
                        weights=weights
                    )
                )
        }

    if method == "BETA":

        X = beta_features(raw)

    elif method == "PLATT":

        X = platt_features(raw)

    else:

        raise ValueError(method)

    estimator = LogisticRegression(

        C=1.0,

        max_iter=1000
    )

    estimator.fit(

        X,

        target,

        sample_weight=weights
    )

    return {

        "type": method,

        "coef":

            estimator.coef_[0].tolist(),

        "intercept":

            float(estimator.intercept_[0]),

        "clip_epsilon": EPS
    }


# ==================================================
# Fit final calibration parameters on full VALID.
# ==================================================

calibrators = {}

fit_records = []

for model_id in MEMBERS:

    frame = data[
        data.model_id.eq(model_id)
    ].copy()

    assert len(frame) > 0

    raw = frame.raw_confidence.to_numpy(
        dtype=float
    )

    y50 = frame.iou50.to_numpy(
        dtype=int
    )

    y75 = frame.iou75.to_numpy(
        dtype=int
    )

    actual = frame.actual_iou.to_numpy(
        dtype=float
    )

    weights = image_weights(frame)

    beta50 = fit_binary(

        raw,

        y50,

        weights,

        "BETA"
    )

    platt75 = fit_binary(

        raw,

        y75,

        weights,

        "PLATT"
    )

    expected = IsotonicRegression(

        y_min=0.0,

        y_max=1.0,

        out_of_bounds="clip"
    )

    expected.fit(

        raw,

        actual,

        sample_weight=weights
    )

    calibrators[model_id] = {

        "BETA50": beta50,

        "PLATT75": platt75,

        "EXPECTED_IOU": {

            "type": "ISOTONIC",

            "x_thresholds":

                expected.X_thresholds_.tolist(),

            "y_thresholds":

                expected.y_thresholds_.tolist(),

            "out_of_bounds": "clip"
        }
    }

    fit_records.append({

        "model_id": model_id,

        "calibration_boxes": len(frame),

        "calibration_images":
            frame.sha256.nunique(),

        "iou50_positive_boxes":
            int(y50.sum()),

        "iou75_positive_boxes":
            int(y75.sum()),

        "isotonic_knots":
            len(expected.X_thresholds_)
    })

fit_summary = pd.DataFrame(
    fit_records
)

fit_summary.to_csv(

    OUT / "final_calibrator_fit_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

calibrator_path = (

    OUT / "detector_mix_calibrators.json"
)

write_json(
    calibrator_path,
    calibrators
)

print("\nFINAL CALIBRATOR FIT")

print(
    fit_summary.to_string(index=False)
)


# ==================================================
# Verify serialized calibrator behavior.
# ==================================================

from scipy.special import expit


def predict_binary(config, scores):

    scores = np.asarray(
        scores,
        dtype=float
    )

    mode = config["type"]

    if mode == "CONSTANT":

        return np.full(
            len(scores),
            config["value"]
        )

    if mode == "BETA":

        X = beta_features(scores)

    elif mode == "PLATT":

        X = platt_features(scores)

    else:

        raise ValueError(mode)

    coefficients = np.asarray(
        config["coef"]
    )

    return expit(

        X @ coefficients

        + config["intercept"]
    )


def predict_expected(config, scores):

    return np.interp(

        np.asarray(scores, dtype=float),

        np.asarray(
            config["x_thresholds"]
        ),

        np.asarray(
            config["y_thresholds"]
        )
    )


loaded = read_json(calibrator_path)

probe = np.linspace(
    0, 1, 1001
)

calibration_checks = []

for model_id in MEMBERS:

    cfg = loaded[model_id]

    p50 = predict_binary(
        cfg["BETA50"],
        probe
    )

    p75 = predict_binary(
        cfg["PLATT75"],
        probe
    )

    expected = predict_expected(
        cfg["EXPECTED_IOU"],
        probe
    )

    for name, result in [

        ("BETA50", p50),

        ("PLATT75", p75),

        ("EXPECTED_IOU", expected)
    ]:

        assert np.isfinite(result).all()

        assert (
            (result >= 0)
            & (result <= 1)
        ).all()

        calibration_checks.append({

            "model_id": model_id,

            "calibrator": name,

            "minimum":
                float(result.min()),

            "maximum":
                float(result.max()),

            "nondecreasing":

                bool(
                    np.all(
                        np.diff(result) >= -1e-10
                    )
                )
        })

print("\nSerialized calibration: PASS")

print(
    pd.DataFrame(
        calibration_checks
    ).round(6).to_string(index=False)
)

pd.DataFrame(
    calibration_checks
).to_csv(

    OUT / "calibrator_serialization_checks.csv",

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# Final detector methods.
# ==================================================

BASE = {

    "members": MEMBERS.copy(),

    "score_mode": "RAW_BETA_50",

    "coordinate_mode": "EXPECTED_IOU",

    "architecture_balance": True,

    "consensus_power": 1.5,

    "input_threshold": 0.01,

    "top_k_per_model": 10,

    "fusion_iou": 0.15,

    "pre_anatomy": True,

    "pre_anatomy_profile": "P1_RANKING",

    "pre_anatomy_feature": "ANATOMY_IOU_X2",

    "pre_anatomy_mode": "LOGIT",

    "pre_anatomy_alpha": 0.75,

    "post_anatomy": True,

    "post_anatomy_feature": "ANATOMY_IOU",

    "post_anatomy_mode": "LOGIT",

    "post_anatomy_alpha": 0.20
}

methods = {

    "MIX_FULL_HYBRID": {

        **BASE
    },

    "MIX_FULL_PRE": {

        **BASE,

        "post_anatomy": False
    },

    "MIX_FULL_RAW": {

        **BASE,

        "score_mode": "RAW"
    },

    "MIX_FULL_NO_ANATOMY": {

        **BASE,

        "pre_anatomy": False,

        "post_anatomy": False
    },

    "MIX_FAST": {

        **BASE,

        "members": [

            "YOLO11s_V5_C",

            "YOLOv8s_V5_C"
        ]
    }
}

# ==================================================
# Attach OOF reference results.
# ==================================================

ablation_path = (

    ANA / "ablation_analysis"
    / "all_ablation_results.csv"
)

ablation = pd.read_csv(
    ablation_path
).set_index("method")

references = {

    "MIX_FULL_HYBRID":
        "A0_FULL_HYBRID",

    "MIX_FULL_PRE":
        "A3_NO_POST_ANATOMY",

    "MIX_FULL_RAW":
        "A4_NO_BETA_CALIBRATION",

    "MIX_FULL_NO_ANATOMY":
        "A1_NO_ANATOMY",

    "MIX_FAST":
        "A13_TWO_MODELS"
}

metric_names = [

    "mAP50",

    "mAP75",

    "mAP50_95",

    "mean_top1_iou",

    "mean_oracle_iou"
]

for name, source_method in references.items():

    methods[name][
        "reference_ablation"
    ] = source_method

    methods[name]["oof_metrics"] = {

        metric:

            float(
                ablation.loc[
                    source_method,
                    metric
                ]
            )

        for metric in metric_names
    }


# ==================================================
# Final configuration.
#
# Preparation only. No FROZEN marker is created.
# ==================================================

config = {

    "status": "PREPARED_NOT_FROZEN",

    "component": "DetectorMIX",

    "version": "1.0",

    "default_method": "MIX_FULL_HYBRID",

    "validation_group": group,

    "validation_images": len(valid),

    "validation_positive":
        int(valid.label.sum()),

    "validation_lock_sha256":
        lock_hash,

    "model_registry_sha256":
        sha256_file(registry_path),

    "calibration_data_sha256":
        sha256_file(calibration_path),

    "calibrator_file":
        str(calibrator_path.resolve()),

    "calibrator_sha256":
        sha256_file(calibrator_path),

    "calibration_fit_scope":
        "FULL_CLEAN_VALID_154",

    "calibration_target":

        "GEOMETRIC_MATCH_NOT_CLINICAL_PROBABILITY",

    "anatomy_method": "MIX_E",

    "anatomy_lock_path":
        str(anatomy_lock_path.resolve()),

    "anatomy_lock_sha256":
        anatomy_lock_hash,

    "anatomy_config_sha256":
        sha256_file(anatomy_config_path),

    "models": model_configs,

    "methods": methods,

    "output_contract": {

        "coordinate_frame":
            "NORMALIZED_XYXY",

        "return_fused_predictions": True,

        "return_individual_predictions": True,

        "return_calibrated_scores": True,

        "return_cluster_members": True,

        "return_consensus_features": True,

        "return_uncertainty_features": True,

        "return_timing": True,

        "return_anatomy_diagnostics": True
    },

    "fusion_v6_candidate_policy": {

        "status":
            "NOT_YET_OPTIMIZED",

        "preserve_all_cached_candidates":
            True,

        "recommended_initial_hybrid_top_k":
            10,

        "recommended_initial_individual_top_k":
            5,

        "hard_filtering_by_classifier":
            False,

        "hard_filtering_by_anatomy":
            False
    },

    "research_report_sha256": {

        name: sha256_file(path)

        for name, path in required_reports.items()
    },

    "excluded_experimental_components": [

        "ADAPTIVE_CONSENSUS",

        "LEARNED_SCORING",

        "LEARNED_GEOMETRY_CORRECTION"
    ],

    "test_images_used": False
}

config_path = (

    OUT / "detector_mix_config.json"
)

write_json(
    config_path,
    config
)

print("\nFINAL METHODS")

for name, cfg in methods.items():

    metrics = cfg["oof_metrics"]

    print(

        f"{name:<24}"

        f" | models={len(cfg['members'])}"

        f" | mAP50-95="

        f"{metrics['mAP50_95']:.6f}"

        f" | Top1="

        f"{metrics['mean_top1_iou']:.6f}"
    )

report = {

    "status":
        "DETECTOR_FINAL_CONFIGURATION_PREPARED",

    "models": len(model_configs),

    "methods": len(methods),

    "calibrators":
        len(calibrators) * 3,

    "calibration_images":
        len(valid),

    "calibration_boxes":
        len(data),

    "default_method":
        config["default_method"],

    "checkpoint_integrity_pass": True,

    "original_inference_configs_verified": True,

    "calibration_serialization_pass": True,

    "anatomy_component_integrity_pass": True,

    "configuration_sha256":
        sha256_file(config_path),

    "calibrator_sha256":
        sha256_file(calibrator_path),

    "validation_lock_sha256":
        lock_hash,

    "runtime_component_created": False,

    "gpu_benchmark_completed": False,

    "final_component_frozen": False,

    "test_images_used": False,

    "runtime_seconds":
        time.perf_counter() - started
}

write_json(

    OUT / "preparation_report.json",

    report
)

print("\nFINAL SUMMARY")

print(
    json.dumps(
        report,
        indent=2
    )
)

print("\nRESULTS:", OUT)


