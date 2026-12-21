import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch

from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from classifier_mix_models import (
    sha256_file
)

from classifier_mix_final import (
    aggregate_cached,
    calibrate_logits
)

EXP = Path(__file__).resolve().parent

ROOT = EXP / "results/classifier_mix_v1"

OUT = ROOT / "final_component"

OUT.mkdir(parents=True, exist_ok=True)

assert not (OUT / "_FROZEN.json").exists(), (
    "Classifier MIX already frozen. "
    "Do not overwrite without a new version."
)

SEED = 20261215

source_path = (
    EXP / "compare_classifier_mix_final_candidates.py"
)

source = source_path.read_text(
    encoding="utf-8-sig"
)

marker = "# Main OOF experiment"

assert marker in source

ns = {
    "__file__": str(source_path),
    "__name__": "stage4_reuse"
}

exec(
    compile(
        source.split(marker, 1)[0],
        str(source_path),
        "exec"
    ),
    ns
)

members = ns["members"]
ids = ns["ids"]
y = ns["y"]
P = ns["P"]
Z = ns["Z"]
groups = ns["groups"]
inventory = ns["inventory"]

clip = ns["clip"]
metrics = ns["metrics"]
fit_core = ns["fit_core"]
predict_core = ns["predict_core"]
best_threshold = ns["best_threshold"]

inner_calibration = ns["inner_calibration"]
apply_calibrators = ns["apply_calibrators"]

get_inner_splits = ns["get_inner_splits"]
prepare_inner_data = ns["prepare_inner_data"]

assert len(y) == 187
assert y.sum() == 59

validated = pd.read_csv(
    ROOT / "model_validation/model_validation.csv"
).set_index("model_id")

stability = pd.read_csv(
    ROOT / "stability_final/stability_summary.csv"
).set_index("candidate")

contribution = pd.read_csv(
    ROOT
    / "densenet_contribution_final"
    / "densenet_contribution_summary.csv"
).set_index("candidate")

assert stability.mean_f1.idxmax() == "MIX_B"
assert contribution.mean_f1.idxmax() == "MIX_B"

definitions = {
    c["id"]: c.copy()
    for c in ns["CANDIDATES"]
}

mix_b1 = definitions["MIX_B"].copy()
mix_b1["id"] = "MIX_B1"

mix_b1["indices"] = list(
    mix_b1["indices"]
) + [
    members.index("V5_DenseNet_B")
]

mix_i = definitions["MIX_C"].copy()
mix_i["id"] = "MIX_I"

mix_i["indices"] = [
    i for i in mix_i["indices"]
    if members[i] != "V5_SwinTiny"
]

configs = [
    definitions["MIX_B"],
    mix_b1,
    definitions["MIX_G"],
    mix_i,
    definitions["MIX_C"],
    definitions["MIX_D"]
]

print("=" * 80)
print("CLASSIFIER MIX - FINAL COMPONENT FREEZE")
print("=" * 80)

print("Optimization VALID images:", len(y))
print("Positive:", int(y.sum()))
print("Negative:", int((y == 0).sum()))
print("Default method: MIX_B")


# ==================================================
# Serializable calibration parameters
# ==================================================

def fit_serializable_calibrator(
    y_fit,
    logits,
    method
):

    logits = np.asarray(
        logits, dtype=np.float64
    )

    if method == "RAW":

        return {"method": "RAW"}

    if method == "PLATT":

        model = LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=SEED
        )

        model.fit(
            logits.reshape(-1, 1),
            y_fit
        )

        return {
            "method": "PLATT",
            "coefficient": float(
                model.coef_[0, 0]
            ),
            "intercept": float(
                model.intercept_[0]
            )
        }

    if method == "TEMPERATURE":

        def objective(log_temperature):

            temperature = np.exp(
                log_temperature
            )

            p = clip(
                expit(
                    logits / temperature
                )
            )

            return log_loss(
                y_fit,
                p,
                labels=[0, 1]
            )

        result = minimize_scalar(
            objective,
            bounds=(-3.0, 3.0),
            method="bounded"
        )

        assert result.success

        return {
            "method": "TEMPERATURE",
            "temperature": float(
                np.exp(result.x)
            )
        }

    raise ValueError(method)


# ==================================================
# Final fit of each candidate
# ==================================================

methods = {}
stackers = {}

weight_records = []
threshold_records = []
reproduction_records = []
validation_records = []

for config in configs:

    method = config["id"]
    kind = config["type"]
    calibration = config["calibration"]

    cols = list(config["indices"])

    names = [
        members[i] for i in cols
    ]

    z = Z[:, cols]
    p = P[:, cols]

    if calibration == "RAW":

        p_fit = clip(p)

    else:

        p_fit = inner_calibration(
            y,
            z,
            groups,
            calibration
        )

    fitted = fit_core(
        kind,
        y,
        p_fit,
        names
    )

    if kind == "GB_STACK":

        inner = prepare_inner_data(
            y,
            z,
            groups,
            get_inner_splits(
                y, groups
            ),
            calibration
        )

        q_threshold = np.full(
            len(y), np.nan
        )

        for data in inner:

            a = data["fit"]
            b = data["evaluate"]

            inner_model = fit_core(
                kind,
                y[a],
                data["p_fit"],
                names
            )

            q_threshold[b] = predict_core(
                kind,
                inner_model,
                data["p_eval"],
                names
            )

        assert np.isfinite(
            q_threshold
        ).all()

        threshold_source = (
            "GROUPED_INNER_OOF"
        )

    else:

        q_threshold = predict_core(
            kind,
            fitted,
            p_fit,
            names
        )

        threshold_source = (
            "FULL_OPTIMIZATION_VALID_FIT"
        )

    threshold = float(
        best_threshold(
            y,
            q_threshold
        )
    )

    if kind == "PAIR":

        pair = fitted["pair"]

        names = [
            names[i] for i in pair
        ]

        cols = [
            cols[i] for i in pair
        ]

        z = Z[:, cols]
        p = P[:, cols]

        fitted = {"pair": [0, 1]}

    calibrators = [
        fit_serializable_calibrator(
            y,
            z[:, j],
            calibration
        )
        for j in range(len(names))
    ]

    if calibration == "RAW":

        p_deploy = clip(p)

    else:

        p_deploy = np.vstack([
            calibrate_logits(
                row,
                calibrators
            )
            for row in z
        ])

        reference_calibration = (
            apply_calibrators(
                y,
                z,
                z,
                calibration
            )
        )

        calibration_difference = float(
            np.max(
                np.abs(
                    p_deploy
                    - reference_calibration
                )
            )
        )

        assert calibration_difference < 1e-6, (
            method,
            calibration_difference
        )

    method_config = {
        "id": method,
        "kind": kind,
        "models": names,

        "architectures": [
            str(
                inventory.loc[
                    m, "architecture"
                ]
            )
            for m in names
        ],

        "calibration": calibration,
        "calibrators": calibrators,

        "threshold": threshold,
        "threshold_source":
            threshold_source,

        "weights": None,
        "stacker_file": None
    }

    if kind == "F1_WEIGHTED":

        method_config["weights"] = [
            float(w)
            for w in fitted["weights"]
        ]

    elif kind == "PAIR":

        method_config["weights"] = [
            0.5, 0.5
        ]

    elif kind == "GB_STACK":

        filename = (
            f"{method.lower()}_stacker.joblib"
        )

        joblib.dump(
            fitted["model"],
            OUT / filename,
            compress=3
        )

        method_config["stacker_file"] = (
            filename
        )

        stackers[method] = joblib.load(
            OUT / filename
        )

    methods[method] = method_config

    reference = predict_core(
        kind,
        fitted,
        p_deploy,
        names
    )

    actual = np.asarray([
        aggregate_cached(
            p[j],
            z[j],
            method_config,
            stackers.get(method)
        )["fracture_probability"]
        for j in range(len(y))
    ])

    max_difference = float(
        np.max(
            np.abs(
                reference - actual
            )
        )
    )

    assert max_difference < 1e-8, (
        method,
        max_difference
    )

    h = (
        actual >= threshold
    ).astype(int)

    reference_h = (
        reference >= threshold
    ).astype(int)

    assert np.array_equal(
        h,
        reference_h
    )

    reproduction_records.append({
        "method": method,
        "images": len(y),
        "max_probability_difference":
            max_difference,
        "different_decisions": int(
            (h != reference_h).sum()
        ),
        "status": "PASS"
    })

    validation_records.append({
        "method": method,
        "evaluation_type":
            "FULL_VALID_REFIT_NOT_OOF",
        "model_count": len(names),
        **metrics(y, actual, h)
    })

    threshold_records.append({
        "method": method,
        "threshold": threshold,
        "source": threshold_source
    })

    if method_config["weights"] is not None:

        for model_id, weight in zip(
            names,
            method_config["weights"]
        ):

            weight_records.append({
                "method": method,
                "model_id": model_id,
                "weight": weight
            })

    print(
        f"{method:<8} | "
        f"Models={len(names):2d} | "
        f"Threshold={threshold:.4f} | "
        f"Reproduction=PASS"
    )


# ==================================================
# DenseNet161 individual reference
# ==================================================

dense_name = "V5_DenseNet_B"

col = members.index(
    dense_name
)

p = clip(P[:, col])
z = Z[:, col]

threshold = float(
    best_threshold(y, p)
)

dense_config = {
    "id": "DENSENET_V5_B",
    "kind": "INDIVIDUAL",
    "models": [dense_name],
    "architectures": ["DenseNet161"],
    "calibration": "RAW",
    "calibrators": [{"method": "RAW"}],
    "threshold": threshold,
    "threshold_source":
        "FULL_OPTIMIZATION_VALID_FIT",
    "weights": [1.0],
    "stacker_file": None
}

methods["DENSENET_V5_B"] = dense_config

actual = np.asarray([
    aggregate_cached(
        [p[j]],
        [z[j]],
        dense_config
    )["fracture_probability"]
    for j in range(len(y))
])

assert np.max(
    np.abs(actual - p)
) < 1e-8

h = (actual >= threshold).astype(int)

validation_records.append({
    "method": "DENSENET_V5_B",
    "evaluation_type":
        "FULL_VALID_REFIT_NOT_OOF",
    "model_count": 1,
    **metrics(y, actual, h)
})

reproduction_records.append({
    "method": "DENSENET_V5_B",
    "images": len(y),
    "max_probability_difference": float(
        np.max(
            np.abs(actual - p)
        )
    ),
    "different_decisions": 0,
    "status": "PASS"
})

threshold_records.append({
    "method": "DENSENET_V5_B",
    "threshold": threshold,
    "source": "FULL_OPTIMIZATION_VALID_FIT"
})

weight_records.append({
    "method": "DENSENET_V5_B",
    "model_id": dense_name,
    "weight": 1.0
})


# ==================================================
# Final checkpoint registry
# ==================================================

registry = {}

required_models = sorted({
    m
    for config in methods.values()
    for m in config["models"]
})

for model_id in required_models:

    row = inventory.loc[model_id]

    path = Path(
        row.weights
    ).resolve()

    assert path.is_relative_to(
        EXP.resolve()
    )

    assert sha256_file(path) == (
        row.sha256
    )

    verified = validated.loc[
        model_id
    ]

    assert verified.status == "PASSED"

    registry[model_id] = {
        "architecture":
            str(row.architecture),

        "relative_weights":
            str(path.relative_to(EXP)),

        "state_dict_key":
            str(row.state_dict_key),

        "checkpoint_sha256":
            str(row.sha256),

        "state_dict_sha256":
            str(
                verified.state_dict_sha256
            ),

        "image_size":
            int(verified.image_size),

        "preprocessing":
            "PADDING",

        "precision":
            "FP32"
    }


# ==================================================
# Save artifacts
# ==================================================

final_config = {
    "version": "classifier_mix_v1",

    "default_method":
        "MIX_B",

    "optimization_validation_images":
        len(y),

    "positive": int(y.sum()),

    "negative": int((y == 0).sum()),

    "model_registry":
        registry,

    "methods":
        methods,

    "selection_basis":
        "REPEATED_GROUPED_VALID_CV",

    "probability_calibration_note":
        "MIX_B and MIX_B1 use uncalibrated weighted sigmoid scores.",

    "disagreement_definition":
        "2 * min(raw_positive_vote_fraction, 1 - raw_positive_vote_fraction), individual threshold 0.5"
}

config_path = (
    OUT / "classifier_mix_config.json"
)

config_path.write_text(
    json.dumps(
        final_config,
        indent=2
    ),
    encoding="utf-8"
)

weights = pd.DataFrame(
    weight_records
)

thresholds = pd.DataFrame(
    threshold_records
)

reproduction = pd.DataFrame(
    reproduction_records
)

validation = pd.DataFrame(
    validation_records
)

weights.to_csv(
    OUT / "final_model_weights.csv",
    index=False,
    encoding="utf-8-sig"
)

thresholds.to_csv(
    OUT / "final_thresholds.csv",
    index=False,
    encoding="utf-8-sig"
)

reproduction.to_csv(
    OUT / "final_component_reproduction.csv",
    index=False,
    encoding="utf-8-sig"
)

validation.to_csv(
    OUT / "final_validation_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

artifact_sha = {
    path.name: sha256_file(path)
    for path in OUT.iterdir()
    if path.is_file()
    and path.name != "_FROZEN.json"
}

source_files = [
    "classifier_mix_final.py",
    "classifier_mix_models.py",
    "freeze_classifier_mix_final.py"
]

source_sha = {
    name: sha256_file(EXP / name)
    for name in source_files
}

lock = {
    "status": "FROZEN",

    "version": "classifier_mix_v1",

    "default_method": "MIX_B",

    "methods": list(methods),

    "unique_neural_models":
        len(registry),

    "optimization_validation_images":
        len(y),

    "config_sha256":
        sha256_file(config_path),

    "artifact_sha256":
        artifact_sha,

    "source_sha256":
        source_sha,

    "validation_manifest_lock_sha256":
        sha256_file(
            ROOT
            / "optimization_validation"
            / "_FROZEN.json"
        ),

    "prediction_registry_sha256":
        sha256_file(
            ROOT
            / "inference_corrected"
            / "all_classifier_predictions.csv"
        ),

    "fit_source_sha256":
        sha256_file(source_path),

    "torch_version":
        str(torch.__version__),

    "sklearn_version":
        sklearn.__version__,

    "all_cached_reproduction_passed":
        True,

    "live_reproduction_verified":
        False,

    "test_datasets_accessed":
        False,

    "neural_network_retraining":
        False,

    "final_independent_performance_established":
        False
}

(OUT / "_FROZEN.json").write_text(
    json.dumps(lock, indent=2),
    encoding="utf-8"
)


# ==================================================
# Compact terminal output
# ==================================================

print("\nFINAL MIX B WEIGHTS")

print(
    weights[
        weights.method == "MIX_B"
    ].round(6).to_string(index=False)
)

print("\nFINAL MIX B1 WEIGHTS")

print(
    weights[
        weights.method == "MIX_B1"
    ].round(6).to_string(index=False)
)

print("\nFINAL THRESHOLDS")

print(
    thresholds.round(6)
    .to_string(index=False)
)

print("\nFINAL MIX G MODELS")

for model_id in methods["MIX_G"]["models"]:

    print(model_id)

print("\nCOMPONENT REPRODUCTION")

print(
    reproduction.to_string(index=False)
)

print("\nFULL VALID REFIT METRICS - NOT OOF")

print(
    validation[[
        "method",
        "model_count",
        "f1",
        "sensitivity",
        "specificity",
        "roc_auc",
        "brier",
        "fn",
        "fp"
    ]].round(4).to_string(index=False)
)

print("\nFINAL SUMMARY")

print(json.dumps({
    "status": lock["status"],
    "default_method": "MIX_B",
    "frozen_methods": len(methods),
    "unique_neural_models": len(registry),
    "optimization_validation_images": len(y),
    "cached_reproduction_checks":
        len(y) * len(methods),
    "all_reproduction_passed": True,
    "live_reproduction_verified": False,
    "test_datasets_accessed": False,
    "config_sha256":
        lock["config_sha256"]
}, indent=2))

print("\nRESULTS:", OUT)


