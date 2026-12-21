import json
import time
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

from detector_mix_final import (
    DetectorMIX,
    CONFIG_PATH,
    predict_binary,
    predict_expected
)

EXP = Path(__file__).resolve().parent

DET = EXP / "results/detector_mix_v1"
ANA = DET / "anatomy_integration"

FINAL = DET / "final_component"

OUT = FINAL / "algorithm_verification"
OUT.mkdir(parents=True, exist_ok=True)

EPS = 1e-6

started = time.perf_counter()

print("=" * 90)
print("DETECTOR MIX - FINAL ALGORITHM VERIFICATION")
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


# ==================================================
# Verify runtime provenance.
# ==================================================

config = read_json(CONFIG_PATH)

build = read_json(
    FINAL / "runtime_build_report.json"
)

preparation = read_json(
    FINAL / "preparation_report.json"
)

runtime_path = (
    EXP / "detector_mix_final.py"
)

assert sha256_file(runtime_path) == (
    build["runtime_sha256"]
)

assert sha256_file(CONFIG_PATH) == (
    preparation["configuration_sha256"]
)

assert sha256_file(
    config["calibrator_file"]
) == config["calibrator_sha256"]

assert not (
    FINAL / "_FROZEN.json"
).exists()

print("Runtime import: PASS")
print("Runtime provenance: PASS")
print("Configuration provenance: PASS")


# ==================================================
# Load frozen validation.
# ==================================================

lock_path = (
    ANA / "validation_final"
    / "_FROZEN.json"
)

lock = read_json(lock_path)

lock_hash = sha256_file(lock_path)

assert lock_hash == (
    config["validation_lock_sha256"]
)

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

eligible = set(valid.sha256)

folds = sorted(valid.fold.unique())

MEMBERS = list(config["models"])

METHODS = list(config["methods"])

metadata = valid.set_index(
    "sha256"
).to_dict("index")

assert len(MEMBERS) == 4
assert len(METHODS) == 5

print("Frozen validation: PASS")


# ==================================================
# Initialize verified evaluation and calibration
# helpers without running experimental searches.
# ==================================================

source_path = (
    EXP / "run_detector_mix_nested_cv.py"
)

source = source_path.read_text(
    encoding="utf-8-sig"
)

marker = (
    "# Outer-fold reproduction against previous results"
)

assert marker in source

prefix = source.split(marker, 1)[0]

prefix = prefix.replace(
    'OUT = ANA / "nested_cv"',
    'OUT = ANA / "final_component_verification"'
)

prefix = prefix.replace(
    '"anatomy_integration/nested_cv"',
    '"anatomy_integration/final_component_verification"'
)

ns = {
    "__file__": str(source_path),
    "__name__": "final_detector_verification"
}

exec(
    compile(
        prefix,
        str(source_path),
        "exec"
    ),
    ns
)

evaluate = ns["evaluate"]

fit_calibrators = ns[
    "fit_calibrators"
]

predict_beta_reference = ns[
    "predict_beta"
]

data = ns["data"]

assert set(ns["eligible"]) == eligible

assert len(data) == 11230


# ==================================================
# Create runtime without loading neural networks.
#
# Only CPU-based cached fusion is tested here.
# ==================================================

runtime = DetectorMIX.__new__(
    DetectorMIX
)

runtime.config_path = CONFIG_PATH

runtime.config = config

runtime.methods = config["methods"]

runtime.model_configs = config["models"]

runtime.calibrators = read_json(
    config["calibrator_file"]
)

runtime.models = {}

runtime.faster_configs = {}

runtime.anatomy_model = None

runtime.verify_hashes = True

runtime.method = config[
    "default_method"
]

assert runtime.verify_integrity()

print("Runtime integrity: PASS")


# ==================================================
# Load original individual detector predictions.
# ==================================================

individual_cache = {}

for model_id in MEMBERS:

    path = (
        DET / "inference"
        / "model_predictions"
        / f"{model_id}.jsonl"
    )

    records = {}

    with path.open(
        encoding="utf-8-sig"
    ) as f:

        for line in f:

            row = json.loads(line)

            digest = row["sha256"]

            if digest not in eligible:
                continue

            assert digest not in records

            assert row["model_id"] == model_id

            assert row["coordinate_frame"] == (
                "RAW_IMAGE_XYXY_PIXELS"
            )

            info = metadata[digest]

            width = int(row["width"])
            height = int(row["height"])

            assert width == int(info["width"])
            assert height == int(info["height"])

            boxes = np.asarray(
                row["boxes"],
                dtype=np.float64
            ).reshape(-1, 4)

            scores = np.asarray(
                row["scores"],
                dtype=np.float64
            )

            assert len(boxes) == len(scores)

            if len(boxes):

                boxes[:, [0, 2]] /= width
                boxes[:, [1, 3]] /= height

            records[digest] = {
                "model_id": model_id,
                "boxes": boxes,
                "scores": scores,

                "coordinate_frame":
                    "NORMALIZED_XYXY",

                "image_shape":
                    (height, width),

                "inference_ms":
                    float(row["inference_ms"])
            }

    assert set(records) == eligible

    individual_cache[model_id] = records

    print(
        f"{model_id}: "
        f"{len(records)} cached images"
    )


# ==================================================
# Load original Anatomy MIX inference masks.
# ==================================================

anatomy_cache = {}

ANATOMY_INFERENCE = (
    ANA / "inference"
)

for digest in sorted(eligible):

    mask_path = (
        ANATOMY_INFERENCE
        / "masks"
        / f"{digest}.npz"
    )

    diagnostic_path = (
        ANATOMY_INFERENCE
        / "diagnostics"
        / f"{digest}.json"
    )

    diagnostic = read_json(
        diagnostic_path
    )

    assert diagnostic["sha256"] == digest

    assert diagnostic["status"] == (
        "COMPLETE"
    )

    assert diagnostic["method"] == (
        "MIX_E"
    )

    assert sha256_file(mask_path) == (
        diagnostic["mask_file_sha256"]
    )

    with np.load(
        mask_path,
        allow_pickle=False
    ) as cached:

        union = cached[
            "union_mask"
        ].astype(bool)

    shape = (
        int(metadata[digest]["height"]),
        int(metadata[digest]["width"])
    )

    assert union.shape == shape

    anatomy_cache[digest] = {
        "union_mask": union,

        "anatomy_available":
            bool(union.any()),

        "zone_diagnostics":
            diagnostic.get(
                "zone_diagnostics"
            ),

        "zone_overlap":
            diagnostic.get(
                "zone_overlap"
            )
    }

print(
    "Anatomy cache: PASS | Images:",
    len(anatomy_cache)
)


# ==================================================
# Serialize fold-specific calibrators.
#
# P75 is not used in WBF scoring, but is fitted
# on the same training fold for diagnostics.
# ==================================================

from scipy.special import logit

from sklearn.linear_model import (
    LogisticRegression
)


def export_fold_calibrators(train_sha):

    fitted = fit_calibrators(train_sha)

    output = {}

    for model_id in MEMBERS:

        item = fitted[model_id]

        beta = item["beta"]

        if beta["type"] == "CONSTANT":

            beta_config = {
                "type": "CONSTANT",

                "value":
                    float(beta["value"])
            }

        else:

            estimator = beta["model"]

            beta_config = {
                "type": "BETA",

                "coef":
                    estimator.coef_[0].tolist(),

                "intercept":
                    float(
                        estimator.intercept_[0]
                    ),

                "clip_epsilon": EPS
            }

        iso = item["expected_iou"]

        expected_config = {
            "type": "ISOTONIC",

            "x_thresholds":
                iso.X_thresholds_.tolist(),

            "y_thresholds":
                iso.y_thresholds_.tolist()
        }

        frame = data[
            data.model_id.eq(model_id)
            & data.sha256.isin(train_sha)
        ].copy()

        assert set(frame.sha256) <= train_sha

        raw = frame.raw_confidence.to_numpy(
            dtype=float
        )

        y = frame.iou75.to_numpy(
            dtype=int
        )

        weights = ns["image_weights"](
            frame
        )

        if len(np.unique(y)) < 2:

            platt_config = {
                "type": "CONSTANT",

                "value":
                    float(
                        np.average(
                            y,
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
                logit(
                    np.clip(
                        raw,
                        EPS,
                        1 - EPS
                    )
                ).reshape(-1, 1),

                y,

                sample_weight=weights
            )

            platt_config = {
                "type": "PLATT",

                "coef":
                    estimator.coef_[0].tolist(),

                "intercept":
                    float(
                        estimator.intercept_[0]
                    ),

                "clip_epsilon": EPS
            }

        probe = np.linspace(
            0, 1, 1001
        )

        expected_beta = (
            predict_beta_reference(
                beta,
                probe
            )
        )

        actual_beta = predict_binary(
            beta_config,
            probe
        )

        assert np.allclose(
            expected_beta,
            actual_beta,
            atol=1e-10,
            rtol=0
        )

        assert np.allclose(
            iso.predict(probe),

            predict_expected(
                expected_config,
                probe
            ),

            atol=1e-10,
            rtol=0
        )

        output[model_id] = {
            "BETA50": beta_config,

            "PLATT75": platt_config,

            "EXPECTED_IOU":
                expected_config
        }

    return output


# ==================================================
# Load original ablation reference predictions.
# ==================================================

references = {}

for method in METHODS:

    reference_name = config[
        "methods"
    ][method][
        "reference_ablation"
    ]

    path = (
        ANA / "ablation_analysis"
        / "predictions"
        / f"{reference_name}.jsonl"
    )

    records = {}

    with path.open(
        encoding="utf-8-sig"
    ) as f:

        for line in f:

            row = json.loads(line)

            digest = row["sha256"]

            assert digest not in records

            records[digest] = (

                np.asarray(
                    row["boxes"],
                    dtype=np.float64
                ).reshape(-1, 4),

                np.asarray(
                    row["scores"],
                    dtype=np.float64
                )
            )

    assert set(records) == eligible

    references[method] = records


# ==================================================
# OOF reproduction.
# ==================================================

oof_predictions = {

    method: {}

    for method in METHODS
}

checks = []

print("\nOOF REPRODUCTION")

for fold in folds:

    heldout_sha = set(
        valid.loc[
            valid.fold.eq(fold),
            "sha256"
        ]
    )

    train_sha = eligible - heldout_sha

    ns["verify_split"](
        train_sha,
        heldout_sha
    )

    calibrators = export_fold_calibrators(
        train_sha
    )

    for digest in sorted(heldout_sha):

        info = metadata[digest]

        shape = (
            int(info["height"]),
            int(info["width"])
        )

        individual = {

            model_id:
                individual_cache[
                    model_id
                ][digest]

            for model_id in MEMBERS
        }

        for method in METHODS:

            result = runtime.fuse_cached(

                individual,

                shape,

                method=method,

                anatomy_result=
                    anatomy_cache[digest],

                calibrators=calibrators,

                return_individual=True,

                return_cluster_members=True
            )

            fused = result[
                "fused_predictions"
            ]

            boxes = fused["boxes"]
            scores = fused["scores"]

            ref_boxes, ref_scores = (
                references[method][digest]
            )

            same_shape = (
                boxes.shape == ref_boxes.shape
                and scores.shape == ref_scores.shape
            )

            if same_shape:

                box_diff = float(
                    np.max(
                        np.abs(
                            boxes - ref_boxes
                        )
                    )
                ) if len(boxes) else 0.0

                score_diff = float(
                    np.max(
                        np.abs(
                            scores - ref_scores
                        )
                    )
                ) if len(scores) else 0.0

            else:

                box_diff = None
                score_diff = None

            passed = (
                same_shape

                and box_diff <= 1e-8

                and score_diff <= 1e-8
            )

            checks.append({
                "method": method,

                "sha256": digest,

                "fold": int(fold),

                "actual_boxes": len(boxes),

                "reference_boxes":
                    len(ref_boxes),

                "same_shape": same_shape,

                "max_box_difference":
                    box_diff,

                "max_score_difference":
                    score_diff,

                "passed": passed
            })

            oof_predictions[method][digest] = (
                boxes,
                scores
            )

    print(
        f"Fold {fold}: "
        f"{len(heldout_sha)} images completed"
    )

checks = pd.DataFrame(checks)

assert len(checks) == 770

checks.to_csv(
    OUT / "oof_prediction_checks.csv",
    index=False,
    encoding="utf-8-sig"
)

summary = (
    checks.groupby("method")
    .agg(
        checks=("passed", "size"),

        passed=("passed", "sum"),

        max_box_difference=(
            "max_box_difference", "max"
        ),

        max_score_difference=(
            "max_score_difference", "max"
        )
    )
    .reset_index()
)

print("\nOOF ARRAY REPRODUCTION SUMMARY")

print(
    summary.to_string(index=False)
)

failures = checks[
    ~checks.passed
]

if len(failures):

    failures.to_csv(
        OUT / "oof_reproduction_failures.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nFIRST REPRODUCTION FAILURES")

    print(
        failures.head(10)
        .to_string(index=False)
    )

    raise RuntimeError(
        f"{len(failures)} OOF checks failed. "
        "Review before proceeding."
    )

assert checks.passed.all()

print("All 770 OOF checks: PASS")


# ==================================================
# Compare OOF metrics.
# ==================================================

oof_results = []

for method in METHODS:

    metrics = evaluate(
        oof_predictions[method]
    )

    reference = config[
        "methods"
    ][method][
        "oof_metrics"
    ]

    for metric, expected in (
        reference.items()
    ):

        assert abs(
            metrics[metric] - expected
        ) <= 1e-8

    oof_results.append({
        "method": method,
        **metrics
    })

oof_results = pd.DataFrame(
    oof_results
)

oof_results.to_csv(
    OUT / "runtime_oof_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nRUNTIME OOF METRICS")

print(
    oof_results[[
        "method",
        "mAP50",
        "mAP75",
        "mAP50_95",
        "mean_top1_iou",
        "mean_oracle_iou"
    ]].round(6).to_string(index=False)
)


# ==================================================
# Full-VALID refit evaluation.
#
# These predictions use calibrators fitted
# on the entire VALID set.
# Not independent OOF results.
# ==================================================

refit_predictions = {

    method: {}

    for method in METHODS
}

pool_checks = []

print("\nFULL VALID REFIT")

for digest in sorted(eligible):

    info = metadata[digest]

    shape = (
        int(info["height"]),
        int(info["width"])
    )

    individual = {

        model_id:
            individual_cache[
                model_id
            ][digest]

        for model_id in MEMBERS
    }

    for method in METHODS:

        result = runtime.fuse_cached(

            individual,

            shape,

            method=method,

            anatomy_result=
                anatomy_cache[digest],

            return_individual=True,

            return_cluster_members=True
        )

        fused = result[
            "fused_predictions"
        ]

        refit_predictions[method][digest] = (
            fused["boxes"],
            fused["scores"]
        )

        pool = runtime.build_candidate_pool(

            result,

            fused_top_k=10,

            individual_top_k=5
        )

        expected_fused = min(
            10,
            len(fused["boxes"])
        )

        expected_individual = sum(

            min(
                5,
                len(row["boxes"])
            )

            for row in result[
                "individual_predictions"
            ].values()
        )

        assert len(pool) == (
            expected_fused
            + expected_individual
        )

        assert len(pool) <= (

            10

            + 5 * len(
                config["methods"][
                    method
                ]["members"]
            )
        )

        for candidate in pool:

            box = np.asarray(
                candidate["box"]
            )

            assert box.shape == (4,)

            assert np.isfinite(box).all()

            assert (
                (box >= 0)
                & (box <= 1)
            ).all()

            assert box[2] > box[0]
            assert box[3] > box[1]

        pool_checks.append({
            "method": method,

            "sha256": digest,

            "label": int(info["label"]),

            "fused_candidates":
                expected_fused,

            "individual_candidates":
                expected_individual,

            "total_candidates":
                len(pool)
        })

refit_results = []

PRED = OUT / "refit_predictions"

PRED.mkdir(exist_ok=True)

for method in METHODS:

    predictions = refit_predictions[method]

    metrics = evaluate(predictions)

    refit_results.append({
        "method": method,
        **metrics
    })

    with (
        PRED / f"{method}.jsonl"
    ).open(
        "w",
        encoding="utf-8"
    ) as f:

        for digest, (boxes, scores) in (
            predictions.items()
        ):

            f.write(
                json.dumps({
                    "sha256": digest,

                    "boxes": boxes.tolist(),

                    "scores": scores.tolist(),

                    "coordinate_frame":
                        "NORMALIZED_XYXY"
                })
                + "\n"
            )

refit_results = pd.DataFrame(
    refit_results
)

refit_results.to_csv(
    OUT / "full_valid_refit_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nFULL VALID REFIT METRICS")

print(
    refit_results[[
        "method",
        "mAP50",
        "mAP75",
        "mAP50_95",
        "mean_top1_iou",
        "mean_oracle_iou"
    ]].round(6).to_string(index=False)
)


# ==================================================
# OOF vs final refit.
# ==================================================

comparison = oof_results.merge(

    refit_results,

    on="method",

    suffixes=("_oof", "_refit"),

    validate="one_to_one"
)

comparison["delta_mAP50_95_pp"] = (

    comparison.mAP50_95_refit

    - comparison.mAP50_95_oof

) * 100

comparison["delta_top1_iou_pp"] = (

    comparison.mean_top1_iou_refit

    - comparison.mean_top1_iou_oof

) * 100

comparison.to_csv(
    OUT / "oof_vs_refit_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nOOF VS REFIT")

print(
    comparison[[
        "method",
        "mAP50_95_oof",
        "mAP50_95_refit",
        "delta_mAP50_95_pp",
        "mean_top1_iou_oof",
        "mean_top1_iou_refit",
        "delta_top1_iou_pp"
    ]].round(6).to_string(index=False)
)


# ==================================================
# Candidate pool summary.
# ==================================================

pool_checks = pd.DataFrame(
    pool_checks
)

assert len(pool_checks) == 770

pool_checks.to_csv(
    OUT / "candidate_pool_checks.csv",
    index=False,
    encoding="utf-8-sig"
)

pool_summary = (
    pool_checks.groupby("method")
    .agg(
        images=("sha256", "size"),

        mean_fused=(
            "fused_candidates", "mean"
        ),

        mean_individual=(
            "individual_candidates", "mean"
        ),

        mean_total=(
            "total_candidates", "mean"
        ),

        max_total=(
            "total_candidates", "max"
        )
    )
    .reset_index()
)

print("\nHETEROGENEOUS CANDIDATE POOL")

print(
    pool_summary.round(4)
    .to_string(index=False)
)


# ==================================================
# Final verification report.
# ==================================================

report = {

    "status":
        "DETECTOR_RUNTIME_ALGORITHM_VERIFIED",

    "images": len(valid),

    "positive_images":
        int(valid.label.sum()),

    "methods": len(METHODS),

    "oof_prediction_checks":
        len(checks),

    "oof_prediction_checks_passed":
        int(checks.passed.sum()),

    "maximum_box_difference":

        float(
            checks.max_box_difference.max()
        ),

    "maximum_score_difference":

        float(
            checks.max_score_difference.max()
        ),

    "oof_metric_reproduction_pass":
        True,

    "full_valid_refit_completed":
        True,

    "refit_metrics_are_independent":
        False,

    "candidate_pool_checks":
        len(pool_checks),

    "candidate_pool_checks_passed":
        True,

    "runtime_import_pass":
        True,

    "runtime_integrity_pass":
        True,

    "runtime_gpu_verified":
        False,

    "gpu_benchmark_completed":
        False,

    "final_component_frozen":
        False,

    "test_images_used":
        False,

    "runtime_sha256":
        sha256_file(runtime_path),

    "configuration_sha256":
        sha256_file(CONFIG_PATH),

    "calibrator_sha256":
        config["calibrator_sha256"],

    "validation_lock_sha256":
        lock_hash,

    "runtime_seconds":
        time.perf_counter() - started
}

(OUT / "algorithm_verification_report.json").write_text(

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

