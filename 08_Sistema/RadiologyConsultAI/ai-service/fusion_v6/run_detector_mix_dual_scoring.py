import json
import time
import hashlib

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

EXP = Path(__file__).resolve().parent

DET = EXP / "results/detector_mix_v1"
ANA = DET / "anatomy_integration"

OUT = ANA / "dual_scoring"
OUT.mkdir(parents=True, exist_ok=True)

EPS = 1e-6

started = time.perf_counter()

print("=" * 90)
print("DETECTOR MIX - DETECTION AND LOCALIZATION SCORING")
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
# Reuse verified nested-CV initialization.
# ==================================================

source_path = (
    EXP / "run_detector_mix_nested_cv.py"
)

source = source_path.read_text(
    encoding="utf-8-sig"
)

marker = "# Outer-fold reproduction against previous results"

assert marker in source

prefix = source.split(marker, 1)[0]

prefix = prefix.replace(
    'OUT = ANA / "nested_cv"',
    'OUT = ANA / "dual_scoring"'
)

prefix = prefix.replace(
    '"anatomy_integration/nested_cv"',
    '"anatomy_integration/dual_scoring"'
)

ns = {
    "__file__": str(source_path),
    "__name__": "dual_scoring_base"
}

exec(
    compile(
        prefix,
        str(source_path),
        "exec"
    ),
    ns
)

valid = ns["valid"]
eligible = ns["eligible"]

folds = ns["folds"]
fold_sha = ns["fold_sha"]

data = ns["data"]

MEMBERS = ns["MEMBERS"]

raw_candidates = ns["raw_candidates"]

fit_calibrators = ns["fit_calibrators"]

calibrated_candidates = ns[
    "calibrated_candidates"
]

verify_split = ns["verify_split"]

evaluate = ns["evaluate"]

base_ns = ns["base_ns"]

iou_matrix = base_ns["iou_matrix"]

ground_truth = base_ns[
    "reliability_namespace"
]["ground_truth"]

anatomy_iou = ns["ns"]["anatomy_iou"]

anatomy_cache = ns["ns"]["anatomy_cache"]

lock_hash = ns["lock_hash"]

assert len(valid) == 154
assert valid.label.astype(int).sum() == 46

assert len(MEMBERS) == 4

assert set(raw_candidates) == eligible

assert "iou75" in data.columns

print("\nFrozen inputs: PASS")

print("Images:", len(valid))
print("Models:", MEMBERS)


# ==================================================
# Additional P75 calibration.
# ==================================================

def fit_all_calibrators(train_sha):

    fitted = fit_calibrators(train_sha)

    for model in MEMBERS:

        frame = data[
            data.model_id.eq(model)
            & data.sha256.isin(train_sha)
        ].copy()

        assert set(frame.sha256) <= train_sha

        raw = np.clip(
            frame.raw_confidence.to_numpy(
                dtype=float
            ),
            EPS,
            1 - EPS
        )

        y = frame.iou75.to_numpy(
            dtype=int
        )

        weights = ns["image_weights"](
            frame
        )

        if len(np.unique(y)) < 2:

            fitted[model]["platt75"] = {
                "type": "CONSTANT",

                "value": float(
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
                logit(raw).reshape(-1, 1),
                y,
                sample_weight=weights
            )

            fitted[model]["platt75"] = {
                "type": "PLATT",

                "model": estimator
            }

    return fitted


def predict_platt75(calibrator, score):

    if calibrator["type"] == "CONSTANT":

        return calibrator["value"]

    value = np.clip(
        score,
        EPS,
        1 - EPS
    )

    return float(
        calibrator["model"]
        .predict_proba(
            [[logit(value)]]
        )[0, 1]
    )


# ==================================================
# Reproduce the selected Hybrid WBF.
#
# Retain model contributions for each fused box.
# ==================================================

def fuse_with_diagnostics(
    digest,
    fitted
):

    candidates = calibrated_candidates(
        digest,
        fitted
    )

    if not candidates:
        return []

    prepared = []

    for candidate in candidates:

        c = candidate.copy()

        model = MEMBERS[
            c["model_index"]
        ]

        raw = float(
            c["raw_confidence"]
        )

        beta50 = float(
            ns["predict_beta"](
                fitted[model]["beta"],
                [raw]
            )[0]
        )

        p75 = predict_platt75(
            fitted[model]["platt75"],
            raw
        )

        base_score = float(
            c["raw_beta_50"]
        )

        expected_iou = float(
            c["expected_iou"]
        )

        a = float(
            c["ANATOMY_IOU_X2"]
        )

        rank_score = base_score

        if c["anatomy_available"]:

            rank_score = float(
                expit(
                    logit(
                        np.clip(
                            base_score,
                            EPS,
                            1 - EPS
                        )
                    )
                    + 0.75 * (2 * a - 1)
                )
            )

        c.update({
            "raw": raw,
            "beta50": beta50,
            "platt75": p75,

            "expected": expected_iou,

            "base_score": base_score,

            "rank_score": rank_score,

            "model_weight": 0.25,

            "coordinate_weight": max(
                EPS,
                expected_iou * 0.25
            )
        })

        prepared.append(c)

    order = np.argsort(
        -np.asarray([
            c["rank_score"]
            for c in prepared
        ]),
        kind="stable"
    )

    clusters = []

    for index in order:

        c = prepared[index]

        model_index = c["model_index"]

        box = c["box"]

        cw = c["coordinate_weight"]

        possible = [
            j for j, cluster in enumerate(
                clusters
            )

            if model_index not in (
                cluster["members"]
            )
        ]

        chosen = None

        if possible:

            current = np.asarray([
                clusters[j]["box"]

                for j in possible
            ])

            overlaps = iou_matrix(
                box.reshape(1, 4),
                current
            )[0]

            j = int(
                np.argmax(overlaps)
            )

            if overlaps[j] >= 0.15:

                chosen = possible[j]

        if chosen is None:

            clusters.append({
                "box": box.copy(),

                "coordinate_sum":
                    box * cw,

                "coordinate_weight":
                    cw,

                "members": {
                    model_index
                },

                "candidates": [c]
            })

        else:

            cluster = clusters[chosen]

            cluster["coordinate_sum"] += (
                box * cw
            )

            cluster["coordinate_weight"] += cw

            cluster["box"] = (
                cluster["coordinate_sum"]
                / cluster["coordinate_weight"]
            )

            cluster["members"].add(
                model_index
            )

            cluster["candidates"].append(c)

    records = []

    anatomy = anatomy_cache[digest]

    gt = ground_truth[digest]

    for index, cluster in enumerate(clusters):

        box = cluster["box"]

        items = cluster["candidates"]

        n = len(items)

        support = n / len(MEMBERS)

        raw = np.asarray([
            c["raw"]
            for c in items
        ])

        beta50 = np.asarray([
            c["beta50"]
            for c in items
        ])

        platt75 = np.asarray([
            c["platt75"]
            for c in items
        ])

        expected = np.asarray([
            c["expected"]
            for c in items
        ])

        base = np.asarray([
            c["base_score"]
            for c in items
        ])

        member_boxes = np.asarray([
            c["box"]
            for c in items
        ])

        fused_agreement = float(
            iou_matrix(
                member_boxes,
                box.reshape(1, 4)
            ).mean()
        )

        if n >= 2:

            pairwise = iou_matrix(
                member_boxes,
                member_boxes
            )

            upper = np.triu_indices(
                n, k=1
            )

            pairwise_agreement = float(
                pairwise[upper].mean()
            )

        else:

            pairwise_agreement = 0.0

        widths = (
            member_boxes[:, 2]
            - member_boxes[:, 0]
        )

        heights = (
            member_boxes[:, 3]
            - member_boxes[:, 1]
        )

        centers = (
            member_boxes[:, :2]
            + member_boxes[:, 2:]
        ) / 2

        center_dispersion = float(
            np.linalg.norm(
                centers.std(axis=0)
            )
        )

        width_dispersion = float(
            widths.std()
            / max(widths.mean(), EPS)
        )

        height_dispersion = float(
            heights.std()
            / max(heights.mean(), EPS)
        )

        union_iou = anatomy_iou(
            box,
            anatomy
        )

        available = union_iou is not None

        a = (
            float(union_iou)
            if available
            else 0.0
        )

        baseline = float(
            base.mean()
            * support**1.5
        )

        if available:

            baseline = float(
                expit(
                    logit(
                        np.clip(
                            baseline,
                            EPS,
                            1 - EPS
                        )
                    )
                    + 0.20 * (2 * a - 1)
                )
            )

        # GT is used only for evaluation
        # and fitting on training folds.

        if len(gt):

            actual_iou = float(
                iou_matrix(
                    box.reshape(1, 4),
                    gt
                ).max()
            )

        else:

            actual_iou = 0.0

        records.append({
            "sha256": digest,

            "cluster_id": index,

            "box": box.copy(),

            "baseline": baseline,

            "raw_mean": float(
                raw.mean()
            ),

            "raw_max": float(
                raw.max()
            ),

            "raw_std": float(
                raw.std()
            ),

            "beta50_mean": float(
                beta50.mean()
            ),

            "platt75_mean": float(
                platt75.mean()
            ),

            "expected_mean": float(
                expected.mean()
            ),

            "expected_max": float(
                expected.max()
            ),

            "base_mean": float(
                base.mean()
            ),

            "support": float(support),

            "model_count": n,

            "fused_agreement":
                fused_agreement,

            "pairwise_agreement":
                pairwise_agreement,

            "center_dispersion":
                center_dispersion,

            "width_dispersion":
                width_dispersion,

            "height_dispersion":
                height_dispersion,

            "anatomy_iou": a,

            "anatomy_available":
                int(available),

            "box_area": float(
                (box[2] - box[0])
                * (box[3] - box[1])
            ),

            **{
                f"model_{m}_present":
                    int(
                        m in cluster["members"]
                    )

                for m in range(4)
            },

            "actual_iou": actual_iou,

            "target_iou50":
                int(actual_iou >= 0.50),

            "target_iou75":
                int(actual_iou >= 0.75)
        })

    # Preserve original stable score order.

    records.sort(
        key=lambda r: -r["baseline"]
    )

    return records


def generate_records(
    train_sha,
    heldout_sha
):

    verify_split(
        train_sha,
        heldout_sha
    )

    fitted = fit_all_calibrators(
        train_sha
    )

    output = {}

    for digest in sorted(heldout_sha):

        output[digest] = (
            fuse_with_diagnostics(
                digest,
                fitted
            )
        )

    return output


# ==================================================
# Fixed score formulas.
#
# Consensus exponent remains unchanged here.
# Adaptive consensus will be studied separately.
# ==================================================

def fixed_scores(row):

    support = row["support"]**1.5

    raw = row["raw_mean"]

    p50 = row["beta50_mean"]

    p75 = row["platt75_mean"]

    expected = row["expected_mean"]

    base = row["base_mean"]

    return {
        "S0_BASELINE":
            row["baseline"],

        "S1_RAW":
            raw,

        "S2_BETA50":
            p50,

        "S3_PLATT75":
            p75,

        "S4_EXPECTED":
            expected,

        "S5_RAW_CONSENSUS":
            raw * support,

        "S6_BETA50_CONSENSUS":
            p50 * support,

        "S7_PLATT75_CONSENSUS":
            p75 * support,

        "S8_EXPECTED_CONSENSUS":
            expected * support,

        "S9_P50_P75":
            0.5 * p50
            + 0.5 * p75,

        "S10_P50_EXPECTED":
            0.5 * p50
            + 0.5 * expected,

        "S11_BASE_EXPECTED":
            0.5 * base
            + 0.5 * expected,

        "S12_P50_P75_CONSENSUS":
            (
                0.5 * p50
                + 0.5 * p75
            ) * support,

        "S13_P50_EXPECTED_CONSENSUS":
            (
                0.5 * p50
                + 0.5 * expected
            ) * support,

        "S14_BASE_EXPECTED_CONSENSUS":
            (
                0.5 * base
                + 0.5 * expected
            ) * support,

        "S15_EXPECTED_GEOMETRY":
            expected
            * row["fused_agreement"]
            * support
    }


def records_to_predictions(
    records,
    score_function
):

    predictions = {}

    for digest, rows in records.items():

        if not rows:

            predictions[digest] = (
                np.empty((0, 4)),
                np.empty(0)
            )

            continue

        boxes = np.asarray([
            r["box"]
            for r in rows
        ])

        scores = np.asarray([
            score_function(r)
            for r in rows
        ], dtype=float)

        assert np.isfinite(scores).all()

        scores = np.clip(
            scores, 0, 1
        )

        order = np.argsort(
            -scores,
            kind="stable"
        )

        predictions[digest] = (
            boxes[order].copy(),
            scores[order].copy()
        )

    return predictions


# ==================================================
# Reproduce fixed baseline on all outer folds.
# ==================================================

outer_records = {}

print("\nOUTER FUSED CANDIDATE GENERATION")

for outer in folds:

    heldout_sha = fold_sha[outer]

    train_sha = eligible - heldout_sha

    records = generate_records(
        train_sha,
        heldout_sha
    )

    assert not (
        set(outer_records)
        & set(records)
    )

    outer_records.update(records)

    print(
        f"Outer {outer}: "
        f"{len(records)} images"
        f" | "
        f"{sum(len(v) for v in records.values())} boxes"
    )

assert set(outer_records) == eligible

reference = read_json(
    ANA / "hybrid_anatomy"
    / "hybrid_anatomy_report.json"
)["selected_configurations"]["BEST_OVERALL"]

baseline_predictions = (
    records_to_predictions(
        outer_records,
        lambda r: r["baseline"]
    )
)

baseline = evaluate(
    baseline_predictions
)

assert abs(
    baseline["mAP50_95"]
    - reference["mAP50_95"]
) <= 1e-6

assert abs(
    baseline["mean_top1_iou"]
    - reference["mean_top1_iou"]
) <= 1e-6

assert abs(
    baseline["mean_oracle_iou"]
    - reference["mean_oracle_iou"]
) <= 1e-6

assert baseline["output_boxes"] == 1360

# Check each prediction against the frozen
# Hybrid reference, not only summary metrics.

seen = set()

reference_path = (
    ANA / "hybrid_anatomy"
    / "BEST_OVERALL_predictions.jsonl"
)

with reference_path.open(
    encoding="utf-8"
) as f:

    for line in f:

        row = json.loads(line)

        digest = row["sha256"]

        seen.add(digest)

        boxes, scores = (
            baseline_predictions[digest]
        )

        assert np.allclose(
            boxes,
            np.asarray(
                row["boxes"]
            ).reshape(-1, 4),
            atol=1e-8,
            rtol=0
        )

        assert np.allclose(
            scores,
            np.asarray(
                row["scores"]
            ),
            atol=1e-8,
            rtol=0
        )

assert seen == eligible

print("\nCONTROL REPRODUCTION")
print("mAP50-95:", baseline["mAP50_95"])
print("Top1 IoU:", baseline["mean_top1_iou"])
print("Oracle IoU:", baseline["mean_oracle_iou"])
print("All prediction arrays: PASS")


# ==================================================
# Fixed scoring evaluation
# ==================================================

example = next(
    row

    for rows in outer_records.values()

    for row in rows
)

score_names = list(
    fixed_scores(example)
)

results = []

prediction_cache = {}

print("\nFIXED SCORING METHODS")

for name in score_names:

    predictions = records_to_predictions(
        outer_records,

        lambda r, name=name:
            fixed_scores(r)[name]
    )

    metrics = evaluate(
        predictions
    )

    assert metrics["output_boxes"] == (
        baseline["output_boxes"]
    )

    assert abs(
        metrics["mean_oracle_iou"]
        - baseline["mean_oracle_iou"]
    ) <= 1e-8

    results.append({
        "method": name,
        "type": "FIXED",
        **metrics
    })

    prediction_cache[name] = predictions

    print(
        f"{name}: "
        f"mAP50-95={metrics['mAP50_95']:.5f}"
        f" | Top1={metrics['mean_top1_iou']:.5f}"
    )


# ==================================================
# Learned scoring.
#
# For every outer fold:
#  - generate inner cross-fitted training features
#  - exclude the outer held-out fold completely
#  - fit a small regularized scoring model
#  - predict the outer held-out candidates
# ==================================================

FEATURE_SETS = {

    "CONFIDENCE": [
        "raw_mean",
        "raw_max",
        "beta50_mean",
        "platt75_mean",
        "expected_mean"
    ],

    "CONSENSUS": [
        "raw_mean",
        "beta50_mean",
        "platt75_mean",
        "expected_mean",
        "support",
        "fused_agreement",
        "pairwise_agreement"
    ],

    "FULL": [
        "raw_mean",
        "raw_max",
        "raw_std",
        "beta50_mean",
        "platt75_mean",
        "expected_mean",
        "expected_max",
        "support",
        "fused_agreement",
        "pairwise_agreement",
        "center_dispersion",
        "width_dispersion",
        "height_dispersion",
        "anatomy_iou",
        "anatomy_available",
        "box_area",
        "model_0_present",
        "model_1_present",
        "model_2_present",
        "model_3_present"
    ]
}

LEARNED_CONFIGS = []

for feature_set in FEATURE_SETS:

    for target in [
        "target_iou50",
        "target_iou75",
        "actual_iou"
    ]:

        for regularization in [
            0.01,
            0.10
        ]:

            name = (
                f"L_{feature_set}"
                f"_{target}"
                f"_{regularization}"
            )

            LEARNED_CONFIGS.append({
                "method": name,

                "feature_set":
                    feature_set,

                "target": target,

                "regularization":
                    regularization
            })

learned_oof = {
    cfg["method"]: {}

    for cfg in LEARNED_CONFIGS
}

fit_audit = []


def flatten(records):

    return pd.DataFrame([
        {
            k: v

            for k, v in row.items()

            if k != "box"
        }

        for rows in records.values()

        for row in rows
    ])


print("\nNESTED LEARNED SCORING")

for outer in folds:

    outer_test = fold_sha[outer]

    outer_train = eligible - outer_test

    training_records = {}

    for inner in folds:

        if inner == outer:
            continue

        inner_test = fold_sha[inner]

        inner_train = (
            outer_train - inner_test
        )

        verify_split(
            inner_train,
            inner_test,
            forbidden_sha=outer_test
        )

        records = generate_records(
            inner_train,
            inner_test
        )

        assert not (
            set(training_records)
            & set(records)
        )

        training_records.update(records)

    assert set(training_records) == outer_train

    train = flatten(
        training_records
    )

    assert set(train.sha256) <= outer_train

    assert not (
        set(train.sha256)
        & outer_test
    )

    test_records = {
        d: outer_records[d]

        for d in sorted(outer_test)
    }

    test = flatten(test_records)

    # Equal contribution per image.

    counts = (
        train.groupby("sha256")
        .sha256.transform("size")
        .to_numpy(dtype=float)
    )

    weights = 1.0 / counts
    weights /= weights.mean()

    for cfg in LEARNED_CONFIGS:

        name = cfg["method"]

        features = FEATURE_SETS[
            cfg["feature_set"]
        ]

        target = cfg["target"]

        assert target not in features

        assert not {
            "actual_iou",
            "target_iou50",
            "target_iou75"
        } & set(features)

        X = train[
            features
        ].to_numpy(dtype=float)

        y = train[
            target
        ].to_numpy(dtype=float)

        X_test = test[
            features
        ].to_numpy(dtype=float)

        regularization = cfg[
            "regularization"
        ]

        if target == "actual_iou":

            model = make_pipeline(
                StandardScaler(),

                Ridge(
                    alpha=1 / regularization
                )
            )

            model.fit(
                X,
                y,
                ridge__sample_weight=weights
            )

            predicted = model.predict(
                X_test
            )

        else:

            if len(np.unique(y)) < 2:

                predicted = np.full(
                    len(test),

                    np.average(
                        y,
                        weights=weights
                    )
                )

            else:

                model = make_pipeline(
                    StandardScaler(),

                    LogisticRegression(
                        C=regularization,
                        max_iter=1000
                    )
                )

                model.fit(
                    X,
                    y,

                    logisticregression__sample_weight=(
                        weights
                    )
                )

                predicted = model.predict_proba(
                    X_test
                )[:, 1]

        predicted = np.clip(
            predicted, 0, 1
        )

        score_lookup = {
            (
                row.sha256,
                int(row.cluster_id)
            ): float(score)

            for row, score in zip(
                test.itertuples(index=False),
                predicted
            )
        }

        predictions = records_to_predictions(
            test_records,

            lambda r:
                score_lookup[
                    (
                        r["sha256"],
                        r["cluster_id"]
                    )
                ]
        )

        assert not (
            set(learned_oof[name])
            & set(predictions)
        )

        learned_oof[name].update(
            predictions
        )

        fit_audit.append({
            "outer_fold": int(outer),

            **cfg,

            "training_images":
                len(outer_train),

            "heldout_images":
                len(outer_test),

            "training_clusters":
                len(train),

            "heldout_clusters":
                len(test),

            "outer_training_overlap": 0
        })

    print(
        f"Outer {outer}: "
        f"train clusters={len(train)}"
        f" | test clusters={len(test)}"
        f" | learned methods={len(LEARNED_CONFIGS)}",
        flush=True
    )


# ==================================================
# Learned method evaluation
# ==================================================

for cfg in LEARNED_CONFIGS:

    name = cfg["method"]

    predictions = learned_oof[name]

    assert set(predictions) == eligible

    metrics = evaluate(
        predictions
    )

    assert metrics["output_boxes"] == (
        baseline["output_boxes"]
    )

    assert abs(
        metrics["mean_oracle_iou"]
        - baseline["mean_oracle_iou"]
    ) <= 1e-8

    results.append({
        **cfg,
        "type": "LEARNED",
        **metrics
    })

    prediction_cache[name] = predictions


# ==================================================
# Evaluate detection and localization separately.
# ==================================================

results = pd.DataFrame(results)

assert len(results) == 34

results["delta_mAP50_95_pp"] = (
    results.mAP50_95
    - baseline["mAP50_95"]
) * 100

results["delta_top1_iou_pp"] = (
    results.mean_top1_iou
    - baseline["mean_top1_iou"]
) * 100

results["oracle_gap_pp"] = (
    results.mean_oracle_iou
    - results.mean_top1_iou
) * 100

results.to_csv(
    OUT / "all_scoring_results.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    fit_audit
).to_csv(
    OUT / "learned_scoring_fit_audit.csv",
    index=False,
    encoding="utf-8-sig"
)

fixed = results[
    results.type.eq("FIXED")
]

learned = results[
    results.type.eq("LEARNED")
]

selected = {

    "BASELINE":
        results.loc[
            results.method.eq(
                "S0_BASELINE"
            )
        ].iloc[0],

    "BEST_DETECTION":
        results.loc[
            results.mAP50_95.idxmax()
        ],

    "BEST_LOCALIZATION":
        results.loc[
            results.mean_top1_iou.idxmax()
        ],

    "BEST_FIXED_DETECTION":
        fixed.loc[
            fixed.mAP50_95.idxmax()
        ],

    "BEST_FIXED_LOCALIZATION":
        fixed.loc[
            fixed.mean_top1_iou.idxmax()
        ],

    "BEST_LEARNED_DETECTION":
        learned.loc[
            learned.mAP50_95.idxmax()
        ],

    "BEST_LEARNED_LOCALIZATION":
        learned.loc[
            learned.mean_top1_iou.idxmax()
        ]
}

# ==================================================
# Save all original candidate geometries
# and inference-time features.
# ==================================================

with (
    OUT / "outer_cluster_features.jsonl"
).open(
    "w", encoding="utf-8"
) as f:

    for digest, rows in (
        outer_records.items()
    ):

        for row in rows:

            record = {
                **row,

                "box":
                    row["box"].tolist()
            }

            f.write(
                json.dumps(record)
                + "\n"
            )

flatten(
    outer_records
).to_csv(
    OUT / "outer_cluster_features.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Preserve selected prediction sets
# ==================================================

PRED = OUT / "predictions"
PRED.mkdir(exist_ok=True)

selected_configs = {}

for category, row in selected.items():

    selected_configs[category] = (
        json.loads(row.to_json())
    )

    predictions = prediction_cache[
        row.method
    ]

    with (
        PRED / f"{category}.jsonl"
    ).open(
        "w", encoding="utf-8"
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

# ==================================================
# Dual-score representation.
#
# Preserve detection ranking and attach a
# separate localization score to the same box.
# ==================================================

detection_name = str(
    selected["BEST_DETECTION"].method
)

localization_name = str(
    selected["BEST_LOCALIZATION"].method
)

detection_predictions = (
    prediction_cache[detection_name]
)

localization_predictions = (
    prediction_cache[localization_name]
)

dual_records = []

for digest in sorted(eligible):

    det_boxes, det_scores = (
        detection_predictions[digest]
    )

    loc_boxes, loc_scores = (
        localization_predictions[digest]
    )

    assert len(det_boxes) == len(loc_boxes)

    used = set()

    for i, box in enumerate(det_boxes):

        matches = np.flatnonzero(
            np.all(
                np.isclose(
                    loc_boxes,
                    box,
                    atol=1e-10,
                    rtol=0
                ),
                axis=1
            )
        )

        matches = [
            int(j)
            for j in matches
            if int(j) not in used
        ]

        assert len(matches) > 0

        # Do not silently resolve different
        # scores attached to identical geometry.

        if len(matches) > 1:

            assert np.allclose(
                loc_scores[matches],
                loc_scores[matches[0]]
            )

        j = matches[0]
        used.add(j)

        dual_records.append({
            "sha256": digest,

            "detection_rank": i + 1,

            "localization_rank": j + 1,

            "box": box.tolist(),

            "detection_score":
                float(det_scores[i]),

            "localization_score":
                float(loc_scores[j])
        })

assert len(dual_records) == 1360

with (
    OUT / "dual_score_predictions.jsonl"
).open(
    "w", encoding="utf-8"
) as f:

    for row in dual_records:

        f.write(
            json.dumps(row) + "\n"
        )

# ==================================================
# Final summaries
# ==================================================

columns = [
    "method",
    "type",
    "mAP50",
    "mAP75",
    "mAP50_95",
    "mean_top1_iou",
    "delta_mAP50_95_pp",
    "delta_top1_iou_pp"
]

print("\nTOP 10 DETECTION SCORING")

print(
    results.sort_values(
        "mAP50_95",
        ascending=False
    )[columns]
    .head(10)
    .round(5)
    .to_string(index=False)
)

print("\nTOP 10 LOCALIZATION SCORING")

print(
    results.sort_values(
        "mean_top1_iou",
        ascending=False
    )[columns]
    .head(10)
    .round(5)
    .to_string(index=False)
)

comparison = pd.DataFrame([
    {
        "category": category,
        **json.loads(row.to_json())
    }

    for category, row in selected.items()
])

comparison.to_csv(
    OUT / "selected_scoring_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSELECTED SCORING METHODS")

print(
    comparison[[
        "category",
        "method",
        "mAP50_95",
        "mean_top1_iou",
        "oracle_gap_pp"
    ]].round(5).to_string(index=False)
)

report = {

    "status":
        "DUAL_SCORING_COMPLETE",

    "images": len(valid),

    "positive_images":
        int(valid.label.astype(int).sum()),

    "fused_candidate_boxes":
        len(dual_records),

    "fixed_scoring_methods":
        len(fixed),

    "learned_scoring_methods":
        len(learned),

    "total_methods":
        len(results),

    "learned_outer_model_fits":
        len(fit_audit),

    "selected_configurations":
        selected_configs,

    "dual_detection_method":
        detection_name,

    "dual_localization_method":
        localization_name,

    "control_reproduction_pass":
        True,

    "prediction_array_reproduction_pass":
        True,

    "bbox_geometry_modified":
        False,

    "oracle_iou_preserved":
        True,

    "inner_training_features_cross_fitted":
        True,

    "outer_labels_used_for_model_fitting":
        False,

    "best_scoring_method_selected_on_outer_oof":
        True,

    "method_selection_fully_nested":
        False,

    "score_calibration_is_object_match_probability":
        False,

    "adaptive_consensus_optimized":
        False,

    "test_images_used":
        False,

    "new_gpu_inference":
        False,

    "new_neural_network_training":
        False,

    "final_component_frozen":
        False,

    "validation_lock_sha256":
        lock_hash,

    "runtime_seconds":
        time.perf_counter() - started
}

(OUT / "dual_scoring_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({
    "status": report["status"],

    "total_methods":
        report["total_methods"],

    "learned_outer_model_fits":
        report["learned_outer_model_fits"],

    "best_detection_method":
        detection_name,

    "best_localization_method":
        localization_name,

    "best_detection_mAP50_95":
        float(
            selected[
                "BEST_DETECTION"
            ].mAP50_95
        ),

    "best_localization_top1_iou":
        float(
            selected[
                "BEST_LOCALIZATION"
            ].mean_top1_iou
        ),

    "baseline_mAP50_95":
        baseline["mAP50_95"],

    "baseline_top1_iou":
        baseline["mean_top1_iou"],

    "oracle_iou":
        baseline["mean_oracle_iou"],

    "remaining_oracle_gap_pp":
        float(
            selected[
                "BEST_LOCALIZATION"
            ].oracle_gap_pp
        ),

    "control_pass": True,

    "runtime_seconds":
        report["runtime_seconds"]

}, indent=2))

print("\nRESULTS:", OUT)

