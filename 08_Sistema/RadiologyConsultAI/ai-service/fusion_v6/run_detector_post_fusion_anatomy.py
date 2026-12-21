import json
import hashlib
import time
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

EXP = Path(__file__).resolve().parent
DET = EXP / "results/detector_mix_v1"
ANA = DET / "anatomy_integration"

VALID = ANA / "validation_final"
FEATURES = ANA / "feature_analysis"
BASE = ANA / "baseline_evaluation"

OUT = ANA / "post_fusion_anatomy"
OUT.mkdir(parents=True, exist_ok=True)

EPS = 1e-6

started = time.perf_counter()

print("=" * 90)
print("DETECTOR MIX - POST FUSION SOFT ANATOMY")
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
# Verify frozen inputs
# ==================================================

lock_path = VALID / "_FROZEN.json"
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
assert valid.class_id.astype(int).sum() == 46

assert (
    valid.groupby("patient_group")
    .fold.nunique().max() == 1
)

eligible = set(valid.sha256)

baseline_report = read_json(
    BASE / "clean_baseline_report.json"
)

assert (
    baseline_report["validation_lock_sha256"]
    == lock_hash
)

feature_report = read_json(
    FEATURES / "anatomy_feature_report.json"
)

assert feature_report["status"] == (
    "ANATOMY_FEATURE_ANALYSIS_COMPLETE"
)

feature_path = (
    FEATURES / "all_detector_anatomy_features.csv"
)

data = pd.read_csv(
    feature_path,
    dtype={"sha256": str}
)

assert len(data) == 56396

MODEL = "OPTIMIZED_GEOMETRY_WBF_D"

data = data[
    data.model_id == MODEL
].copy().reset_index(drop=True)

assert len(data) == 1369

assert not data.duplicated([
    "sha256", "rank"
]).any()

assert set(data.sha256) <= eligible

available = (
    data.anatomy_available.astype(str)
    .str.lower().eq("true")
    .to_numpy()
)

raw = data.confidence.to_numpy(
    dtype=float
)

assert np.isfinite(raw).all()
assert ((raw >= 0) & (raw <= 1)).all()

fold_map = valid.set_index(
    "sha256"
).fold.to_dict()

assert all(
    int(r.fold) == int(fold_map[r.sha256])
    for r in data.itertuples(index=False)
)

print("Frozen validation integrity: PASS")
print("Images:", len(valid))
print("Positive:", valid.label.astype(int).sum())
print("Fused BBoxes:", len(data))
print("CV folds:", valid.fold.nunique())


# ==================================================
# Reuse only verified geometry and evaluation
# functions from the earlier reliability script.
# No calibrator refitting is performed here.
# ==================================================

import ast

source_path = EXP / "run_detector_mix_reliability.py"

tree = ast.parse(
    source_path.read_text(
        encoding="utf-8-sig"
    )
)

selected_functions = [
    node for node in tree.body

    if isinstance(node, ast.FunctionDef)
    and node.name in {
        "iou_matrix",
        "evaluate"
    }
]

assert len(selected_functions) == 2

ground_truth = {}

for row in valid.itertuples(index=False):

    gt = np.asarray(
        json.loads(row.evaluation_boxes_json),
        dtype=float
    ).reshape(-1, 4)

    xyxy = np.empty_like(gt)

    if len(gt):

        xyxy[:, :2] = (
            gt[:, :2] - gt[:, 2:] / 2
        )

        xyxy[:, 2:] = (
            gt[:, :2] + gt[:, 2:] / 2
        )

    ground_truth[row.sha256] = xyxy

labels = valid.set_index(
    "sha256"
).label.astype(int).to_dict()

namespace = {
    "np": np,
    "ground_truth": ground_truth,
    "labels": labels,
    "AP_IOUS": np.linspace(0.50, 0.95, 10),
    "RECALL_POINTS": np.linspace(0, 1, 101)
}

module = ast.Module(
    body=selected_functions,
    type_ignores=[]
)

exec(
    compile(module, str(source_path), "exec"),
    namespace
)

evaluate = namespace["evaluate"]


# ==================================================
# Prediction reconstruction
# ==================================================

image_indices = {
    digest: frame.sort_values("rank").index.to_numpy()

    for digest, frame in data.groupby("sha256")
}

box_array = data[[
    "x1", "y1", "x2", "y2"
]].to_numpy(dtype=float)


def make_predictions(scores):

    predictions = {}

    for digest in sorted(eligible):

        indices = image_indices.get(digest)

        if indices is None:

            predictions[digest] = (
                np.empty((0, 4)),
                np.empty(0)
            )

            continue

        order = np.argsort(
            -scores[indices],
            kind="stable"
        )

        selected = indices[order]

        predictions[digest] = (
            box_array[selected].copy(),
            scores[selected].copy()
        )

    return predictions


baseline_predictions = make_predictions(raw)

baseline = evaluate(
    baseline_predictions
)

expected = baseline_report[
    "control_detector_mix"
]["mAP50_95"]

difference = abs(
    baseline["mAP50_95"] - expected
)

print("\nCONTROL REPRODUCTION")
print("Expected mAP50-95:", expected)
print("Actual mAP50-95:", baseline["mAP50_95"])
print("Difference:", difference)

assert difference <= 1e-6

print("Control: PASS")


# ==================================================
# Anatomical scores
# ==================================================

def feature(name):

    x = data[name].to_numpy(dtype=float)

    assert np.isfinite(x[available]).all()

    return np.clip(
        np.nan_to_num(
            x, nan=0.0
        ),
        0,
        1
    )


anatomy_iou = feature("anatomy_iou")
overlap = feature("anatomy_overlap")

dilated01 = feature("dilated_overlap_01")
dilated02 = feature("dilated_overlap_02")
dilated05 = feature("dilated_overlap_05")

distance = feature("center_distance_score")
votes = feature("mean_anatomy_vote")

dominance = feature("zone_dominance")
agreement = feature("anatomy_agreement")

# Fixed transformations, independent of GT.
# IoU scaling is an experimental parameter,
# not a probability calibration.

scores_anatomy = {
    "ANATOMY_IOU":
        anatomy_iou,

    "ANATOMY_IOU_X2":
        np.minimum(2.0 * anatomy_iou, 1.0),

    "ANATOMY_OVERLAP":
        overlap,

    "DILATED_01":
        dilated01,

    "DILATED_02":
        dilated02,

    "DILATED_05":
        dilated05,

    "CENTER_DISTANCE":
        distance,

    "ANATOMY_VOTE":
        votes,

    "ZONE_DOMINANCE":
        dominance,

    "IOU_DILATED":
        0.50 * np.minimum(
            2.0 * anatomy_iou, 1.0
        )
        + 0.50 * dilated02,

    "IOU_DISTANCE":
        0.50 * np.minimum(
            2.0 * anatomy_iou, 1.0
        )
        + 0.50 * distance,

    "IOU_VOTE":
        0.50 * np.minimum(
            2.0 * anatomy_iou, 1.0
        )
        + 0.50 * votes,

    "HYBRID":
        0.40 * np.minimum(
            2.0 * anatomy_iou, 1.0
        )
        + 0.30 * dilated02
        + 0.20 * distance
        + 0.10 * votes
}

MODES = [
    "MULTIPLICATIVE",
    "ADDITIVE",
    "LOGIT",
    "ADAPTIVE"
]

ALPHAS = [
    0.05,
    0.10,
    0.20,
    0.30,
    0.50,
    0.75,
    1.00
]


# ==================================================
# Soft anatomy score fusion
# ==================================================

def rescore(anatomy, mode, alpha):

    if mode == "MULTIPLICATIVE":

        # Keep a non-zero minimum multiplier.

        effective_alpha = min(
            alpha, 0.95
        )

        result = raw * (
            1.0 - effective_alpha
            + effective_alpha * anatomy
        )

    elif mode == "ADDITIVE":

        result = (
            (1.0 - alpha) * raw
            + alpha * anatomy
        )

    elif mode == "LOGIT":

        result = expit(
            logit(
                np.clip(raw, EPS, 1 - EPS)
            )
            + alpha * (2 * anatomy - 1)
        )

    elif mode == "ADAPTIVE":

        # Agreement is a local vote-based score,
        # not a calibrated segmentation probability.

        effective_alpha = (
            min(alpha, 0.95) * agreement
        )

        result = raw * (
            1 - effective_alpha
            + effective_alpha * anatomy
        )

    else:

        raise ValueError(mode)

    # Missing anatomy must never suppress
    # or promote an existing detector proposal.

    result = np.where(
        available,
        result,
        raw
    )

    assert np.isfinite(result).all()

    return np.clip(result, 0, 1)


records = [{
    "method": "A0_BASELINE",
    "anatomy_feature": "NONE",
    "fusion_mode": "NONE",
    "alpha": 0.0,
    "learned": False,
    **baseline
}]

best_score = baseline["mAP50_95"]
best_config = records[0].copy()
best_scores = raw.copy()

total = (
    len(scores_anatomy)
    * len(MODES)
    * len(ALPHAS)
)

print("\nFixed anatomy configurations:", total)

for name, anatomy in scores_anatomy.items():

    current = []

    for mode, alpha in product(
        MODES, ALPHAS
    ):

        adjusted = rescore(
            anatomy,
            mode,
            alpha
        )

        predictions = make_predictions(
            adjusted
        )

        metrics = evaluate(predictions)

        row = {
            "method": "SOFT_ANATOMY",
            "anatomy_feature": name,
            "fusion_mode": mode,
            "alpha": alpha,
            "learned": False,
            **metrics
        }

        records.append(row)
        current.append(row)

        if row["mAP50_95"] > best_score:

            best_score = row["mAP50_95"]
            best_config = row.copy()
            best_scores = adjusted.copy()

    frame = pd.DataFrame(current)

    best = frame.loc[
        frame.mAP50_95.idxmax()
    ]

    print(
        f"{name}: "
        f"{best.fusion_mode}"
        f" | alpha={best.alpha:.2f}"
        f" | mAP50-95={best.mAP50_95:.4f}",
        flush=True
    )


# ==================================================
# Exploratory learned rescoring.
#
# Uses fold-specific logistic regression.
# The historical base WBF OOF scores are reused,
# so these results are NOT fully nested estimates.
# ==================================================

LEARNED_FEATURE_SETS = {
    "CONFIDENCE_ONLY": [],

    "CONFIDENCE_IOU": [
        "anatomy_iou"
    ],

    "CONFIDENCE_IOU_DILATED": [
        "anatomy_iou",
        "dilated_overlap_02"
    ],

    "CONFIDENCE_IOU_DISTANCE": [
        "anatomy_iou",
        "center_distance_score"
    ],

    "CONFIDENCE_HYBRID": [
        "anatomy_iou",
        "dilated_overlap_02",
        "center_distance_score",
        "mean_anatomy_vote"
    ]
}

C_VALUES = [
    0.01,
    0.1,
    1.0
]

LEARNED_BLEND = [
    0.25,
    0.50,
    0.75,
    1.00
]

folds = data.fold.to_numpy()

learned_records = []

print("\nLEARNED RESCORING - EXPLORATORY")

for feature_name, columns in (
    LEARNED_FEATURE_SETS.items()
):

    X = np.column_stack(
        [
            logit(
                np.clip(
                    raw, EPS, 1 - EPS
                )
            )
        ]
        + [
            feature(c)
            for c in columns
        ]
    )

    for target, C in product(
        ["iou50", "iou75"],
        C_VALUES
    ):

        y = data[target].to_numpy(
            dtype=int
        )

        oof = raw.copy()

        for fold in sorted(
            valid.fold.unique()
        ):

            train = (
                (folds != fold)
                & available
            )

            heldout = (
                (folds == fold)
                & available
            )

            assert not (
                set(data.loc[train, "patient_group"])
                & set(data.loc[heldout, "patient_group"])
            )

            assert len(np.unique(y[train])) == 2

            train_frame = data.loc[train]

            weights = (
                1.0
                / train_frame.groupby("sha256")
                .sha256.transform("size")
                .to_numpy()
            )

            weights /= weights.mean()

            scaler = StandardScaler()

            X_train = scaler.fit_transform(
                X[train],
                sample_weight=weights
            )

            model = LogisticRegression(
                C=C,
                max_iter=1000
            )

            model.fit(
                X_train,
                y[train],
                sample_weight=weights
            )

            if heldout.any():

                oof[heldout] = (
                    model.predict_proba(
                        scaler.transform(
                            X[heldout]
                        )
                    )[:, 1]
                )

        for alpha in LEARNED_BLEND:

            adjusted = (
                (1 - alpha) * raw
                + alpha * oof
            )

            adjusted = np.where(
                available,
                adjusted,
                raw
            )

            metrics = evaluate(
                make_predictions(adjusted)
            )

            row = {
                "method": "LEARNED_RESCORING",
                "anatomy_feature": feature_name,
                "fusion_mode": "LOGISTIC_BLEND",
                "target": target,
                "C": C,
                "alpha": alpha,
                "learned": True,
                **metrics
            }

            learned_records.append(row)

            records.append(row)

            # Learned methods remain exploratory.
            # Do not replace the primary fixed
            # anatomy candidate with this result.


# ==================================================
# Save results
# ==================================================

results = pd.DataFrame(records)

results = results.sort_values(
    "mAP50_95",
    ascending=False
)

results.to_csv(
    OUT / "post_fusion_anatomy_results.csv",
    index=False,
    encoding="utf-8-sig"
)

fixed_results = results[
    ~results.learned
].copy()

learned_results = results[
    results.learned
].copy()

best_features = (
    fixed_results[
        fixed_results.method == "SOFT_ANATOMY"
    ]
    .groupby("anatomy_feature", sort=False)
    .head(1)
)

best_modes = (
    fixed_results[
        fixed_results.method == "SOFT_ANATOMY"
    ]
    .groupby("fusion_mode", sort=False)
    .head(1)
)

best_features.to_csv(
    OUT / "best_by_anatomy_feature.csv",
    index=False,
    encoding="utf-8-sig"
)

best_modes.to_csv(
    OUT / "best_by_fusion_mode.csv",
    index=False,
    encoding="utf-8-sig"
)

learned_results.to_csv(
    OUT / "learned_rescoring_results.csv",
    index=False,
    encoding="utf-8-sig"
)

(OUT / "best_fixed_configuration.json").write_text(
    json.dumps(best_config, indent=2),
    encoding="utf-8"
)

best_predictions = make_predictions(
    best_scores
)

with (OUT / "best_fixed_predictions.jsonl").open(
    "w",
    encoding="utf-8"
) as f:

    for digest, (boxes, scores) in (
        best_predictions.items()
    ):

        f.write(
            json.dumps({
                "sha256": digest,
                "fold": int(fold_map[digest]),
                "boxes": boxes.tolist(),
                "scores": scores.tolist(),
                "coordinate_frame": "NORMALIZED_XYXY"
            }) + "\n"
        )


# ==================================================
# Safety and geometry preservation checks
# ==================================================

assert np.array_equal(
    best_scores[~available],
    raw[~available]
)

assert best_config["output_boxes"] == (
    baseline["output_boxes"]
)

assert abs(
    best_config["mean_oracle_iou"]
    - baseline["mean_oracle_iou"]
) <= 1e-8

# Oracle IoU must remain unchanged because
# geometry and proposal membership are unchanged.

columns = [
    "anatomy_feature",
    "fusion_mode",
    "alpha",
    "mAP50",
    "mAP75",
    "mAP50_95",
    "mean_top1_iou"
]

print("\nBEST BY ANATOMY FEATURE")

print(
    best_features[columns]
    .round(4)
    .to_string(index=False)
)

print("\nBEST BY FUSION MODE")

print(
    best_modes[columns]
    .round(4)
    .to_string(index=False)
)

print("\nBEST LEARNED RESCORING - EXPLORATORY")

learned_columns = [
    "anatomy_feature",
    "target",
    "C",
    "alpha",
    "mAP50",
    "mAP75",
    "mAP50_95",
    "mean_top1_iou"
]

print(
    learned_results
    .groupby("anatomy_feature", sort=False)
    .head(1)[learned_columns]
    .round(4)
    .to_string(index=False)
)

print("\nBASELINE VS BEST FIXED ANATOMY")

comparison = pd.DataFrame([
    {
        "method": "BASELINE",
        **baseline
    },
    {
        **best_config,
        "method": "BEST_FIXED_ANATOMY"
    }
])

print(
    comparison[[
        "method",
        "mAP50",
        "mAP75",
        "mAP50_95",
        "mean_top1_iou",
        "mean_oracle_iou"
    ]]
    .round(5)
    .to_string(index=False)
)

best_learned = json.loads(
    learned_results.iloc[0].to_json()
)

report = {
    "status": "POST_FUSION_ANATOMY_COMPLETE",

    "group": group,

    "images": len(valid),

    "positive_images":
        int(valid.class_id.astype(int).sum()),

    "fused_boxes": len(data),

    "fixed_anatomy_configurations": total,

    "learned_configurations":
        len(learned_results),

    "total_evaluated_configurations":
        len(results),

    "baseline_mAP50_95":
        baseline["mAP50_95"],

    "best_fixed_configuration":
        best_config,

    "best_learned_exploratory":
        best_learned,

    "gain_over_baseline_percentage_points":
        100 * (
            best_score - baseline["mAP50_95"]
        ),

    "control_pass": True,

    "missing_anatomy_fallback_pass": True,

    "oracle_iou_preserved": True,

    "bbox_coordinates_modified": False,

    "boxes_removed": False,

    "hard_anatomy_filter_used": False,

    "individual_zone_preference_used": False,

    "learned_rescoring_fully_nested": False,

    "configuration_selection_on_valid": True,

    "final_component_frozen": False,

    "test_images_used": False,

    "new_gpu_inference": False,

    "new_neural_network_training": False,

    "validation_lock_sha256": lock_hash,

    "feature_dataset_sha256":
        sha256_file(feature_path),

    "runtime_seconds":
        time.perf_counter() - started
}

(OUT / "post_fusion_anatomy_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

