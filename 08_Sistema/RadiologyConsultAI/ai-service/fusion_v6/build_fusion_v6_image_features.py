import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    confusion_matrix,
    brier_score_loss
)

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"
FUSION = RESULTS / "fusion_v6"

OUT = FUSION / "image_features"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

print("=" * 90)
print("FUSION V6 - IMAGE LEVEL FEATURE REGISTRY")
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


def load_csv(item, **kwargs):
    return pd.read_csv(
        verify(item),
        dtype={"sha256": str},
        **kwargs
    )


# ==================================================
# Verify frozen components and previous stages.
# ==================================================

prep_path = (
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

reg_path = (
    FUSION / "bbox_candidate_registry"
    / "bbox_candidate_registry_report.json"
)

feat_path = (
    FUSION / "candidate_features"
    / "candidate_features_report.json"
)

math_path = (
    FUSION / "mathematical_nested"
    / "mathematical_nested_report.json"
)

extended_path = (
    FUSION / "extended_model_eligibility"
    / "extended_model_eligibility_report.json"
)

prep = read_json(prep_path)
reg = read_json(reg_path)
feat = read_json(feat_path)
math_report = read_json(math_path)
extended = read_json(extended_path)

assert prep["status"] == (
    "FUSION_V6_VALIDATION_PREPARED"
)

assert reg["status"] == (
    "FUSION_V6_BBOX_CANDIDATE_REGISTRY_COMPLETE"
)

assert feat["status"] == (
    "FUSION_V6_CANDIDATE_FEATURES_COMPLETE"
)

assert math_report["status"] == (
    "FUSION_V6_MATHEMATICAL_NESTED_COMPLETE"
)

assert extended["status"] == (
    "FUSION_V6_EXTENDED_MODEL_ELIGIBILITY_COMPLETE"
)

for report in [prep, reg, feat, math_report, extended]:
    assert report["test_images_used"] is False

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")

assert sha256_file(prep_path) == (
    reg["preparation_report"]["sha256"]
)

assert sha256_file(reg_path) == (
    feat["candidate_registry_report"]["sha256"]
)

print("Research integrity: PASS")


# ==================================================
# Frozen classifier configuration.
# ==================================================

CLS_FINAL = (
    RESULTS / "classifier_mix_v1"
    / "final_component"
)

cls_lock_path = CLS_FINAL / "_FROZEN.json"
cls_config_path = CLS_FINAL / "classifier_mix_config.json"

cls_lock = read_json(cls_lock_path)
cls_config = read_json(cls_config_path)

assert cls_lock["status"] == "FROZEN"

assert sha256_file(cls_config_path) == (
    cls_lock["config_sha256"]
)

for filename, digest in cls_lock["source_sha256"].items():

    assert sha256_file(EXP / filename) == digest, filename

for filename, digest in cls_lock["artifact_sha256"].items():

    assert sha256_file(CLS_FINAL / filename) == digest, filename

mix_b = cls_config["methods"]["MIX_B"]
mix_g = cls_config["methods"]["MIX_G"]

assert mix_b["calibration"] == "RAW"
assert mix_g["calibration"] == "RAW"

assert mix_b["kind"] == "F1_WEIGHTED"
assert mix_g["kind"] == "PAIR"

assert len(mix_b["models"]) == 8

assert np.isclose(
    sum(mix_b["weights"]), 1.0
)

assert np.isclose(mix_b["threshold"], 0.56)
assert np.isclose(mix_g["threshold"], 0.68)

print("Frozen classifier configuration: PASS")


# ==================================================
# Reuse original cached aggregation.
#
# Import does not instantiate neural models.
# ==================================================

from classifier_mix_final import aggregate_cached

# ==================================================
# Load input features.
#
# GT is not loaded during feature construction.
# ==================================================

manifest = load_csv(
    prep["validation_manifest"],
    usecols=["sha256"]
)

classifier = load_csv(
    prep["classifier_predictions"],
    usecols=[
        "sha256",
        "model_id",
        "probability",
        "logit"
    ]
)

bbox = load_csv(
    feat["candidate_features"]
)

members = load_csv(
    reg["pool_membership"]
)

assert len(manifest) == 154
assert len(classifier) == 1232
assert len(bbox) == 17039

assert manifest.sha256.is_unique
assert bbox.candidate_id.is_unique

assert not classifier.duplicated([
    "sha256", "model_id"
]).any()

assert set(classifier.model_id) == set(
    mix_b["models"]
)

assert set(classifier.sha256) == set(
    manifest.sha256
)

assert set(bbox.sha256) == set(
    manifest.sha256
)

assert classifier.groupby(
    "sha256"
).size().eq(8).all()

assert "label" not in bbox
assert "max_gt_iou" not in bbox

print("Candidate and classifier coverage: PASS")
print("GT loaded for feature construction: NO")


# ==================================================
# Reusable score transformations.
# ==================================================

def clip01(x):
    return float(np.clip(x, 0.0, 1.0))


def cam_support(row, method):

    prefix = method.lower() + "_"

    if row[prefix + "points_available"]:

        point_score = (

            0.5 * row[prefix + "rank_support"]

            + 0.5 * np.exp(
                -row[prefix + "top1_distance"] / 0.05
            )
        )

    else:
        point_score = 0.5

    if method == "CAM_D":
        return clip01(point_score)

    if row[prefix + "map_available"]:

        energy = row[prefix + "energy"]

        enrichment = row[prefix + "enrichment"]
        enrichment = enrichment / (1.0 + enrichment)

        peak = row[prefix + "peak_relative"]

        map_score = (
            energy + enrichment + peak
        ) / 3.0

    else:
        map_score = 0.5

    return clip01(
        0.5 * map_score + 0.5 * point_score
    )


def detector_consensus(row):

    return clip01(

        0.5 * row["detector_consensus_mean_iou"]

        + 0.5 * row[
            "detector_consensus50_fraction"
        ]
    )


def anatomy_support(row):

    if not row["anatomy_available"]:
        return 0.5

    return clip01(

        0.5 * row["anatomy_bbox_fraction"]

        + 0.5 * np.exp(
            -row["anatomy_center_distance"] / 0.05
        )
    )


# ==================================================
# Candidate indices.
# ==================================================

DETECTORS = [
    "YOLO11s_V5_C",
    "YOLO26s_V5_C",
    "YOLOv8s_V5_C",
    "FasterRCNN_V5_A"
]

FUSED_METHODS = [
    "MIX_FAST",
    "MIX_FULL_HYBRID",
    "MIX_FULL_NO_ANATOMY",
    "MIX_FULL_PRE",
    "MIX_FULL_RAW"
]

CAM_METHODS = [
    "CAM_A", "CAM_B", "CAM_C",
    "CAM_D", "CAM_E", "CAM_F", "CAM_G"
]

bbox_index = bbox.set_index(
    "candidate_id",
    drop=False
)

bbox_groups = {
    digest: frame

    for digest, frame
    in bbox.groupby("sha256")
}

cls_groups = {
    digest: frame.set_index("model_id")

    for digest, frame
    in classifier.groupby("sha256")
}

baseline = members[
    members.pool.eq("P01_HYBRID_TOP1")
].copy()

assert baseline.sha256.is_unique

baseline_ids = baseline.set_index(
    "sha256"
).candidate_id.to_dict()

p08_members = {

    digest: frame.sort_values(
        "pool_position"
    ).candidate_id.tolist()

    for digest, frame

    in members[
        members.pool.eq("P08_HYBRID5_IND3")
    ].groupby("sha256")
}


# ==================================================
# Build one feature record per image.
# ==================================================

records = []
localization_records = []

for digest in manifest.sha256:

    # ----------------------------------------------
    # Classifier MIX B and G.
    # ----------------------------------------------

    cls_frame = cls_groups[digest]

    result_b = aggregate_cached(

        cls_frame.loc[
            mix_b["models"], "probability"
        ].to_numpy(),

        cls_frame.loc[
            mix_b["models"], "logit"
        ].to_numpy(),

        mix_b
    )

    result_g = aggregate_cached(

        cls_frame.loc[
            mix_g["models"], "probability"
        ].to_numpy(),

        cls_frame.loc[
            mix_g["models"], "logit"
        ].to_numpy(),

        mix_g
    )

    probabilities = np.asarray(
        list(result_b["individual_probabilities"].values())
    )

    record = {

        "sha256": digest,

        "cls_b_score":
            result_b["fracture_probability"],

        "cls_b_threshold":
            result_b["threshold"],

        "cls_b_decision":
            int(result_b["fracture_detected"]),

        "cls_b_margin":
            result_b["decision_margin"],

        "cls_g_score":
            result_g["fracture_probability"],

        "cls_g_threshold":
            result_g["threshold"],

        "cls_g_decision":
            int(result_g["fracture_detected"]),

        "cls_g_margin":
            result_g["decision_margin"],

        "cls_disagreement":
            result_b["model_disagreement"],

        "cls_positive_vote_fraction":
            result_b["positive_vote_fraction"],

        "cls_probability_std":
            result_b["probability_std"],

        "cls_probability_min":
            result_b["probability_min"],

        "cls_probability_max":
            result_b["probability_max"],

        "cls_probability_mean":
            float(probabilities.mean()),

        "cls_probability_range":
            float(np.ptp(probabilities)),

        "cls_bg_absolute_difference":
            abs(
                result_b["fracture_probability"]
                - result_g["fracture_probability"]
            )
    }

    for model, probability in (
        result_b["individual_probabilities"].items()
    ):

        record["cls_" + model] = float(probability)

    for architecture, probability in (
        result_b["architecture_probabilities"].items()
    ):

        name = architecture.lower().replace("-", "_")

        record["cls_arch_" + name] = float(probability)

    # ----------------------------------------------
    # V4 and V5 classifier consensus.
    # ----------------------------------------------

    for version in ["V4", "V5"]:

        version_scores = [

            value

            for model, value

            in result_b["individual_probabilities"].items()

            if model.startswith(version + "_")
        ]

        assert len(version_scores) == 4

        record[
            "cls_" + version.lower() + "_mean"
        ] = float(np.mean(version_scores))

        record[
            "cls_" + version.lower() + "_std"
        ] = float(np.std(version_scores))

    record["cls_v4_v5_difference"] = abs(

        record["cls_v4_mean"]

        - record["cls_v5_mean"]
    )

    # ----------------------------------------------
    # Detector evidence.
    # ----------------------------------------------

    frame = bbox_groups[digest]

    detector_maxima = []

    for model in DETECTORS + FUSED_METHODS:

        subset = frame[
            frame.source_model.eq(model)
        ].sort_values("source_rank")

        prefix = "det_" + model + "_"

        record[prefix + "available"] = int(len(subset) > 0)

        record[prefix + "count"] = len(subset)

        record[prefix + "max_score"] = (

            float(subset.detector_score.max())

            if len(subset) else 0.0
        )

        record[prefix + "top3_mean"] = (

            float(subset.detector_score.head(3).mean())

            if len(subset) else 0.0
        )

        if model in DETECTORS:

            detector_maxima.append(
                record[prefix + "max_score"]
            )

    record["det_individual_available_count"] = sum(

        record["det_" + model + "_available"]

        for model in DETECTORS
    )

    record["det_individual_max_score"] = (
        float(max(detector_maxima))
    )

    record["det_individual_min_score"] = (
        float(min(detector_maxima))
    )

    record["det_individual_mean_score"] = (
        float(np.mean(detector_maxima))
    )

    record["det_individual_score_std"] = (
        float(np.std(detector_maxima))
    )

    # Raw detector scores from different models
    # are kept as descriptive features.
    # They are not calibrated probabilities.

    # ----------------------------------------------
    # Primary localization: Detector MIX Top-1.
    # ----------------------------------------------

    baseline_id = baseline_ids.get(digest, "")

    record["loc_available"] = int(bool(baseline_id))

    record["loc_detector_score"] = 0.0
    record["loc_consensus"] = 0.0

    record["loc_consensus50"] = 0.0
    record["loc_consensus75"] = 0.0

    record["loc_box_area"] = 0.0

    record["loc_anatomy_available"] = 0
    record["loc_anatomy_support"] = 0.0
    record["loc_anatomy_bbox_fraction"] = 0.0

    record["loc_anatomy_center_inside"] = 0
    record["loc_anatomy_center_distance"] = 1.0

    for zone in ["proximal", "shaft", "distal"]:

        record["loc_zone_" + zone] = 0.0

    for method in CAM_METHODS:

        prefix = "loc_" + method.lower()

        record[prefix + "_support"] = 0.0
        record[prefix + "_top1_inside"] = 0
        record[prefix + "_rank_support"] = 0.0

    record["loc_cam_grouped"] = 0.0
    record["loc_cam_ef"] = 0.0
    record["loc_cam_bd"] = 0.0

    record["loc_cam_max"] = 0.0
    record["loc_cam_mean"] = 0.0

    coords = [None, None, None, None]

    if baseline_id:

        row = bbox_index.loc[baseline_id]

        assert row.sha256 == digest

        assert row.source_model == (
            "MIX_FULL_HYBRID"
        )

        assert row.source_rank == 1

        record["loc_detector_score"] = (
            float(row.detector_score)
        )

        record["loc_consensus"] = (
            detector_consensus(row)
        )

        record["loc_consensus50"] = (
            float(row.detector_consensus50_fraction)
        )

        record["loc_consensus75"] = (
            float(row.detector_consensus75_fraction)
        )

        record["loc_box_area"] = float(row.box_area)

        record["loc_anatomy_available"] = (
            int(row.anatomy_available)
        )

        record["loc_anatomy_support"] = (
            anatomy_support(row)
        )

        record["loc_anatomy_bbox_fraction"] = (
            float(row.anatomy_bbox_fraction)
        )

        record["loc_anatomy_center_inside"] = (
            int(row.anatomy_center_inside)
        )

        record["loc_anatomy_center_distance"] = (
            float(row.anatomy_center_distance)
        )

        for zone in ["proximal", "shaft", "distal"]:

            record["loc_zone_" + zone] = float(

                row["zone_" + zone + "_anatomy_support"]
            )

        cam = {

            method: cam_support(row, method)

            for method in CAM_METHODS
        }

        for method in CAM_METHODS:

            prefix = "loc_" + method.lower()
            original = method.lower() + "_"

            record[prefix + "_support"] = cam[method]

            record[prefix + "_top1_inside"] = int(
                row[original + "top1_inside"]
            )

            record[prefix + "_rank_support"] = float(
                row[original + "rank_support"]
            )

        dense_family = np.mean([

            cam["CAM_A"],

            cam["CAM_F"],

            cam["CAM_G"]
        ])

        heterogeneous_family = np.mean([

            cam["CAM_C"],

            cam["CAM_D"]
        ])

        record["loc_cam_grouped"] = float(

            np.mean([

                dense_family,

                heterogeneous_family,

                cam["CAM_B"],

                cam["CAM_E"]
            ])
        )

        record["loc_cam_ef"] = float(
            np.sqrt(cam["CAM_E"] * cam["CAM_F"])
        )

        record["loc_cam_bd"] = float(
            np.mean([cam["CAM_B"], cam["CAM_D"]])
        )

        record["loc_cam_max"] = float(
            max(cam.values())
        )

        record["loc_cam_mean"] = float(
            np.mean(list(cam.values()))
        )

        coords = [

            float(row.x1),

            float(row.y1),

            float(row.x2),

            float(row.y2)
        ]

    # ----------------------------------------------
    # Candidate-pool evidence.
    #
    # No GT-dependent candidate selection.
    # ----------------------------------------------

    ids = p08_members.get(digest, [])

    record["pool_p08_count"] = len(ids)

    record["pool_p08_max_consensus"] = 0.0

    record["pool_p08_max_cam_grouped"] = 0.0

    record["pool_p08_max_joint_support"] = 0.0

    if ids:

        pool_frame = bbox_index.loc[ids]

        consensus_values = []
        cam_values = []
        joint_values = []

        for _, row in pool_frame.iterrows():

            s = detector_consensus(row)

            cams = {

                method: cam_support(row, method)

                for method in CAM_METHODS
            }

            c = float(np.mean([

                np.mean([

                    cams["CAM_A"],
                    cams["CAM_F"],
                    cams["CAM_G"]
                ]),

                np.mean([

                    cams["CAM_C"],
                    cams["CAM_D"]
                ]),

                cams["CAM_B"],

                cams["CAM_E"]
            ]))

            joint = (

                float(row.source_reciprocal_rank)

                + s

                + c

            ) / 3

            consensus_values.append(s)
            cam_values.append(c)
            joint_values.append(joint)

        record["pool_p08_max_consensus"] = (
            float(max(consensus_values))
        )

        record["pool_p08_max_cam_grouped"] = (
            float(max(cam_values))
        )

        record["pool_p08_max_joint_support"] = (
            float(max(joint_values))
        )

    # ----------------------------------------------
    # Cross-component agreement descriptors.
    # ----------------------------------------------

    cls_score = record["cls_b_score"]

    det_score = record["loc_detector_score"]

    record["cls_detector_absolute_difference"] = abs(

        cls_score - det_score
    )

    record["cls_detector_min_score"] = min(

        cls_score, det_score
    )

    record["cls_detector_max_score"] = max(

        cls_score, det_score
    )

    record["cls_detector_product"] = (

        cls_score * det_score
    )

    records.append(record)

    localization_records.append({

        "sha256": digest,

        "candidate_id": baseline_id,

        "localization_available":
            record["loc_available"],

        "x1": coords[0],

        "y1": coords[1],

        "x2": coords[2],

        "y2": coords[3]
    })


# ==================================================
# Feature integrity.
# ==================================================

features = pd.DataFrame(records)

localization = pd.DataFrame(
    localization_records
)

assert len(features) == 154
assert features.sha256.is_unique

assert len(localization) == 154
assert localization.sha256.is_unique

assert not features.isna().any().any()

numeric = features.drop(columns=["sha256"])

assert np.isfinite(
    numeric.to_numpy(dtype=np.float64)
).all()

FORBIDDEN = {

    "label",

    "gt_fracture",

    "gt_zone",

    "max_gt_iou",

    "source",

    "patient_group",

    "global_patient_group",

    "fold",

    "cam_fold"
}

assert not (
    FORBIDDEN & set(features.columns)
)

for column in features.columns:

    assert not column.startswith(
        ("gt_", "target_", "oracle_")
    )

# Missing localization must not imply
# that the image contains no fracture.

assert features.loc_available.isin([0, 1]).all()

assert features.cls_b_score.between(0, 1).all()
assert features.cls_g_score.between(0, 1).all()

features_path = OUT / "image_level_features.csv"

features.to_csv(

    features_path,

    index=False,

    encoding="utf-8-sig"
)

localization_path = OUT / "baseline_localization.csv"

localization.to_csv(

    localization_path,

    index=False,

    encoding="utf-8-sig"
)

feature_hash = sha256_file(features_path)

print("\nIMAGE FEATURE INTEGRITY: PASS")
print("Images:", len(features))
print("Numeric features:", len(numeric.columns))
print("Missing feature values:", 0)
print("Nonfinite feature values:", 0)


# ==================================================
# Feature catalog.
# ==================================================

catalog = []

for column in numeric.columns:

    if column.startswith("cls_detector_"):
        group = "CROSS_COMPONENT"

    elif column.startswith("cls_"):
        group = "CLASSIFIER"

    elif column.startswith("det_"):
        group = "DETECTOR"

    elif column.startswith("loc_cam_"):
        group = "CAM"

    elif column.startswith(
        ("loc_anatomy_", "loc_zone_")
    ):
        group = "ANATOMY"

    elif column.startswith("pool_"):
        group = "CANDIDATE_POOL"

    else:
        group = "LOCALIZATION"

    values = numeric[column]

    catalog.append({

        "feature": column,

        "group": group,

        "minimum": float(values.min()),

        "maximum": float(values.max()),

        "mean": float(values.mean()),

        "std": float(values.std()),

        "constant": bool(values.nunique() <= 1)
    })

catalog = pd.DataFrame(catalog)

catalog_path = OUT / "image_feature_catalog.csv"

catalog.to_csv(

    catalog_path,

    index=False,

    encoding="utf-8-sig"
)

print("\nFEATURE GROUP SUMMARY")

print(

    catalog.groupby("group").agg(

        features=("feature", "size"),

        constant_features=("constant", "sum")

    ).to_string()
)


# ==================================================
# GT evaluation metadata.
#
# Loaded only AFTER feature construction.
# ==================================================

metadata = load_csv(

    prep["validation_manifest"],

    usecols=[

        "sha256",

        "label",

        "source",

        "global_patient_group",

        "cam_fold"
    ]
)

assert len(metadata) == 154

assert metadata.label.eq(1).sum() == 46

assert metadata.label.eq(0).sum() == 108

assert metadata.groupby(

    "global_patient_group"

).cam_fold.nunique().eq(1).all()

metadata_path = OUT / "image_evaluation_metadata.csv"

metadata.to_csv(

    metadata_path,

    index=False,

    encoding="utf-8-sig"
)

evaluation = features.merge(

    metadata,

    on="sha256",

    validate="one_to_one"
)


# ==================================================
# Baseline evaluation.
# ==================================================

def binary_metrics(y, scores, threshold):

    y = np.asarray(y, dtype=int)

    p = np.asarray(scores, dtype=float)

    pred = (p >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(

        y,

        pred,

        labels=[0, 1]

    ).ravel()

    return {

        "threshold": float(threshold),

        "accuracy": float(
            accuracy_score(y, pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        ),

        "sensitivity": float(
            recall_score(y, pred, zero_division=0)
        ),

        "specificity": float(
            tn / max(tn+fp, 1)
        ),

        "precision": float(
            precision_score(y, pred, zero_division=0)
        ),

        "f1": float(
            f1_score(y, pred, zero_division=0)
        ),

        "roc_auc": float(
            roc_auc_score(y, p)
        ),

        "pr_auc_ap": float(
            average_precision_score(y, p)
        ),

        "mcc": float(
            matthews_corrcoef(y, pred)
        ),

        "brier": float(
            brier_score_loss(y, p)
        ),

        "tp": int(tp),

        "tn": int(tn),

        "fp": int(fp),

        "fn": int(fn)
    }


baseline_metrics = []

for name, column, threshold in [

    ("CLASSIFIER_MIX_B", "cls_b_score", 0.56),

    ("CLASSIFIER_MIX_G", "cls_g_score", 0.68)

]:

    baseline_metrics.append({

        "method": name,

        **binary_metrics(

            evaluation.label,

            evaluation[column],

            threshold
        )
    })

baseline_metrics = pd.DataFrame(
    baseline_metrics
)

baseline_path = OUT / "classifier_baseline_metrics.csv"

baseline_metrics.to_csv(

    baseline_path,

    index=False,

    encoding="utf-8-sig"
)

print("\nFROZEN CLASSIFIER BASELINES")

print(

    baseline_metrics.round(6).to_string(index=False)
)


# ==================================================
# Threshold-free detector and support diagnostics.
#
# No diagnostic threshold selected here.
# ==================================================

diagnostic_records = []

diagnostic_columns = [

    "cls_b_score",

    "cls_g_score",

    "loc_detector_score",

    "loc_consensus",

    "loc_anatomy_support",

    "loc_cam_grouped",

    "loc_cam_ef",

    "loc_cam_bd",

    "pool_p08_max_joint_support",

    "det_individual_max_score",

    "det_individual_mean_score"
]

for column in diagnostic_columns:

    positive = evaluation.loc[

        evaluation.label.eq(1),

        column
    ]

    negative = evaluation.loc[

        evaluation.label.eq(0),

        column
    ]

    diagnostic_records.append({

        "feature": column,

        "positive_mean": float(positive.mean()),

        "negative_mean": float(negative.mean()),

        "roc_auc": float(

            roc_auc_score(

                evaluation.label,

                evaluation[column]
            )
        ),

        "average_precision": float(

            average_precision_score(

                evaluation.label,

                evaluation[column]
            )
        )
    })

diagnostics = pd.DataFrame(
    diagnostic_records
)

diagnostic_path = OUT / "image_score_diagnostics.csv"

diagnostics.to_csv(

    diagnostic_path,

    index=False,

    encoding="utf-8-sig"
)

print("\nIMAGE SCORE DIAGNOSTICS")

print(

    diagnostics.round(6).to_string(index=False)
)


# ==================================================
# Classifier error audit.
#
# Descriptive only.
# Do not create case-specific rules.
# ==================================================

errors = evaluation[

    evaluation.cls_b_decision.ne(
        evaluation.label
    )

].copy()

errors["error_type"] = np.where(

    errors.label.eq(1),

    "FN",

    "FP"
)

error_columns = [

    "sha256",

    "source",

    "label",

    "error_type",

    "cls_b_score",

    "cls_g_score",

    "cls_disagreement",

    "loc_available",

    "loc_detector_score",

    "loc_consensus",

    "loc_cam_grouped",

    "loc_anatomy_support",

    "pool_p08_max_joint_support"
]

errors_path = OUT / "classifier_b_error_audit.csv"

errors[error_columns].to_csv(

    errors_path,

    index=False,

    encoding="utf-8-sig"
)

print("\nCLASSIFIER B ERROR AUDIT")

print(

    errors[

        [c for c in error_columns if c != "sha256"]

    ].round(5).to_string(index=False)
)


# ==================================================
# Source-specific baseline diagnostics.
# ==================================================

source_records = []

for source, frame in evaluation.groupby("source"):

    y = frame.label.to_numpy()

    pred = frame.cls_b_decision.to_numpy()

    source_records.append({

        "source": source,

        "images": len(frame),

        "positive": int((y == 1).sum()),

        "negative": int((y == 0).sum()),

        "correct": int((y == pred).sum()),

        "fn": int(((y == 1) & (pred == 0)).sum()),

        "fp": int(((y == 0) & (pred == 1)).sum()),

        "mean_classifier_score":

            float(frame.cls_b_score.mean()),

        "mean_detector_score":

            float(frame.loc_detector_score.mean())
    })

source_summary = pd.DataFrame(
    source_records
)

source_path = OUT / "source_specific_baselines.csv"

source_summary.to_csv(

    source_path,

    index=False,

    encoding="utf-8-sig"
)

print("\nSOURCE SPECIFIC BASELINES")

print(

    source_summary.round(6).to_string(index=False)
)


# ==================================================
# Verify feature immutability.
# ==================================================

assert sha256_file(features_path) == feature_hash


# ==================================================
# Final report.
# ==================================================

report = {

    "status":

        "FUSION_V6_IMAGE_FEATURES_COMPLETE",

    "validation_images": len(features),

    "positive_images": 46,

    "negative_images": 108,

    "patient_identity_groups":

        int(metadata.global_patient_group.nunique()),

    "classifier_models": len(mix_b["models"]),

    "classifier_prediction_records": len(classifier),

    "bbox_candidate_records": len(bbox),

    "numeric_image_features": len(numeric.columns),

    "constant_image_features":

        int(catalog.constant.sum()),

    "missing_feature_values": 0,

    "nonfinite_feature_values": 0,

    "localization_available_images":

        int(features.loc_available.sum()),

    "classifier_b_threshold": 0.56,

    "classifier_g_threshold": 0.68,

    "classifier_b_errors": len(errors),

    "classifier_b_fn":

        int(errors.error_type.eq("FN").sum()),

    "classifier_b_fp":

        int(errors.error_type.eq("FP").sum()),

    "original_classifier_aggregation_reused": True,

    "localization_method":

        "MIX_FULL_HYBRID_TOP1",

    "gt_loaded_after_feature_construction": True,

    "gt_used_for_features": False,

    "raw_detector_scores_are_calibrated_probabilities": False,

    "classifier_hard_gate_applied": False,

    "detector_diagnostic_threshold_selected": False,

    "fusion_weights_optimized": False,

    "fusion_classifier_trained": False,

    "upstream_historical_valid_exposure": True,

    "independent_evaluation": False,

    "new_gpu_inference": False,

    "model_weights_modified": False,

    "test_images_used": False,

    "fusion_algorithm_selected": False,

    "fusion_component_frozen": False,

    "image_features": entry(features_path),

    "evaluation_metadata": entry(metadata_path),

    "feature_catalog": entry(catalog_path),

    "baseline_localization": entry(localization_path),

    "classifier_baselines": entry(baseline_path),

    "image_score_diagnostics": entry(diagnostic_path),

    "classifier_error_audit": entry(errors_path),

    "source_specific_baselines": entry(source_path),

    "classifier_config": entry(cls_config_path),

    "classifier_lock": entry(cls_lock_path),

    "preparation_report": entry(prep_path),

    "candidate_registry_report": entry(reg_path),

    "candidate_features_report": entry(feat_path),

    "runtime_seconds": time.perf_counter() - START
}

(OUT / "image_features_report.json").write_text(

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

