import json
import hashlib
import time
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from sklearn.metrics import f1_score

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"

OUT = FUSION / "zone_nested"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

ZONES = ["Distal", "Proximal", "Shaft"]
CAM_METHODS = [
    "CAM_A", "CAM_B", "CAM_C",
    "CAM_D", "CAM_E", "CAM_F", "CAM_G"
]

print("=" * 90)
print("FUSION V6 - ANATOMICAL ZONE NESTED CV")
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
# Verify previous research stages.
# ==================================================

zone_path = (
    FUSION / "zone_features"
    / "zone_features_report.json"
)

zone_report = read_json(zone_path)

assert zone_report["status"] == (
    "FUSION_V6_ZONE_FEATURES_COMPLETE"
)

assert zone_report["test_images_used"] is False
assert zone_report["gt_zone_used_for_features"] is False

prep = read_json(
    verify(zone_report["preparation_report"])
)

manual = read_json(
    verify(zone_report["manual_annotation_report"])
)

assert manual["status"] == "MANUAL_ANNOTATION_COMPLETE"

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")

print("Research integrity: PASS")


# ==================================================
# Load image-level features and manual annotations.
# ==================================================

features = load_csv(
    zone_report["predicted_bbox_features"]
)

oracle = load_csv(
    zone_report["gt_bbox_control_features"]
)

annotations = load_csv(
    manual["annotation_file"]
)

valid = load_csv(
    prep["validation_manifest"]
)

assert len(features) == 46
assert len(oracle) == 49
assert len(annotations) == 49

assert features.sha256.is_unique
assert oracle.task_id.is_unique

assert annotations.groupby(
    "sha256"
).manual_zone.nunique().eq(1).all()

assert "manual_zone" not in features
assert "manual_zone" not in oracle

image_truth = annotations.groupby(
    "sha256"
).manual_zone.first()

metadata = valid[
    valid.label.eq(1)
][[
    "sha256",
    "source",
    "cam_fold",
    "global_patient_group"
]].copy()

metadata["gt_zone"] = metadata.sha256.map(
    image_truth
)

assert metadata.gt_zone.isin(ZONES).all()

assert set(metadata.sha256) == set(features.sha256)

assert metadata.groupby(
    "global_patient_group"
).cam_fold.nunique().eq(1).all()

features = features.set_index(
    "sha256"
).loc[
    metadata.sha256
].reset_index()

folds = sorted(metadata.cam_fold.unique())

assert len(folds) == 5

print("Manual annotations: PASS")
print("Patient-group separation: PASS")

print("\nGROUND TRUTH DISTRIBUTION")
print(metadata.gt_zone.value_counts().to_string())


# ==================================================
# Fixed score normalization.
#
# Normalize within each image, across three zones.
# All-zero evidence remains zero.
# ==================================================

def normalize(matrix):

    matrix = np.maximum(
        np.asarray(matrix, dtype=float), 0
    )

    sums = matrix.sum(
        axis=1, keepdims=True
    )

    return np.divide(
        matrix,
        sums,
        out=np.zeros_like(matrix),
        where=sums > 0
    )


def geo(frame, suffix):

    columns = [
        zone.lower()+"_"+suffix
        for zone in ZONES
    ]

    return normalize(
        frame[columns].to_numpy(dtype=float)
    )


def cam(frame, method, suffix):

    columns = [

        method.lower()+"_"+zone.lower()+"_"+suffix

        for zone in ZONES
    ]

    return normalize(
        frame[columns].to_numpy(dtype=float)
    )


def combine_available(matrices):

    stack = np.stack(matrices)

    available = (
        stack.sum(axis=2) > 0
    )

    weighted = (
        stack * available[:, :, None]
    ).sum(axis=0)

    counts = available.sum(
        axis=0
    )[:, None]

    return np.divide(
        weighted,
        counts,
        out=np.zeros_like(weighted),
        where=counts > 0
    )


CAM_GROUPS = {

    **{
        method: [method]
        for method in CAM_METHODS
    },

    "CAM_EF": ["CAM_E", "CAM_F"],

    "CAM_BD": ["CAM_B", "CAM_D"],

    "CAM_BDG": [
        "CAM_B", "CAM_D", "CAM_G"
    ],

    "CAM_ALL": CAM_METHODS
}


def cam_group(frame, group, suffix):

    methods = CAM_GROUPS[group]

    matrices = []

    for method in methods:

        columns = [

            method.lower()+"_"+z.lower()+"_"+suffix

            for z in ZONES
        ]

        if set(columns) <= set(frame.columns):

            matrices.append(
                cam(frame, method, suffix)
            )

    if not matrices:
        return None

    return combine_available(matrices)


# ==================================================
# Build GT-independent zone score registry.
# ==================================================

def build_scores(frame):

    scores = {}

    center = geo(frame, "center_inside")
    overlap = geo(frame, "bbox_fraction")
    coverage = geo(frame, "zone_coverage")
    iou = geo(frame, "iou")
    distance = geo(frame, "distance_support")

    scores["CENTER"] = ("GEOMETRY", center)
    scores["OVERLAP"] = ("GEOMETRY", overlap)
    scores["COVERAGE"] = ("GEOMETRY", coverage)
    scores["IOU"] = ("GEOMETRY", iou)
    scores["DISTANCE"] = ("GEOMETRY", distance)

    scores["CENTER_OVERLAP"] = (

        "GEOMETRY",

        combine_available([
            center, overlap
        ])
    )

    scores["OVERLAP_DISTANCE"] = (

        "GEOMETRY",

        combine_available([
            overlap, distance
        ])
    )

    suffixes = [

        "global_energy",

        "local_energy",

        "global_mean",

        "local_mean",

        "top1_inside",

        "rank_support"
    ]

    for group, suffix in product(
        CAM_GROUPS, suffixes
    ):

        c = cam_group(
            frame, group, suffix
        )

        if c is None:
            continue

        key = group+"__"+suffix.upper()

        scores[key] = (
            "CAM_ONLY", c
        )

        for geometry_weight in [0.50, 0.75]:

            weight = int(
                geometry_weight * 100
            )

            # Missing CAM evidence does not
            # suppress available geometry.

            g_available = overlap.sum(
                axis=1
            ) > 0

            c_available = c.sum(
                axis=1
            ) > 0

            result = normalize(

                geometry_weight * overlap

                + (1-geometry_weight) * c
            )

            result[
                g_available & ~c_available
            ] = overlap[
                g_available & ~c_available
            ]

            result[
                ~g_available & c_available
            ] = c[
                ~g_available & c_available
            ]

            scores[

                "OVERLAP_"+str(weight)+"__"+key

            ] = (
                "GEOMETRY_CAM",
                result
            )

        scores[

            "FULL__"+key

        ] = (

            "FULL",

            combine_available([
                overlap,
                distance,
                c
            ])
        )

    return scores


score_registry = build_scores(features)

oracle_registry = build_scores(oracle)

assert set(score_registry) == set(oracle_registry)

print("\nEXPERIMENT DESIGN")
print("Fixed zone score methods:", len(score_registry))


# ==================================================
# Uncertainty rules.
#
# Scores are relative zone support,
# not calibrated clinical probabilities.
# ==================================================

def predict_zones(
    scores,
    anatomy_available,
    margin,
    minimum_support
):

    scores = np.asarray(scores, dtype=float)

    winner = scores.argmax(axis=1)

    ordered = np.sort(
        scores,
        axis=1
    )

    maximum = ordered[:, -1]
    difference = ordered[:, -1] - ordered[:, -2]

    prediction = np.asarray(
        ZONES,
        dtype=object
    )[winner].copy()

    uncertain = (

        ~np.asarray(
            anatomy_available,
            dtype=bool
        )

        | (maximum <= 0)

        | (difference <= 1e-12)

        | (maximum < minimum_support)

        | (difference < margin)
    )

    prediction[uncertain] = "Uncertain"

    return prediction


CONFIGS = []

for name, (family, scores) in score_registry.items():

    for margin, minimum_support in product(

        [0.00, 0.10],

        [0.00, 0.50]
    ):

        CONFIGS.append({

            "family": family,

            "method": name,

            "margin": margin,

            "minimum_support": minimum_support
        })


for i, config in enumerate(CONFIGS, 1):

    config["config_id"] = f"Z{i:04d}"


print("Fixed configurations:", len(CONFIGS))
print("Outer folds:", len(folds))


# ==================================================
# Compute predictions without zone GT.
# ==================================================

predictions = {}

for config in CONFIGS:

    matrix = score_registry[
        config["method"]
    ][1]

    predictions[config["config_id"]] = predict_zones(

        matrix,

        features.anatomy_available,

        config["margin"],

        config["minimum_support"]
    )


# ==================================================
# Evaluation.
#
# Uncertain is counted as incorrect in overall
# accuracy and class recall.
# ==================================================

def metrics(truth, predicted):

    truth = np.asarray(truth, dtype=object)

    predicted = np.asarray(
        predicted, dtype=object
    )

    correct = truth == predicted

    assigned = predicted != "Uncertain"

    recalls = {}

    for zone in ZONES:

        selected = truth == zone

        recalls[zone] = (

            float(correct[selected].mean())

            if selected.any()

            else np.nan
        )

    macro_recall = float(
        np.nanmean(list(recalls.values()))
    )

    macro_f1 = float(

        f1_score(

            truth,

            predicted,

            labels=ZONES,

            average="macro",

            zero_division=0
        )
    )

    accuracy = float(correct.mean())

    return {

        "images": len(truth),

        "correct": int(correct.sum()),

        "accuracy": accuracy,

        "macro_f1": macro_f1,

        "macro_recall": macro_recall,

        "distal_recall": recalls["Distal"],

        "proximal_recall": recalls["Proximal"],

        "shaft_recall": recalls["Shaft"],

        "uncertain": int((~assigned).sum()),

        "coverage": float(assigned.mean()),

        "accuracy_when_assigned":

            float(correct[assigned].mean())

            if assigned.any()

            else np.nan,

        "objective":

            0.50 * accuracy

            + 0.50 * macro_recall
    }


# ==================================================
# Full VALID descriptive results.
# ==================================================

truth = metadata.gt_zone.to_numpy()

exploratory_records = []

for cfg in CONFIGS:

    result = metrics(

        truth,

        predictions[cfg["config_id"]]
    )

    exploratory_records.append({

        **cfg,

        **result
    })

exploratory = pd.DataFrame(
    exploratory_records
).sort_values(

    ["objective", "accuracy", "config_id"],

    ascending=[False, False, True]
)


# ==================================================
# Reproduce preliminary geometry controls.
# ==================================================

previous = load_csv(
    zone_report["preliminary_metrics"]
)

reference_methods = {

    "CENTER": "CENTER",

    "OVERLAP": "BBOX_OVERLAP",

    "COVERAGE": "ZONE_COVERAGE",

    "IOU": "IOU",

    "DISTANCE": "DISTANCE"
}

control_count = 0

for name, reference in reference_methods.items():

    result = exploratory[

        exploratory.method.eq(name)

        & exploratory.margin.eq(0)

        & exploratory.minimum_support.eq(0)

    ].iloc[0]

    old = previous[

        previous.cohort.eq("PREDICTED_BBOX")

        & previous.method.eq(reference)

    ].iloc[0]

    assert result.correct == old.correct

    assert result.uncertain == old.uncertain

    control_count += 1

print("Preliminary controls reproduced:", control_count)


# ==================================================
# Grouped nested selection.
#
# Fixed mathematical methods do not require
# training. Configuration selection is restricted
# to the outer training groups.
# ==================================================

FAMILIES = [

    "GEOMETRY",

    "CAM_ONLY",

    "GEOMETRY_CAM",

    "FULL",

    "ALL"
]

outer_records = []
selection_records = []
inner_records = []

for outer_fold in folds:

    training_mask = (

        metadata.cam_fold.ne(outer_fold)
        .to_numpy()
    )

    heldout_mask = ~training_mask

    train_meta = metadata[
        training_mask
    ]

    heldout_meta = metadata[
        heldout_mask
    ]

    assert not (

        set(train_meta.global_patient_group)

        & set(heldout_meta.global_patient_group)
    )

    ranking = []

    for cfg in CONFIGS:

        predicted = predictions[
            cfg["config_id"]
        ]

        # Fixed formulas have no fitted parameters.
        # Pooling the four inner folds is equivalent
        # to evaluating these formulas on all inner
        # validation images.

        result = metrics(

            truth[training_mask],

            predicted[training_mask]
        )

        record = {

            "outer_fold": int(outer_fold),

            **cfg,

            **result
        }

        ranking.append(record)
        inner_records.append(record)

    ranking = pd.DataFrame(ranking)

    ranking["complexity"] = ranking.family.map({

        "GEOMETRY": 0,

        "CAM_ONLY": 1,

        "GEOMETRY_CAM": 2,

        "FULL": 3
    })

    ranking = ranking.sort_values(

        [

            "objective",

            "macro_recall",

            "uncertain",

            "complexity",

            "config_id"
        ],

        ascending=[
            False,
            False,
            True,
            True,
            True
        ]
    )

    print("\nOUTER FOLD", outer_fold)

    for family in FAMILIES:

        eligible = ranking

        if family != "ALL":

            eligible = ranking[
                ranking.family.eq(family)
            ]

        best = eligible.iloc[0]

        predicted = predictions[
            best.config_id
        ][heldout_mask]

        evaluated = heldout_meta.copy()

        evaluated["predicted_zone"] = predicted

        evaluated["selection_family"] = family

        evaluated["config_id"] = best.config_id

        evaluated["method"] = best.method

        evaluated["outer_fold"] = int(outer_fold)

        outer_records.append(evaluated)

        selection_records.append({

            "outer_fold": int(outer_fold),

            "selection_family": family,

            "config_id": best.config_id,

            "method": best.method,

            "margin": best.margin,

            "minimum_support":
                best.minimum_support,

            "inner_objective":
                best.objective
        })

        correct = int((

            evaluated.gt_zone

            == evaluated.predicted_zone

        ).sum())

        print(

            f"  {family:14s}"

            f" | {best.config_id}"

            f" | {best.method}"

            f" | correct={correct}/{len(evaluated)}",

            flush=True
        )


outer = pd.concat(
    outer_records,
    ignore_index=True
)

assert len(outer) == 46 * len(FAMILIES)

assert not outer.duplicated([

    "selection_family",

    "sha256"

]).any()


# ==================================================
# Outer heldout results.
# ==================================================

summary_records = []

for family, frame in outer.groupby(
    "selection_family"
):

    summary_records.append({

        "selection_family": family,

        **metrics(

            frame.gt_zone,

            frame.predicted_zone
        )
    })

summary = pd.DataFrame(summary_records)

summary = summary.sort_values(
    "objective",
    ascending=False
)


# ==================================================
# Majority-class baseline.
# ==================================================

majority_records = []

for outer_fold in folds:

    training = metadata[
        metadata.cam_fold.ne(outer_fold)
    ]

    heldout = metadata[
        metadata.cam_fold.eq(outer_fold)
    ].copy()

    majority = training.gt_zone.mode().iloc[0]

    heldout["predicted_zone"] = majority

    majority_records.append(heldout)

majority = pd.concat(
    majority_records,
    ignore_index=True
)

majority_metrics = metrics(

    majority.gt_zone,

    majority.predicted_zone
)


# ==================================================
# GT BBox control: evaluate only the configurations
# selected using predicted BBox inner VALID results.
#
# GT controls are not used for recipe selection.
# ==================================================

oracle_meta = oracle[[
    "task_id",
    "sha256"
]].merge(

    annotations[[
        "task_id",
        "manual_zone"
    ]],

    on="task_id",

    validate="one_to_one"
).merge(

    metadata[[
        "sha256",
        "cam_fold"
    ]],

    on="sha256",

    validate="many_to_one"
)

selections = pd.DataFrame(
    selection_records
)

oracle_records = []

for selected in selections.itertuples(
    index=False
):

    mask = oracle_meta.cam_fold.eq(
        selected.outer_fold
    ).to_numpy()

    matrix = oracle_registry[
        selected.method
    ][1]

    predicted = predict_zones(

        matrix,

        oracle.anatomy_available,

        selected.margin,

        selected.minimum_support
    )

    part = oracle_meta[mask].copy()

    part["predicted_zone"] = predicted[mask]

    part["selection_family"] = (
        selected.selection_family
    )

    part["config_id"] = selected.config_id

    oracle_records.append(part)

oracle_results = pd.concat(

    oracle_records,

    ignore_index=True
)

assert len(oracle_results) == 49*len(FAMILIES)

oracle_summary = pd.DataFrame([

    {

        "selection_family": family,

        **metrics(

            frame.manual_zone,

            frame.predicted_zone
        )
    }

    for family, frame

    in oracle_results.groupby(
        "selection_family"
    )
])


# ==================================================
# Source diagnostics.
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

        "correct": int((

            frame.gt_zone

            == frame.predicted_zone

        ).sum()),

        "accuracy": float((

            frame.gt_zone

            == frame.predicted_zone

        ).mean()),

        "uncertain": int(

            frame.predicted_zone.eq(
                "Uncertain"
            ).sum()
        )
    })

source_summary = pd.DataFrame(
    source_records
)


# ==================================================
# Save artifacts.
# ==================================================

files = {}

for name, frame in [

    ("exploratory_zone_metrics", exploratory),

    ("inner_configuration_metrics",
        pd.DataFrame(inner_records)),

    ("outer_predictions", outer),

    ("zone_nested_summary", summary),

    ("selected_configurations", selections),

    ("gt_bbox_control_predictions", oracle_results),

    ("gt_bbox_control_summary", oracle_summary),

    ("source_specific_metrics", source_summary),

    ("majority_baseline_predictions", majority)

]:

    path = OUT / f"{name}.csv"

    frame.to_csv(

        path,

        index=False,

        encoding="utf-8-sig"
    )

    files[name] = entry(path)

registry_path = OUT / "zone_configuration_registry.json"

registry_path.write_text(

    json.dumps({

        "configurations": CONFIGS,

        "cam_groups": CAM_GROUPS,

        "zones": ZONES,

        "selection_objective": {

            "accuracy": 0.50,

            "macro_recall": 0.50
        }

    }, indent=2),

    encoding="utf-8"
)


# ==================================================
# Terminal summary.
# ==================================================

columns = [

    "selection_family",

    "accuracy",

    "macro_f1",

    "macro_recall",

    "distal_recall",

    "proximal_recall",

    "shaft_recall",

    "uncertain",

    "coverage",

    "accuracy_when_assigned"
]

print("\nMAJORITY BASELINE")

print(

    json.dumps(
        majority_metrics,
        indent=2
    )
)

print("\nTOP 10 EXPLORATORY METHODS")

print(

    exploratory.head(10)[[

        "method",

        "family",

        "margin",

        "minimum_support",

        "accuracy",

        "macro_f1",

        "macro_recall",

        "uncertain"

    ]].round(6).to_string(index=False)
)

print("\nZONE NESTED CV RESULTS")

print(

    summary[columns]

    .round(6)

    .to_string(index=False)
)

print("\nGT BBOX CONTROL RESULTS")

print(

    oracle_summary[columns]

    .round(6)

    .to_string(index=False)
)

print("\nSELECTED CONFIGURATIONS")

print(

    selections.round(6).to_string(index=False)
)

print("\nOUTER CONFUSION TABLES")

for family in FAMILIES:

    frame = outer[
        outer.selection_family.eq(family)
    ]

    print("\nMETHOD:", family)

    print(

        pd.crosstab(

            frame.gt_zone,

            frame.predicted_zone

        ).to_string()
    )

print("\nSOURCE SPECIFIC RESULTS")

print(

    source_summary.round(6)

    .to_string(index=False)
)


# ==================================================
# Final report.
# ==================================================

report = {

    "status":

        "FUSION_V6_ZONE_NESTED_COMPLETE",

    "positive_images": 46,

    "manual_fracture_annotations": 49,

    "outer_folds": len(folds),

    "fixed_zone_score_methods":

        len(score_registry),

    "fixed_configurations": len(CONFIGS),

    "selection_families": FAMILIES,

    "outer_prediction_records": len(outer),

    "gt_bbox_control_records":

        len(oracle_results),

    "preliminary_controls_reproduced":

        control_count,

    "patient_group_overlap": 0,

    "outer_targets_used_for_selection": False,

    "gt_bbox_controls_used_for_selection": False,

    "uncertain_counted_as_incorrect": True,

    "majority_baseline_evaluated": True,

    "model_parameters_fitted": False,

    "continuous_weight_optimization": False,

    "medical_expert_verification_confirmed":

        manual[
            "medical_expert_verification_confirmed"
        ],

    "upstream_historical_valid_exposure": True,

    "search_space_informed_by_previous_valid_results":

        True,

    "new_gpu_inference": False,

    "model_weights_modified": False,

    "test_images_used": False,

    "independent_evaluation": False,

    "zone_algorithm_selected": False,

    "fusion_component_frozen": False,

    "zone_configuration_registry":

        entry(registry_path),

    "zone_features_report":

        entry(zone_path),

    "results": files,

    "runtime_seconds":

        time.perf_counter()-START
}

(OUT / "zone_nested_report.json").write_text(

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

