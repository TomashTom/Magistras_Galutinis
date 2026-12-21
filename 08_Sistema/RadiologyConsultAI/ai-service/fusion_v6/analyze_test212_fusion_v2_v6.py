import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import binomtest

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    auc,
    precision_recall_curve,
    brier_score_loss,
    matthews_corrcoef
)

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"

FUSION = RESULTS / "fusion_v6"
FINAL = FUSION / "final_component"

TEST = FUSION / "final_test_evaluation/TEST212"

LIVE = TEST / "live_evaluation"

OUT = TEST / "paired_comparison"
OUT.mkdir(parents=True, exist_ok=True)

N_BOOTSTRAP = 10000
SEED = 20261217

ZONES = ["Proximal", "Shaft", "Distal"]

CLASSES = [
    "No fracture",
    "Proximal",
    "Shaft",
    "Distal"
]

START = time.perf_counter()

print("=" * 75)
print("TEST212 - FUSION V2 VS FUSION V6 PAIRED ANALYSIS")
print("=" * 75)


def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def entry(path):
    path = Path(path).resolve()

    return {
        "path": str(path),
        "sha256": sha(path)
    }


def verify(item):
    path = Path(item["path"])

    assert path.is_file(), path
    assert sha(path) == item["sha256"], path

    return path


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def save_csv(frame, name):
    path = OUT / f"{name}.csv"

    temporary = path.with_suffix(".csv.tmp")

    frame.to_csv(
        temporary,
        index=False,
        encoding="utf-8-sig"
    )

    temporary.replace(path)

    return entry(path)


# ==================================================
# 1. Verify complete Fusion V6 freeze.
# ==================================================

lock_path = FINAL / "fusion_v6_FROZEN.json"
lock = read_json(lock_path)

assert lock["status"] == "FULL_FUSION_V6_FROZEN"


def verify_frozen():

    assert sha(lock_path) == (

        FINAL / "fusion_v6_FROZEN.sha256"

    ).read_text(
        encoding="utf-8-sig"
    ).split()[0]

    verify(lock["configuration"])
    verify(lock["source_code"])

    for component in lock["frozen_components"].values():

        for item in component.values():

            verify(item)

    for item in lock["algorithm_dependencies"].values():

        verify(item)

    for item in lock["model_artifacts"].values():

        verify(item)

    verify(lock["protected_test_registry"])


verify_frozen()

print("Full Fusion V6 FROZEN: PASS")


# ==================================================
# 2. Verify completed live TEST212 evaluation.
# ==================================================

report_path = LIVE / "fusion_v6_test212_live_report.json"

report = read_json(report_path)

assert report["status"] == (
    "TEST212_FULL_FUSION_V6_LIVE_EVALUATION_COMPLETE"
)

assert report["all_cases_evaluated_end_to_end"]

assert not report["previous_component_predictions_used"]
assert not report["parameter_optimization"]
assert not report["test_based_model_selection"]

for item in report["outputs"].values():

    verify(item)

v6 = pd.read_csv(

    verify(
        report["outputs"]["per_image_predictions"]
    ),

    keep_default_na=False
)

cache = pd.read_csv(

    verify(
        report["outputs"]["cache_registry"]
    ),

    keep_default_na=False
)

manifest = pd.read_csv(

    verify(report["evaluation_manifest"]),

    keep_default_na=False
)

assert len(v6) == 212
assert len(cache) == 212
assert len(manifest) == 212

assert v6.sha256.is_unique
assert cache.sha256.is_unique

assert v6.gt_fracture.sum() == 106

print("Fusion V6 live evaluation: PASS")


# ==================================================
# 3. Original Fusion V2 predictions.
# ==================================================

old_root = (

    RESULTS / "end_to_end_test212_v1"
    / "final_pipeline_fusion_v1_v2"
)

v2_path = old_root / "end_to_end_per_image.csv"

assert v2_path.is_file(), v2_path

v2 = pd.read_csv(
    v2_path,
    keep_default_na=False
)

required = {

    "sha256",
    "test_id",
    "gt_fracture",
    "gt_zone",
    "fracture_probability",
    "pred_fracture",
    "gt_final",
    "final_v2"
}

assert required.issubset(v2.columns)

assert len(v2) == 212
assert v2.sha256.is_unique

assert set(v2.sha256) == set(v6.sha256)

v2 = v2[list(required)].rename(columns={

    "test_id": "v2_test_id",

    "gt_fracture": "v2_gt_fracture",

    "gt_zone": "v2_gt_zone",

    "fracture_probability": "v2_probability",

    "pred_fracture": "v2_prediction",

    "gt_final": "v2_gt_final",

    "final_v2": "v2_final_class"
})


def binary(value):

    text = str(value).strip().lower()

    if text in {
        "1", "1.0", "true", "yes", "fracture"
    }:
        return 1

    if text in {
        "0", "0.0", "false", "no", "no fracture"
    }:
        return 0

    raise ValueError(f"Unknown binary value: {value!r}")


v2["v2_prediction"] = v2.v2_prediction.map(binary)

v2["v2_gt_fracture"] = v2.v2_gt_fracture.map(binary)

v2["v2_probability"] = pd.to_numeric(
    v2.v2_probability
)

paired = v6.merge(

    v2,

    on="sha256",

    how="inner",

    validate="one_to_one"
)

assert len(paired) == 212

assert paired.test_id.eq(paired.v2_test_id).all()

assert paired.gt_fracture.eq(
    paired.v2_gt_fracture
).all()

assert paired.gt_zone.eq(paired.v2_gt_zone).all()

assert paired.gt_zone.eq(paired.v2_gt_final).all()

assert paired.v2_probability.between(0,1).all()

paired["v2_binary_correct"] = (

    paired.v2_prediction.eq(paired.gt_fracture)
)

paired["v6_binary_correct"] = (

    paired.pred_fracture.eq(paired.gt_fracture)
)

paired["v2_final_correct"] = (

    paired.v2_final_class.eq(paired.gt_zone)
)

paired["v6_final_correct"] = (

    paired.pred_final_class.eq(paired.gt_zone)
)

assert paired.v6_binary_correct.sum() == 173

assert paired.v6_final_correct.sum() == 164

print("Fusion V2 / V6 identity and GT agreement: PASS")


# ==================================================
# 4. Identical classification metrics.
# ==================================================

def metrics(y, prediction, probability):

    y = np.asarray(y, dtype=int)

    prediction = np.asarray(
        prediction, dtype=int
    )

    probability = np.asarray(
        probability, dtype=float
    )

    tn,fp,fn,tp = confusion_matrix(

        y,prediction,

        labels=[0,1]

    ).ravel()

    both_classes = len(np.unique(y)) == 2

    if both_classes:

        precision_curve, recall_curve, _ = (
            precision_recall_curve(y, probability)
        )

        pr_trapezoid = auc(
            recall_curve, precision_curve
        )

        average_precision = average_precision_score(
            y, probability
        )

        roc = roc_auc_score(y, probability)

    else:

        pr_trapezoid = np.nan

        average_precision = np.nan

        roc = np.nan

    return {

        "images": len(y),

        "tp": int(tp),

        "tn": int(tn),

        "fp": int(fp),

        "fn": int(fn),

        "accuracy":

            accuracy_score(y,prediction),

        "sensitivity":

            tp/(tp+fn) if tp+fn else np.nan,

        "specificity":

            tn/(tn+fp) if tn+fp else np.nan,

        "precision":

            precision_score(
                y,prediction,zero_division=0
            ),

        "f1":

            f1_score(
                y,prediction,zero_division=0
            ),

        "macro_f1":

            f1_score(
                y,prediction,
                labels=[0,1],
                average="macro",
                zero_division=0
            ),

        "mcc":

            matthews_corrcoef(y,prediction)
            if both_classes else np.nan,

        "roc_auc": roc,

        "average_precision": average_precision,

        "pr_auc_trapezoid": pr_trapezoid,

        "brier_score":

            brier_score_loss(y,probability)
    }


SYSTEMS = {

    "Fusion_V2": (
        "v2_prediction",
        "v2_probability",
        "v2_final_class"
    ),

    "Fusion_V6": (
        "pred_fracture",
        "fracture_probability",
        "pred_final_class"
    )
}

system_records = []

for system, (prediction, probability, final) in SYSTEMS.items():

    result = metrics(

        paired.gt_fracture,

        paired[prediction],

        paired[probability]
    )

    positive = paired[paired.gt_fracture.eq(1)]

    detected_positive = positive[
        positive[prediction].eq(1)
    ]

    determined = detected_positive[
        detected_positive[final].isin(ZONES)
    ]

    result.update({

        "system": system,

        "four_class_accuracy":

            paired[final].eq(paired.gt_zone).mean(),

        "four_class_macro_f1":

            f1_score(

                paired.gt_zone,

                paired[final],

                labels=CLASSES,

                average="macro",

                zero_division=0
            ),

        "positive_zone_end_to_end_accuracy":

            positive[final].eq(
                positive.gt_zone
            ).mean(),

        "determined_positive_zones":

            len(determined),

        "zone_accuracy_when_determined":

            determined[final].eq(
                determined.gt_zone
            ).mean()

            if len(determined) else np.nan,

        "zone_coverage":

            len(determined)/len(positive)
    })

    system_records.append(result)

systems = pd.DataFrame(system_records)

outputs = {}

outputs["system_comparison"] = save_csv(

    systems,

    "fusion_v2_v6_identical_metrics"
)

print("\nFUSION V2 VS V6 - IDENTICAL METRICS")

print(
    systems.set_index("system").T.round(6)
    .to_string()
)


# ==================================================
# 5. Paired improvement and regression.
# ==================================================

def outcome(old_correct,new_correct):

    return np.select(

        [
            old_correct & new_correct,

            ~old_correct & new_correct,

            old_correct & ~new_correct
        ],

        [
            "BOTH_CORRECT",

            "V6_IMPROVED",

            "V6_REGRESSED"
        ],

        default="BOTH_WRONG"
    )


paired["binary_transition"] = outcome(

    paired.v2_binary_correct,

    paired.v6_binary_correct
)

paired["final_transition"] = outcome(

    paired.v2_final_correct,

    paired.v6_final_correct
)

transitions = []

populations = {

    "ALL": paired,

    "POSITIVE": paired[
        paired.gt_fracture.eq(1)
    ],

    "NEGATIVE": paired[
        paired.gt_fracture.eq(0)
    ]
}

for zone in ZONES:

    populations[zone] = paired[
        paired.gt_zone.eq(zone)
    ]

for source, frame in paired.groupby("source"):

    populations["SOURCE_" + source] = frame

for population, frame in populations.items():

    for task, column in [

        ("BINARY", "binary_transition"),

        ("FINAL_CLASS", "final_transition")
    ]:

        counts = frame[column].value_counts()

        record = {

            "population": population,

            "task": task,

            "images": len(frame)
        }

        for key in [

            "BOTH_CORRECT",

            "V6_IMPROVED",

            "V6_REGRESSED",

            "BOTH_WRONG"
        ]:

            record[key] = int(counts.get(key,0))

        assert sum(

            record[key]

            for key in [

                "BOTH_CORRECT",

                "V6_IMPROVED",

                "V6_REGRESSED",

                "BOTH_WRONG"
            ]

        ) == len(frame)

        transitions.append(record)

transitions = pd.DataFrame(transitions)

outputs["paired_transitions"] = save_csv(

    transitions,

    "paired_improvement_regression"
)

print("\nPAIRED BINARY AND FINAL-CLASS TRANSITIONS")

print(

    transitions[
        transitions.population.isin([
            "ALL","POSITIVE","NEGATIVE",
            "Proximal","Shaft","Distal"
        ])
    ].to_string(index=False)
)


# ==================================================
# 6. Load all eight individual Classifier MIX_B
# probabilities from original live JSON results.
# ==================================================

classifier_config_path = verify(

    lock["frozen_components"]["CLASSIFIER"]["configuration"]
)

classifier_config = read_json(
    classifier_config_path
)

method_config = classifier_config["methods"]["MIX_B"]

expected_models = method_config["models"]

assert len(expected_models) == 8

individual_records = []

extra_records = []

for row in cache.itertuples(index=False):

    path = Path(row.metadata_path)

    assert sha(path) == row.metadata_sha256

    assert sha(row.arrays_path) == row.arrays_sha256

    data = read_json(path)

    assert data["sha256"] == row.sha256

    prediction = data["prediction"]

    assert prediction["classifier_method"] == "MIX_B"

    probabilities = prediction[
        "individual_classifier_probabilities"
    ]

    assert isinstance(probabilities, dict)

    assert set(expected_models).issubset(
        probabilities
    ), list(probabilities)

    for model in expected_models:

        probability = float(probabilities[model])

        assert 0 <= probability <= 1

        individual_records.append({

            "sha256": row.sha256,

            "model_id": model,

            "probability": probability,

            "prediction_at_0_50":

                int(probability >= 0.50)
        })

    extra_records.append({

        "sha256": row.sha256,

        "detector_consensus_json":

            json.dumps(
                prediction["detector_consensus"],
                ensure_ascii=False
            ),

        "cam_detector_agreement_json":

            json.dumps(
                prediction["gradcam_detector_agreement"],
                ensure_ascii=False
            )
    })

individual = pd.DataFrame(individual_records)

assert len(individual) == 212*8

assert not individual.duplicated([

    "sha256","model_id"

]).any()

individual = individual.merge(

    paired[[

        "sha256",

        "test_id",

        "gt_fracture",

        "gt_zone",

        "source",

        "pred_fracture",

        "fracture_probability"
    ]],

    on="sha256",

    validate="many_to_one"
)

outputs["individual_classifier_predictions"] = save_csv(

    individual,

    "mix_b_eight_model_predictions"
)

print("\nIndividual MIX_B model predictions:",len(individual))


# ==================================================
# 7. Individual classifier comparison.
#
# Fixed 0.50 reference threshold.
# Not an alternative optimized system.
# ==================================================

individual_summary = []

individual_subgroups = []

for model, frame in individual.groupby("model_id"):

    result = metrics(

        frame.gt_fracture,

        frame.prediction_at_0_50,

        frame.probability
    )

    result.update({

        "model_id": model,

        "reference_threshold": 0.50
    })

    individual_summary.append(result)

    positives = frame[frame.gt_fracture.eq(1)]

    for field in ["gt_zone","source"]:

        for subgroup, group in positives.groupby(field):

            individual_subgroups.append({

                "model_id": model,

                "group_type": field,

                "group": subgroup,

                "images": len(group),

                "detected": int(
                    group.prediction_at_0_50.sum()
                ),

                "sensitivity":

                    group.prediction_at_0_50.mean(),

                "mean_probability":

                    group.probability.mean(),

                "median_probability":

                    group.probability.median()
            })

individual_summary = pd.DataFrame(
    individual_summary
)

individual_subgroups = pd.DataFrame(
    individual_subgroups
)

outputs["individual_classifier_summary"] = save_csv(

    individual_summary,

    "mix_b_individual_model_metrics"
)

outputs["individual_classifier_subgroups"] = save_csv(

    individual_subgroups,

    "mix_b_individual_source_zone_metrics"
)

print("\nMIX_B INDIVIDUAL CLASSIFIERS AT FIXED 0.50")

print(

    individual_summary[[

        "model_id",

        "accuracy",

        "sensitivity",

        "specificity",

        "f1",

        "roc_auc"
    ]].round(5).to_string(index=False)
)

print("\nINDIVIDUAL PROXIMAL SENSITIVITY")

print(

    individual_subgroups[

        individual_subgroups.group_type.eq("gt_zone")

        & individual_subgroups.group.eq("Proximal")

    ].round(5).to_string(index=False)
)


# ==================================================
# 8. Matched V4 versus V5 classifier comparison.
# ==================================================

pairs = []

for architecture in [

    "ConvNeXtTiny",

    "EfficientNetV2S",

    "ResNet50",

    "SwinTiny"
]:

    a = individual[
        individual.model_id.eq("V4_" + architecture)
    ]

    b = individual[
        individual.model_id.eq("V5_" + architecture)
    ]

    assert len(a) == 212
    assert len(b) == 212

    ab = a.merge(

        b,

        on="sha256",

        suffixes=("_V4","_V5"),

        validate="one_to_one"
    )

    for population, frame in {

        "ALL": ab,

        "POSITIVE": ab[
            ab.gt_fracture_V4.eq(1)
        ],

        "PROXIMAL": ab[
            ab.gt_zone_V4.eq("Proximal")
        ],

        "MURA_POSITIVE": ab[

            ab.source_V4.eq("MURA")

            & ab.gt_fracture_V4.eq(1)
        ]

    }.items():

        old_correct = frame.prediction_at_0_50_V4.eq(
            frame.gt_fracture_V4
        )

        new_correct = frame.prediction_at_0_50_V5.eq(
            frame.gt_fracture_V5
        )

        pairs.append({

            "architecture": architecture,

            "population": population,

            "images": len(frame),

            "V4_accuracy": old_correct.mean(),

            "V5_accuracy": new_correct.mean(),

            "V5_minus_V4":

                new_correct.mean()-old_correct.mean(),

            "V5_improved":

                int((~old_correct & new_correct).sum()),

            "V5_regressed":

                int((old_correct & ~new_correct).sum()),

            "V4_mean_probability":

                frame.probability_V4.mean(),

            "V5_mean_probability":

                frame.probability_V5.mean()
        })

v4_v5 = pd.DataFrame(pairs)

outputs["matched_v4_v5_comparison"] = save_csv(

    v4_v5,

    "matched_v4_v5_classifier_comparison"
)

print("\nV4 VS V5 - PROXIMAL FRACTURES")

print(

    v4_v5[
        v4_v5.population.eq("PROXIMAL")
    ].round(5).to_string(index=False)
)


# ==================================================
# 9. Individual probability and voting diagnostics.
# ==================================================

probability_matrix = individual.pivot(

    index="sha256",

    columns="model_id",

    values="probability"
)

assert probability_matrix.shape == (212,8)

wide = probability_matrix.add_prefix(
    "probability_"
).reset_index()

wide["raw_probability_mean"] = (
    probability_matrix.mean(axis=1).to_numpy()
)

wide["raw_probability_min"] = (
    probability_matrix.min(axis=1).to_numpy()
)

wide["raw_probability_max"] = (
    probability_matrix.max(axis=1).to_numpy()
)

wide["raw_probability_std"] = (
    probability_matrix.std(
        axis=1, ddof=0
    ).to_numpy()
)

wide["individual_positive_votes"] = (

    probability_matrix.ge(0.50)
    .sum(axis=1).to_numpy()
)

paired = paired.merge(

    wide,

    on="sha256",

    validate="one_to_one"
)

paired = paired.merge(

    pd.DataFrame(extra_records),

    on="sha256",

    validate="one_to_one"
)

assert len(paired) == 212

fn = paired[

    paired.gt_fracture.eq(1)

    & paired.pred_fracture.eq(0)
].copy()

fp = paired[

    paired.gt_fracture.eq(0)

    & paired.pred_fracture.eq(1)
].copy()

assert len(fn) == 33
assert len(fp) == 6

outputs["false_negative_diagnostics"] = save_csv(

    fn,

    "fusion_v6_false_negative_model_diagnostics"
)

outputs["false_positive_diagnostics"] = save_csv(

    fp,

    "fusion_v6_false_positive_model_diagnostics"
)

print("\n33 FALSE NEGATIVES - INDIVIDUAL MODEL VOTES")

print(

    fn[[

        "test_id",

        "source",

        "gt_zone",

        "v2_prediction",

        "v2_probability",

        "fracture_probability",

        "raw_probability_max",

        "individual_positive_votes",

        "zone_evidence"
    ]].sort_values(

        ["gt_zone","fracture_probability"]

    ).round(5).to_string(index=False)
)


# ==================================================
# 10. Fixed probability bands.
#
# Descriptive failure diagnosis.
# No threshold sweep or threshold selection.
# ==================================================

bins = [

    -0.000001,

    0.10,

    0.25,

    0.40,

    0.50,

    0.56,

    0.75,

    1.000001
]

band_names = [

    "[0.00,0.10)",

    "[0.10,0.25)",

    "[0.25,0.40)",

    "[0.40,0.50)",

    "[0.50,0.56)",

    "[0.56,0.75)",

    "[0.75,1.00]"
]

paired["probability_band"] = pd.cut(

    paired.fracture_probability,

    bins=bins,

    labels=band_names,

    right=False
)

bands = paired.groupby(

    ["probability_band","gt_zone"],

    observed=False

).size().reset_index(name="images")

outputs["probability_band_summary"] = save_csv(

    bands,

    "fixed_probability_band_summary"
)

fn = paired[

    paired.gt_fracture.eq(1)

    & paired.pred_fracture.eq(0)
]

fn_bands = pd.crosstab(

    fn.probability_band,

    fn.gt_zone

).reindex(

    index=band_names,

    columns=ZONES,

    fill_value=0
).reset_index()

outputs["false_negative_probability_bands"] = save_csv(

    fn_bands,

    "false_negative_probability_bands"
)

print("\nFALSE NEGATIVE PROBABILITY BANDS")

print(fn_bands.to_string(index=False))

print("\nFALSE NEGATIVE VOTING SUMMARY")

print(

    fn.individual_positive_votes.value_counts()
    .sort_index().to_string()
)

print(

    "At least one individual positive vote:",

    int(fn.individual_positive_votes.ge(1).sum())
)

print(

    "At least four individual positive votes:",

    int(fn.individual_positive_votes.ge(4).sum())
)


# ==================================================
# 11. Source and zone paired comparison.
# ==================================================

subgroup_records = []

for population, frame in populations.items():

    for system, (
        prediction, probability, final
    ) in SYSTEMS.items():

        result = metrics(

            frame.gt_fracture,

            frame[prediction],

            frame[probability]
        )

        subgroup_records.append({

            "population": population,

            "system": system,

            **result,

            "final_class_accuracy":

                frame[final].eq(frame.gt_zone).mean()
        })

subgroups = pd.DataFrame(subgroup_records)

outputs["source_zone_paired_metrics"] = save_csv(

    subgroups,

    "fusion_v2_v6_source_zone_metrics"
)

print("\nFUSION V2 VS V6 - ANATOMICAL ZONES")

print(

    subgroups[

        subgroups.population.isin(ZONES)

    ][[

        "population",

        "system",

        "images",

        "tp",

        "fn",

        "sensitivity",

        "final_class_accuracy"
    ]].round(5).to_string(index=False)
)


# ==================================================
# 12. Exact paired McNemar test.
#
# Exploratory image-level test.
# Does not account for patient clustering.
# ==================================================

mcnemar_records = []

for population, frame in populations.items():

    for task, old_column,new_column in [

        (
            "BINARY",
            "v2_binary_correct",
            "v6_binary_correct"
        ),

        (
            "FINAL_CLASS",
            "v2_final_correct",
            "v6_final_correct"
        )
    ]:

        a = frame[old_column].to_numpy(dtype=bool)

        b = frame[new_column].to_numpy(dtype=bool)

        improved = int((~a & b).sum())

        regressed = int((a & ~b).sum())

        discordant = improved + regressed

        p = (

            float(
                binomtest(
                    improved,
                    discordant,
                    p=0.5
                ).pvalue
            )

            if discordant else 1.0
        )

        mcnemar_records.append({

            "population": population,

            "task": task,

            "images": len(frame),

            "V6_improved": improved,

            "V6_regressed": regressed,

            "discordant_pairs": discordant,

            "exact_mcnemar_p": p,

            "patient_cluster_adjusted": False
        })

mcnemar = pd.DataFrame(mcnemar_records)

outputs["mcnemar_tests"] = save_csv(

    mcnemar,

    "paired_exact_mcnemar_tests"
)

print("\nEXACT MCNEMAR - PRIMARY COMPARISONS")

print(

    mcnemar[
        mcnemar.population.eq("ALL")
    ].round(6).to_string(index=False)
)


# ==================================================
# 13. Patient identity and grouping.
#
# Known MURA patients are grouped.
# Unknown identities are treated as image-level groups.
# ==================================================

paired = paired.sort_values(
    "sha256"
).reset_index(drop=True)

patient = paired.mura_patient_id.astype(str).str.strip()

unknown = patient.str.lower().isin([

    "", "nan", "none", "unknown", "n/a"
])

group_ids = np.where(

    unknown,

    "UNKNOWN_IMAGE:" + paired.sha256,

    "MURA:" + patient
)

paired["bootstrap_group"] = group_ids

paired["known_patient_identity"] = ~unknown

print("\nPATIENT GROUPING")

print("Images:",len(paired))

print("Known patient images:",int((~unknown).sum()))

print("Unknown patient images:",int(unknown.sum()))

print("Patient or image groups:",len(set(group_ids)))


# ==================================================
# 14. Paired patient-group bootstrap.
# ==================================================

y = paired.gt_fracture.to_numpy(dtype=int)

old = paired.v2_prediction.to_numpy(dtype=int)

new = paired.pred_fracture.to_numpy(dtype=int)

old_final = paired.v2_final_correct.to_numpy(dtype=int)

new_final = paired.v6_final_correct.to_numpy(dtype=int)

old_probability = paired.v2_probability.to_numpy(dtype=float)

new_probability = paired.fracture_probability.to_numpy(dtype=float)


def divide(a,b):

    return np.divide(

        a,b,

        out=np.full(np.shape(a),np.nan,dtype=float),

        where=b>0
    )


def weighted_metrics(counts,prediction,final_correct):

    tp = counts @ (
        (y==1)&(prediction==1)
    ).astype(float)

    tn = counts @ (
        (y==0)&(prediction==0)
    ).astype(float)

    fp = counts @ (
        (y==0)&(prediction==1)
    ).astype(float)

    fn = counts @ (
        (y==1)&(prediction==0)
    ).astype(float)

    total = tp+tn+fp+fn

    return {

        "accuracy":

            divide(tp+tn,total),

        "sensitivity":

            divide(tp,tp+fn),

        "specificity":

            divide(tn,tn+fp),

        "precision":

            divide(tp,tp+fp),

        "f1":

            divide(2*tp,2*tp+fp+fn),

        "four_class_accuracy":

            divide(
                counts @ final_correct.astype(float),
                total
            ),

        "positive_zone_end_to_end_accuracy":

            divide(

                counts @ (
                    final_correct*(y==1)
                ).astype(float),

                tp+fn
            )
    }


boot_populations = {

    "ALL_212":

        np.ones(len(paired),dtype=bool),

    "KNOWN_PATIENTS":

        ~unknown.to_numpy()
}

bootstrap_records = []

for pop_index,(population, mask) in enumerate(

    boot_populations.items()
):

    indices = np.flatnonzero(mask)

    groups = sorted(
        set(group_ids[indices])
    )

    group_index = {
        group:i
        for i,group in enumerate(groups)
    }

    positions = np.asarray([

        group_index[group_ids[i]]

        for i in indices

    ],dtype=np.int64)

    n_groups = len(groups)

    rng = np.random.default_rng(
        SEED+pop_index
    )

    samples = rng.integers(

        0,

        n_groups,

        size=(N_BOOTSTRAP,n_groups)
    )

    counts = np.zeros(

        (N_BOOTSTRAP,len(paired)),

        dtype=np.int16
    )

    for iteration in range(N_BOOTSTRAP):

        multiplicity = np.bincount(

            samples[iteration],

            minlength=n_groups
        )

        counts[iteration,indices] = (
            multiplicity[positions]
        )

    old_metrics = weighted_metrics(

        counts.astype(float),

        old,

        old_final
    )

    new_metrics = weighted_metrics(

        counts.astype(float),

        new,

        new_final
    )

    reference_counts = mask.astype(float).reshape(1,-1)

    old_reference = weighted_metrics(

        reference_counts,

        old,

        old_final
    )

    new_reference = weighted_metrics(

        reference_counts,

        new,

        new_final
    )

    # Probability-based measures.
    #
    # Identical patient draws are used for both systems.

    for name in [

        "roc_auc",

        "average_precision",

        "brier_score"
    ]:

        old_metrics[name] = np.full(
            N_BOOTSTRAP,np.nan
        )

        new_metrics[name] = np.full(
            N_BOOTSTRAP,np.nan
        )

    for iteration in range(N_BOOTSTRAP):

        weight = counts[iteration].astype(float)

        if (weight*y).sum() == 0:

            continue

        if (weight*(1-y)).sum() == 0:

            continue

        for probability, target in [

            (old_probability,old_metrics),

            (new_probability,new_metrics)
        ]:

            target["roc_auc"][iteration] = (

                roc_auc_score(

                    y,probability,

                    sample_weight=weight
                )
            )

            target["average_precision"][iteration] = (

                average_precision_score(

                    y,probability,

                    sample_weight=weight
                )
            )

            target["brier_score"][iteration] = (

                np.average(

                    (probability-y)**2,

                    weights=weight
                )
            )

    for probability,target in [

        (old_probability,old_reference),

        (new_probability,new_reference)
    ]:

        target["roc_auc"] = np.asarray([

            roc_auc_score(
                y[mask],probability[mask]
            )
        ])

        target["average_precision"] = np.asarray([

            average_precision_score(
                y[mask],probability[mask]
            )
        ])

        target["brier_score"] = np.asarray([

            np.mean(
                (probability[mask]-y[mask])**2
            )
        ])

    differences = {}

    for name in old_metrics:

        delta = new_metrics[name]-old_metrics[name]

        differences[name] = delta

        finite = delta[np.isfinite(delta)]

        if not len(finite):
            continue

        lower,upper = np.quantile(
            finite,[0.025,0.975]
        )

        observed = float(

            new_reference[name][0]

            - old_reference[name][0]
        )

        bootstrap_records.append({

            "population":population,

            "metric":name,

            "images":int(mask.sum()),

            "groups":n_groups,

            "V2":float(old_reference[name][0]),

            "V6":float(new_reference[name][0]),

            "difference_V6_minus_V2":observed,

            "ci95_lower":float(lower),

            "ci95_upper":float(upper),

            "iterations":len(finite),

            "ci_excludes_zero":

                bool(lower>0 or upper<0)
        })

    npz_path = OUT / f"bootstrap_{population}.npz"

    np.savez_compressed(

        npz_path,

        sha256=paired.sha256.to_numpy(dtype=str),

        group_ids=np.asarray(group_ids,dtype=str),

        sampling_counts=counts,

        **differences
    )

    outputs[f"bootstrap_{population}"] = entry(
        npz_path
    )

    print(

        "Bootstrap population completed:",

        population,

        "| iterations:",N_BOOTSTRAP,

        flush=True
    )

bootstrap = pd.DataFrame(bootstrap_records)

outputs["paired_patient_bootstrap"] = save_csv(

    bootstrap,

    "fusion_v2_v6_paired_patient_bootstrap"
)

print("\nPAIRED BOOTSTRAP - ALL 212")

print(

    bootstrap[

        bootstrap.population.eq("ALL_212")

    ][[

        "metric",

        "V2",

        "V6",

        "difference_V6_minus_V2",

        "ci95_lower",

        "ci95_upper",

        "ci_excludes_zero"
    ]].round(5).to_string(index=False)
)


# ==================================================
# 15. Final paired per-image dataset.
# ==================================================

outputs["all_paired_predictions"] = save_csv(

    paired,

    "fusion_v2_v6_all_paired_predictions"
)

for task,column in [

    ("binary","binary_transition"),

    ("final_class","final_transition")
]:

    for outcome_name in [

        "V6_IMPROVED",

        "V6_REGRESSED",

        "BOTH_WRONG"
    ]:

        subset = paired[
            paired[column].eq(outcome_name)
        ]

        key = task+"_"+outcome_name.lower()

        outputs[key] = save_csv(
            subset,key
        )


# ==================================================
# 16. Verify unchanged original artifacts.
# ==================================================

verify_frozen()

for item in report["outputs"].values():

    verify(item)

print("\nPOST-ANALYSIS FROZEN INTEGRITY: PASS")


# ==================================================
# 17. Final summary.
# ==================================================

final_report = {

    "status":

        "TEST212_FUSION_V2_V6_PAIRED_ANALYSIS_COMPLETE",

    "paired_images":212,

    "positive_images":106,

    "negative_images":106,

    "ground_truth_agreement":True,

    "individual_mix_b_models":8,

    "individual_model_predictions":len(individual),

    "V2_binary_correct":

        int(paired.v2_binary_correct.sum()),

    "V6_binary_correct":

        int(paired.v6_binary_correct.sum()),

    "V2_final_class_correct":

        int(paired.v2_final_correct.sum()),

    "V6_final_class_correct":

        int(paired.v6_final_correct.sum()),

    "V6_binary_improvements":

        int(paired.binary_transition.eq(
            "V6_IMPROVED"
        ).sum()),

    "V6_binary_regressions":

        int(paired.binary_transition.eq(
            "V6_REGRESSED"
        ).sum()),

    "V6_final_class_improvements":

        int(paired.final_transition.eq(
            "V6_IMPROVED"
        ).sum()),

    "V6_final_class_regressions":

        int(paired.final_transition.eq(
            "V6_REGRESSED"
        ).sum()),

    "V6_false_negatives":33,

    "V6_false_positives":6,

    "false_negatives_with_any_individual_positive_vote":

        int(fn.individual_positive_votes.ge(1).sum()),

    "false_negatives_with_four_or_more_positive_votes":

        int(fn.individual_positive_votes.ge(4).sum()),

    "known_patient_images":

        int((~unknown).sum()),

    "unknown_patient_images":

        int(unknown.sum()),

    "patient_or_image_groups":

        len(set(group_ids)),

    "bootstrap_iterations":N_BOOTSTRAP,

    "bootstrap_populations":len(boot_populations),

    "bootstrap_comparison_rows":len(bootstrap),

    "mcnemar_comparisons":len(mcnemar),

    "multiple_comparison_adjustment":False,

    "mcnemar_patient_cluster_adjusted":False,

    "individual_reference_threshold":0.50,

    "frozen_mix_b_threshold":0.56,

    "threshold_optimization":False,

    "new_gpu_inference":False,

    "model_training":False,

    "test_based_model_selection":False,

    "historical_exposure_audit_finalized":False,

    "bbox_annotation_provenance_finalized":False,

    "frozen_integrity_verified":True,

    "original_results_modified":False,

    "fusion_v2_predictions":entry(v2_path),

    "fusion_v6_live_report":entry(report_path),

    "fusion_frozen_lock":entry(lock_path),

    "outputs":outputs,

    "runtime_seconds":time.perf_counter()-START
}

(OUT / "paired_fusion_v2_v6_report.json").write_text(

    json.dumps(

        final_report,

        indent=2,

        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key:value

    for key,value in final_report.items()

    if not isinstance(value,dict)

},indent=2))

print("\nRESULTS:",OUT)

