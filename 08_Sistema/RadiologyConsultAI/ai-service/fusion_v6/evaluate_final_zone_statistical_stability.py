import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"

BASE = FUSION / "final_zone_evaluation"
OUT = FUSION / "final_zone_statistics"

OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261216
N_BOOTSTRAP = 10000

ZONES = ["Distal", "Proximal", "Shaft"]

MAIN_METHOD = "Z08_FULL_EQUAL"

COMPARATORS = [
    "Z07_OVERLAP_CAM_ENERGY",
    "Z02_OVERLAP",
    "Z01_CENTER"
]

METRICS = [
    "accuracy",
    "macro_recall",
    "macro_f1",
    "joint_hit50"
]

print("=" * 90)
print("FUSION V6 - ANATOMICAL ZONE STATISTICAL STABILITY")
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


# ==================================================
# Verify frozen components.
# ==================================================

prep = read_json(
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")


# ==================================================
# Verify evaluation artifacts.
# ==================================================

report_path = (
    BASE / "final_zone_evaluation_report.json"
)

report = read_json(report_path)

assert report["status"] == (
    "FINAL_ZONE_METHOD_COMPARISON_COMPLETE"
)

frame = pd.read_csv(
    verify(
        report["outputs"][
            "predicted_bbox_zone_predictions"
        ]
    ),
    keep_default_na=False
)

assert len(frame) == 348 * 8

assert not frame.duplicated(
    ["sha256", "method"]
).any()

assert frame.evaluation_group.ne("").all()

protected = pd.read_csv(
    verify(prep["protected_test_registry"]),
    dtype=str
)

assert not (
    set(frame.sha256) & set(protected.sha256)
)

print("Evaluation integrity: PASS")
print("Protected TEST separation: PASS")


# ==================================================
# Evaluation cohorts.
# ==================================================

balanced_mask = (
    frame.selected_balanced.astype(str)
    .str.lower().isin(["true", "1"])
)

cohorts = {

    "FULL348": frame,

    "BALANCED228":
        frame[balanced_mask],

    "NEW_UNUSED116":
        frame[frame.cohort.eq("NEW_UNUSED")],

    "NEW_UNUSED_PS115":

        frame[
            frame.cohort.eq("NEW_UNUSED")
            & frame.gt_zone.isin(
                ["Proximal", "Shaft"]
            )
        ],

    "PRIMARY46":
        frame[frame.cohort.eq("PRIMARY")],

    "EXTENDED186":
        frame[frame.cohort.eq("EXTENDED")]
}

METHODS = sorted(frame.method.unique())

assert MAIN_METHOD in METHODS

for method in COMPARATORS:
    assert method in METHODS


# ==================================================
# Group-level sufficient statistics.
#
# Unknown predictions are counted as errors.
# Resampling is paired across all methods.
# ==================================================

def prepare_group_statistics(subset):

    base = subset[
        subset.method.eq(METHODS[0])
    ].sort_values("sha256")

    groups = sorted(
        base.evaluation_group.unique()
    )

    group_index = {
        group: i
        for i, group in enumerate(groups)
    }

    supported = [
        zone for zone in ZONES
        if zone in set(base.gt_zone)
    ]

    index = {
        zone: i
        for i, zone in enumerate(ZONES)
    }

    k = len(ZONES)

    # Per group:
    # n, correct, joint hit,
    # true count by class,
    # predicted count by class,
    # true positives by class.

    arrays = {}

    for method in METHODS:

        data = subset[
            subset.method.eq(method)
        ].sort_values("sha256")

        assert data.sha256.tolist() == (
            base.sha256.tolist()
        )

        assert data.evaluation_group.tolist() == (
            base.evaluation_group.tolist()
        )

        assert data.gt_zone.tolist() == (
            base.gt_zone.tolist()
        )

        a = np.zeros(
            (len(groups), 3 + 3*k),
            dtype=np.float64
        )

        for row in data.itertuples(index=False):

            gi = group_index[
                row.evaluation_group
            ]

            yi = index[row.gt_zone]

            a[gi, 0] += 1

            a[gi, 1] += int(
                row.gt_zone == row.predicted_zone
            )

            a[gi, 2] += row.joint_hit50

            a[gi, 3 + yi] += 1

            if row.predicted_zone in index:

                pi = index[row.predicted_zone]

                a[gi, 3+k+pi] += 1

                if yi == pi:
                    a[gi, 3+2*k+yi] += 1

        arrays[method] = a

    return (
        base,
        groups,
        supported,
        arrays
    )


def metric_arrays(totals, supported):

    totals = np.atleast_2d(totals)

    n = totals[:, 0]

    true = totals[:, 3:6]
    pred = totals[:, 6:9]
    tp = totals[:, 9:12]

    indices = [
        ZONES.index(zone)
        for zone in supported
    ]

    valid = (
        true[:, indices] > 0
    ).all(axis=1)

    recall = np.divide(
        tp,
        true,
        out=np.zeros_like(tp),
        where=true > 0
    )

    f1 = np.divide(
        2*tp,
        true+pred,
        out=np.zeros_like(tp),
        where=(true+pred) > 0
    )

    macro_recall = recall[:, indices].mean(axis=1)
    macro_f1 = f1[:, indices].mean(axis=1)

    macro_recall[~valid] = np.nan
    macro_f1[~valid] = np.nan

    return {

        "accuracy":
            totals[:, 1] / n,

        "macro_recall":
            macro_recall,

        "macro_f1":
            macro_f1,

        "joint_hit50":
            totals[:, 2] / n
    }


def confidence_interval(values):

    values = np.asarray(values)

    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan, np.nan, 0

    low, high = np.percentile(
        values,
        [2.5, 97.5]
    )

    return (
        float(low),
        float(high),
        len(values)
    )


# ==================================================
# Grouped bootstrap.
# ==================================================

ci_records = []
paired_records = []
transition_records = []

for cohort_number, (
    cohort_name, subset
) in enumerate(cohorts.items()):

    (
        base,
        groups,
        supported,
        arrays
    ) = prepare_group_statistics(subset)

    rng = np.random.default_rng(
        SEED + cohort_number
    )

    ng = len(groups)

    # Sample whole patient groups with replacement.

    weights = rng.multinomial(

        ng,

        np.full(ng, 1/ng),

        size=N_BOOTSTRAP

    )

    distributions = {}
    point_estimates = {}

    for method in METHODS:

        a = arrays[method]

        distributions[method] = metric_arrays(

            weights @ a,

            supported
        )

        point_estimates[method] = metric_arrays(

            a.sum(axis=0),

            supported
        )

        for metric in METRICS:

            low, high, valid = confidence_interval(

                distributions[method][metric]
            )

            ci_records.append({

                "cohort": cohort_name,

                "method": method,

                "metric": metric,

                "images": len(base),

                "groups": ng,

                "estimate": float(
                    point_estimates[method][metric][0]
                ),

                "ci95_low": low,

                "ci95_high": high,

                "valid_bootstrap_iterations": valid,

                "supported_zones":
                    ";".join(supported)
            })

    for comparator in COMPARATORS:

        for metric in METRICS:

            differences = (

                distributions[MAIN_METHOD][metric]

                - distributions[comparator][metric]
            )

            low, high, valid = confidence_interval(
                differences
            )

            point_difference = float(

                point_estimates[MAIN_METHOD][metric][0]

                - point_estimates[comparator][metric][0]
            )

            paired_records.append({

                "cohort": cohort_name,

                "candidate": MAIN_METHOD,

                "comparator": comparator,

                "metric": metric,

                "difference": point_difference,

                "ci95_low": low,

                "ci95_high": high,

                "valid_bootstrap_iterations": valid,

                "ci_excludes_zero":

                    bool(
                        low > 0 or high < 0
                    )
                    if valid else False
            })

        candidate = subset[
            subset.method.eq(MAIN_METHOD)
        ].set_index("sha256")

        baseline = subset[
            subset.method.eq(comparator)
        ].set_index("sha256")

        baseline = baseline.loc[candidate.index]

        old = baseline.correct.astype(bool)
        new = candidate.correct.astype(bool)

        rescued = int((~old & new).sum())
        regressed = int((old & ~new).sum())

        discordant = rescued + regressed

        # Descriptive image-level McNemar.
        # This does not account for patient clustering.

        p_value = (

            float(
                binomtest(
                    rescued,
                    discordant,
                    p=0.5
                ).pvalue
            )

            if discordant else 1.0
        )

        transition_records.append({

            "cohort": cohort_name,

            "candidate": MAIN_METHOD,

            "comparator": comparator,

            "both_correct":
                int((old & new).sum()),

            "both_wrong":
                int((~old & ~new).sum()),

            "rescued": rescued,

            "regressed": regressed,

            "net_gain": rescued-regressed,

            "image_level_mcnemar_p_descriptive":
                p_value
        })

    print(

        cohort_name,

        "| images:", len(base),

        "| groups:", ng,

        "| bootstrap:", N_BOOTSTRAP,

        flush=True
    )


ci = pd.DataFrame(ci_records)

paired = pd.DataFrame(paired_records)

transitions = pd.DataFrame(
    transition_records
)


# ==================================================
# Source-specific and class-specific evaluation.
# ==================================================

source_records = []

for (
    cohort, source, method, zone
), group in frame.groupby([

    "cohort",
    "source",
    "method",
    "gt_zone"
]):

    source_records.append({

        "cohort": cohort,

        "source": source,

        "method": method,

        "zone": zone,

        "images": len(group),

        "groups":
            group.evaluation_group.nunique(),

        "correct":
            int(group.correct.sum()),

        "recall":
            float(group.correct.mean()),

        "joint_hit50":
            float(group.joint_hit50.mean())
    })

source_summary = pd.DataFrame(
    source_records
)


# ==================================================
# Print results.
# ==================================================

for name in [

    "FULL348",
    "BALANCED228",
    "NEW_UNUSED_PS115"

]:

    print("\nCONFIDENCE INTERVALS -", name)

    subset = ci[

        ci.cohort.eq(name)

        & ci.metric.isin([
            "accuracy",
            "macro_recall",
            "macro_f1",
            "joint_hit50"
        ])

        & ci.method.isin(
            [MAIN_METHOD] + COMPARATORS
        )
    ]

    print(

        subset[[

            "method",
            "metric",
            "estimate",
            "ci95_low",
            "ci95_high",
            "valid_bootstrap_iterations"

        ]].round(5).to_string(index=False)
    )


print("\nPAIRED DIFFERENCES - BALANCED228")

print(

    paired[
        paired.cohort.eq("BALANCED228")
    ][[

        "comparator",
        "metric",
        "difference",
        "ci95_low",
        "ci95_high",
        "ci_excludes_zero"

    ]].round(5).to_string(index=False)
)


print("\nPAIRED DIFFERENCES - NEW_UNUSED_PS115")

print(

    paired[
        paired.cohort.eq("NEW_UNUSED_PS115")
    ][[

        "comparator",
        "metric",
        "difference",
        "ci95_low",
        "ci95_high",
        "ci_excludes_zero"

    ]].round(5).to_string(index=False)
)


print("\nRESCUE / REGRESSION")

print(

    transitions[

        transitions.cohort.isin([

            "FULL348",
            "BALANCED228",
            "NEW_UNUSED_PS115"

        ])

    ][[

        "cohort",
        "comparator",
        "rescued",
        "regressed",
        "net_gain"

    ]].to_string(index=False)
)


print("\nNEW_UNUSED ZONE-SPECIFIC RESULTS")

print(

    source_summary[

        source_summary.cohort.eq("NEW_UNUSED")

        & source_summary.method.isin(
            [MAIN_METHOD] + COMPARATORS
        )

    ][[

        "method",
        "zone",
        "images",
        "groups",
        "recall",
        "joint_hit50"

    ]].round(5).to_string(index=False)
)


# ==================================================
# Save artifacts.
# ==================================================

tables = {

    "grouped_bootstrap_confidence_intervals": ci,

    "paired_grouped_bootstrap_differences": paired,

    "rescue_regression_analysis": transitions,

    "source_class_specific_results":
        source_summary
}

outputs = {}

for name, table in tables.items():

    path = OUT / f"{name}.csv"

    table.to_csv(

        path,
        index=False,
        encoding="utf-8-sig"
    )

    outputs[name] = entry(path)


final_report = {

    "status":
        "FINAL_ZONE_STATISTICAL_STABILITY_COMPLETE",

    "methods": len(METHODS),

    "cohorts": len(cohorts),

    "bootstrap_iterations": N_BOOTSTRAP,

    "bootstrap_unit": "EVALUATION_GROUP",

    "paired_bootstrap": True,

    "random_seed": SEED,

    "main_candidate": MAIN_METHOD,

    "comparators": COMPARATORS,

    "confidence_interval_rows": len(ci),

    "paired_difference_rows": len(paired),

    "rescue_regression_rows": len(transitions),

    "new_unused_ps_images": 115,

    "confidence_intervals_multiple_comparison_adjusted":
        False,

    "image_level_mcnemar_is_descriptive":
        True,

    "zone_algorithm_optimized": False,

    "final_algorithm_selected": False,

    "model_weights_modified": False,

    "protected_test_images_used": False,

    "evaluation_report": entry(report_path),

    "outputs": outputs
}

(OUT / "zone_statistical_stability_report.json").write_text(

    json.dumps(
        final_report,
        indent=2,
        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in final_report.items()

    if not isinstance(value, dict)

}, indent=2))

print("\nRESULTS:", OUT)

