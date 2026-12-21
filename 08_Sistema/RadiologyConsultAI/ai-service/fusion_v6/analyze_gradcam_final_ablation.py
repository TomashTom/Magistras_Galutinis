import json
import hashlib
import time

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from scipy.stats import binomtest

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

EXP = Path(__file__).resolve().parent

GRAD = EXP / "results/gradcam_mix_v1"
VAL = GRAD / "validation_final"
INF = GRAD / "inference"
HET = GRAD / "heterogeneous_analysis"
ANA = GRAD / "anatomy_integration"

WEIGHTED = HET / "weighted_consensus"
BCAM = HET / "classifier_b_candidate_pool"
MIX = ANA / "cam_distance_mix"
POOL = ANA / "candidate_pool_anatomy"

OUT = GRAD / "final_ablation"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

SEED = 20261216
BOOTSTRAP_ITERATIONS = 10000

print("=" * 90)
print("GRAD-CAM MIX - FINAL ABLATION AND STATISTICAL ANALYSIS")
print("=" * 90)


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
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
# Frozen dependencies.
# ==================================================

lock_path = VAL / "_FROZEN.json"
lock = read_json(lock_path)
lock_hash = sha256_file(lock_path)

assert lock["status"] == "FROZEN"

for name, dependency in lock["dependencies"].items():

    assert sha256_file(
        Path(dependency["path"])
    ) == dependency["sha256"]

anatomy_report = read_json(
    ANA / "anatomy_preparation_report.json"
)

mix_report = read_json(
    MIX / "cam_anatomy_mix_report.json"
)

pool_report = read_json(
    POOL / "pool_anatomy_report.json"
)

heterogeneous_report = read_json(
    WEIGHTED / "heterogeneous_mix_analysis_report.json"
)

b_report = read_json(
    BCAM / "classifier_b_candidate_pool_report.json"
)

for report in [

    anatomy_report,
    mix_report,
    pool_report,
    heterogeneous_report,
    b_report
]:

    assert report["validation_lock_sha256"] == lock_hash
    assert report["test_images_used"] is False

print("Frozen dependencies: PASS")


# ==================================================
# Common validation cohort.
# ==================================================

entry = lock["cohorts"]["MODERN_COMMON"]

manifest = Path(entry["path"])

assert sha256_file(manifest) == entry["sha256"]

valid = pd.read_csv(
    manifest,
    dtype={"sha256": str}
)

valid = valid[
    valid.label.eq(1)
].copy()

assert len(valid) == 46
assert valid.sha256.is_unique

valid = valid.sort_values(
    "sha256"
).reset_index(drop=True)

DIGESTS = valid.sha256.tolist()

assert valid.global_patient_group.notna().all()

groups = valid.global_patient_group.astype(str)

print("Positive images:", len(valid))
print("Patient/identity groups:", groups.nunique())


# ==================================================
# Load verified results.
# ==================================================

def verified_csv(path, expected_hash):

    assert sha256_file(path) == expected_hash

    return pd.read_csv(
        path,
        dtype={"sha256": str}
    )


anatomy = verified_csv(

    ANA / "anatomy_only_case_metrics.csv",

    anatomy_report["baseline_case_metrics_sha256"]
)

cam_mix = verified_csv(

    MIX / "cam_anatomy_case_metrics.csv",

    mix_report["case_metrics_sha256"]
)

pool_mix = verified_csv(

    POOL / "pool_anatomy_case_metrics.csv",

    pool_report["case_metrics_sha256"]
)

raw_pool = verified_csv(

    BCAM / "candidate_pool_case_metrics.csv",

    b_report["candidate_pool_case_metrics_sha256"]
)

oof = pd.read_csv(

    MIX / "fixed_cam_restricted_oof_cases.csv",

    dtype={"sha256": str}
)

assert len(oof) == 368

assert not oof.duplicated([
    "base_cam", "sha256"
]).any()


# ==================================================
# Fixed analysis shortlist.
# ==================================================

METHODS = {}


def register(
    name,
    frame,
    family,
    selection_scope
):

    frame = frame.copy()

    assert len(frame) == 46, name

    assert frame.sha256.is_unique, name

    assert set(frame.sha256) == set(DIGESTS)

    frame = frame.set_index("sha256").loc[
        DIGESTS
    ].reset_index()

    for column in [

        "top1_hit",
        "top3_hit",
        "top5_hit"
    ]:

        assert frame[column].isin([0, 1]).all()

    assert frame.top1_hit.le(frame.top3_hit).all()

    assert frame.top3_hit.le(frame.top5_hit).all()

    frame["method"] = name
    frame["method_family"] = family
    frame["selection_scope"] = selection_scope

    METHODS[name] = frame


def select_map(name, base, operation, scope):

    config = base + "|||" + operation

    register(

        name,

        cam_mix[
            cam_mix.configuration.eq(config)
        ],

        "CAM_MAP",

        scope
    )


register(

    "UNIFORM",

    anatomy[
        anatomy.method.eq("UNIFORM_BASELINE")
    ],

    "ANATOMY_CONTROL",

    "CONTROL"
)

register(

    "ANATOMY_DISTANCE",

    anatomy[
        anatomy.method.eq(
            "ANATOMY_DISTANCE_INSIDE"
        )
    ],

    "ANATOMY_CONTROL",

    "FIXED_CONTROL"
)

register(

    "ANATOMY_SOFT",

    anatomy[
        anatomy.method.eq("ANATOMY_SOFT")
    ],

    "ANATOMY_CONTROL",

    "FIXED_CONTROL"
)

select_map(

    "RAW_CONVNEXT",

    "IND_CONVNEXT_V4",

    "RAW_CAM",

    "PRIOR_VALID_SELECTED"
)

select_map(

    "RAW_DENSENET_D",

    "MULTI_DENSENET_V5_D",

    "RAW_CAM",

    "PRIOR_VALID_SELECTED"
)

select_map(

    "RAW_DENSENET_B",

    "IND_DENSENET_V5_B",

    "RAW_CAM",

    "PRIOR_VALID_SELECTED"
)

select_map(

    "RAW_HET_CONSENSUS",

    "HET_CONSENSUS_STRONG",

    "RAW_CAM",

    "FOLD_SELECTED_EXPLORATORY"
)

select_map(

    "RAW_HET_THREE_EQUAL",

    "HET_THREE_EQUAL",

    "RAW_CAM",

    "FOLD_SELECTED_EXPLORATORY"
)

select_map(

    "RAW_CLASSIFIER_B",

    "CLASSIFIER_B_ANCHOR",

    "RAW_CAM",

    "FOLD_SELECTED_EXPLORATORY"
)

select_map(

    "CAM_A",

    "MULTI_DENSENET_V5_D",

    "ADD_INSIDE_W0.50",

    "FULL_VALID_SELECTED"
)

select_map(

    "CAM_B",

    "IND_DENSENET_V5_B",

    "SOFT_GAUSSIAN_A0.10",

    "FULL_VALID_SELECTED"
)

select_map(

    "CAM_C",

    "HET_THREE_EQUAL",

    "OUTSIDE_DECAY_S0.050",

    "FULL_VALID_SELECTED"
)

select_map(

    "CAM_E",

    "CLASSIFIER_B_ANCHOR",

    "MULT_INSIDE_W0.90",

    "FULL_VALID_SELECTED"
)

best_pool_config = pool_report[
    "best_configuration"
]

original_pool_config = best_pool_config.rsplit(
    "|||", 1
)[0]

register(

    "RAW_POOL",

    raw_pool[
        raw_pool.configuration.eq(
            original_pool_config
        )
    ],

    "CANDIDATE_POOL",

    "PRIOR_VALID_SELECTED"
)

register(

    "CAM_D",

    pool_mix[
        pool_mix.configuration.eq(
            best_pool_config
        )
    ],

    "CANDIDATE_POOL",

    "FULL_VALID_SELECTED"
)

register(

    "CAM_A_RESTRICTED_OOF",

    oof[
        oof.base_cam.eq(
            "MULTI_DENSENET_V5_D"
        )
    ],

    "CAM_MAP",

    "RESTRICTED_OOF_PRIOR_SHORTLIST"
)

register(

    "CAM_B_RESTRICTED_OOF",

    oof[
        oof.base_cam.eq(
            "IND_DENSENET_V5_B"
        )
    ],

    "CAM_MAP",

    "RESTRICTED_OOF_PRIOR_SHORTLIST"
)

print("Analysis methods:", len(METHODS))


# ==================================================
# Grouped bootstrap.
#
# Patient/identity groups sampled with replacement.
# Unknown patient identities remain grouped according
# to the frozen manifest.
# ==================================================

rng = np.random.default_rng(SEED)

unique_groups = groups.unique()

group_indices = [

    np.flatnonzero(
        groups.to_numpy() == group
    )

    for group in unique_groups
]

group_count = len(group_indices)

weights = rng.multinomial(

    group_count,

    np.full(
        group_count,
        1 / group_count
    ),

    size=BOOTSTRAP_ITERATIONS
)

group_sizes = np.asarray([

    len(indices)

    for indices in group_indices

], dtype=np.float64)

denominators = weights @ group_sizes


def bootstrap(values):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    assert values.shape == (46,)

    assert np.isfinite(values).all()

    group_sums = np.asarray([

        values[indices].sum()

        for indices in group_indices
    ])

    replicates = (

        weights @ group_sums

    ) / denominators

    return (

        float(values.mean()),

        float(np.quantile(replicates, 0.025)),

        float(np.quantile(replicates, 0.975))
    )


# ==================================================
# Method-level metrics and confidence intervals.
# ==================================================

summary_records = []

for name, frame in METHODS.items():

    record = {

        "method": name,

        "family": frame.method_family.iloc[0],

        "selection_scope":
            frame.selection_scope.iloc[0],

        "images": len(frame)
    }

    for metric in [

        "top1_hit",

        "top3_hit",

        "top5_hit",

        "top10_hit",

        "pixel_ap",

        "energy_inside_gt"
    ]:

        if metric not in frame.columns:
            continue

        values = pd.to_numeric(

            frame[metric],

            errors="coerce"
        )

        if not values.notna().all():
            continue

        mean, low, high = bootstrap(values)

        key = metric.removesuffix("_hit")

        record[key] = mean
        record[key+"_ci_low"] = low
        record[key+"_ci_high"] = high

    summary_records.append(record)

summary = pd.DataFrame(
    summary_records
)

summary.to_csv(

    OUT / "final_cam_method_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nFINAL METHOD COMPARISON")

print(

    summary[[

        "method",

        "top1",

        "top1_ci_low",

        "top1_ci_high",

        "top3",

        "top5",

        "pixel_ap"

    ]].round(6).to_string(index=False)
)


# ==================================================
# Paired comparisons.
#
# Bootstrap preserves paired observations.
# McNemar is supplementary image-level evidence.
# ==================================================

COMPARISONS = [

    ("CAM_A", "ANATOMY_DISTANCE"),

    ("CAM_A", "RAW_DENSENET_D"),

    ("CAM_B", "ANATOMY_DISTANCE"),

    ("CAM_B", "RAW_DENSENET_B"),

    ("CAM_C", "ANATOMY_DISTANCE"),

    ("CAM_C", "RAW_HET_THREE_EQUAL"),

    ("CAM_D", "RAW_POOL"),

    ("CAM_D", "ANATOMY_DISTANCE"),

    ("CAM_E", "RAW_CLASSIFIER_B"),

    ("CAM_E", "ANATOMY_DISTANCE"),

    (
        "CAM_A_RESTRICTED_OOF",
        "ANATOMY_DISTANCE"
    ),

    (
        "CAM_B_RESTRICTED_OOF",
        "ANATOMY_DISTANCE"
    ),

    ("CAM_D", "CAM_A")
]

paired_records = []

for method, baseline in COMPARISONS:

    a = METHODS[method]
    b = METHODS[baseline]

    x = a.top1_hit.to_numpy(dtype=int)
    y = b.top1_hit.to_numpy(dtype=int)

    rescued = int(
        ((x == 1) & (y == 0)).sum()
    )

    regressions = int(
        ((x == 0) & (y == 1)).sum()
    )

    difference = x - y

    mean, low, high = bootstrap(
        difference
    )

    discordant = rescued + regressions

    if discordant:

        p = binomtest(

            rescued,

            discordant,

            0.5,

            alternative="two-sided"

        ).pvalue

    else:

        p = 1.0

    record = {

        "method": method,

        "baseline": baseline,

        "top1_gain_pp": 100 * mean,

        "top1_ci_low_pp": 100 * low,

        "top1_ci_high_pp": 100 * high,

        "rescued": rescued,

        "regressions": regressions,

        "mcnemar_exact_p": float(p)
    }

    for metric in [

        "top3_hit",

        "top5_hit",

        "pixel_ap",

        "energy_inside_gt"
    ]:

        if (

            metric not in a.columns

            or metric not in b.columns
        ):

            continue

        delta = (

            pd.to_numeric(
                a[metric],
                errors="coerce"
            )

            - pd.to_numeric(
                b[metric],
                errors="coerce"
            )
        )

        if not delta.notna().all():
            continue

        mean, low, high = bootstrap(delta)

        key = metric.removesuffix("_hit")

        record[key+"_gain_pp"] = 100 * mean

        record[key+"_ci_low_pp"] = 100 * low

        record[key+"_ci_high_pp"] = 100 * high

    paired_records.append(record)


# ==================================================
# Holm adjustment across specified comparisons.
# ==================================================

paired = pd.DataFrame(paired_records)

p_values = paired.mcnemar_exact_p.to_numpy()

order = np.argsort(p_values)

adjusted = np.empty_like(p_values)

running_maximum = 0.0

for rank, index in enumerate(order):

    value = min(

        1.0,

        (len(p_values)-rank) * p_values[index]
    )

    running_maximum = max(
        running_maximum,
        value
    )

    adjusted[index] = running_maximum

paired["mcnemar_holm_p"] = adjusted

paired.to_csv(

    OUT / "paired_cam_statistical_comparisons.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nPAIRED TOP1 COMPARISONS")

print(

    paired[[

        "method",

        "baseline",

        "top1_gain_pp",

        "top1_ci_low_pp",

        "top1_ci_high_pp",

        "rescued",

        "regressions",

        "mcnemar_exact_p",

        "mcnemar_holm_p"

    ]].round(6).to_string(index=False)
)


# ==================================================
# Source-specific evaluation.
# ==================================================

source_records = []

for name, frame in METHODS.items():

    merged = frame.merge(

        valid[["sha256", "source"]],

        on="sha256",

        suffixes=("", "_manifest"),

        validate="one_to_one"
    )

    for source, subset in merged.groupby(
        "source_manifest"
        if "source_manifest" in merged.columns
        else "source"
    ):

        source_records.append({

            "method": name,

            "source": source,

            "images": len(subset),

            "top1": subset.top1_hit.mean(),

            "top3": subset.top3_hit.mean(),

            "top5": subset.top5_hit.mean()
        })

source_summary = pd.DataFrame(
    source_records
)

source_summary.to_csv(

    OUT / "source_specific_cam_results.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nSOURCE-SPECIFIC TOP1")

print(

    source_summary[

        source_summary.method.isin([

            "ANATOMY_DISTANCE",

            "CAM_A",

            "CAM_B",

            "CAM_C",

            "CAM_D",

            "CAM_E"
        ])

    ].pivot(

        index="method",

        columns="source",

        values="top1"

    ).round(6).to_string()
)


# ==================================================
# Error overlap and complementarity.
# ==================================================

FINALISTS = [

    "CAM_A",

    "CAM_B",

    "CAM_C",

    "CAM_D",

    "CAM_E"
]

errors = valid[[

    "sha256",

    "source",

    "global_patient_group",

    "cam_fold",

    "image_path"

]].copy()

for name in FINALISTS:

    errors[name+"_top1"] = (
        METHODS[name].top1_hit.to_numpy()
    )

    errors[name+"_top5"] = (
        METHODS[name].top5_hit.to_numpy()
    )

top1_columns = [
    name+"_top1"
    for name in FINALISTS
]

top5_columns = [
    name+"_top5"
    for name in FINALISTS
]

errors["top1_successful_methods"] = (
    errors[top1_columns].sum(axis=1)
)

errors["top5_successful_methods"] = (
    errors[top5_columns].sum(axis=1)
)

errors["all_methods_miss_top1"] = (
    errors.top1_successful_methods.eq(0)
)

errors["all_methods_miss_top5"] = (
    errors.top5_successful_methods.eq(0)
)

errors.to_csv(

    OUT / "finalist_case_error_matrix.csv",

    index=False,

    encoding="utf-8-sig"
)

errors[
    errors.all_methods_miss_top1
].to_csv(

    OUT / "shared_top1_failure_cases.csv",

    index=False,

    encoding="utf-8-sig"
)

complementarity = []

for first, second in combinations(
    FINALISTS, 2
):

    a = METHODS[first]
    b = METHODS[second]

    complementarity.append({

        "first": first,

        "second": second,

        "oracle_top1": float(

            np.maximum(

                a.top1_hit,

                b.top1_hit

            ).mean()
        ),

        "oracle_top5": float(

            np.maximum(

                a.top5_hit,

                b.top5_hit

            ).mean()
        ),

        "both_miss_top1": int((

            a.top1_hit.eq(0)

            & b.top1_hit.eq(0)

        ).sum())
    })

complementarity = pd.DataFrame(
    complementarity
).sort_values(

    ["oracle_top1", "oracle_top5"],

    ascending=False
)

complementarity.to_csv(

    OUT / "finalist_pair_complementarity.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nFINALIST COMPLEMENTARITY - ORACLE")

print(

    complementarity.round(6)
    .to_string(index=False)
)

print(

    "All finalists miss Top1:",

    int(errors.all_methods_miss_top1.sum())
)

print(

    "All finalists miss Top5:",

    int(errors.all_methods_miss_top5.sum())
)


# ==================================================
# Publication figures.
# ==================================================

plot_methods = [

    "ANATOMY_DISTANCE",

    "RAW_DENSENET_D",

    "RAW_DENSENET_B",

    "RAW_HET_CONSENSUS",

    "RAW_POOL",

    "CAM_A",

    "CAM_B",

    "CAM_C",

    "CAM_D",

    "CAM_E",

    "CAM_A_RESTRICTED_OOF"
]

plot = summary.set_index(
    "method"
).loc[plot_methods].reset_index()

fig, ax = plt.subplots(
    figsize=(10, 7)
)

y = np.arange(len(plot))

mean = plot.top1.to_numpy() * 100

lower = (

    plot.top1 - plot.top1_ci_low

).to_numpy() * 100

upper = (

    plot.top1_ci_high - plot.top1

).to_numpy() * 100

ax.errorbar(

    mean,

    y,

    xerr=np.maximum(
        np.stack([lower, upper]), 0
    ),

    fmt="o",

    capsize=4
)

ax.set_yticks(y)

ax.set_yticklabels(
    plot.method
)

ax.invert_yaxis()

ax.set_xlim(0, 102)

ax.set_xlabel(
    "Top-1 pointing accuracy (%)"
)

ax.set_title(
    "Localization performance with grouped bootstrap intervals"
)

ax.grid(axis="x", alpha=0.25)

fig.tight_layout()

for extension in ["png", "svg"]:

    fig.savefig(

        OUT / f"cam_top1_confidence_intervals.{extension}",

        dpi=600,

        bbox_inches="tight"
    )

plt.close(fig)


fig, ax = plt.subplots(
    figsize=(10, 8)
)

p = paired.iloc[::-1].reset_index(
    drop=True
)

y = np.arange(len(p))

mean = p.top1_gain_pp.to_numpy()

lower = (
    p.top1_gain_pp - p.top1_ci_low_pp
).to_numpy()

upper = (
    p.top1_ci_high_pp - p.top1_gain_pp
).to_numpy()

ax.errorbar(

    mean,

    y,

    xerr=np.maximum(
        np.stack([lower, upper]), 0
    ),

    fmt="o",

    capsize=4
)

ax.axvline(
    0,
    linestyle="--"
)

ax.set_yticks(y)

ax.set_yticklabels([

    f"{r.method} vs {r.baseline}"

    for r in p.itertuples()
])

ax.set_xlabel(
    "Paired Top-1 improvement (percentage points)"
)

ax.set_title(
    "Ablation analysis with grouped bootstrap intervals"
)

ax.grid(axis="x", alpha=0.25)

fig.tight_layout()

for extension in ["png", "svg"]:

    fig.savefig(

        OUT / f"cam_paired_ablation_forest.{extension}",

        dpi=600,

        bbox_inches="tight"
    )

plt.close(fig)


# ==================================================
# Final summary.
# ==================================================

oracle_top1 = float(

    errors.top1_successful_methods.gt(0).mean()
)

oracle_top5 = float(

    errors.top5_successful_methods.gt(0).mean()
)

report = {

    "status":

        "GRADCAM_FINAL_ABLATION_COMPLETE",

    "primary_cohort": "MODERN_COMMON",

    "positive_images": 46,

    "patient_identity_groups": group_count,

    "methods_analyzed": len(METHODS),

    "finalists": FINALISTS,

    "paired_comparisons": len(paired),

    "bootstrap_iterations":
        BOOTSTRAP_ITERATIONS,

    "bootstrap_seed": SEED,

    "confidence_level": 0.95,

    "bootstrap_unit":

        "FROZEN_PATIENT_IDENTITY_GROUP",

    "mcnemar_scope":

        "SUPPLEMENTARY_IMAGE_LEVEL",

    "holm_adjusted_comparisons": len(paired),

    "finalist_oracle_top1": oracle_top1,

    "finalist_oracle_top5": oracle_top5,

    "shared_top1_failures":

        int(errors.all_methods_miss_top1.sum()),

    "shared_top5_failures":

        int(errors.all_methods_miss_top5.sum()),

    "selection_uncertainty_in_bootstrap": False,

    "post_selection_exploratory_analysis": True,

    "independent_evaluation": False,

    "nested_cv_completed": False,

    "test_images_used": False,

    "new_gpu_inference": False,

    "gradcam_component_frozen": False,

    "validation_lock_sha256": lock_hash,

    "runtime_seconds":

        time.perf_counter() - START
}

(OUT / "final_ablation_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

