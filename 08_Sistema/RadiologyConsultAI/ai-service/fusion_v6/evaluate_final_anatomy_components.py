from pathlib import Path
import hashlib
import json
import shutil
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

START = time.perf_counter()

P = Path("Magistras_Naujas_Nepriklausomas_Tyrimas")
R = P / "results"
G = R / "anatomy_mix_v1"

OUT = (
    R / "fusion_v6/final_test_evaluation/TEST1016"
    / "component_analysis/anatomy_final_comprehensive"
)

FIG = OUT / "figures"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

ZONES = ["Distal", "Proximal", "Shaft"]
N_BOOT = 5000
SEED = 42

rng = np.random.default_rng(SEED)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "figure.dpi": 120,
    "savefig.dpi": 600,
    "axes.spines.top": False,
    "axes.spines.right": False
})

print("=" * 70)
print("FINAL ANATOMY COMPONENT ANALYSIS")
print("=" * 70)


# ============================================================
# 1. INPUT REGISTRY AND INTEGRITY
# ============================================================

INPUTS = {
    "individual_summary":
        G / "inference/individual_model_summary.csv",

    "individual_cases":
        G / "inference/per_image_per_zone.csv",

    "validation":
        G / "validation_final/validation_summary.csv",

    "baseline_summary":
        G / "baseline_mix/mix_summary.csv",

    "baseline_cases":
        G / "baseline_mix/mix_per_image_per_zone.csv",

    "adaptive_summary":
        G / "adaptive_mix_v1/adaptive_summary.csv",

    "adaptive_cases":
        G / "adaptive_mix_v1/adaptive_per_image_per_zone.csv",

    "ablation_summary":
        G / "ablation_study/ablation_summary.csv",

    "ablation_cases":
        G / "ablation_study/ablation_per_image_per_zone.csv",

    "timing":
        G / "ablation_study/timing_summary.csv",

    "oof":
        G / "stability_analysis/out_of_fold_summary.csv",

    "known_patients":
        G / "stability_analysis/known_patient_summary.csv",

    "folds":
        G / "stability_analysis/fold_summary.csv",

    "agreement":
        G / "complementarity/prediction_agreement_summary.csv",

    "complementarity":
        G / "complementarity/per_case_complementarity.csv",

    "final_summary":
        G / "final_component/full_valid_summary.csv",

    "final_cases":
        G / "final_component/full_valid_per_zone.csv",

    "reproduction":
        G / "final_component/final_component_reproduction.csv",

    "weights":
        G / "final_component/final_reliability_weights.csv",

    "oof_weights":
        G / "final_component/oof_vs_frozen_weights.csv",

    "config":
        G / "final_component/anatomy_mix_config.json",

    "lock":
        G / "final_component/_FROZEN.json",

    "patient_provenance":
        G / "patient_provenance/V5_candidates.csv",

    "patient_coverage":
        G / "patient_provenance/patient_coverage.csv",

    "annotation_summary":
        R / "anatomy_v5_refinement_comparison"
        / "comparison_summary.csv",

    "annotation_per_class":
        R / "anatomy_v5_refinement_comparison"
        / "per_class_all_summary.csv",

    "annotation_corrected":
        R / "anatomy_v5_refinement_comparison"
        / "per_class_corrected_summary.csv"
}

training_paths = sorted(
    (R / "anatomy_segmentation")
    .glob("*/final_valid_summary.json")
)

for path in training_paths:
    INPUTS["training_" + path.parent.name] = path


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


missing = [
    str(p) for p in INPUTS.values()
    if not p.exists()
]

if missing:
    raise FileNotFoundError("\n".join(missing))

hash_before = {
    k: sha256(v)
    for k, v in INPUTS.items()
}

data = {
    k: pd.read_csv(v, low_memory=False)
    for k, v in INPUTS.items()
    if v.suffix.lower() == ".csv"
}

config = json.loads(
    INPUTS["config"].read_text(encoding="utf-8-sig")
)

assert config["status"] == "FROZEN"
assert config["primary_method"] == "MIX_E"

print("[1/8] Input files verified:", len(INPUTS))


# ============================================================
# 2. TRAINING RESULTS
# ============================================================

training = []

for path in training_paths:

    obj = json.loads(
        path.read_text(encoding="utf-8-sig")
    )

    row = {"model": path.parent.name}

    for key, value in obj.items():

        if isinstance(value, (str, int, float, bool)):
            row[key] = value

    training.append(row)

training = pd.DataFrame(training)

training.to_csv(
    OUT / "individual_training_metrics.csv",
    index=False
)

individual = data["individual_summary"].copy()

individual["macro_iou"] = individual[
    [z + "_iou" for z in ZONES]
].mean(axis=1)

individual["macro_dice"] = individual[
    [z + "_dice" for z in ZONES]
].mean(axis=1)

individual.to_csv(
    OUT / "complete_individual_model_metrics.csv",
    index=False
)

print("[2/8] Individual model summaries:", len(individual))


# ============================================================
# 3. COMPLETE EXPERIMENT TABLES
# ============================================================

tables = {
    "validation": "validation_population_summary",
    "baseline_summary": "complete_baseline_mix_metrics",
    "adaptive_summary": "complete_adaptive_mix_metrics",
    "final_summary": "frozen_mix_full_valid_metrics",
    "oof": "out_of_fold_metrics",
    "known_patients": "known_patient_stability_metrics",
    "folds": "fold_stability_metrics",
    "agreement": "pairwise_model_agreement",
    "complementarity": "per_case_complementarity",
    "weights": "final_reliability_weights",
    "oof_weights": "oof_vs_frozen_weights",
    "reproduction": "original_component_reproduction",
    "patient_coverage": "patient_identity_coverage",
    "annotation_summary": "annotation_refinement_metrics",
    "annotation_per_class": "annotation_per_class_metrics",
    "annotation_corrected": "annotation_corrected_class_metrics"
}

for key, name in tables.items():

    data[key].to_csv(
        OUT / (name + ".csv"),
        index=False
    )

ablation = data["ablation_summary"].copy()
timing = data["timing"].copy()

timing["estimated_total_ms"] = (
    timing["mean_inference_ms"]
    + timing["mean_fusion_ms"]
)

ablation = ablation.merge(
    timing[[
        "group", "model",
        "mean_inference_ms",
        "mean_fusion_ms",
        "estimated_total_ms"
    ]],
    on=["group", "model"],
    how="left",
    validate="one_to_one"
)

ablation.to_csv(
    OUT / "complete_ablation_and_timing.csv",
    index=False
)

print("[3/8] Complete experiment tables exported")


# ============================================================
# 4. CASE-LEVEL ALIGNMENT
# ============================================================

def normalize_bool(series):

    values = (
        series.astype(str)
        .str.strip()
        .str.lower()
    )

    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "1.0": True,
        "0.0": False
    }

    result = values.map(mapping)

    if result.isna().any():
        raise ValueError("Invalid boolean values")

    return result.astype(bool)


def prepare_cases(df, family):

    df = df[df["group"] == "V5"].copy()

    required = [
        "identity", "model", "zone",
        "iou", "dice", "gt_present",
        "pred_present", "gt_pixels"
    ]

    absent = [c for c in required if c not in df]

    if absent:
        raise ValueError(
            f"{family}: missing columns {absent}"
        )

    for col in ["gt_present", "pred_present"]:

        df[col] = normalize_bool(df[col])

    if "patient_known" in df:

        df["patient_known"] = normalize_bool(
            df["patient_known"]
        )

    df["family"] = family

    if df.duplicated(
        ["model", "identity", "zone"]
    ).any():

        raise ValueError(
            f"{family}: duplicate model-image-zone rows"
        )

    return df


individual_cases = prepare_cases(
    data["individual_cases"],
    "INDIVIDUAL"
)

# Restore verified image identity and patient metadata.

final_raw = data["final_cases"].copy()

if "identity" not in final_raw.columns:

    mapping = data["individual_cases"].loc[
        data["individual_cases"]["group"] == "V5",
        [
            "group",
            "case_id",
            "identity",
            "image_sha256",
            "patient_known",
            "patients"
        ]
    ].drop_duplicates()

    assert len(mapping) == 85

    assert not mapping.duplicated(
        ["group", "case_id"]
    ).any()

    assert mapping["identity"].nunique() == 85

    assert mapping["identity"].notna().all()

    original_rows = len(final_raw)

    final_raw = final_raw.merge(
        mapping,
        on=["group", "case_id"],
        how="left",
        validate="many_to_one",
        indicator=True
    )

    assert len(final_raw) == original_rows

    assert final_raw["_merge"].eq("both").all()

    assert final_raw["identity"].notna().all()

    assert final_raw["identity"].nunique() == 85

    final_raw = final_raw.drop(columns="_merge")

    print(
        "Final case identity mapping: PASS",
        "| images:", final_raw["identity"].nunique(),
        "| rows:", len(final_raw)
    )

final_cases = prepare_cases(
    final_raw,
    "FULL_VALID_SELECTED"
)

ablation_cases = prepare_cases(
    data["ablation_cases"],
    "ABLATION"
)

cases = pd.concat(
    [
        individual_cases,
        final_cases,
        ablation_cases
    ],
    ignore_index=True,
    sort=False
)

reference = individual_cases[
    individual_cases["model"] == "A7_V5_Refined_V2"
].copy()

assert reference["identity"].nunique() == 85

keys = ["identity", "zone"]

reference = reference.sort_values(keys)

reference_index = pd.MultiIndex.from_frame(
    reference[keys]
)

for (family, model), part in cases.groupby(
    ["family", "model"]
):

    part = part.sort_values(keys)

    idx = pd.MultiIndex.from_frame(part[keys])

    if not idx.equals(reference_index):
        raise ValueError(
            f"Case mismatch: {family}/{model}"
        )

    if not np.array_equal(
        part["gt_present"].to_numpy(),
        reference["gt_present"].to_numpy()
    ):
        raise ValueError(
            f"GT presence mismatch: {family}/{model}"
        )

    if not np.array_equal(
        part["gt_pixels"].to_numpy(),
        reference["gt_pixels"].to_numpy()
    ):
        raise ValueError(
            f"GT pixels mismatch: {family}/{model}"
        )

cases.to_csv(
    OUT / "aligned_v5_case_zone_metrics.csv",
    index=False
)

print("[4/8] Aligned case-zone rows:", len(cases))


# ============================================================
# 5. METRIC REPRODUCTION
# ============================================================

def macro_metric(df, metric, policy):

    if policy == "GT_PRESENT":

        df = df[df["gt_present"]]

    elif policy == "UNION_PRESENT":

        df = df[
            df["gt_present"] | df["pred_present"]
        ]

    elif policy == "ALL_FINITE":

        pass

    else:

        raise ValueError(policy)

    return (
        df.groupby("zone")[metric]
        .mean()
        .reindex(ZONES)
        .mean()
    )


original = data["final_summary"]

original = original[
    original["group"] == "V5"
].copy()

policies = [
    "GT_PRESENT",
    "UNION_PRESENT",
    "ALL_FINITE"
]

reproduction = []

for policy in policies:

    for _, row in original.iterrows():

        part = final_cases[
            final_cases["model"] == row["model"]
        ]

        if part.empty:
            raise ValueError(
                "Missing final method: " + row["model"]
            )

        for metric in ["iou", "dice"]:

            calculated = macro_metric(
                part, metric, policy
            )

            expected = row["macro_" + metric]

            reproduction.append({
                "policy": policy,
                "model": row["model"],
                "metric": metric,
                "original": expected,
                "reproduced": calculated,
                "absolute_error": abs(
                    calculated - expected
                )
            })

reproduction = pd.DataFrame(reproduction)

reproduction.to_csv(
    OUT / "metric_reproduction_audit.csv",
    index=False
)

policy_errors = reproduction.groupby(
    "policy"
)["absolute_error"].max()

policy = policy_errors.idxmin()

if policy_errors[policy] > 1e-5:

    raise RuntimeError(
        "Original macro metric could not be reproduced:\n"
        + policy_errors.to_string()
    )

print("[5/8] Metric reproduction: PASS")
print("Metric policy:", policy)


# ============================================================
# 6. PAIRED PATIENT-GROUP BOOTSTRAP
# ============================================================

meta = reference[
    ["identity", "patient_known", "patients"]
].drop_duplicates("identity").copy()

meta["patients"] = (
    meta["patients"]
    .fillna("")
    .astype(str)
    .str.strip()
)

meta["bootstrap_group"] = np.where(
    meta["patient_known"] & meta["patients"].ne(""),
    meta["patients"],
    "UNKNOWN_IMAGE:" + meta["identity"]
)

# Merge linked patient identifiers conservatively.
# Multiple identifiers within one image are treated
# as a connected patient group.

parent = {}


def find(x):

    parent.setdefault(x, x)

    if parent[x] != x:
        parent[x] = find(parent[x])

    return parent[x]


def union(a, b):

    a, b = find(a), find(b)

    if a != b:
        parent[b] = a


for _, row in meta.iterrows():

    if not row["patient_known"]:
        continue

    value = row["patients"]

    tokens = [
        x.strip()
        for x in value.replace("|", ";").split(";")
        if x.strip()
    ]

    for token in tokens[1:]:
        union(tokens[0], token)

    if tokens:
        union(value, tokens[0])

meta["bootstrap_group"] = (
    meta["bootstrap_group"].map(find)
)

meta.to_csv(
    OUT / "bootstrap_patient_groups.csv",
    index=False
)

methods = {}

for family, frame in [
    ("INDIVIDUAL", individual_cases),
    ("FINAL", final_cases),
    ("ABLATION", ablation_cases)
]:

    for model, part in frame.groupby("model"):

        methods[(family, model)] = part.copy()


def metric_arrays(df, identities, metric):

    idx = pd.MultiIndex.from_product(
        [identities, ZONES],
        names=["identity", "zone"]
    )

    df = df.set_index(
        ["identity", "zone"]
    ).reindex(idx)

    values = df[metric].to_numpy(
        dtype=float
    ).reshape(-1, 3)

    gt = df["gt_present"].to_numpy(
        dtype=bool
    ).reshape(-1, 3)

    pred = df["pred_present"].to_numpy(
        dtype=bool
    ).reshape(-1, 3)

    valid = np.isfinite(values)

    if policy == "GT_PRESENT":
        valid &= gt

    elif policy == "UNION_PRESENT":
        valid &= gt | pred

    return np.where(valid, values, 0), valid


def grouped_scores(df, identities, metric, W):

    values, valid = metric_arrays(
        df, identities, metric
    )

    numerator = W @ values
    denominator = W @ valid.astype(float)

    zone_means = np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan),
        where=denominator > 0
    )

    # Require all three anatomical zones.
    return np.mean(zone_means, axis=1)


boot_rows = []

for population, pop in [
    ("V5_ALL", meta),
    (
        "V5_KNOWN_PATIENTS",
        meta[meta["patient_known"]]
    )
]:

    pop = pop.sort_values("identity")

    identities = pop["identity"].tolist()

    groups, inverse = np.unique(
        pop["bootstrap_group"],
        return_inverse=True
    )

    n_groups = len(groups)

    draws = rng.multinomial(
        n_groups,
        np.full(n_groups, 1 / n_groups),
        size=N_BOOT
    )

    W = draws[:, inverse].astype(float)

    W = np.vstack([
        np.ones(len(identities)),
        W
    ])

    for metric in ["iou", "dice"]:

        primary = grouped_scores(
            methods[("FINAL", "MIX_E")],
            identities,
            metric,
            W
        )

        for (family, model), part in methods.items():

            if family == "FINAL" and model == "MIX_E":
                continue

            other = grouped_scores(
                part,
                identities,
                metric,
                W
            )

            diff = primary - other

            valid = diff[1:][
                np.isfinite(diff[1:])
            ]

            if len(valid) < 0.95 * N_BOOT:

                raise RuntimeError(
                    "Too many invalid bootstrap replicates"
                )

            low, high = np.quantile(
                valid, [0.025, 0.975]
            )

            boot_rows.append({
                "population": population,
                "images": len(identities),
                "bootstrap_groups": n_groups,
                "metric": "macro_" + metric,
                "reference": "MIX_E",
                "comparison_family": family,
                "comparison": model,
                "reference_value": primary[0],
                "comparison_value": other[0],
                "difference": diff[0],
                "ci95_low": low,
                "ci95_high": high,
                "interval_excludes_zero":
                    bool(low > 0 or high < 0),
                "valid_iterations": len(valid),
                "interpretation":
                    "EXPLORATORY_VALID_POST_SELECTION"
            })

bootstrap = pd.DataFrame(boot_rows)

bootstrap.to_csv(
    OUT / "paired_anatomy_patient_bootstrap.csv",
    index=False
)

print("[6/8] Bootstrap comparisons:", len(bootstrap))


# ============================================================
# 7. CONFIGURATION AND CASE-LEVEL EQUIVALENCE
# ============================================================

a = final_cases[
    final_cases["model"] == "MIX_E"
].sort_values(keys)

b = ablation_cases[
    ablation_cases["model"] == "08_Without_Confidence"
].sort_values(keys)

assert len(a) == len(b)

equivalence = []

for col in [
    "iou", "dice",
    "gt_pixels", "pred_pixels",
    "tp_pixels", "fp_pixels", "fn_pixels"
]:

    if col not in a or col not in b:
        continue

    equal = np.allclose(
        a[col].to_numpy(dtype=float),
        b[col].to_numpy(dtype=float),
        atol=1e-10,
        rtol=0,
        equal_nan=True
    )

    equivalence.append({
        "metric": col,
        "case_level_equal": bool(equal)
    })

equivalence = pd.DataFrame(equivalence)

equivalence.to_csv(
    OUT / "mix_e_ablation_equivalence.csv",
    index=False
)

metric_equivalent = bool(
    len(equivalence) > 0
    and equivalence["case_level_equal"].all()
)

shutil.copy2(
    INPUTS["config"],
    OUT / "frozen_anatomy_mix_config.json"
)

shutil.copy2(
    INPUTS["lock"],
    OUT / "original_anatomy_frozen_lock.json"
)

print("[7/8] MIX_E ablation metric equivalence:",
      metric_equivalent)


# ============================================================
# 8. SCIENTIFIC FIGURES
# ============================================================

def save(fig, name):

    fig.tight_layout()

    fig.savefig(
        FIG / (name + ".png"),
        dpi=600,
        bbox_inches="tight"
    )

    fig.savefig(
        FIG / (name + ".pdf"),
        bbox_inches="tight"
    )

    plt.close(fig)


def short(name):

    name = str(name)

    replacements = {
        "A5_V5_Original": "A5",
        "A6_V5_Refined": "A6",
        "A7_V5_Refined_V2": "A7",
        "A4_V4": "A4",
        "A3_V3": "A3",
        "A2_V2": "A2",
        "A1_V1": "A1"
    }

    return replacements.get(name, name)


def bars(df, label, metric, title, filename):

    fig, ax = plt.subplots(figsize=(8, 4.8))

    df = df.sort_values(metric)

    ax.barh(
        df[label].astype(str),
        df[metric] * 100
    )

    ax.set_xlabel(
        metric.replace("_", " ").title() + " (%)"
    )

    ax.set_title(title)

    ax.grid(axis="x", alpha=0.2)

    save(fig, filename)


# Figure 01: individual models, common ALL.

d = individual[
    individual["group"] == "ALL"
].copy()

d["label"] = d["model"].map(short)

bars(
    d, "label", "macro_iou",
    "Individual anatomy models: ALL validation (n=16)",
    "01_individual_model_evolution"
)


# Figure 02: training metrics.

metrics = [
    "mask_precision",
    "mask_recall",
    "mask_map50",
    "mask_map50_95"
]

if all(c in training for c in metrics):

    d = training.copy()

    d["label"] = d["model"].str.replace(
        "anatomy_yolov8s_seg_", "",
        regex=False
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    d.set_index("label")[metrics].mul(100).plot.bar(
        ax=ax
    )

    ax.set_ylabel("Metric (%)")

    ax.set_title(
        "Training validation metrics: different datasets"
    )

    ax.tick_params(axis="x", rotation=20)

    save(fig, "02_training_validation_metrics")


# Figure 03: common validation populations.

d = individual.copy()

d["label"] = d["model"].map(short)

pivot = d.pivot(
    index="label",
    columns="group",
    values="macro_iou"
)

fig, ax = plt.subplots(figsize=(9, 5))

pivot.mul(100).plot.bar(ax=ax)

ax.set_ylabel("Macro IoU (%)")

ax.set_title("Common validation populations")

ax.tick_params(axis="x", rotation=0)

save(fig, "03_common_validation_populations")


# Figure 04: anatomical zone IoU heatmap.

d = individual[
    individual["group"] == "V5"
].copy()

d["label"] = d["model"].map(short)

f = original.copy()

f["label"] = f["model"]

d = pd.concat(
    [d, f],
    ignore_index=True
)

values = d[
    [z + "_iou" for z in ZONES]
].to_numpy() * 100

fig, ax = plt.subplots(figsize=(7, 5))

im = ax.imshow(values, aspect="auto")

ax.set_xticks(range(3), ZONES)

ax.set_yticks(
    range(len(d)), d["label"]
)

for i in range(len(d)):

    for j in range(3):

        ax.text(
            j, i,
            f"{values[i,j]:.1f}",
            ha="center",
            va="center"
        )

fig.colorbar(im, ax=ax, label="IoU (%)")

ax.set_title("Anatomical zone IoU: V5 validation")

save(fig, "04_zone_iou_heatmap")


# Figure 05: zone Dice.

fig, ax = plt.subplots(figsize=(10, 5))

d.set_index("label")[
    [z + "_dice" for z in ZONES]
].mul(100).plot.bar(ax=ax)

ax.set_ylabel("Dice (%)")

ax.set_title("Anatomical zone Dice: V5 validation")

ax.tick_params(axis="x", rotation=25)

save(fig, "05_zone_dice")


# Figure 06: baseline and adaptive distributions.

fig, ax = plt.subplots(figsize=(8, 5))

baseline = data["baseline_summary"]

baseline = baseline[
    baseline["group"] == "V5"
]

adaptive = data["adaptive_summary"]

adaptive = adaptive[
    adaptive["group"] == "V5"
]

ax.boxplot([
    baseline["macro_iou"].dropna() * 100,
    adaptive["macro_iou"].dropna() * 100
])

ax.set_xticks([1, 2], ["Baseline", "Adaptive"])

ax.axhline(
    original.loc[
        original["model"] == "MIX_E",
        "macro_iou"
    ].iloc[0] * 100,
    linestyle="--",
    label="Frozen MIX_E"
)

ax.set_ylabel("Macro IoU (%)")

ax.set_title("Explored MIX configuration distributions")

ax.legend()

save(fig, "06_baseline_adaptive_distributions")


# Figure 07: final methods.

d = original.copy()

bars(
    d, "model", "macro_iou",
    "Final anatomy MIX methods: V5 VALID",
    "07_final_mix_comparison"
)


# Figure 08: model ablation.

d = ablation[
    (ablation["group"] == "V5")
    & ablation["model"].str.match(r"0[1-6]_")
].copy()

bars(
    d, "model", "macro_iou",
    "Individual models and model-removal ablations",
    "08_model_ablation"
)


# Figure 09: mechanism ablation.

d = ablation[
    (ablation["group"] == "V5")
    & ablation["model"].str.match(r"(0[7-9]|10)_")
].copy()

bars(
    d, "model", "macro_iou",
    "Anatomy fusion mechanism ablations",
    "09_mechanism_ablation"
)


# Figure 10: accuracy and computational cost.

d = ablation[
    ablation["group"] == "V5"
].copy()

fig, ax = plt.subplots(figsize=(8, 5))

ax.scatter(
    d["estimated_total_ms"],
    d["macro_iou"] * 100
)

for _, row in d.iterrows():

    ax.annotate(
        row["model"][:2],
        (
            row["estimated_total_ms"],
            row["macro_iou"] * 100
        ),
        xytext=(3, 5),
        textcoords="offset points"
    )

ax.set_xlabel("Estimated inference + fusion time (ms)")

ax.set_ylabel("Macro IoU (%)")

ax.set_title("Anatomy accuracy and computational cost")

ax.grid(alpha=0.2)

save(fig, "10_accuracy_latency_tradeoff")


# Figure 11: paired bootstrap.

d = bootstrap[
    (bootstrap["population"] == "V5_ALL")
    & (bootstrap["metric"] == "macro_iou")
    & bootstrap["comparison_family"].isin(
        ["INDIVIDUAL", "FINAL"]
    )
].copy()

d = d.sort_values("difference")

y = np.arange(len(d))

fig, ax = plt.subplots(figsize=(8, 5))

ax.hlines(
    y,
    d["ci95_low"] * 100,
    d["ci95_high"] * 100
)

ax.scatter(
    d["difference"] * 100,
    y
)

ax.axvline(0, linestyle="--")

ax.set_yticks(
    y, d["comparison"].map(short)
)

ax.set_xlabel(
    "MIX_E minus comparator (percentage points)"
)

ax.set_title(
    "Paired bootstrap: exploratory VALID comparisons"
)

save(fig, "11_paired_bootstrap_iou")


# Figure 12: annotation comparison.

d = data["annotation_summary"].copy()

fig, ax = plt.subplots(figsize=(8, 5))

d.set_index("group")[
    ["original_iou_pct", "refined_iou_pct"]
].plot.bar(ax=ax)

ax.set_ylabel("Prediction-to-annotation IoU (%)")

ax.set_title(
    "Fixed predictions versus original and refined annotations"
)

ax.tick_params(axis="x", rotation=15)

save(fig, "12_annotation_refinement")


# Additional figure 13: stability.

d = data["oof"]

d = d[d["group"] == "V5"].copy()

d["population"] = "OOF all"

k = data["known_patients"]

k = k[k["group"] == "V5"].copy()

k["population"] = "Known patients"

d = pd.concat([d, k], ignore_index=True)

d["label"] = d["model"].map(short)

pivot = d.pivot(
    index="label",
    columns="population",
    values="macro_iou"
)

fig, ax = plt.subplots(figsize=(9, 5))

pivot.mul(100).plot.bar(ax=ax)

ax.set_ylabel("Macro IoU (%)")

ax.set_title("Anatomy MIX validation stability")

ax.tick_params(axis="x", rotation=15)

save(fig, "13_oof_patient_stability")


# ============================================================
# 9. FINAL INTEGRITY AND REPORT
# ============================================================

hash_after = {
    k: sha256(v)
    for k, v in INPUTS.items()
}

unchanged = hash_before == hash_after

assert unchanged

registry = pd.DataFrame([
    {
        "input": key,
        "path": str(path),
        "sha256_before": hash_before[key],
        "sha256_after": hash_after[key],
        "unchanged":
            hash_before[key] == hash_after[key]
    }
    for key, path in INPUTS.items()
])

registry.to_csv(
    OUT / "input_integrity_registry.csv",
    index=False
)

report = {
    "status": "FINAL_ANATOMY_COMPONENT_ANALYSIS_COMPLETE",
    "evaluation_type": "VALID_COMPONENT_ANALYSIS",
    "primary_method": "MIX_E",
    "frozen_configuration": True,
    "v5_validation_images": 85,
    "known_patient_images": int(
        meta["patient_known"].sum()
    ),
    "metric_policy": policy,
    "metric_reproduction_max_error": float(
        policy_errors[policy]
    ),
    "bootstrap_iterations": N_BOOT,
    "bootstrap_comparisons": len(bootstrap),
    "bootstrap_seed": SEED,
    "confidence_intervals_adjusted": False,
    "post_selection_validation": True,
    "mix_e_ablation_metric_equivalence":
        metric_equivalent,
    "mask_identity_proven": False,
    "test50_evaluated": False,
    "new_inference": False,
    "new_training": False,
    "new_optimization": False,
    "model_selection_changed": False,
    "original_inputs_unchanged": unchanged,
    "input_files": len(INPUTS),
    "png_figures": len(list(FIG.glob("*.png"))),
    "pdf_figures": len(list(FIG.glob("*.pdf"))),
    "runtime_seconds": round(
        time.perf_counter() - START, 3
    )
}

(OUT / "final_anatomy_component_analysis_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("[8/8] Scientific figures generated")

print("\n[FINAL V5 RESULTS]")

print(
    original[[
        "model",
        "macro_iou",
        "macro_dice",
        "zone_recall",
        "false_zone_rate"
    ]].round(5).to_string(index=False)
)

print("\n[PAIRED BOOTSTRAP - MACRO IOU]")

d = bootstrap[
    (bootstrap["population"] == "V5_ALL")
    & (bootstrap["metric"] == "macro_iou")
    & bootstrap["comparison_family"].isin(
        ["INDIVIDUAL", "FINAL"]
    )
]

print(
    d[[
        "comparison",
        "difference",
        "ci95_low",
        "ci95_high",
        "interval_excludes_zero"
    ]].round(5).to_string(index=False)
)

print("\n[FINAL REPORT]")

for key, value in report.items():
    print(f"{key}: {value}")

print("\nOutput:", OUT)

