from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

START = time.perf_counter()

P = Path("Magistras_Naujas_Nepriklausomas_Tyrimas")
R = P / "results/fusion_v6/final_test_evaluation"
C = R / "TEST1016/component_analysis"

OUT = C / "fusion_complementarity_final"
FIG = OUT / "figures"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

N_BOOT = 5000
SEED = 42

rng = np.random.default_rng(SEED)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})

print("=" * 70)
print("FINAL FUSION V6 COMPLEMENTARITY ANALYSIS")
print("=" * 70)


# ============================================================
# 1. INPUT INTEGRITY
# ============================================================

paths = {
    "components":
        C / "fusion_v6_test1016_components.csv",

    "detector":
        C / "detector_final_comprehensive"
        / "all_detector_case_metrics.csv",

    "gradcam":
        C / "gradcam_final_comprehensive"
        / "pooled804_all_gradcam_case_metrics.csv",

    "previous_complementarity":
        C / "gradcam_final_comprehensive"
        / "complete_cam_detector_complementarity.csv",

    "test515_manifest":
        R / "TEST515/end_to_end_preparation"
        / "test515_end_to_end_manifest.csv",

    "test289_manifest":
        R / "TEST_EXTENSION/TEST_EXTENSION289_preparation"
        / "TEST_EXTENSION289_preliminary_manifest.csv",

    "frozen_lock":
        P / "results/fusion_v6/final_component"
        / "fusion_v6_FROZEN.json"
}


def sha(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


before = {
    k: sha(v)
    for k, v in paths.items()
}

base = pd.read_csv(
    paths["components"], low_memory=False
)

det = pd.read_csv(
    paths["detector"], low_memory=False
)

cam = pd.read_csv(
    paths["gradcam"], low_memory=False
)

previous = pd.read_csv(
    paths["previous_complementarity"]
)

assert len(base) == 1016
assert base["sha256"].is_unique

assert det["sha256"].nunique() == 804
assert cam["sha256"].nunique() == 804

assert set(det["sha256"]) == set(cam["sha256"])
assert set(det["sha256"]) <= set(base["sha256"])

print("[1/9] Input integrity: PASS")


# ============================================================
# 2. NORMALIZATION AND DATASET IDENTITY
# ============================================================

def boolean(s, allow_missing=False):

    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "1.0": True,
        "0.0": False
    }

    result = (
        s.astype(str)
        .str.strip()
        .str.lower()
        .map(mapping)
    )

    invalid = result.isna() & s.notna()

    if invalid.any():
        raise ValueError(
            f"Invalid boolean values: {s.name}"
        )

    if not allow_missing and result.isna().any():
        raise ValueError(
            f"Missing boolean values: {s.name}"
        )

    return result.astype("boolean")


for col in [
    "gt_fracture",
    "pred_fracture",
    "binary_correct",
    "anatomy_available",
    "gradcam_available",
    "localization_available",
    "patient_identity_known",
    "excluded_from_TEST514"
]:

    base[col] = boolean(
        base[col],
        allow_missing=(
            col in [
                "excluded_from_TEST514",
                "patient_identity_known"
            ]
        )
    )

m515 = pd.read_csv(paths["test515_manifest"])
m289 = pd.read_csv(paths["test289_manifest"])

ids515 = set(m515["sha256"])
ids289 = set(m289["sha256"])

assert len(ids515) == 515
assert len(ids289) == 289
assert not ids515 & ids289

assert ids515 | ids289 == set(det["sha256"])

base["dataset"] = np.select(
    [
        base["sha256"].isin(ids515),
        base["sha256"].isin(ids289)
    ],
    ["TEST515", "TEST289"],
    default="TEST212"
)

assert base["dataset"].value_counts().to_dict() == {
    "TEST515": 515,
    "TEST289": 289,
    "TEST212": 212
}

assert (
    base["binary_correct"]
    == (base["gt_fracture"] == base["pred_fracture"])
).all()

base["error"] = ~base["binary_correct"]

base["absolute_margin"] = (
    base["fracture_probability"]
    - base["classification_threshold"]
).abs()

assert np.allclose(
    base["classification_threshold"], 0.56
)

base["excluded"] = (
    base["excluded_from_TEST514"]
    .fillna(False)
)

assert base["excluded"].sum() == 1

print("[2/9] Dataset and prediction identity: PASS")


# ============================================================
# 3. JOIN FROZEN DETECTOR AND CAM RESULTS
# ============================================================

d = det[
    det["method"] == "MIX_FULL_HYBRID"
].copy()

g = cam[
    cam["method"] == "CAM_A"
].copy()

assert len(d) == len(g) == 804

assert d["sha256"].is_unique
assert g["sha256"].is_unique

d = d[[
    "sha256", "label",
    "top1_iou", "top1_hit50",
    "top1_hit75", "top3_hit50",
    "top5_hit50", "oracle_hit50"
]].rename(columns={
    "label": "detector_gt_label",
    "top1_iou": "component_detector_iou",
    "top1_hit50": "detector_hit",
    "top1_hit75": "detector_hit75",
    "top3_hit50": "detector_top3_hit",
    "top5_hit50": "detector_top5_hit",
    "oracle_hit50": "detector_oracle_hit"
})

g = g[[
    "sha256", "label",
    "top1_hit", "top3_hit", "top5_hit",
    "pixel_ap", "energy_inside_gt",
    "distance_to_gt",
    "detector_top1_hit50",
    "detector_provenance",
    "bootstrap_group"
]].rename(columns={
    "label": "cam_gt_label",
    "top1_hit": "cam_hit",
    "top3_hit": "cam_top3_hit",
    "top5_hit": "cam_top5_hit",
    "detector_top1_hit50": "cam_reference_detector_hit"
})

joined = base.merge(
    d, on="sha256",
    how="inner",
    validate="one_to_one"
).merge(
    g, on="sha256",
    how="inner",
    validate="one_to_one"
)

assert len(joined) == 804

assert np.array_equal(
    joined["gt_fracture"].astype(int),
    joined["detector_gt_label"].astype(int)
)

assert np.array_equal(
    joined["gt_fracture"].astype(int),
    joined["cam_gt_label"].astype(int)
)

positive = joined[
    joined["gt_fracture"]
].copy()

assert len(positive) == 318

for col in [
    "detector_hit",
    "detector_hit75",
    "detector_top3_hit",
    "detector_top5_hit",
    "detector_oracle_hit",
    "cam_hit",
    "cam_top3_hit",
    "cam_top5_hit",
    "cam_reference_detector_hit"
]:

    positive[col] = boolean(positive[col])

assert (
    positive["detector_hit"]
    == positive["cam_reference_detector_hit"]
).all()

positive["classifier_hit"] = (
    positive["pred_fracture"]
)

positive["localization_oracle"] = (
    positive["detector_hit"]
    | positive["cam_hit"]
)

positive["any_component_success"] = (
    positive["classifier_hit"]
    | positive["detector_hit"]
    | positive["cam_hit"]
)

positive["all_components_success"] = (
    positive["classifier_hit"]
    & positive["detector_hit"]
    & positive["cam_hit"]
)

positive["combination"] = (
    "C" + positive["classifier_hit"].astype(int).astype(str)
    + "_D" + positive["detector_hit"].astype(int).astype(str)
    + "_G" + positive["cam_hit"].astype(int).astype(str)
)

positive.to_csv(
    OUT / "positive_case_complementarity.csv",
    index=False
)

base.to_csv(
    OUT / "full_diagnostic_component_cases.csv",
    index=False
)

print("[3/9] Component alignment: 804 images / 318 positives")


# ============================================================
# 4. COMPLEMENTARITY AND ORACLE ANALYSIS
# ============================================================

populations = {
    "TEST515":
        positive[positive["dataset"] == "TEST515"],

    "TEST514":
        positive[
            (positive["dataset"] == "TEST515")
            & ~positive["excluded"]
        ],

    "TEST289":
        positive[positive["dataset"] == "TEST289"],

    "POOLED804": positive,

    "POOLED803":
        positive[~positive["excluded"]]
}

summary = []
patterns = []
fn_rows = []


def summarize(name, df):

    c = df["classifier_hit"]
    d = df["detector_hit"]
    g = df["cam_hit"]

    n = len(df)

    return {
        "population": name,
        "positive_images": n,
        "classifier_hits": int(c.sum()),
        "detector_hits": int(d.sum()),
        "cam_hits": int(g.sum()),
        "detector_cam_both": int((d & g).sum()),
        "cam_only_localization": int((~d & g).sum()),
        "detector_only_localization": int((d & ~g).sum()),
        "neither_localization": int((~d & ~g).sum()),
        "localization_oracle_hits": int((d | g).sum()),
        "localization_oracle_rate": float((d | g).mean()),
        "classifier_and_detector": int((c & d).sum()),
        "classifier_and_cam": int((c & g).sum()),
        "classifier_and_either_localizer":
            int((c & (d | g)).sum()),
        "all_three_success": int((c & d & g).sum()),
        "all_three_fail": int((~c & ~d & ~g).sum()),
        "any_component_success": int((c | d | g).sum()),
        "classifier_false_negatives": int((~c).sum()),
        "fn_with_detector_hit": int((~c & d).sum()),
        "fn_with_cam_hit": int((~c & g).sum()),
        "fn_with_either_localizer": int((~c & (d | g)).sum()),
        "fn_with_both_localizers": int((~c & d & g).sum())
    }


for name, df in populations.items():

    summary.append(summarize(name, df))

    counts = df["combination"].value_counts()

    for c in [0, 1]:
        for d in [0, 1]:
            for g in [0, 1]:

                key = f"C{c}_D{d}_G{g}"

                patterns.append({
                    "population": name,
                    "combination": key,
                    "classifier": c,
                    "detector": d,
                    "gradcam": g,
                    "images": int(counts.get(key, 0))
                })

    fn = df[~df["classifier_hit"]]

    for method in [
        "detector_hit",
        "detector_top3_hit",
        "detector_top5_hit",
        "cam_hit",
        "cam_top3_hit",
        "cam_top5_hit",
        "localization_oracle"
    ]:

        fn_rows.append({
            "population": name,
            "method": method,
            "false_negatives": len(fn),
            "localized": int(fn[method].sum()),
            "localization_rate":
                float(fn[method].mean()) if len(fn) else np.nan
        })

summary = pd.DataFrame(summary)
patterns = pd.DataFrame(patterns)
fn_rows = pd.DataFrame(fn_rows)

pooled = summary[
    summary["population"] == "POOLED804"
].iloc[0]

assert pooled["detector_cam_both"] == 234
assert pooled["cam_only_localization"] == 26
assert pooled["detector_only_localization"] == 30
assert pooled["neither_localization"] == 28

summary.to_csv(
    OUT / "localization_complementarity_summary.csv",
    index=False
)

patterns.to_csv(
    OUT / "three_component_intersections.csv",
    index=False
)

fn_rows.to_csv(
    OUT / "classifier_fn_localization_summary.csv",
    index=False
)

source_summary = []

for (dataset, source), df in positive.groupby(
    ["dataset", "source"]
):

    row = summarize(dataset, df)
    row["source"] = source

    source_summary.append(row)

pd.DataFrame(source_summary).to_csv(
    OUT / "source_specific_complementarity.csv",
    index=False
)

print("[4/9] Original complementarity reproduced: PASS")


# ============================================================
# 5. DIAGNOSTIC ERROR AND DISAGREEMENT
# ============================================================

diagnostic_populations = {
    "TEST1016": base,
    "TEST1015": base[~base["excluded"]],
    "TEST212": base[base["dataset"] == "TEST212"],
    "TEST289": base[base["dataset"] == "TEST289"],
    "TEST515": base[base["dataset"] == "TEST515"],
    "TEST514": base[
        (base["dataset"] == "TEST515")
        & ~base["excluded"]
    ],
    "TEST501": base[
        base["dataset"].isin(["TEST212", "TEST289"])
    ]
}

diagnostic_rows = []


def diagnostic_group(pop, feature, level, df):

    n = len(df)

    return {
        "population": pop,
        "feature": feature,
        "level": str(level),
        "images": n,
        "positive_images": int(df["gt_fracture"].sum()),
        "negative_images": int((~df["gt_fracture"]).sum()),
        "errors": int(df["error"].sum()),
        "error_rate": float(df["error"].mean()),
        "false_negatives": int((
            df["gt_fracture"] & ~df["pred_fracture"]
        ).sum()),
        "false_positives": int((
            ~df["gt_fracture"] & df["pred_fracture"]
        ).sum())
    }


features = [
    "model_disagreement",
    "localization_evidence_status",
    "anatomy_available",
    "gradcam_available",
    "localization_available",
    "detector_consensus_available",
    "cam_detector_available",
    "cam_detector_top1_inside"
]

for name, df in diagnostic_populations.items():

    for feature in features:

        for level, part in df.groupby(
            feature, dropna=False
        ):

            diagnostic_rows.append(
                diagnostic_group(
                    name, feature, level, part
                )
            )

    temp = df.copy()

    temp["margin_bin"] = pd.cut(
        temp["absolute_margin"],
        bins=[-1, 0.05, 0.10, 0.20, 1],
        labels=[
            "0-0.05",
            "0.05-0.10",
            "0.10-0.20",
            ">0.20"
        ]
    )

    for level, part in temp.groupby(
        "margin_bin", observed=True
    ):

        diagnostic_rows.append(
            diagnostic_group(
                name, "absolute_margin", level, part
            )
        )

    temp["std_bin"] = pd.cut(
        temp["classifier_probability_std"],
        bins=[-1, 0.05, 0.10, 0.20, 1],
        labels=[
            "0-0.05",
            "0.05-0.10",
            "0.10-0.20",
            ">0.20"
        ]
    )

    for level, part in temp.groupby(
        "std_bin", observed=True
    ):

        diagnostic_rows.append(
            diagnostic_group(
                name, "classifier_std", level, part
            )
        )

diagnostic = pd.DataFrame(diagnostic_rows)

diagnostic.to_csv(
    OUT / "diagnostic_error_stratification.csv",
    index=False
)

continuous = []

for name, df in diagnostic_populations.items():

    for outcome, part in df.groupby("outcome"):

        for feature in [
            "fracture_probability",
            "absolute_margin",
            "classifier_probability_std",
            "classifier_probability_range",
            "detector_consensus_support50_fraction",
            "detector_consensus_mean_best_iou",
            "cam_detector_energy_inside_bbox",
            "zone_confidence",
            "zone_margin"
        ]:

            values = pd.to_numeric(
                part[feature], errors="coerce"
            ).dropna()

            continuous.append({
                "population": name,
                "outcome": outcome,
                "feature": feature,
                "available": len(values),
                "missing": len(part) - len(values),
                "mean": values.mean(),
                "median": values.median(),
                "q25": values.quantile(0.25),
                "q75": values.quantile(0.75)
            })

pd.DataFrame(continuous).to_csv(
    OUT / "continuous_evidence_by_outcome.csv",
    index=False
)

print("[5/9] Diagnostic error stratification complete")


# ============================================================
# 6. PAIRED GROUP BOOTSTRAP
# ============================================================

boot = []

comparisons = {
    "CAM_A_minus_detector":
        ("cam_hit", "detector_hit"),

    "Oracle_minus_detector":
        ("localization_oracle", "detector_hit"),

    "Oracle_minus_CAM_A":
        ("localization_oracle", "cam_hit"),

    "CAM_Top3_minus_Top1":
        ("cam_top3_hit", "cam_hit"),

    "Detector_Top3_minus_Top1":
        ("detector_top3_hit", "detector_hit")
}

boot_populations = dict(populations)

boot_populations["POOLED804_KNOWN_PATIENTS"] = positive[
    positive["patient_identity_known"].fillna(False)
]

for name, df in boot_populations.items():

    if df.empty:
        continue

    groups = df["bootstrap_group"].copy()

    groups = groups.where(
        groups.notna(),
        "UNKNOWN_IMAGE:" + df["sha256"]
    ).astype(str)

    unique, inverse = np.unique(
        groups, return_inverse=True
    )

    n_groups = len(unique)

    draws = rng.multinomial(
        n_groups,
        np.full(n_groups, 1 / n_groups),
        size=N_BOOT
    )

    W = draws[:, inverse]

    denominator = W.sum(axis=1)

    for label, (a, b) in comparisons.items():

        delta = (
            df[a].astype(float).to_numpy()
            - df[b].astype(float).to_numpy()
        )

        estimates = (W @ delta) / denominator

        low, high = np.quantile(
            estimates, [0.025, 0.975]
        )

        boot.append({
            "population": name,
            "comparison": label,
            "images": len(df),
            "bootstrap_groups": n_groups,
            "difference": float(delta.mean()),
            "ci95_low": float(low),
            "ci95_high": float(high),
            "interval_excludes_zero":
                bool(low > 0 or high < 0),
            "iterations": N_BOOT
        })

boot = pd.DataFrame(boot)

boot.to_csv(
    OUT / "paired_complementarity_bootstrap.csv",
    index=False
)

print("[6/9] Bootstrap comparisons:", len(boot))


# ============================================================
# 7. TIMING AND EVIDENCE AVAILABILITY
# ============================================================

timing_rows = []

timing_features = [
    "classifier_ms",
    "anatomy_ms",
    "detector_ms",
    "gradcam_ms",
    "fusion_ms",
    "pipeline_total_ms",
    "wall_ms"
]

for name, df in diagnostic_populations.items():

    for feature in timing_features:

        v = pd.to_numeric(
            df[feature], errors="coerce"
        ).dropna()

        timing_rows.append({
            "population": name,
            "component": feature,
            "images": len(v),
            "mean_ms": v.mean(),
            "median_ms": v.median(),
            "p95_ms": v.quantile(0.95),
            "maximum_ms": v.max()
        })

timing = pd.DataFrame(timing_rows)

timing.to_csv(
    OUT / "pipeline_timing_summary.csv",
    index=False
)

availability = []

for name, df in diagnostic_populations.items():

    for feature in [
        "anatomy_available",
        "gradcam_available",
        "localization_available",
        "detector_consensus_available",
        "cam_detector_available"
    ]:

        values = boolean(
            df[feature],
            allow_missing=True
        )

        availability.append({
            "population": name,
            "feature": feature,
            "images": len(df),
            "available": int(values.eq(True).sum()),
            "unavailable": int(values.eq(False).sum()),
            "missing": int(values.isna().sum())
        })

pd.DataFrame(availability).to_csv(
    OUT / "component_evidence_availability.csv",
    index=False
)

print("[7/9] Timing and availability complete")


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


# 01. Three-component intersection matrix.

p = patterns[
    patterns["population"] == "POOLED804"
].sort_values("images", ascending=False)

x = np.arange(len(p))

fig = plt.figure(figsize=(10, 6))

gs = fig.add_gridspec(
    2, 1,
    height_ratios=[3, 1],
    hspace=0.05
)

ax = fig.add_subplot(gs[0])
mx = fig.add_subplot(gs[1], sharex=ax)

ax.bar(x, p["images"])

for i, n in enumerate(p["images"]):
    ax.text(i, n + 2, str(n), ha="center")

ax.set_ylabel("Fracture images")

ax.set_title(
    "Classifier, detector and Grad-CAM success intersections"
)

ax.tick_params(labelbottom=False)

for i, (_, row) in enumerate(p.iterrows()):

    active = []

    for y, col in enumerate([
        "classifier", "detector", "gradcam"
    ]):

        state = bool(row[col])

        mx.scatter(
            i, y,
            s=65,
            c="black" if state else "lightgray"
        )

        if state:
            active.append(y)

    if len(active) > 1:

        mx.plot(
            [i, i],
            [min(active), max(active)],
            c="black"
        )

mx.set_yticks(
    [0, 1, 2],
    ["Classifier", "Detector", "Grad-CAM"]
)

mx.set_xticks([])
mx.invert_yaxis()

save(fig, "01_component_intersections")


# 02. Detector-CAM complementarity.

fig, ax = plt.subplots(figsize=(8, 5))

labels = [
    "Both correct",
    "CAM only",
    "Detector only",
    "Neither"
]

values = [
    pooled["detector_cam_both"],
    pooled["cam_only_localization"],
    pooled["detector_only_localization"],
    pooled["neither_localization"]
]

ax.bar(labels, values)

ax.set_ylabel("Fracture images")
ax.set_title("Detector and CAM_A complementarity")

save(fig, "02_detector_cam_complementarity")


# 03. Localization oracle.

s = summary[
    summary["population"].isin([
        "TEST289", "TEST515", "POOLED804"
    ])
].copy()

for col in [
    "detector_hits", "cam_hits",
    "localization_oracle_hits"
]:

    s[col] = (
        s[col] / s["positive_images"] * 100
    )

fig, ax = plt.subplots(figsize=(8, 5))

s.set_index("population")[[
    "detector_hits",
    "cam_hits",
    "localization_oracle_hits"
]].plot.bar(ax=ax)

ax.set_ylabel("Localization success (%)")
ax.set_title("Observed localization and theoretical oracle")
ax.tick_params(axis="x", rotation=0)

save(fig, "03_localization_oracle")


# 04. Classifier false negatives.

s = fn_rows[
    fn_rows["population"] == "POOLED804"
].copy()

fig, ax = plt.subplots(figsize=(8, 5))

ax.barh(
    s["method"],
    s["localization_rate"] * 100
)

ax.set_xlabel("Localized classifier FN cases (%)")
ax.set_title("Localization of classifier false negatives")

save(fig, "04_false_negative_localization")


# 05. Classification probability by outcome.

fig, ax = plt.subplots(figsize=(8, 5))

labels = []
values = []

for outcome in ["TN", "TP", "FP", "FN"]:

    v = base.loc[
        base["outcome"] == outcome,
        "fracture_probability"
    ].dropna()

    if len(v):
        labels.append(outcome)
        values.append(v)

ax.boxplot(values)

ax.set_xticks(
    range(1, len(labels) + 1), labels
)

ax.axhline(
    0.56, linestyle="--",
    label="Frozen threshold"
)

ax.set_ylabel("Fracture probability")
ax.set_title("Classification probability by outcome")
ax.legend()

save(fig, "05_probability_by_outcome")


# 06. Classifier probability dispersion.

fig, ax = plt.subplots(figsize=(8, 5))

ax.boxplot([
    base.loc[
        ~base["error"],
        "classifier_probability_std"
    ].dropna(),

    base.loc[
        base["error"],
        "classifier_probability_std"
    ].dropna()
])

ax.set_xticks(
    [1, 2],
    ["Correct", "Incorrect"]
)

ax.set_ylabel("Classifier probability standard deviation")
ax.set_title("Classifier dispersion and diagnostic outcome")

save(fig, "06_classifier_dispersion")


# 07. Classification margin and error rate.

s = diagnostic[
    (diagnostic["population"] == "TEST1016")
    & (diagnostic["feature"] == "absolute_margin")
]

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    s["level"],
    s["error_rate"] * 100
)

ax.set_xlabel("Distance from frozen threshold")
ax.set_ylabel("Error rate (%)")
ax.set_title("Classification margin and error rate")

save(fig, "07_margin_error_relationship")


# 08. Model disagreement and error rate.

s = diagnostic[
    (diagnostic["population"] == "TEST1016")
    & (diagnostic["feature"] == "model_disagreement")
]

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    s["level"],
    s["error_rate"] * 100
)

ax.set_ylabel("Error rate (%)")
ax.set_title("Model disagreement and diagnostic error")
ax.tick_params(axis="x", rotation=20)

save(fig, "08_disagreement_error_relationship")


# 09. Paired bootstrap forest plot.

s = boot[
    boot["population"] == "POOLED804"
].copy()

y = np.arange(len(s))

fig, ax = plt.subplots(figsize=(9, 5))

ax.hlines(
    y,
    s["ci95_low"] * 100,
    s["ci95_high"] * 100
)

ax.scatter(
    s["difference"] * 100,
    y
)

ax.axvline(0, linestyle="--")

ax.set_yticks(y, s["comparison"])

ax.set_xlabel("Difference (percentage points)")
ax.set_title("Paired localization bootstrap intervals")

save(fig, "09_paired_bootstrap")


# 10. Pipeline computational cost.

s = timing[
    (timing["population"] == "TEST1016")
    & timing["component"].isin(
        timing_features[:5]
    )
]

fig, ax = plt.subplots(figsize=(8, 5))

ax.barh(
    s["component"],
    s["mean_ms"]
)

ax.set_xlabel("Mean execution time (ms)")
ax.set_title("Fusion V6 component computational cost")

save(fig, "10_pipeline_latency")


# 11. Source-specific complementarity.

s = pd.DataFrame(source_summary)

s["label"] = (
    s["population"] + " / " + s["source"]
)

s["detector_rate"] = (
    s["detector_hits"] / s["positive_images"]
)

s["cam_rate"] = (
    s["cam_hits"] / s["positive_images"]
)

fig, ax = plt.subplots(figsize=(10, 6))

s.set_index("label")[[
    "detector_rate",
    "cam_rate",
    "localization_oracle_rate"
]].mul(100).plot.barh(ax=ax)

ax.set_xlabel("Localization success (%)")
ax.set_title("Source-specific component complementarity")

save(fig, "11_source_complementarity")

print("[8/9] Scientific figures generated")


# ============================================================
# 9. FINAL INTEGRITY
# ============================================================

after = {
    k: sha(v)
    for k, v in paths.items()
}

assert before == after

pd.DataFrame([
    {
        "input": key,
        "path": str(path),
        "sha256_before": before[key],
        "sha256_after": after[key],
        "unchanged": before[key] == after[key]
    }
    for key, path in paths.items()
]).to_csv(
    OUT / "input_integrity_registry.csv",
    index=False
)

report = {
    "status": "FINAL_FUSION_COMPLEMENTARITY_COMPLETE",
    "diagnostic_images": len(base),
    "localization_images": len(joined),
    "positive_bbox_images": len(positive),
    "bootstrap_iterations": N_BOOT,
    "bootstrap_comparisons": len(boot),
    "original_complementarity_reproduced": True,
    "detector_provenance_mixed": True,
    "oracle_is_theoretical": True,
    "confidence_intervals_adjusted": False,
    "zone_ablation_completed": False,
    "new_inference": False,
    "new_training": False,
    "new_optimization": False,
    "model_selection_changed": False,
    "original_inputs_unchanged": True,
    "png_figures": len(list(FIG.glob("*.png"))),
    "pdf_figures": len(list(FIG.glob("*.pdf"))),
    "runtime_seconds": round(
        time.perf_counter() - START, 3
    )
}

(OUT / "final_complementarity_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("[9/9] Original inputs unchanged: PASS")

print("\n[THREE-COMPONENT INTERSECTIONS]")

print(
    patterns.loc[
        patterns["population"] == "POOLED804",
        ["combination", "images"]
    ].to_string(index=False)
)

print("\n[POOLED804 COMPLEMENTARITY]")

for key in [
    "positive_images",
    "classifier_hits",
    "detector_hits",
    "cam_hits",
    "all_three_success",
    "all_three_fail",
    "classifier_false_negatives",
    "fn_with_detector_hit",
    "fn_with_cam_hit",
    "fn_with_either_localizer",
    "fn_with_both_localizers",
    "localization_oracle_hits"
]:

    print(f"{key}: {pooled[key]}")

print("\n[BOOTSTRAP - POOLED804]")

print(
    boot.loc[
        boot["population"] == "POOLED804",
        [
            "comparison",
            "difference",
            "ci95_low",
            "ci95_high"
        ]
    ].round(5).to_string(index=False)
)

print("\n[FINAL REPORT]")

for key, value in report.items():
    print(f"{key}: {value}")

print("\nOutput:", OUT)

