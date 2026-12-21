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

OUT = C / "comprehensive_error_analysis"
FIG = OUT / "figures"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

ZONES = ["Distal", "Proximal", "Shaft"]
THRESHOLD = 0.56

print("=" * 70)
print("FUSION V6 - COMPREHENSIVE ERROR ANALYSIS")
print("=" * 70)


# ============================================================
# 1. INPUT INTEGRITY
# ============================================================

paths = {
    "base":
        C / "fusion_v6_test1016_components.csv",

    "complementarity":
        C / "fusion_complementarity_final/"
        "positive_case_complementarity.csv",

    "detector":
        C / "detector_final_comprehensive/"
        "all_detector_case_metrics.csv",

    "zone":
        C / "zone_final_comprehensive/"
        "test501_all_zone_predictions.csv",

    "zone_features":
        C / "zone_final_comprehensive/"
        "test501_reconstructed_zone_features.csv",

    "final_class_errors":
        R / "TEST501/all_final_class_errors.csv",

    "lock":
        P / "results/fusion_v6/final_component/"
        "fusion_v6_FROZEN.json"
}


def sha(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


before = {
    name: sha(path)
    for name, path in paths.items()
}

assert before["lock"] == (
    "8f3071e3c20c5986842101ad81cd50c7d3102152d73abb6ad9c2adc6422937d1"
)


def as_bool(series):

    values = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": True,
            "false": False,
            "1": True,
            "0": False,
            "1.0": True,
            "0.0": False
        })
    )

    return values.astype("boolean")


base = pd.read_csv(
    paths["base"],
    low_memory=False
)

assert len(base) == 1016
assert base["sha256"].is_unique

for col in [
    "gt_fracture",
    "pred_fracture",
    "anatomy_available",
    "localization_available",
    "gradcam_available",
    "bbox_reference_available"
]:

    base[col] = as_bool(base[col])

    assert base[col].notna().all()

assert base["outcome"].value_counts().to_dict() == {
    "TN": 475,
    "TP": 358,
    "FP": 117,
    "FN": 66
}

base["diagnostic_error"] = (
    base["outcome"].isin(["FN", "FP"])
)

base["absolute_margin"] = (
    base["fracture_probability"] - THRESHOLD
).abs()

print("[1/10] Input integrity and TEST1016: PASS")


# ============================================================
# 2. INDIVIDUAL CLASSIFIER ERROR ANALYSIS
# ============================================================

prob_cols = sorted([
    c for c in base.columns
    if c.startswith("prob_V4_")
    or c.startswith("prob_V5_")
])

assert len(prob_cols) == 8

assert base[prob_cols].notna().all().all()

gt = base["gt_fracture"].to_numpy(dtype=bool)

model_rows = []

for col in prob_cols:

    name = col.removeprefix("prob_")

    decision = base[col] >= THRESHOLD

    correct = decision.to_numpy() == gt

    base["correct_" + name] = correct

    for outcome, part in base.groupby("outcome"):

        values = part["correct_" + name]

        model_rows.append({
            "model": name,
            "outcome": outcome,
            "images": len(part),
            "correct": int(values.sum()),
            "incorrect": int((~values).sum()),
            "accuracy": values.mean()
        })

correct_cols = [
    "correct_" + c.removeprefix("prob_")
    for c in prob_cols
]

v4_cols = [
    c for c in correct_cols
    if c.startswith("correct_V4_")
]

v5_cols = [
    c for c in correct_cols
    if c.startswith("correct_V5_")
]

base["individual_correct_count"] = (
    base[correct_cols].sum(axis=1)
)

base["v4_correct_count"] = (
    base[v4_cols].sum(axis=1)
)

base["v5_correct_count"] = (
    base[v5_cols].sum(axis=1)
)

base["any_individual_correct"] = (
    base["individual_correct_count"] > 0
)

base["all_individual_wrong"] = (
    base["individual_correct_count"] == 0
)

base["all_individual_correct"] = (
    base["individual_correct_count"] == 8
)

base["classifier_error_pattern"] = np.select(
    [
        ~base["diagnostic_error"],
        base["all_individual_wrong"],
        (base["v4_correct_count"] > 0)
        & (base["v5_correct_count"] > 0),
        base["v4_correct_count"] > 0,
        base["v5_correct_count"] > 0
    ],
    [
        "MIX_CORRECT",
        "ALL_8_INDIVIDUALS_WRONG",
        "V4_AND_V5_CONTAIN_CORRECT",
        "ONLY_V4_CONTAINS_CORRECT",
        "ONLY_V5_CONTAINS_CORRECT"
    ],
    default="UNRESOLVED"
)

model_summary = pd.DataFrame(model_rows)

model_summary.to_csv(
    OUT / "individual_classifier_outcome_metrics.csv",
    index=False
)

print("[2/10] Eight individual classifiers analyzed")


# ============================================================
# 3. COMPONENT COMPLEMENTARITY MERGE
# ============================================================

comp = pd.read_csv(
    paths["complementarity"],
    low_memory=False
)

assert len(comp) == 318
assert comp["sha256"].is_unique
assert set(comp["sha256"]).issubset(base["sha256"])

comp_cols = [
    "sha256",
    "component_detector_iou",
    "detector_hit",
    "detector_hit75",
    "detector_top3_hit",
    "detector_top5_hit",
    "detector_oracle_hit",
    "cam_hit",
    "cam_top3_hit",
    "cam_top5_hit",
    "pixel_ap",
    "energy_inside_gt",
    "distance_to_gt",
    "detector_provenance",
    "combination"
]

base = base.merge(
    comp[comp_cols],
    on="sha256",
    how="left",
    validate="one_to_one"
)

for col in [
    "detector_hit",
    "detector_hit75",
    "detector_top3_hit",
    "detector_top5_hit",
    "detector_oracle_hit",
    "cam_hit",
    "cam_top3_hit",
    "cam_top5_hit"
]:

    base[col] = as_bool(base[col])

base["localization_reference_evaluated"] = (
    base["sha256"].isin(comp["sha256"])
)

assert base["localization_reference_evaluated"].sum() == 318

annotated = base[
    base["localization_reference_evaluated"]
]

assert annotated["gt_fracture"].all()

assert annotated[
    ["detector_hit", "cam_hit"]
].notna().all().all()

print("[3/10] Localization references merged: 318")


# ============================================================
# 4. ANATOMICAL ZONE MERGE
# ============================================================

zone = pd.read_csv(paths["zone"])

zone = zone[
    zone["method"] == "Z08_FULL_EQUAL"
].copy()

assert len(zone) == 501
assert zone["sha256"].is_unique

zone = zone[[
    "sha256",
    "gt_zone",
    "predicted_zone",
    "zone_correct",
    "zone_returned",
    "end_to_end_correct"
]].rename(columns={
    "gt_zone": "z08_reference_zone",
    "predicted_zone": "z08_internal_zone",
    "zone_correct": "z08_zone_correct",
    "zone_returned": "z08_zone_returned",
    "end_to_end_correct": "z08_end_to_end_correct"
})

base = base.merge(
    zone,
    on="sha256",
    how="left",
    validate="one_to_one"
)

for col in [
    "z08_zone_correct",
    "z08_zone_returned",
    "z08_end_to_end_correct"
]:

    base[col] = as_bool(base[col])

base["anatomical_reference_evaluated"] = (
    base["z08_reference_zone"].isin(ZONES)
)

assert base["anatomical_reference_evaluated"].sum() == 169

z = base[
    base["anatomical_reference_evaluated"]
]

assert (
    z["gt_zone"] == z["z08_reference_zone"]
).all()

assert z["gt_fracture"].all()

zf = pd.read_csv(paths["zone_features"])

assert len(zf) == 501
assert zf["sha256"].is_unique

feature_cols = [
    "bbox_fraction_available",
    "distance_support_available",
    "cam_a_top1_inside_available",
    "cam_a_global_energy_available",
    "center_inside_available"
]

base = base.merge(
    zf[["sha256"] + feature_cols],
    on="sha256",
    how="left",
    validate="one_to_one"
)

for col in feature_cols:

    base[col] = as_bool(base[col])

print("[4/10] Anatomical references merged: 169")


# ============================================================
# 5. DETECTOR METHOD ERROR PATTERNS
# ============================================================

det = pd.read_csv(paths["detector"])

assert len(det) == 7236
assert det["method"].nunique() == 9
assert det["sha256"].nunique() == 804

assert not det.duplicated(
    ["sha256", "method"]
).any()

det["top1_hit50"] = as_bool(
    det["top1_hit50"]
)

det = det.merge(
    base[["sha256", "outcome", "gt_fracture"]],
    on="sha256",
    validate="many_to_one"
)

det_positive = det[
    det["gt_fracture"]
].copy()

assert det_positive["sha256"].nunique() == 318

det_summary = (
    det_positive.groupby(
        ["method", "outcome"]
    ).agg(
        images=("sha256", "size"),
        mean_iou=("top1_iou", "mean"),
        hit50=("top1_hit50", "mean")
    ).reset_index()
)

det_summary.to_csv(
    OUT / "detector_diagnostic_outcome_metrics.csv",
    index=False
)

det_pivot = det_positive.pivot(
    index="sha256",
    columns="method",
    values="top1_hit50"
)

det_pivot.columns = [
    "det_hit50_" + c
    for c in det_pivot.columns
]

base = base.merge(
    det_pivot.reset_index(),
    on="sha256",
    how="left",
    validate="one_to_one"
)

print("[5/10] Nine detector methods analyzed")


# ============================================================
# 6. SOURCE AND DATASET ERROR METRICS
# ============================================================

def diagnostic_metrics(group, df):

    counts = df["outcome"].value_counts()

    tp = int(counts.get("TP", 0))
    tn = int(counts.get("TN", 0))
    fp = int(counts.get("FP", 0))
    fn = int(counts.get("FN", 0))

    def divide(a, b):
        return a / b if b else np.nan

    return {
        "group": group,
        "images": len(df),
        "positive": tp + fn,
        "negative": tn + fp,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "errors": fp + fn,
        "accuracy": divide(tp + tn, len(df)),
        "error_rate": divide(fp + fn, len(df)),
        "sensitivity": divide(tp, tp + fn),
        "specificity": divide(tn, tn + fp),
        "false_negative_rate": divide(fn, tp + fn),
        "false_positive_rate": divide(fp, tn + fp)
    }


source_summary = pd.DataFrame([
    diagnostic_metrics(name, part)
    for name, part in base.groupby("source")
])

dataset_summary = pd.DataFrame([
    diagnostic_metrics(name, part)
    for name, part in base.groupby("evaluation_subset")
])

source_dataset = []

for (dataset, source), part in base.groupby([
    "evaluation_subset", "source"
]):

    result = diagnostic_metrics(source, part)

    result["dataset"] = dataset

    source_dataset.append(result)

source_summary.to_csv(
    OUT / "source_diagnostic_error_metrics.csv",
    index=False
)

dataset_summary.to_csv(
    OUT / "dataset_diagnostic_error_metrics.csv",
    index=False
)

pd.DataFrame(source_dataset).to_csv(
    OUT / "source_dataset_error_metrics.csv",
    index=False
)

zone_summary = []

for name, part in base[
    base["gt_fracture"]
].groupby(
    base["gt_zone"].fillna("Unknown")
):

    zone_summary.append(
        diagnostic_metrics(name, part)
    )

zone_summary = pd.DataFrame(zone_summary)

zone_summary.to_csv(
    OUT / "anatomical_diagnostic_error_metrics.csv",
    index=False
)

print("[6/10] Source, dataset and zone metrics complete")


# ============================================================
# 7. OBSERVED FAILURE TAXONOMY
# ============================================================

def localization_pattern(row):

    if not row["localization_reference_evaluated"]:
        return "NOT_EVALUABLE"

    d = bool(row["detector_hit"])
    g = bool(row["cam_hit"])

    if d and g:
        return "DETECTOR_AND_CAM_HIT"

    if d:
        return "DETECTOR_ONLY_HIT"

    if g:
        return "CAM_ONLY_HIT"

    return "NEITHER_HIT"


def zone_pattern(row):

    if not row["anatomical_reference_evaluated"]:
        return "NOT_EVALUABLE"

    if bool(row["z08_zone_correct"]):
        return "ZONE_CORRECT"

    if not bool(row["z08_zone_returned"]):
        return "ZONE_UNCERTAIN"

    return "ZONE_WRONG"


base["localization_pattern"] = base.apply(
    localization_pattern,
    axis=1
)

base["zone_pattern"] = base.apply(
    zone_pattern,
    axis=1
)

base["pipeline_observed_failure"] = np.select(
    [
        base["outcome"] == "FN",
        base["outcome"] == "FP",
        (base["outcome"] == "TP")
        & base["anatomical_reference_evaluated"]
        & base["z08_zone_correct"].eq(False).fillna(False),
        (base["outcome"] == "TP")
        & base["anatomical_reference_evaluated"],
        base["outcome"] == "TP",
        base["outcome"] == "TN"
    ],
    [
        "DIAGNOSTIC_FALSE_NEGATIVE",
        "DIAGNOSTIC_FALSE_POSITIVE",
        "TP_WITH_ZONE_ERROR",
        "TP_WITH_CORRECT_ZONE",
        "TP_ZONE_NOT_EVALUABLE",
        "TRUE_NEGATIVE"
    ],
    default="UNRESOLVED"
)

errors = base[
    base["diagnostic_error"]
].copy()

fn = base[base["outcome"] == "FN"].copy()
fp = base[base["outcome"] == "FP"].copy()

assert len(errors) == 183
assert len(fn) == 66
assert len(fp) == 117

assert fn["any_individual_correct"].sum() == 30
assert fp["any_individual_correct"].sum() == 96

assert fn["localization_reference_evaluated"].sum() == 33
assert fn["anatomical_reference_evaluated"].sum() == 46

assert fn["z08_zone_correct"].sum() == 34

taxonomy = (
    base.groupby([
        "outcome",
        "classifier_error_pattern",
        "localization_pattern",
        "zone_pattern"
    ], dropna=False)
    .size()
    .rename("images")
    .reset_index()
)

taxonomy.to_csv(
    OUT / "observed_error_taxonomy.csv",
    index=False
)

pd.crosstab(
    base["outcome"],
    base["classifier_error_pattern"]
).to_csv(
    OUT / "classifier_error_patterns.csv"
)

pd.crosstab(
    base["outcome"],
    base["localization_pattern"]
).to_csv(
    OUT / "localization_error_patterns.csv"
)

pd.crosstab(
    base["outcome"],
    base["zone_pattern"]
).to_csv(
    OUT / "anatomical_error_patterns.csv"
)

final_errors = pd.read_csv(
    paths["final_class_errors"]
)

test501 = base[
    base["z08_reference_zone"].notna()
]

reproduced_errors = test501[
    test501["z08_end_to_end_correct"].eq(False)
]

assert len(reproduced_errors) == 182

assert set(reproduced_errors["sha256"]) == set(
    final_errors["sha256"]
)

print("[7/10] Error taxonomy and original errors: PASS")


# ============================================================
# 8. CONFIDENCE AND DISAGREEMENT
# ============================================================

continuous_cols = [
    "fracture_probability",
    "absolute_margin",
    "classifier_probability_std",
    "classifier_probability_range",
    "model_disagreement",
    "detection_confidence",
    "zone_confidence",
    "zone_margin"
]

continuous_rows = []

for outcome, part in base.groupby("outcome"):

    for col in continuous_cols:

        x = pd.to_numeric(
            part[col], errors="coerce"
        ).dropna()

        continuous_rows.append({
            "outcome": outcome,
            "feature": col,
            "available": len(x),
            "mean": x.mean(),
            "median": x.median(),
            "q25": x.quantile(0.25),
            "q75": x.quantile(0.75)
        })

pd.DataFrame(continuous_rows).to_csv(
    OUT / "continuous_evidence_by_outcome.csv",
    index=False
)

base["margin_group"] = pd.cut(
    base["absolute_margin"],
    [-1, 0.05, 0.10, 0.20, 1.01]
)

margin_summary = (
    base.groupby(
        "margin_group", observed=True
    ).agg(
        images=("sha256", "size"),
        errors=("diagnostic_error", "sum"),
        error_rate=("diagnostic_error", "mean")
    ).reset_index()
)

margin_summary.to_csv(
    OUT / "diagnostic_margin_error_summary.csv",
    index=False
)

base.to_csv(
    OUT / "all_1016_integrated_cases.csv",
    index=False
)

errors.to_csv(
    OUT / "all_183_diagnostic_errors.csv",
    index=False
)

fn.to_csv(
    OUT / "all_66_false_negatives.csv",
    index=False
)

fp.to_csv(
    OUT / "all_117_false_positives.csv",
    index=False
)

reproduced_errors.to_csv(
    OUT / "all_182_test501_final_class_errors.csv",
    index=False
)

print("[8/10] Integrated case registries saved")


# ============================================================
# 9. SCIENTIFIC FIGURES
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})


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


# 01. Diagnostic outcomes.

fig, ax = plt.subplots(figsize=(7, 5))

counts = base["outcome"].value_counts().reindex([
    "TN", "TP", "FN", "FP"
])

ax.bar(counts.index, counts.values)
ax.set_ylabel("Images")
ax.set_title("Fusion V6 diagnostic outcomes")

save(fig, "01_diagnostic_outcomes")


# 02. Errors by source.

fig, ax = plt.subplots(figsize=(8, 5))

source_summary.set_index("group")[[
    "FN", "FP"
]].plot.bar(ax=ax)

ax.set_ylabel("Errors")
ax.set_title("Diagnostic errors by data source")
ax.tick_params(axis="x", rotation=20)

save(fig, "02_source_errors")


# 03. Sensitivity and specificity.

fig, ax = plt.subplots(figsize=(9, 5))

source_summary.set_index("group")[[
    "sensitivity", "specificity"
]].mul(100).plot.bar(ax=ax)

ax.set_ylabel("Performance (%)")
ax.set_ylim(0, 105)
ax.set_title("Source-specific diagnostic performance")
ax.tick_params(axis="x", rotation=20)

save(fig, "03_source_performance")


# 04. Anatomical diagnostic failures.

fig, ax = plt.subplots(figsize=(8, 5))

zone_summary.set_index("group")[[
    "TP", "FN"
]].plot.bar(
    stacked=True,
    ax=ax
)

ax.set_ylabel("Fracture images")
ax.set_title("Diagnostic outcomes by anatomical zone")
ax.tick_params(axis="x", rotation=0)

save(fig, "04_anatomical_diagnostic_errors")


# 05. Individual classifier error matrix.

matrix = model_summary.pivot(
    index="model",
    columns="outcome",
    values="accuracy"
).reindex(columns=["FN", "FP", "TP", "TN"])

fig, ax = plt.subplots(figsize=(8, 6))

im = ax.imshow(
    matrix.to_numpy() * 100,
    vmin=0,
    vmax=100,
    cmap="Blues"
)

for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):

        value = matrix.iloc[i, j] * 100

        ax.text(
            j, i,
            f"{value:.1f}",
            ha="center",
            va="center",
            color="white" if value > 55 else "black"
        )

ax.set_xticks(
    range(len(matrix.columns)),
    matrix.columns
)

ax.set_yticks(
    range(len(matrix.index)),
    matrix.index
)

ax.set_title("Individual classifier accuracy by MIX outcome")

fig.colorbar(im, ax=ax, label="Accuracy (%)")

save(fig, "05_classifier_error_matrix")


# 06. V4 and V5 error complementarity.

fig, ax = plt.subplots(figsize=(10, 5))

pd.crosstab(
    errors["outcome"],
    errors["classifier_error_pattern"]
).plot.bar(
    stacked=True,
    ax=ax
)

ax.set_ylabel("Errors")
ax.set_title("V4 and V5 complementarity in MIX errors")
ax.tick_params(axis="x", rotation=0)

save(fig, "06_classifier_generation_complementarity")


# 07. FN localization complementarity.

part = fn[
    fn["localization_reference_evaluated"]
]

fig, ax = plt.subplots(figsize=(9, 5))

part["localization_pattern"].value_counts().plot.barh(
    ax=ax
)

ax.set_xlabel("False-negative fracture images")
ax.set_title("Localization evidence in classifier FN cases")

save(fig, "07_fn_localization_complementarity")


# 08. Anatomical pipeline decomposition.

part = base[
    base["anatomical_reference_evaluated"]
]

counts = pd.crosstab(
    part["outcome"],
    part["zone_pattern"]
)

fig, ax = plt.subplots(figsize=(8, 5))

counts.plot.bar(
    stacked=True,
    ax=ax
)

ax.set_ylabel("Fracture images")
ax.set_title("Diagnosis and anatomical zone decomposition")
ax.tick_params(axis="x", rotation=0)

save(fig, "08_anatomical_pipeline_decomposition")


# 09. Error concentration.

s = source_summary.sort_values(
    "errors", ascending=False
)

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(s["group"], s["errors"])
ax.set_ylabel("Diagnostic errors")
ax.set_title("Diagnostic error concentration by source")

ax2 = ax.twinx()

ax2.plot(
    s["group"],
    s["errors"].cumsum() / s["errors"].sum() * 100,
    marker="o"
)

ax2.set_ylabel("Cumulative errors (%)")
ax2.set_ylim(0, 105)

save(fig, "09_error_concentration_pareto")


# 10. Model disagreement.

s = (
    base.groupby("model_disagreement")
    ["diagnostic_error"]
    .mean()
)

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    s.index.astype(str),
    s.values * 100
)

ax.set_xlabel("Model disagreement")
ax.set_ylabel("Diagnostic error rate (%)")
ax.set_title("Model disagreement and diagnostic errors")

save(fig, "10_model_disagreement_errors")


# 11. Diagnostic probability distribution.

fig, ax = plt.subplots(figsize=(9, 5))

for outcome in ["TN", "TP", "FN", "FP"]:

    part = base[
        base["outcome"] == outcome
    ]

    ax.hist(
        part["fracture_probability"],
        bins=np.linspace(0, 1, 31),
        density=True,
        histtype="step",
        linewidth=1.6,
        label=outcome
    )

ax.axvline(
    THRESHOLD,
    linestyle="--",
    label="Frozen threshold"
)

ax.set_xlabel("Fracture probability score")
ax.set_ylabel("Density")
ax.set_title("Diagnostic score distribution")
ax.legend()

save(fig, "11_diagnostic_probability_distribution")


# 12. Observed failure taxonomy.

fig, ax = plt.subplots(figsize=(10, 5))

base["pipeline_observed_failure"].value_counts().plot.barh(
    ax=ax
)

ax.set_xlabel("Images")
ax.set_title("Observed pipeline outcomes and failures")

save(fig, "12_observed_failure_taxonomy")

print("[9/10] Scientific figures generated")


# ============================================================
# 10. FINAL INTEGRITY AND REPORT
# ============================================================

after = {
    name: sha(path)
    for name, path in paths.items()
}

assert before == after

assert len(base) == 1016
assert base["sha256"].is_unique

pd.DataFrame([
    {
        "input": name,
        "path": str(path),
        "sha256_before": before[name],
        "sha256_after": after[name],
        "unchanged": before[name] == after[name]
    }
    for name, path in paths.items()
]).to_csv(
    OUT / "input_integrity_registry.csv",
    index=False
)

report = {
    "status": "COMPREHENSIVE_ERROR_ANALYSIS_COMPLETE",
    "images": len(base),
    "diagnostic_errors": len(errors),
    "false_negatives": len(fn),
    "false_positives": len(fp),
    "test501_final_class_errors": len(reproduced_errors),
    "individual_classifiers": len(prob_cols),
    "detector_methods": det["method"].nunique(),
    "bbox_reference_positive_images": 318,
    "zone_reference_positive_images": 169,
    "fn_with_bbox_reference": 33,
    "fn_with_zone_reference": 46,
    "fn_correct_internal_zone": 34,
    "fn_any_individual_classifier_correct": 30,
    "fp_any_individual_classifier_correct": 96,
    "unknown_references_treated_as_failures": False,
    "individual_classifier_threshold": THRESHOLD,
    "visual_cause_review_completed": False,
    "causal_error_attribution_performed": False,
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

(OUT / "comprehensive_error_analysis_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("[10/10] Original inputs unchanged: PASS")

print("\n[CLASSIFIER ERROR PATTERNS]")

print(pd.crosstab(
    errors["classifier_error_pattern"],
    errors["outcome"]
).to_string())

print("\n[FN LOCALIZATION PATTERNS]")

print(
    fn["localization_pattern"]
    .value_counts().to_string()
)

print("\n[FN ANATOMICAL PATTERNS]")

print(
    fn["zone_pattern"]
    .value_counts().to_string()
)

print("\n[OBSERVED PIPELINE FAILURES]")

print(
    base["pipeline_observed_failure"]
    .value_counts().to_string()
)

print("\n[FINAL REPORT]")

for key, value in report.items():
    print(f"{key}: {value}")

print("\nOutput:", OUT)

