import json
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

EXP = Path(__file__).resolve().parent

GRAD = EXP / "results/gradcam_mix_v1"
VAL = GRAD / "validation_final"
INF = GRAD / "inference"

OUT = GRAD / "individual_analysis"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("GRAD-CAM MIX - INDIVIDUAL MODEL AND LAYER ANALYSIS")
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
# Verify frozen validation and inference.
# ==================================================

lock_path = VAL / "_FROZEN.json"
lock = read_json(lock_path)

report_path = INF / "inference_report_positive.json"
inference = read_json(report_path)

assert lock["status"] == "FROZEN"

assert inference["status"] == (
    "GRADCAM_INFERENCE_COMPLETE"
)

assert inference["completed_jobs"] == 5039
assert inference["saved_cam_maps"] == 75585

assert inference["validation_lock_sha256"] == (
    sha256_file(lock_path)
)

assert inference["core_sha256"] == sha256_file(
    EXP / "gradcam_mix_core.py"
)

assert inference["metrics_sha256"] == sha256_file(
    EXP / "gradcam_mix_metrics.py"
)

metrics_path = INF / "cam_metrics_positive.csv"

metrics = pd.read_csv(
    metrics_path,
    dtype={"sha256": str}
)

completed = pd.read_csv(
    INF / "completed_jobs_positive.csv",
    dtype={"sha256": str}
)

assert len(metrics) == 75585
assert len(completed) == 5039

assert metrics.model_id.nunique() == 37

assert not metrics.duplicated([
    "model_id",
    "sha256",
    "layer",
    "method"
]).any()

assert metrics.groupby("job_id").size().eq(15).all()
assert metrics.label.eq(1).all()

assert metrics.top1_hit.le(metrics.top3_hit).all()
assert metrics.top3_hit.le(metrics.top5_hit).all()

print("Inference integrity: PASS")


# ==================================================
# Probability reproduction audit.
# ==================================================

meta = []

for path in sorted(
    (INF / "metadata").glob("*.json")
):

    item = read_json(path)

    if item["status"] != "COMPLETE":
        continue

    if int(item["label"]) != 1:
        continue

    meta.append({

        "job_id": item["job_id"],

        "model_id": item["model_id"],

        "sha256": item["sha256"],

        "reference_probability":
            item["reference_probability"],

        "cam_probability":
            item["probability"],

        "difference":
            item["probability_difference"]
    })

prob = pd.DataFrame(meta)

assert len(prob) == 5039
assert prob.job_id.is_unique

prob["decision_change_050"] = (

    prob.reference_probability.ge(0.5)

    != prob.cam_probability.ge(0.5)
)

prob["above_1e5"] = prob.difference.gt(1e-5)
prob["above_1e4"] = prob.difference.gt(1e-4)
prob["above_1e3"] = prob.difference.gt(1e-3)
prob["above_1e2"] = prob.difference.gt(1e-2)

prob.to_csv(

    OUT / "probability_reproduction_cases.csv",

    index=False,

    encoding="utf-8-sig"
)

prob_summary = prob.groupby("model_id").agg(

    checks=("job_id", "size"),

    mean_difference=("difference", "mean"),

    max_difference=("difference", "max"),

    above_1e5=("above_1e5", "sum"),

    above_1e3=("above_1e3", "sum"),

    above_1e2=("above_1e2", "sum"),

    decision_changes_050=(
        "decision_change_050", "sum"
    )

).reset_index().sort_values(

    "max_difference",
    ascending=False
)

prob_summary.to_csv(

    OUT / "probability_reproduction_by_model.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nPROBABILITY REPRODUCTION AUDIT")

print(
    prob_summary.head(10)
    .round(8)
    .to_string(index=False)
)

print(
    "Total individual decision changes at 0.50:",
    int(prob.decision_change_050.sum())
)


# ==================================================
# Cohort-specific individual configurations.
# ==================================================

cohort_frames = {}
rankings = []

for name in [

    "ALL_MODELS",

    "MODERN_COMMON",

    "V4_EXTENDED",

    "V5_EXTENDED"
]:

    entry = lock["cohorts"][name]

    path = Path(entry["path"])

    assert sha256_file(path) == entry["sha256"]

    valid = pd.read_csv(
        path,
        dtype={"sha256": str}
    )

    positive = valid[
        valid.label.eq(1)
    ].copy()

    frame = metrics[

        metrics.sha256.isin(positive.sha256)

        & metrics.model_id.isin(entry["models"])

    ].copy()

    expected = (

        len(positive)

        * len(entry["models"])

        * 15
    )

    assert len(frame) == expected, name

    frame = frame.merge(

        positive[[
            "sha256",
            "cam_fold",
            "global_patient_group"
        ]],

        on="sha256",

        validate="many_to_one"
    )

    cohort_frames[name] = frame

    ranking = frame.groupby([

        "model_id",

        "architecture",

        "layer",

        "method"

    ]).agg(

        images=("sha256", "size"),

        top1=("top1_hit", "mean"),

        top3=("top3_hit", "mean"),

        top5=("top5_hit", "mean"),

        energy_inside=(
            "energy_inside_gt", "mean"
        ),

        energy_enrichment=(
            "energy_enrichment", "mean"
        ),

        distance_to_gt=(
            "distance_to_gt", "mean"
        ),

        distance_defined=(
            "distance_to_gt", "count"
        ),

        pixel_ap=("pixel_ap", "mean"),

        anatomy_energy=(
            "anatomy_energy", "mean"
        ),

        empty_rate=("empty_map", "mean")

    ).reset_index()

    assert ranking.images.eq(len(positive)).all()

    ranking["cohort"] = name

    ranking["top1_pct"] = ranking.top1 * 100
    ranking["top3_pct"] = ranking.top3 * 100
    ranking["top5_pct"] = ranking.top5 * 100

    ranking = ranking.sort_values(

        ["top1", "top3", "pixel_ap"],

        ascending=False
    ).reset_index(drop=True)

    ranking["rank"] = np.arange(
        1, len(ranking) + 1
    )

    ranking.to_csv(

        OUT / f"{name}_individual_ranking.csv",

        index=False,

        encoding="utf-8-sig"
    )

    rankings.append(ranking)

    print("\n" + "=" * 90)

    print(

        name,

        "| images:", len(positive),

        "| configurations:", len(ranking)
    )

    print("=" * 90)

    print(

        ranking[[

            "rank",
            "model_id",
            "layer",
            "method",
            "top1_pct",
            "top3_pct",
            "top5_pct",
            "pixel_ap"

        ]].head(10).round(4).to_string(index=False)
    )


all_rankings = pd.concat(
    rankings,
    ignore_index=True
)

all_rankings.to_csv(

    OUT / "all_cohort_individual_rankings.csv",

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# Primary MODERN_COMMON comparisons.
# ==================================================

primary = cohort_frames["MODERN_COMMON"]

assert primary.sha256.nunique() == 46

assert primary.model_id.nunique() == 20

assert len(primary) == 46 * 20 * 15

primary_rank = all_rankings[

    all_rankings.cohort.eq("MODERN_COMMON")

].copy()

best_architecture = (

    primary_rank.sort_values(

        ["top1", "top3", "pixel_ap"],

        ascending=False

    ).groupby("architecture", sort=False)

    .head(1)
)

print("\nBEST CONFIGURATION PER ARCHITECTURE")

print(

    best_architecture[[

        "architecture",
        "model_id",
        "layer",
        "method",
        "top1_pct",
        "top3_pct",
        "top5_pct",
        "pixel_ap"

    ]].round(4).to_string(index=False)
)

best_architecture.to_csv(

    OUT / "modern_best_per_architecture.csv",

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# Method and layer comparisons.
# ==================================================

method_summary = primary.groupby("method").agg(

    maps=("job_id", "size"),

    top1=("top1_hit", "mean"),

    top3=("top3_hit", "mean"),

    top5=("top5_hit", "mean"),

    energy_inside=("energy_inside_gt", "mean"),

    pixel_ap=("pixel_ap", "mean"),

    empty_rate=("empty_map", "mean")

).reset_index().sort_values(

    "top1", ascending=False
)

method_summary.to_csv(

    OUT / "modern_cam_method_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nMODERN COMMON - METHOD COMPARISON")

print(
    method_summary.round(6).to_string(index=False)
)

layer_summary = primary.groupby("layer").agg(

    maps=("job_id", "size"),

    top1=("top1_hit", "mean"),

    top3=("top3_hit", "mean"),

    top5=("top5_hit", "mean"),

    energy_inside=("energy_inside_gt", "mean"),

    pixel_ap=("pixel_ap", "mean"),

    empty_rate=("empty_map", "mean")

).reset_index().sort_values(

    "top1", ascending=False
)

layer_summary.to_csv(

    OUT / "modern_layer_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nMODERN COMMON - LAYER COMPARISON")

print(
    layer_summary.round(6).to_string(index=False)
)

architecture_methods = primary.groupby([

    "architecture",

    "method",

    "layer"

]).agg(

    maps=("job_id", "size"),

    top1=("top1_hit", "mean"),

    top3=("top3_hit", "mean"),

    top5=("top5_hit", "mean"),

    pixel_ap=("pixel_ap", "mean"),

    energy_inside=("energy_inside_gt", "mean"),

    empty_rate=("empty_map", "mean")

).reset_index()

architecture_methods.to_csv(

    OUT / "modern_architecture_method_layer.csv",

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# Fixed best configuration per model.
#
# Exploratory results on the same VALID cohort.
# Not an independent evaluation.
# ==================================================

best_models = primary_rank.sort_values(

    ["top1", "top3", "pixel_ap"],

    ascending=False

).groupby(

    "model_id", sort=False

).head(1)

assert len(best_models) == 20

print("\nMODERN COMMON - BEST CONFIGURATION PER MODEL")

print(

    best_models[[

        "model_id",
        "layer",
        "method",
        "top1_pct",
        "top3_pct",
        "top5_pct",
        "pixel_ap"

    ]].round(4).to_string(index=False)
)

best_models.to_csv(

    OUT / "modern_best_per_model.csv",

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# Oracle complementarity.
#
# Oracle uses GT and cannot be deployed.
# ==================================================

oracle_records = []

for name, frame in cohort_frames.items():

    configurations = frame.groupby([

        "model_id",

        "layer",

        "method"

    ]).ngroups

    per_image = frame.groupby("sha256").agg(

        oracle_top1=("top1_hit", "max"),

        oracle_top3=("top3_hit", "max"),

        oracle_top5=("top5_hit", "max"),

        oracle_energy=("energy_inside_gt", "max"),

        oracle_pixel_ap=("pixel_ap", "max")

    ).reset_index()

    oracle_records.append({

        "cohort": name,

        "images": len(per_image),

        "configurations": configurations,

        "oracle_top1": per_image.oracle_top1.mean(),

        "oracle_top3": per_image.oracle_top3.mean(),

        "oracle_top5": per_image.oracle_top5.mean(),

        "oracle_energy": per_image.oracle_energy.mean(),

        "oracle_pixel_ap": per_image.oracle_pixel_ap.mean()
    })

oracle = pd.DataFrame(oracle_records)

oracle.to_csv(

    OUT / "individual_cam_oracle.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nINDIVIDUAL CAM ORACLE POTENTIAL")

print(
    oracle.round(6).to_string(index=False)
)


# ==================================================
# Source-specific primary analysis.
# ==================================================

source_results = primary.groupby([

    "source",

    "model_id",

    "layer",

    "method"

]).agg(

    images=("sha256", "size"),

    top1=("top1_hit", "mean"),

    top3=("top3_hit", "mean"),

    top5=("top5_hit", "mean"),

    pixel_ap=("pixel_ap", "mean"),

    energy_inside=("energy_inside_gt", "mean")

).reset_index()

source_results.to_csv(

    OUT / "modern_source_specific_results.csv",

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# Figures.
# ==================================================

fig, ax = plt.subplots(figsize=(11, 6))

x = np.arange(len(method_summary))

width = 0.25

for i, metric in enumerate([

    "top1", "top3", "top5"

]):

    ax.bar(

        x + (i - 1) * width,

        method_summary[metric] * 100,

        width,

        label=metric.upper()
    )

ax.set_xticks(x)

ax.set_xticklabels(

    method_summary.method,

    rotation=15,

    ha="right"
)

ax.set_ylabel("Pointing accuracy (%)")

ax.set_title(

    "CAM method comparison - common validation cohort"
)

ax.legend()

ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(

    OUT / "modern_cam_method_comparison.png",

    dpi=300,

    bbox_inches="tight"
)

fig.savefig(

    OUT / "modern_cam_method_comparison.svg",

    bbox_inches="tight"
)

plt.close(fig)


fig, ax = plt.subplots(figsize=(11, 8))

plot = best_models.sort_values("top1")

labels = [

    f"{r.model_id} | {r.layer} | {r.method}"

    for r in plot.itertuples()
]

ax.barh(

    labels,

    plot.top1 * 100
)

ax.set_xlabel("Top-1 pointing accuracy (%)")

ax.set_title(

    "Best exploratory CAM configuration per model"
)

ax.grid(axis="x", alpha=0.25)

fig.tight_layout()

fig.savefig(

    OUT / "modern_best_model_configurations.png",

    dpi=300,

    bbox_inches="tight"
)

fig.savefig(

    OUT / "modern_best_model_configurations.svg",

    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# Final summary.
# ==================================================

best = primary_rank.iloc[0]

report = {

    "status": "GRADCAM_INDIVIDUAL_ANALYSIS_COMPLETE",

    "classifier_models": 37,

    "architectures": 5,

    "individual_configurations": 555,

    "cohorts_analyzed": 4,

    "primary_cohort": "MODERN_COMMON",

    "primary_positive_images": 46,

    "primary_configurations": len(primary_rank),

    "primary_best_model": str(best.model_id),

    "primary_best_layer": str(best.layer),

    "primary_best_method": str(best.method),

    "primary_best_top1": float(best.top1),

    "primary_best_top3": float(best.top3),

    "primary_best_top5": float(best.top5),

    "primary_best_pixel_ap": float(best.pixel_ap),

    "maximum_probability_difference":

        float(prob.difference.max()),

    "probability_differences_above_1e3":

        int(prob.above_1e3.sum()),

    "probability_differences_above_1e2":

        int(prob.above_1e2.sum()),

    "individual_decision_changes_at_050":

        int(prob.decision_change_050.sum()),

    "ranking_scope": "EXPLORATORY_VALID_ONLY",

    "independent_evaluation": False,

    "oracle_uses_ground_truth": True,

    "test_images_used": False,

    "model_weights_modified": False,

    "new_gpu_inference": False,

    "gradcam_component_frozen": False,

    "validation_lock_sha256":

        sha256_file(lock_path),

    "input_metrics_sha256":

        sha256_file(metrics_path)
}

(OUT / "individual_analysis_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

