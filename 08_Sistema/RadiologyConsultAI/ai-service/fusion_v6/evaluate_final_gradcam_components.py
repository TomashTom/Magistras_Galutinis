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

P = Path(__file__).resolve().parent

R = P / "results/fusion_v6/final_test_evaluation"

OUT = (
    R / "TEST1016/component_analysis"
    / "gradcam_final_comprehensive"
)

FIG = OUT / "figures"

FIG.mkdir(parents=True, exist_ok=True)

LOCK = (
    P / "results/fusion_v6/final_component"
    / "fusion_v6_FROZEN.json"
)

EXPECTED_LOCK = (
    "8f3071e3c20c5986842101ad81cd50c7"
    "d3102152d73abb6ad9c2adc6422937d1"
)

N_BOOT = 5000
SEED = 20261217

METHODS = [
    "CAM_A", "CAM_B", "CAM_C",
    "CAM_D", "CAM_E", "CAM_F", "CAM_G"
]

RAW = [m + "_RAW" for m in METHODS[:5]]

CONTROLS = [
    "ANATOMY_SOFT",
    "ANATOMY_DISTANCE",
    "UNIFORM"
]

MAIN = METHODS + RAW + CONTROLS

METRICS = [
    "top1_hit",
    "top3_hit",
    "top5_hit",
    "top10_hit",
    "pool_oracle_hit",
    "pixel_ap",
    "energy_inside_gt",
    "energy_enrichment",
    "distance_to_gt",
    "distance_to_gt_center",
    "anatomy_energy"
]


def sha(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(lambda: f.read(1024**2), b""):

            h.update(block)

    return h.hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def as_bool(series):

    values = series.astype(str).str.strip().str.lower()

    valid = values.isin([
        "true", "false", "1", "0", "1.0", "0.0"
    ])

    assert valid.all(), values[~valid].unique()

    return values.isin(["true", "1", "1.0"])


outputs = {}


def save(frame, name):

    path = OUT / (name + ".csv")

    frame.to_csv(path, index=False)

    outputs[name] = {
        "path": str(path),
        "sha256": sha(path),
        "rows": len(frame)
    }

    return frame


def figure(name):

    plt.tight_layout()

    for ext in ["png", "pdf"]:

        path = FIG / f"{name}.{ext}"

        plt.savefig(
            path,
            dpi=600,
            bbox_inches="tight"
        )

        outputs[f"{name}_{ext}"] = {
            "path": str(path),
            "sha256": sha(path)
        }

    plt.close()


print("=" * 75)
print("FINAL GRADCAM COMPONENT ANALYSIS")
print("=" * 75)

# ============================================================
# 1. Input integrity
# ============================================================

assert sha(LOCK) == EXPECTED_LOCK

prep_path = OUT / "pooled804_preparation_report.json"

prep = read_json(prep_path)

assert prep["status"] == "POOLED804_GRADCAM_INPUTS_READY"

assert not prep["parameter_optimization"]
assert not prep["test_based_model_selection"]

inputs = {
    Path(path): digest
    for path, digest in prep["input_hashes"].items()
}

data_path = OUT / "pooled804_all_gradcam_case_metrics.csv"

inputs[data_path] = sha(data_path)
inputs[prep_path] = sha(prep_path)
inputs[LOCK] = sha(LOCK)

for path, digest in inputs.items():

    assert sha(path) == digest, path

df = pd.read_csv(data_path)

assert len(df) == 132660
assert df.sha256.nunique() == 804
assert df.method.nunique() == 165

assert not df.duplicated(
    ["sha256", "method"]
).any()

assert df.groupby("method").size().eq(804).all()

for col in [
    "patient_identity_known",
    "classifier_false_negative",
    "anatomy_available"
]:

    df[col] = as_bool(df[col])

for metric in METRICS:

    df[metric] = pd.to_numeric(
        df[metric],
        errors="raise"
    )

pos = df[df.label.eq(1)].copy()

assert len(pos) == 318 * 165

assert pos.groupby("method").size().eq(318).all()

assert pos[
    ["top1_hit", "top3_hit", "top5_hit"]
].notna().all().all()

print("Original input integrity: PASS")
print("165 methods / 804 images: PASS")

# ============================================================
# 2. TEST514 and POOLED803 sensitivity subsets
# ============================================================

original_515_report = read_json(
    R / "TEST515/gradcam_preparation"
    / "test515_gradcam_preparation_report.json"
)

duplicate = original_515_report[
    "known_duplicate_sha256"
]

assert duplicate in set(
    df.loc[
        df.test_dataset.eq("TEST515"),
        "sha256"
    ]
)

populations = {
    "TEST515":
        df[df.test_dataset.eq("TEST515")],

    "TEST514":
        df[
            df.test_dataset.eq("TEST515")
            & df.sha256.ne(duplicate)
        ],

    "TEST289":
        df[df.test_dataset.eq("TEST289")],

    "POOLED804":
        df,

    "POOLED803":
        df[df.sha256.ne(duplicate)]
}

expected = {
    "TEST515": (515, 255),
    "TEST514": (514, 254),
    "TEST289": (289, 63),
    "POOLED804": (804, 318),
    "POOLED803": (803, 317)
}

for name, frame in populations.items():

    n, p = expected[name]

    assert frame.sha256.nunique() == n

    assert frame[
        frame.label.eq(1)
    ].sha256.nunique() == p

    assert frame.groupby("method").size().eq(n).all()

print("Five evaluation populations: PASS")

# ============================================================
# 3. Complete method summaries
# ============================================================

def summarize(frame, keys):

    records = []

    for key, group in frame.groupby(
        keys,
        dropna=False
    ):

        if not isinstance(key, tuple):

            key = (key,)

        row = dict(zip(keys, key))

        row["images"] = group.sha256.nunique()

        row["image_map_rows"] = len(group)

        for metric in METRICS:

            row[metric] = group[metric].mean()

            row[metric + "_valid_n"] = int(
                group[metric].notna().sum()
            )

        records.append(row)

    return pd.DataFrame(records)


summaries = []
sources = []
algorithms = []
models = []
layers = []
interactions = []

for dataset, frame in populations.items():

    positive = frame[frame.label.eq(1)]

    individual = positive[
        positive.family.eq("INDIVIDUAL_MAP")
    ]

    assert individual.method.nunique() == 150

    for keys, target in [
        (["method", "family"], summaries),
        (["source", "method", "family"], sources)
    ]:

        result = summarize(positive, keys)

        result.insert(0, "dataset", dataset)

        target.append(result)

    for keys, target in [
        (["cam_algorithm"], algorithms),
        (["model_id"], models),
        (["layer"], layers),
        (
            ["model_id", "cam_algorithm", "layer"],
            interactions
        )
    ]:

        result = summarize(individual, keys)

        result.insert(0, "dataset", dataset)

        target.append(result)

summary = save(
    pd.concat(summaries, ignore_index=True),
    "complete_gradcam_method_metrics"
)

assert len(summary) == 825

source_summary = save(
    pd.concat(sources, ignore_index=True),
    "source_specific_gradcam_metrics"
)

algorithm_summary = save(
    pd.concat(algorithms, ignore_index=True),
    "individual_cam_algorithm_metrics"
)

model_summary = save(
    pd.concat(models, ignore_index=True),
    "individual_cam_model_metrics"
)

layer_summary = save(
    pd.concat(layers, ignore_index=True),
    "individual_cam_layer_metrics"
)

interaction_summary = save(
    pd.concat(interactions, ignore_index=True),
    "individual_model_algorithm_layer_metrics"
)

print("Method, source, model and layer summaries: PASS")

# ============================================================
# 4. Direct anatomy ablation
# ============================================================

ablation = []

for dataset in populations:

    table = summary[
        summary.dataset.eq(dataset)
    ].set_index("method")

    for method in METHODS[:5]:

        raw = method + "_RAW"

        for metric in METRICS:

            a = table.loc[raw, metric]
            b = table.loc[method, metric]

            if pd.isna(a) or pd.isna(b):

                continue

            ablation.append({
                "dataset": dataset,
                "method": method,
                "raw_method": raw,
                "metric": metric,
                "raw_value": a,
                "corrected_value": b,
                "difference": b-a
            })

ablation = save(
    pd.DataFrame(ablation),
    "complete_anatomy_ablation"
)

# ============================================================
# 5. CAM and detector complementarity
# ============================================================

complementarity = []
fn_summary = []
missing_anatomy = []

for dataset, frame in populations.items():

    positive = frame[
        frame.label.eq(1)
        & frame.method.isin(METHODS)
    ].copy()

    positive["detector_hit"] = as_bool(
        positive.detector_top1_hit50
    )

    for method, group in positive.groupby("method"):

        cam = group.top1_hit.eq(1)
        det = group.detector_hit

        complementarity.append({
            "dataset": dataset,
            "method": method,
            "images": len(group),
            "cam_hits": int(cam.sum()),
            "detector_hits": int(det.sum()),
            "both_hit": int((cam & det).sum()),
            "cam_only_hit": int((cam & ~det).sum()),
            "detector_only_hit": int((~cam & det).sum()),
            "neither_hit": int((~cam & ~det).sum()),
            "oracle_hit_rate": (cam | det).mean(),
            "oracle_gain_over_detector":
                (cam | det).mean() - det.mean()
        })

        fn = group[group.classifier_false_negative]

        c = fn.top1_hit.eq(1)
        d = fn.detector_hit

        fn_summary.append({
            "dataset": dataset,
            "method": method,
            "classifier_false_negatives": len(fn),
            "cam_top1_hits": int(c.sum()),
            "cam_top3_hits": int(fn.top3_hit.sum()),
            "cam_top5_hits": int(fn.top5_hit.sum()),
            "detector_hits": int(d.sum()),
            "both_hit": int((c & d).sum()),
            "cam_only_hit": int((c & ~d).sum()),
            "detector_only_hit": int((~c & d).sum()),
            "neither_hit": int((~c & ~d).sum())
        })

        for available, subset in group.groupby(
            "anatomy_available"
        ):

            missing_anatomy.append({
                "dataset": dataset,
                "method": method,
                "anatomy_available": available,
                "images": len(subset),
                "top1": subset.top1_hit.mean(),
                "top3": subset.top3_hit.mean(),
                "top5": subset.top5_hit.mean()
            })

complementarity = save(
    pd.DataFrame(complementarity),
    "complete_cam_detector_complementarity"
)

fn_summary = save(
    pd.DataFrame(fn_summary),
    "complete_classifier_fn_complementarity"
)

missing_anatomy = save(
    pd.DataFrame(missing_anatomy),
    "anatomy_availability_analysis"
)

print("Component complementarity: PASS")

# ============================================================
# 6. Paired patient-group bootstrap
# ============================================================

comparisons = [
    ("CAM_A", method)
    for method in METHODS[1:] + RAW[:1] + CONTROLS
]

comparisons += [
    (method, method + "_RAW")
    for method in METHODS[1:5]
]

BOOT_METRICS = [
    "top1_hit",
    "top3_hit",
    "top5_hit",
    "pixel_ap",
    "energy_inside_gt"
]

bootstrap_populations = {}

for dataset, frame in populations.items():

    positive = frame[frame.label.eq(1)]

    bootstrap_populations[
        dataset + "_ALL_POSITIVE"
    ] = positive

bootstrap_populations[
    "POOLED804_KNOWN_PATIENTS"
] = pos[pos.patient_identity_known]

bootstrap_records = []

for index, (population, frame) in enumerate(
    bootstrap_populations.items()
):

    image_table = frame[
        ["sha256", "bootstrap_group"]
    ].drop_duplicates().sort_values("sha256")

    assert image_table.sha256.is_unique

    digests = image_table.sha256.tolist()

    groups, inverse = np.unique(
        image_table.bootstrap_group.astype(str),
        return_inverse=True
    )

    n_groups = len(groups)

    assert n_groups > 0

    rng = np.random.default_rng(SEED + index)

    # Resample entire patient groups.
    weights = rng.multinomial(
        n_groups,
        np.full(n_groups, 1/n_groups),
        size=N_BOOT
    ).astype(float)

    cache = {}

    for method in MAIN:

        cache[method] = frame[
            frame.method.eq(method)
        ].set_index("sha256").loc[digests]

    for method, comparator in comparisons:

        for metric in BOOT_METRICS:

            a = cache[method][metric].to_numpy(float)
            b = cache[comparator][metric].to_numpy(float)

            valid = np.isfinite(a) & np.isfinite(b)

            if not valid.any():

                continue

            difference = a[valid] - b[valid]

            sums = np.bincount(
                inverse[valid],
                weights=difference,
                minlength=n_groups
            )

            counts = np.bincount(
                inverse[valid],
                minlength=n_groups
            )

            denominator = weights @ counts

            valid_boot = denominator > 0

            estimates = (
                (weights @ sums)[valid_boot]
                / denominator[valid_boot]
            )

            lo, hi = np.quantile(
                estimates,
                [0.025, 0.975]
            )

            bootstrap_records.append({
                "population": population,
                "method": method,
                "comparator": comparator,
                "metric": metric,
                "paired_images": int(valid.sum()),
                "patient_groups":
                    int(np.unique(inverse[valid]).size),
                "difference": difference.mean(),
                "ci95_lower": lo,
                "ci95_upper": hi,
                "ci_excludes_zero":
                    bool(lo > 0 or hi < 0),
                "bootstrap_iterations": N_BOOT,
                "valid_iterations": len(estimates)
            })

    print(
        "Bootstrap:",
        population,
        "| images:", len(digests),
        "| groups:", n_groups
    )

bootstrap = save(
    pd.DataFrame(bootstrap_records),
    "paired_gradcam_patient_bootstrap"
)

# ============================================================
# 7. Sensitivity analysis
# ============================================================

sensitivity = []

for full, reduced in [
    ("TEST515", "TEST514"),
    ("POOLED804", "POOLED803")
]:

    a = summary[
        summary.dataset.eq(full)
    ].set_index("method")

    b = summary[
        summary.dataset.eq(reduced)
    ].set_index("method")

    for method in MAIN:

        for metric in BOOT_METRICS:

            x = a.loc[method, metric]
            y = b.loc[method, metric]

            if pd.isna(x) or pd.isna(y):

                continue

            sensitivity.append({
                "full_population": full,
                "reduced_population": reduced,
                "method": method,
                "metric": metric,
                "full_value": x,
                "reduced_value": y,
                "difference": y-x
            })

save(
    pd.DataFrame(sensitivity),
    "duplicate_exclusion_sensitivity"
)

# ============================================================
# 8. Figures
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "pdf.fonttype": 42
})

main = summary[
    summary.dataset.eq("POOLED804")
].set_index("method")

# Figure 1: Frozen CAM methods

x = np.arange(len(METHODS))
width = 0.25

plt.figure(figsize=(9, 4.8))

for i, metric in enumerate([
    "top1_hit", "top3_hit", "top5_hit"
]):

    plt.bar(
        x + (i-1)*width,
        main.loc[METHODS, metric]*100,
        width,
        label=["Top-1", "Top-3", "Top-5"][i]
    )

plt.xticks(x, METHODS)
plt.ylabel("Localization success (%)")
plt.ylim(0, 105)
plt.legend()
plt.grid(axis="y", alpha=0.2)

figure("01_frozen_cam_methods")

# Figure 2: Anatomy ablation

x = np.arange(5)

plt.figure(figsize=(8, 4.8))

plt.bar(
    x-0.18,
    main.loc[RAW, "top1_hit"]*100,
    0.36,
    label="Without anatomy"
)

plt.bar(
    x+0.18,
    main.loc[METHODS[:5], "top1_hit"]*100,
    0.36,
    label="With anatomy"
)

plt.xticks(x, METHODS[:5])
plt.ylabel("Top-1 localization success (%)")
plt.ylim(0, 100)
plt.legend()
plt.grid(axis="y", alpha=0.2)

figure("02_anatomy_ablation")

# Figure 3: CAM algorithms

a = algorithm_summary[
    algorithm_summary.dataset.eq("POOLED804")
].sort_values("top1_hit", ascending=False)

x = np.arange(len(a))

plt.figure(figsize=(9, 4.8))

for i, metric in enumerate([
    "top1_hit", "top3_hit", "top5_hit"
]):

    plt.bar(
        x+(i-1)*0.25,
        a[metric]*100,
        0.25,
        label=["Top-1", "Top-3", "Top-5"][i]
    )

plt.xticks(
    x,
    a.cam_algorithm.str.replace(
        "GRADCAM_PLUS_PLUS",
        "Grad-CAM++"
    ),
    rotation=15
)

plt.ylabel("Localization success (%)")
plt.legend()
plt.grid(axis="y", alpha=0.2)

figure("03_individual_cam_algorithms")

# Figure 4: Classifier architecture comparison

a = model_summary[
    model_summary.dataset.eq("POOLED804")
].sort_values("top1_hit")

plt.figure(figsize=(8, 5.5))

plt.barh(
    a.model_id,
    a.top1_hit*100
)

plt.xlabel("Mean Top-1 localization success (%)")
plt.grid(axis="x", alpha=0.2)

figure("04_classifier_cam_comparison")

# Figure 5: Model and CAM algorithm heatmap

individual = pos[
    pos.family.eq("INDIVIDUAL_MAP")
]

matrix = individual.pivot_table(
    index="model_id",
    columns="cam_algorithm",
    values="top1_hit",
    aggfunc="mean"
)*100

plt.figure(figsize=(9, 6))

plt.imshow(matrix, aspect="auto")

plt.colorbar(label="Top-1 success (%)")

plt.xticks(
    np.arange(len(matrix.columns)),
    matrix.columns,
    rotation=25,
    ha="right"
)

plt.yticks(
    np.arange(len(matrix.index)),
    matrix.index
)

for i in range(matrix.shape[0]):

    for j in range(matrix.shape[1]):

        plt.text(
            j, i,
            f"{matrix.iloc[i,j]:.1f}",
            ha="center",
            va="center",
            fontsize=8,
            color="white",
            bbox={
                "facecolor": "black",
                "alpha": 0.25,
                "edgecolor": "none",
                "pad": 1
            }
        )

figure("05_model_algorithm_heatmap")

# Figure 6: Layer comparison

matrix = individual.pivot_table(
    index="cam_algorithm",
    columns="layer",
    values="top1_hit",
    aggfunc="mean"
)*100

matrix.plot.bar(
    figsize=(9, 4.8),
    rot=15
)

plt.ylabel("Mean Top-1 localization success (%)")
plt.xlabel("")
plt.grid(axis="y", alpha=0.2)

figure("06_cam_layer_comparison")

# Figure 7: Dataset generalization

plt.figure(figsize=(9, 4.8))

x = np.arange(len(METHODS))

for i, dataset in enumerate([
    "TEST515", "TEST289", "POOLED804"
]):

    a = summary[
        summary.dataset.eq(dataset)
    ].set_index("method")

    plt.bar(
        x+(i-1)*0.25,
        a.loc[METHODS, "top1_hit"]*100,
        0.25,
        label=dataset
    )

plt.xticks(x, METHODS)
plt.ylabel("Top-1 localization success (%)")
plt.ylim(0, 105)
plt.legend()
plt.grid(axis="y", alpha=0.2)

figure("07_dataset_generalization")

# Figure 8: CAM and detector complementarity

a = complementarity[
    complementarity.dataset.eq("POOLED804")
].set_index("method").loc[METHODS]

plt.figure(figsize=(9, 4.8))

bottom = np.zeros(len(a))

for field, label in [
    ("both_hit", "Both"),
    ("cam_only_hit", "CAM only"),
    ("detector_only_hit", "Detector only"),
    ("neither_hit", "Neither")
]:

    values = a[field].to_numpy()

    plt.bar(
        METHODS,
        values,
        bottom=bottom,
        label=label
    )

    bottom += values

plt.ylabel("Positive radiographs")
plt.legend(ncol=2)

figure("08_cam_detector_complementarity")

# Figure 9: Paired bootstrap

a = bootstrap[
    bootstrap.population.eq("POOLED804_ALL_POSITIVE")
    & bootstrap.method.eq("CAM_A")
    & bootstrap.metric.eq("top1_hit")
].sort_values("difference")

y = np.arange(len(a))

d = a.difference.to_numpy()*100
lo = a.ci95_lower.to_numpy()*100
hi = a.ci95_upper.to_numpy()*100

plt.figure(figsize=(8, 5.5))

plt.hlines(y, lo, hi)
plt.plot(d, y, "o")

plt.axvline(
    0,
    linestyle="--",
    linewidth=1
)

plt.yticks(y, a.comparator)

plt.xlabel(
    "CAM_A minus comparator (percentage points)"
)

plt.grid(axis="x", alpha=0.2)

figure("09_paired_bootstrap_top1")

# Figure 10: Anatomy controls

selected = [
    "CAM_A_RAW",
    "ANATOMY_SOFT",
    "ANATOMY_DISTANCE",
    "CAM_A",
    "UNIFORM"
]

plt.figure(figsize=(8, 4.5))

plt.bar(
    selected,
    main.loc[selected, "top1_hit"]*100
)

plt.ylabel("Top-1 localization success (%)")
plt.xticks(rotation=20)
plt.grid(axis="y", alpha=0.2)

figure("10_anatomy_control_comparison")

# Figure 11: BBox-based Pixel AP

a = main.loc[METHODS].dropna(
    subset=["pixel_ap"]
).sort_values("pixel_ap")

plt.figure(figsize=(7, 4.5))

plt.barh(a.index, a.pixel_ap)

plt.xlabel("Bounding-box region average precision")
plt.grid(axis="x", alpha=0.2)

figure("11_bbox_region_average_precision")

# Figure 12: Source-specific performance

a = source_summary[
    source_summary.dataset.eq("POOLED804")
    & source_summary.method.isin(METHODS)
]

matrix = a.pivot(
    index="source",
    columns="method",
    values="top1_hit"
)*100

matrix.plot.bar(
    figsize=(10, 5),
    rot=0
)

plt.ylabel("Top-1 localization success (%)")
plt.xlabel("")
plt.legend(ncol=4)
plt.grid(axis="y", alpha=0.2)

figure("12_source_specific_localization")

print("Scientific figures: COMPLETE")

# ============================================================
# 9. Final integrity and concise terminal results
# ============================================================

for path, digest in inputs.items():

    assert sha(path) == digest, path

assert sha(LOCK) == EXPECTED_LOCK

print("\n[POOLED804 - FROZEN AND CONTROL METHODS]")

print(
    main.loc[METHODS + CONTROLS, [
        "top1_hit",
        "top3_hit",
        "top5_hit",
        "pixel_ap"
    ]].round(5).to_string()
)

print("\n[POOLED804 - CAM_A BOOTSTRAP TOP1]")

print(
    bootstrap[
        bootstrap.population.eq("POOLED804_ALL_POSITIVE")
        & bootstrap.method.eq("CAM_A")
        & bootstrap.metric.eq("top1_hit")
    ][[
        "comparator",
        "difference",
        "ci95_lower",
        "ci95_upper",
        "ci_excludes_zero"
    ]].round(5).to_string(index=False)
)

print("\n[POOLED804 - CAM AND DETECTOR COMPLEMENTARITY]")

print(
    complementarity[
        complementarity.dataset.eq("POOLED804")
    ][[
        "method",
        "both_hit",
        "cam_only_hit",
        "detector_only_hit",
        "neither_hit",
        "oracle_hit_rate"
    ]].round(5).to_string(index=False)
)

print("\n[POOLED804 - CLASSIFIER FALSE NEGATIVES]")

print(
    fn_summary[
        fn_summary.dataset.eq("POOLED804")
    ][[
        "method",
        "classifier_false_negatives",
        "cam_top1_hits",
        "cam_top3_hits",
        "cam_top5_hits",
        "detector_hits"
    ]].to_string(index=False)
)

print("\n[POOLED804 - CLASSIFIER CAM PERFORMANCE]")

print(
    model_summary[
        model_summary.dataset.eq("POOLED804")
    ][[
        "model_id",
        "top1_hit",
        "top3_hit",
        "top5_hit",
        "pixel_ap"
    ]].round(5).to_string(index=False)
)

report = {
    "status": "FINAL_GRADCAM_COMPONENT_ANALYSIS_COMPLETE",
    "images": 804,
    "positive_images": 318,
    "negative_images": 486,
    "methods": 165,
    "case_metric_rows": len(df),
    "evaluation_populations": len(populations),
    "bootstrap_populations": len(bootstrap_populations),
    "bootstrap_iterations": N_BOOT,
    "bootstrap_comparison_rows": len(bootstrap),
    "method_summary_rows": len(summary),
    "figures_png": len([
        k for k in outputs if k.endswith("_png")
    ]),
    "figures_pdf": len([
        k for k in outputs if k.endswith("_pdf")
    ]),
    "positive_images_unknown_patient_identity": int(
        (~pos.drop_duplicates(
            "sha256"
        ).patient_identity_known).sum()
    ),
    "primary_method": "CAM_A",
    "pixel_ap_ground_truth": "BOUNDING_BOX_REGION",
    "unknown_patient_policy": "ONE_GROUP_PER_IMAGE",
    "known_patient_policy": "SOURCE_QUALIFIED_PATIENT",
    "multiple_comparison_adjustment": False,
    "detector_provenance_mixed": True,
    "pooled_descriptive_evaluation": True,
    "independent_fourth_test": False,
    "new_gpu_inference": False,
    "new_training": False,
    "parameter_optimization": False,
    "test_based_model_selection": False,
    "original_inputs_unchanged": True,
    "frozen_integrity_verified": True,
    "runtime_seconds": time.perf_counter()-START,
    "outputs": outputs
}

(OUT / "final_gradcam_component_analysis_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n[FINAL REPORT]")

for key, value in report.items():

    if key != "outputs":

        print(f"{key}: {value}")

print("\nOriginal inputs unchanged: PASS")
print("Frozen Fusion V6: PASS")
print("RESULTS:", OUT)
print("\nFINAL GRADCAM COMPONENT ANALYSIS COMPLETE")
