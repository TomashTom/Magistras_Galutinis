import ast
import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

P = Path(__file__).resolve().parent

R = P / "results/fusion_v6/final_test_evaluation"

T289 = R / "TEST_EXTENSION/TEST_EXTENSION289"
T515 = R / "TEST515"

OUT = (
    R / "TEST1016/component_analysis/"
    "detector_final_comprehensive"
)

FIG = OUT / "figures"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

PRIMARY = "MIX_FULL_HYBRID"

METHODS = [
    PRIMARY,
    "YOLO11s_V5_C",
    "YOLO26s_V5_C",
    "YOLOv8s_V5_C",
    "FasterRCNN_V5_A",
    "MIX_FULL_PRE",
    "MIX_FULL_RAW",
    "MIX_FULL_NO_ANATOMY",
    "MIX_FAST"
]

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
RECALL_POINTS = np.linspace(0, 1, 101)

CONFIDENCE_LEVELS = [
    0.01, 0.05, 0.10, 0.25, 0.50
]

N_BOOTSTRAP = 5000
SEED = 20261216

METRICS = [
    "mAP50",
    "mAP75",
    "mAP50_95",
    "mean_top1_iou",
    "mean_oracle_iou"
]

START = time.perf_counter()

print("=" * 75)
print("FINAL DETECTOR COMPONENT EVALUATION")
print("=" * 75)


# ============================================================
# 2. INPUT INTEGRITY
# ============================================================

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()


paths = {

    "manifest289": (
        R / "TEST_EXTENSION/"
        "TEST_EXTENSION289_preparation/"
        "TEST_EXTENSION289_preliminary_manifest.csv"
    ),

    "manifest515": (
        T515 / "end_to_end_preparation/"
        "test515_end_to_end_manifest.csv"
    ),

    "individual289": (
        T289 / "individual_detector_evaluation/"
        "candidate_predictions.csv"
    ),

    "mix289": (
        T289 / "detector_mix_cached_evaluation/"
        "candidate_predictions.csv"
    ),

    "candidates515": (
        T515 / "detector_evaluation/"
        "candidate_predictions.csv"
    ),

    "reference515": (
        T515 / "detector_final_metrics/"
        "complete_detection_metrics.csv"
    ),

    "metric_source": (
        P / "evaluate_detector_mix_individual.py"
    ),

    "baseline_source": (
        P / "run_detector_mix_baseline.py"
    ),

    "bootstrap_source": (
        P / "run_detector_mix_patient_bootstrap.py"
    ),

    "original_evaluation": (
        P / "evaluate_test515_detector_metrics.py"
    )
}

for name, path in paths.items():

    assert path.is_file(), (name, path)

input_hashes = {
    name: sha(path)
    for name, path in paths.items()
}


# ============================================================
# 3. REUSE ORIGINAL METRIC FUNCTIONS
# ============================================================

def extract_functions(path, names, namespace):

    tree = ast.parse(
        path.read_text(encoding="utf-8-sig")
    )

    selected = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in names
    ]

    assert {
        node.name for node in selected
    } == set(names)

    exec(
        compile(
            ast.Module(
                body=selected,
                type_ignores=[]
            ),
            str(path),
            "exec"
        ),
        namespace
    )

    return namespace


metric_ns = extract_functions(

    paths["metric_source"],

    [
        "safe_div",
        "detection_ap",
        "detection_metrics"
    ],

    {
        "np": np,
        "IOU_THRESHOLDS": IOU_THRESHOLDS,
        "RECALL_POINTS": RECALL_POINTS
    }
)

iou_ns = extract_functions(

    paths["baseline_source"],

    ["iou_matrix"],

    {"np": np}
)

detection_ap = metric_ns["detection_ap"]
detection_metrics = metric_ns["detection_metrics"]
iou_matrix = iou_ns["iou_matrix"]

print("Original AP functions: LOADED")
print("Original IoU function: LOADED")


# ============================================================
# 4. ANNOTATIONS AND CANDIDATES
# ============================================================

m289 = pd.read_csv(paths["manifest289"])
m515 = pd.read_csv(paths["manifest515"])

m289["dataset"] = "TEST289"
m515["dataset"] = "TEST515"

m289["excluded_from_TEST514"] = False

manifest = pd.concat(
    [m289, m515],
    ignore_index=True
)

assert len(manifest) == 804
assert manifest.sha256.is_unique

labels = manifest.label.to_numpy(dtype=np.int64)

assert labels.sum() == 318

gt_boxes = []

for row in manifest.itertuples(index=False):

    boxes = np.asarray(
        [
            b["xyxy"]
            for b in json.loads(row.boxes_json)
        ],
        dtype=np.float64
    ).reshape(-1, 4)

    assert len(boxes) == row.bbox_count
    assert bool(len(boxes)) == bool(row.label)

    assert np.isfinite(boxes).all()
    assert ((boxes >= 0) & (boxes <= 1)).all()

    if len(boxes):

        assert (boxes[:, 2] > boxes[:, 0]).all()
        assert (boxes[:, 3] > boxes[:, 1]).all()

    gt_boxes.append(boxes)

gt_counts = np.asarray(
    [len(b) for b in gt_boxes],
    dtype=np.int64
)

assert gt_counts.sum() == 326

candidates = pd.concat(
    [
        pd.read_csv(paths["individual289"]),
        pd.read_csv(paths["mix289"]),
        pd.read_csv(paths["candidates515"])
    ],
    ignore_index=True
)

assert len(candidates) == 78495

assert set(candidates.method) == set(METHODS)

assert set(candidates.sha256).issubset(
    set(manifest.sha256)
)

assert not candidates.duplicated(
    ["sha256", "method", "rank"]
).any()

coordinates = candidates[
    ["x1", "y1", "x2", "y2"]
].to_numpy(dtype=float)

assert np.isfinite(coordinates).all()
assert np.isfinite(candidates.score).all()

assert (
    (coordinates >= -1e-8)
    & (coordinates <= 1 + 1e-8)
).all()

assert (coordinates[:, 2] > coordinates[:, 0]).all()
assert (coordinates[:, 3] > coordinates[:, 1]).all()

assert candidates.score.between(0, 1).all()

candidate_groups = {
    key: frame.sort_values("rank", kind="stable")
    for key, frame in candidates.groupby(
        ["sha256", "method"],
        sort=False
    )
}

print("Images:", len(manifest))
print("Positive images:", labels.sum())
print("Negative images:", (labels == 0).sum())
print("GT boxes:", gt_counts.sum())
print("Candidate boxes:", len(candidates))


# ============================================================
# 5. PREPARE ORIGINAL AP INPUT FORMAT
# ============================================================

prepared = {}
case_records = []

for method in METHODS:

    cases = []

    for i, row in enumerate(
        manifest.itertuples(index=False)
    ):

        frame = candidate_groups.get(
            (row.sha256, method)
        )

        if frame is None:

            boxes = np.empty((0, 4))
            scores = np.empty(0)

        else:

            assert np.array_equal(
                frame["rank"].to_numpy(),
                np.arange(1, len(frame) + 1)
            )

            boxes = frame[
                ["x1", "y1", "x2", "y2"]
            ].to_numpy(dtype=np.float64)

            scores = frame.score.to_numpy(
                dtype=np.float64
            )

            assert (
                np.diff(scores) <= 1e-8
            ).all(), (method, row.sha256)

        gt = gt_boxes[i]

        ious = (
            iou_matrix(boxes, gt)
            if len(boxes) and len(gt)
            else np.zeros((len(boxes), len(gt)))
        )

        assert ious.shape == (
            len(boxes), len(gt)
        )

        case = {
            "sha256": row.sha256,
            "gt": gt,
            "boxes": boxes,
            "scores": scores,
            "ious": ious,
            "label": int(row.label)
        }

        cases.append(case)

        best = (
            ious.max(axis=1)
            if ious.size
            else np.zeros(len(boxes))
        )

        top1 = float(best[0]) if len(best) else 0.0

        top3 = float(
            best[:3].max()
        ) if len(best) else 0.0

        top5 = float(
            best[:5].max()
        ) if len(best) else 0.0

        oracle = float(
            best.max()
        ) if len(best) else 0.0

        case_records.append({

            "sha256": row.sha256,
            "dataset": row.dataset,
            "source": row.source,
            "method": method,
            "label": int(row.label),
            "gt_bbox_count": len(gt),
            "candidate_count": len(boxes),

            "top1_iou": top1 if row.label else np.nan,
            "top3_iou": top3 if row.label else np.nan,
            "top5_iou": top5 if row.label else np.nan,
            "oracle_iou": oracle if row.label else np.nan,

            "top1_hit50":
                float(top1 >= 0.5)
                if row.label else np.nan,

            "top1_hit75":
                float(top1 >= 0.75)
                if row.label else np.nan,

            "top3_hit50":
                float(top3 >= 0.5)
                if row.label else np.nan,

            "top5_hit50":
                float(top5 >= 0.5)
                if row.label else np.nan,

            "oracle_hit50":
                float(oracle >= 0.5)
                if row.label else np.nan
        })

    prepared[method] = cases

case_frame = pd.DataFrame(case_records)

assert len(case_frame) == 804 * 9

case_frame.to_csv(
    OUT / "all_detector_case_metrics.csv",
    index=False
)


# ============================================================
# 6. EVALUATION POPULATIONS
# ============================================================

mask289 = manifest.dataset.eq(
    "TEST289"
).to_numpy()

mask515 = manifest.dataset.eq(
    "TEST515"
).to_numpy()

excluded = (
    manifest.excluded_from_TEST514
    .astype(str)
    .str.lower()
    .isin(["true", "1", "1.0"])
    .to_numpy()
)

assert excluded.sum() == 1

mask514 = mask515 & ~excluded

populations = {

    "TEST289": mask289,
    "TEST515": mask515,
    "TEST514": mask514,
    "POOLED804": np.ones(804, dtype=bool),
    "POOLED803": ~excluded
}

assert mask289.sum() == 289
assert mask515.sum() == 515
assert mask514.sum() == 514


# ============================================================
# 7. AP, LOCALIZATION AND CONFIDENCE METRICS
# ============================================================

ap_records = []
threshold_records = []
source_records = []

for dataset, mask in populations.items():

    indices = np.flatnonzero(mask)

    print("\nEVALUATING:", dataset, flush=True)

    for method in METHODS:

        cases = [
            prepared[method][i]
            for i in indices
        ]

        measured = detection_ap(cases)

        subset = case_frame[
            case_frame.method.eq(method)
            & case_frame.sha256.isin(
                manifest.loc[mask, "sha256"]
            )
        ]

        positive = subset[subset.label.eq(1)]
        negative = subset[subset.label.eq(0)]

        ap_records.append({

            "dataset": dataset,
            "method": method,
            "images": len(cases),
            "positive_images": len(positive),
            "negative_images": len(negative),

            **measured,

            "mean_top1_iou":
                positive.top1_iou.mean(),

            "median_top1_iou":
                positive.top1_iou.median(),

            "mean_oracle_iou":
                positive.oracle_iou.mean(),

            "top1_hit50":
                positive.top1_hit50.mean(),

            "top1_hit75":
                positive.top1_hit75.mean(),

            "top3_hit50":
                positive.top3_hit50.mean(),

            "top5_hit50":
                positive.top5_hit50.mean(),

            "oracle_hit50":
                positive.oracle_hit50.mean(),

            "negative_candidate_presence":
                negative.candidate_count.gt(0).mean(),

            "mean_candidate_count":
                subset.candidate_count.mean()
        })

        for confidence in CONFIDENCE_LEVELS:

            for threshold in [0.50, 0.75]:

                result = detection_metrics(

                    cases,

                    confidence=confidence,

                    iou_threshold=threshold
                )

                assert (
                    result["detection_tp"]
                    + result["detection_fn"]
                    == int(gt_counts[indices].sum())
                )

                threshold_records.append({

                    "dataset": dataset,
                    "method": method,
                    "confidence": confidence,
                    "iou_threshold": threshold,
                    "images": len(cases),

                    **result,

                    "fp_per_image":
                        result["detection_fp"]
                        / len(cases)
                })

        for source in sorted(
            manifest.loc[mask, "source"].unique()
        ):

            source_indices = np.flatnonzero(

                mask

                & manifest.source.eq(
                    source
                ).to_numpy()
            )

            source_cases = [
                prepared[method][i]
                for i in source_indices
            ]

            if not gt_counts[source_indices].sum():

                continue

            source_records.append({

                "dataset": dataset,
                "method": method,
                "source": source,

                "images": len(source_cases),

                "positive_images":
                    int(labels[source_indices].sum()),

                **detection_ap(source_cases)
            })

    print("Methods complete: 9/9", flush=True)


summary = pd.DataFrame(ap_records)

assert len(summary) == 45

summary.to_csv(
    OUT / "complete_detector_metrics.csv",
    index=False
)

pd.DataFrame(threshold_records).to_csv(
    OUT / "fixed_confidence_metrics.csv",
    index=False
)

pd.DataFrame(source_records).to_csv(
    OUT / "source_specific_ap.csv",
    index=False
)


# ============================================================
# 8. REPRODUCE ORIGINAL TEST515 AP
# ============================================================

reference = pd.read_csv(
    paths["reference515"]
)

ap_columns = [
    "mAP50",
    "mAP75",
    "mAP50_95"
]

comparison = summary[
    summary.dataset.isin(
        ["TEST515", "TEST514"]
    )
].merge(

    reference[
        reference.method.isin(METHODS)
    ][
        ["dataset", "method"] + ap_columns
    ],

    on=["dataset", "method"],

    suffixes=("_new", "_original"),

    validate="one_to_one"
)

assert len(comparison) == 18

for metric in ap_columns:

    comparison[metric + "_abs_difference"] = abs(

        comparison[metric + "_new"]

        - comparison[metric + "_original"]
    )

    assert (
        comparison[
            metric + "_abs_difference"
        ].max() < 1e-8
    ), metric

comparison.to_csv(
    OUT / "original_test515_ap_reproduction.csv",
    index=False
)

print("\nOriginal TEST515/514 AP reproduction: PASS")


# ============================================================
# 9. ORIGINAL BOOTSTRAP IMPLEMENTATION
# ============================================================

bootstrap_ns = extract_functions(

    paths["bootstrap_source"],

    ["evaluate_counts"],

    {
        "np": np,
        "gt_counts": gt_counts,
        "labels": labels,
        "METRICS": METRICS,
        "IOU_THRESHOLDS": IOU_THRESHOLDS,
        "RECALL_POINTS": RECALL_POINTS
    }
)

evaluate_counts = bootstrap_ns["evaluate_counts"]

cache_ns = extract_functions(

    paths["original_evaluation"],

    ["prepare_bootstrap_cache"],

    {
        "np": np,
        "IOU_THRESHOLDS": IOU_THRESHOLDS
    }
)

prepare_bootstrap_cache = cache_ns[
    "prepare_bootstrap_cache"
]

bootstrap_caches = {

    method: prepare_bootstrap_cache(
        prepared[method]
    )

    for method in METHODS
}

for dataset, mask in populations.items():

    for method in METHODS:

        actual = evaluate_counts(

            bootstrap_caches[method],

            mask.astype(np.int64)
        )

        expected = summary.loc[

            summary.dataset.eq(dataset)

            & summary.method.eq(method),

            METRICS

        ].iloc[0].to_numpy(dtype=float)

        assert np.max(
            np.abs(actual - expected)
        ) < 1e-8, (dataset, method)

print("Original Bootstrap metric reproduction: PASS")


# ============================================================
# 10. PAIRED GROUP BOOTSTRAP
# ============================================================

patient_group = (
    manifest.patient_group
    .fillna("")
    .astype(str)
    .str.strip()
)

known_flag = (
    manifest.patient_identity_known
    .astype(str)
    .str.lower()
    .isin(["true", "1", "1.0"])
    .to_numpy()
)

unknown = (

    patient_group.str.lower().isin(
        ["", "unknown", "nan", "none", "n/a"]
    ).to_numpy()

    | ~known_flag
)

group_ids = np.where(

    unknown,

    "UNKNOWN_IMAGE:" + manifest.sha256,

    manifest.source.astype(str)
    + ":"
    + patient_group
)

print("\nUnknown patient identities:", unknown.sum())
print("Patient/image groups:", len(set(group_ids)))

bootstrap_populations = {

    "TEST289": mask289,

    "TEST515": mask515,

    "TEST514": mask514,

    "POOLED804": populations["POOLED804"],

    "POOLED803": populations["POOLED803"],

    "POOLED804_KNOWN_PATIENTS": ~unknown
}

bootstrap_records = []

for number, (dataset, mask) in enumerate(
    bootstrap_populations.items()
):

    indices = np.flatnonzero(mask)

    groups = sorted(set(group_ids[indices]))

    positions = {
        group: i
        for i, group in enumerate(groups)
    }

    group_index = np.asarray(
        [
            positions[group_ids[i]]
            for i in indices
        ],
        dtype=np.int64
    )

    rng = np.random.default_rng(SEED + number)

    counts = np.zeros(
        (N_BOOTSTRAP, len(manifest)),
        dtype=np.int16
    )

    for iteration in range(N_BOOTSTRAP):

        sampled = rng.integers(
            0, len(groups), size=len(groups)
        )

        multiplicity = np.bincount(
            sampled,
            minlength=len(groups)
        )

        counts[iteration, indices] = (
            multiplicity[group_index]
        )

    valid = (counts @ gt_counts) > 0

    counts = counts[valid]

    print(
        "\nBOOTSTRAP:",
        dataset,
        "| groups:", len(groups),
        "| valid iterations:", len(counts),
        flush=True
    )

    actual = {}
    point = {}

    for method in METHODS:

        cache = bootstrap_caches[method]

        point[method] = evaluate_counts(

            cache,

            mask.astype(np.int64)
        )

        measured = np.empty(
            (len(counts), len(METRICS))
        )

        for iteration, count in enumerate(counts):

            measured[iteration] = evaluate_counts(
                cache, count
            )

        actual[method] = measured

        print(
            "  ",
            method,
            "| complete",
            flush=True
        )

    np.savez_compressed(

        OUT / f"bootstrap_{dataset}.npz",

        methods=np.asarray(METHODS),

        metrics=np.asarray(METRICS),

        values=np.stack(
            [actual[m] for m in METHODS]
        )
    )

    for comparator in METHODS[1:]:

        delta = actual[PRIMARY] - actual[comparator]

        for k, metric in enumerate(METRICS):

            values = delta[:, k]

            low, high = np.percentile(
                values, [2.5, 97.5]
            )

            bootstrap_records.append({

                "dataset": dataset,
                "primary": PRIMARY,
                "comparator": comparator,
                "metric": metric,

                "primary_value": point[PRIMARY][k],

                "comparator_value":
                    point[comparator][k],

                "difference":
                    point[PRIMARY][k]
                    - point[comparator][k],

                "ci95_low": low,
                "ci95_high": high,

                "ci_excludes_zero":
                    bool(low > 0 or high < 0),

                "iterations": len(counts),

                "groups": len(groups),

                "unknown_patient_images":
                    int((mask & unknown).sum())
            })

bootstrap = pd.DataFrame(bootstrap_records)

bootstrap.to_csv(
    OUT / "paired_detector_bootstrap.csv",
    index=False
)


# ============================================================
# 11. PRECISION-RECALL CURVES
# ============================================================

pr_records = []

for dataset in [
    "TEST289",
    "TEST515",
    "POOLED804"
]:

    indices = np.flatnonzero(
        populations[dataset]
    )

    total_gt = gt_counts[indices].sum()

    for method in METHODS:

        cache = bootstrap_caches[method]

        keep = np.isin(
            cache["image_ids"],
            indices
        )

        for threshold in [0.50, 0.75]:

            k = int(np.argmin(
                abs(IOU_THRESHOLDS - threshold)
            ))

            tp = cache["tp"][keep, k]

            interpolated = np.zeros(101)

            if len(tp):

                cumulative_tp = np.cumsum(tp)

                recall = cumulative_tp / total_gt

                precision = cumulative_tp / np.arange(
                    1, len(tp) + 1
                )

                envelope = np.maximum.accumulate(
                    precision[::-1]
                )[::-1]

                positions = np.searchsorted(
                    recall,
                    RECALL_POINTS,
                    side="left"
                )

                inside = positions < len(envelope)

                interpolated[inside] = (
                    envelope[positions[inside]]
                )

            metric = (
                "mAP50"
                if threshold == 0.50
                else "mAP75"
            )

            expected = summary.loc[

                summary.dataset.eq(dataset)

                & summary.method.eq(method),

                metric

            ].iloc[0]

            assert abs(
                interpolated.mean() - expected
            ) < 1e-8

            for recall, precision in zip(
                RECALL_POINTS, interpolated
            ):

                pr_records.append({

                    "dataset": dataset,
                    "method": method,
                    "iou_threshold": threshold,
                    "recall": recall,
                    "precision": precision
                })

pr = pd.DataFrame(pr_records)

pr.to_csv(
    OUT / "precision_recall_curves.csv",
    index=False
)

print("\nPR curve AP reproduction: PASS")


# ============================================================
# 12. ABLATION STUDY
# ============================================================

ablation_records = []

ablation_methods = {

    "MIX_FULL_NO_ANATOMY":
        "Anatomical integration",

    "MIX_FULL_PRE":
        "Post-fusion anatomical adjustment",

    "MIX_FULL_RAW":
        "Beta confidence calibration",

    "MIX_FAST":
        "Four-model versus two-model composition"
}

for dataset in populations:

    rows = summary[
        summary.dataset.eq(dataset)
    ].set_index("method")

    for comparator, component in ablation_methods.items():

        for metric in [

            "mAP50",
            "mAP75",
            "mAP50_95",
            "mean_top1_iou",
            "top1_hit50",
            "top3_hit50",
            "top5_hit50",
            "oracle_hit50"
        ]:

            a = rows.loc[PRIMARY, metric]
            b = rows.loc[comparator, metric]

            ablation_records.append({

                "dataset": dataset,
                "component": component,
                "primary": PRIMARY,
                "comparator": comparator,
                "metric": metric,
                "primary_value": a,
                "comparator_value": b,
                "difference": a - b
            })

ablation = pd.DataFrame(ablation_records)

ablation.to_csv(
    OUT / "detector_ablation_metrics.csv",
    index=False
)


# ============================================================
# 13. SCIENTIFIC FIGURES
# ============================================================

plt.rcParams.update({

    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 8,
    "pdf.fonttype": 42
})


def save_figure(fig, name):

    fig.tight_layout()

    fig.savefig(
        FIG / f"{name}.png",
        dpi=600,
        bbox_inches="tight"
    )

    fig.savefig(
        FIG / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)


# AP comparison by dataset.

for dataset in [
    "TEST289", "TEST515", "POOLED804"
]:

    frame = summary[
        summary.dataset.eq(dataset)
    ].set_index("method").loc[METHODS]

    fig, ax = plt.subplots(figsize=(11, 6))

    frame[[
        "mAP50", "mAP75", "mAP50_95"
    ]].mul(100).plot.bar(ax=ax)

    ax.set_ylabel("Average precision (%)")
    ax.set_xlabel("")
    ax.set_title(f"Detector comparison - {dataset}")
    ax.set_ylim(0, 105)

    ax.grid(axis="y", alpha=0.25)

    plt.setp(
        ax.get_xticklabels(),
        rotation=35,
        ha="right"
    )

    save_figure(
        fig,
        f"AP_comparison_{dataset}"
    )


# Precision-recall curves.

for dataset in [
    "TEST289", "TEST515", "POOLED804"
]:

    for threshold in [0.50, 0.75]:

        fig, ax = plt.subplots(figsize=(8, 6))

        for method in METHODS:

            frame = pr[

                pr.dataset.eq(dataset)

                & pr.method.eq(method)

                & pr.iou_threshold.eq(threshold)
            ]

            ap = frame.precision.mean()

            ax.plot(

                frame.recall,

                frame.precision,

                label=f"{method} ({ap:.3f})",

                linewidth=2.5
                if method == PRIMARY
                else 1.2
            )

        ax.set_xlabel("Recall")
        ax.set_ylabel("Interpolated precision")

        ax.set_title(
            f"{dataset}: PR at IoU {threshold:.2f}"
        )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)

        ax.grid(alpha=0.2)
        ax.legend(loc="lower left")

        save_figure(

            fig,

            f"PR_{dataset}_IoU{int(threshold*100)}"
        )


# Top-k localization potential.

frame = summary[
    summary.dataset.eq("POOLED804")
].set_index("method").loc[METHODS]

fig, ax = plt.subplots(figsize=(11, 6))

frame[[
    "top1_hit50",
    "top3_hit50",
    "top5_hit50",
    "oracle_hit50"
]].mul(100).plot.bar(ax=ax)

ax.set_ylabel("Localization Hit@50 (%)")
ax.set_xlabel("")
ax.set_title("Top-k localization potential - POOLED804")
ax.set_ylim(0, 105)
ax.grid(axis="y", alpha=0.25)

plt.setp(
    ax.get_xticklabels(),
    rotation=35,
    ha="right"
)

save_figure(fig, "top_k_localization")


# Paired Bootstrap forest plots.

for dataset in [
    "TEST289", "TEST515", "POOLED804"
]:

    frame = bootstrap[

        bootstrap.dataset.eq(dataset)

        & bootstrap.metric.eq("mAP50_95")

    ].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9, 6))

    y = np.arange(len(frame))

    ax.hlines(

        y,

        frame.ci95_low * 100,

        frame.ci95_high * 100
    )

    ax.scatter(
        frame.difference * 100,
        y
    )

    ax.axvline(
        0,
        linestyle="--",
        linewidth=1
    )

    ax.set_yticks(y)
    ax.set_yticklabels(frame.comparator)

    ax.invert_yaxis()

    ax.set_xlabel(
        "HYBRID minus comparator (percentage points)"
    )

    ax.set_title(
        f"{dataset}: paired mAP50-95 differences"
    )

    ax.grid(axis="x", alpha=0.2)

    save_figure(
        fig,
        f"bootstrap_forest_{dataset}"
    )


# ============================================================
# 14. FINAL REPORT
# ============================================================

for name, path in paths.items():

    assert sha(path) == input_hashes[name], name

for dataset in populations:

    print("\n[" + dataset + "]")

    frame = summary[
        summary.dataset.eq(dataset)
    ]

    print(frame[[

        "method",
        "mAP50",
        "mAP75",
        "mAP50_95",
        "mean_top1_iou",
        "top1_hit50",
        "top3_hit50",
        "top5_hit50",
        "oracle_hit50"

    ]].sort_values(

        "mAP50_95",
        ascending=False

    ).round(4).to_string(index=False))


print("\n[POOLED804 PAIRED BOOTSTRAP]")

print(

    bootstrap[

        bootstrap.dataset.eq("POOLED804")

        & bootstrap.metric.eq("mAP50_95")

    ][[

        "comparator",
        "difference",
        "ci95_low",
        "ci95_high",
        "ci_excludes_zero"

    ]].round(5).to_string(index=False)
)


print("\n[ANATOMY ABLATION]")

print(

    ablation[

        ablation.comparator.eq(
            "MIX_FULL_NO_ANATOMY"
        )

        & ablation.metric.isin(
            ["mAP50_95", "mean_top1_iou"]
        )

    ][[

        "dataset",
        "metric",
        "primary_value",
        "comparator_value",
        "difference"

    ]].round(5).to_string(index=False)
)


report = {

    "status":
        "FINAL_DETECTOR_COMPONENT_EVALUATION_COMPLETE",

    "images": len(manifest),
    "positive_images": int(labels.sum()),
    "ground_truth_boxes": int(gt_counts.sum()),
    "candidate_boxes": len(candidates),
    "methods": len(METHODS),
    "evaluation_populations": len(populations),

    "bootstrap_iterations_requested": N_BOOTSTRAP,
    "bootstrap_populations": len(bootstrap_populations),

    "unknown_patient_images": int(unknown.sum()),

    "original_ap_functions_reused": True,
    "original_test515_ap_reproduced": True,
    "bootstrap_metric_reproduction_pass": True,
    "pr_metric_reproduction_pass": True,

    "input_files_unchanged": True,

    "new_neural_network_inference": False,
    "model_training": False,
    "parameter_optimization": False,
    "test_based_model_selection": False,

    "component_predictions_not_exact_live_reproduction":
        True,

    "pooled_population_is_new_independent_test":
        False,

    "complete_patient_independence_verified":
        False,

    "bootstrap_intervals_adjusted_for_multiple_comparisons":
        False,

    "input_sha256": input_hashes,

    "png_figures": len(list(FIG.glob("*.png"))),
    "pdf_figures": len(list(FIG.glob("*.pdf"))),

    "runtime_seconds": time.perf_counter() - START
}

(OUT / "evaluation_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\n[FINAL INTEGRITY]")

for key, value in report.items():

    if key != "input_sha256":

        print(key, ":", value)

print("\nOutput:", OUT)

print("\nFINAL DETECTOR EVALUATION COMPLETE")
