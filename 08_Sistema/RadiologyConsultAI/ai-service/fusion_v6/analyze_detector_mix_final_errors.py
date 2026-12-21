import json
import time
import hashlib

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

EXP = Path(__file__).resolve().parent

DET = EXP / "results/detector_mix_v1"
ANA = DET / "anatomy_integration"

OUT = ANA / "final_error_analysis"
OUT.mkdir(parents=True, exist_ok=True)

started = time.perf_counter()

print("=" * 90)
print("DETECTOR MIX - COMPREHENSIVE ERROR ANALYSIS")
print("=" * 90)


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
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
# Reuse verified evaluation implementation.
# ==================================================

source_path = (
    EXP / "run_detector_mix_patient_bootstrap.py"
)

source = source_path.read_text(
    encoding="utf-8-sig"
)

marker = "# Efficient image-level matching cache"

assert marker in source

prefix = source.split(marker, 1)[0]

ns = {
    "__file__": str(source_path),
    "__name__": "final_error_analysis"
}

exec(
    compile(
        prefix,
        str(source_path),
        "exec"
    ),
    ns
)

valid = ns["valid"].copy()

ground_truth = ns["ground_truth"]

evaluate = ns["evaluate"]

iou_matrix = ns["iou_matrix"]

load_predictions = ns["load_predictions"]

lock_hash = ns["lock_hash"]

eligible = set(valid.sha256)

metadata = valid.set_index(
    "sha256"
).to_dict("index")

assert len(valid) == 154
assert valid.label.astype(int).sum() == 46

METHODS = {

    "FULL_HYBRID":
        "A0_FULL_HYBRID",

    "FULL_PRE":
        "A3_NO_POST_ANATOMY",

    "FULL_RAW":
        "A4_NO_BETA_CALIBRATION",

    "FULL_NO_ANATOMY":
        "A1_NO_ANATOMY",

    "FAST_MIX":
        "A13_TWO_MODELS",

    "YOLO11":
        "A18_INDIVIDUAL_YOLO11s_V5_C",

    "YOLO26":
        "A19_INDIVIDUAL_YOLO26s_V5_C",

    "YOLOV8":
        "A20_INDIVIDUAL_YOLOv8s_V5_C",

    "FASTER_RCNN":
        "A21_INDIVIDUAL_FasterRCNN_V5_A"
}

predictions = {

    name: load_predictions(method)

    for name, method in METHODS.items()
}

baseline = evaluate(
    predictions["FULL_HYBRID"]
)

assert abs(
    baseline["mAP50_95"]
    - 0.4503705761656442
) <= 1e-8

assert abs(
    baseline["mean_top1_iou"]
    - 0.6905268455500287
) <= 1e-8

print("Frozen validation: PASS")
print("Control reproduction: PASS")

print("Images:", len(valid))
print("Positive:", valid.label.astype(int).sum())
print("Methods:", len(METHODS))


# ==================================================
# Per-image localization and confidence analysis.
# ==================================================

TOP_K = [1, 2, 3, 5, 10]

case_records = []

for method, all_predictions in (
    predictions.items()
):

    for digest in sorted(eligible):

        info = metadata[digest]

        gt = ground_truth[digest]

        boxes, scores = (
            all_predictions[digest]
        )

        label = int(info["label"])

        n = len(boxes)

        max_score = float(
            scores.max()
        ) if n else 0.0

        top1 = 0.0
        oracle = 0.0

        oracle_rank = None
        first_iou50_rank = None
        first_iou75_rank = None

        max_iou = np.zeros(n)

        if n and len(gt):

            ious = iou_matrix(
                boxes,
                gt
            )

            max_iou = ious.max(axis=1)

            top1 = float(max_iou[0])

            oracle = float(max_iou.max())

            oracle_rank = int(
                max_iou.argmax() + 1
            )

            indices50 = np.flatnonzero(
                max_iou >= 0.50
            )

            indices75 = np.flatnonzero(
                max_iou >= 0.75
            )

            if len(indices50):

                first_iou50_rank = int(
                    indices50[0] + 1
                )

            if len(indices75):

                first_iou75_rank = int(
                    indices75[0] + 1
                )

        if label == 0:

            category = "NEGATIVE"

        elif top1 >= 0.75:

            category = "ACCURATE"

        elif top1 >= 0.50:

            category = "MODERATE"

        elif oracle >= 0.50:

            category = "RECOVERABLE_RANKING"

        else:

            category = "LOCALIZATION_FAILURE"

        gt_areas = (
            (gt[:, 2] - gt[:, 0])
            * (gt[:, 3] - gt[:, 1])
        ) if len(gt) else np.empty(0)

        # Descriptive size grouping.
        # For multi-fracture images, the smallest
        # annotated box determines this group.

        gt_area = (
            float(gt_areas.min())

            if len(gt_areas)

            else np.nan
        )

        if not len(gt):

            size_group = "NEGATIVE"

        elif gt_area < 0.01:

            size_group = "VERY_SMALL"

        elif gt_area < 0.05:

            size_group = "SMALL"

        else:

            size_group = "MEDIUM_LARGE"

        case_records.append({

            "method": method,

            "sha256": digest,

            "source": info["source"],

            "patient_group":
                info["patient_group"],

            "fold": int(info["fold"]),

            "label": label,

            "gt_boxes": len(gt),

            "predicted_boxes": n,

            "max_confidence": max_score,

            "top1_iou": top1,

            "oracle_iou": oracle,

            "oracle_gap": oracle - top1,

            "oracle_rank": oracle_rank,

            "first_iou50_rank":
                first_iou50_rank,

            "first_iou75_rank":
                first_iou75_rank,

            "gt_min_area": gt_area,

            "size_group": size_group,

            "error_category": category,

            **{

                f"top{k}_oracle_iou":

                    float(
                        max_iou[:k].max()
                    )

                    if n

                    else 0.0

                for k in TOP_K
            }
        })

cases = pd.DataFrame(case_records)

assert len(cases) == (
    len(METHODS) * len(valid)
)

cases.to_csv(
    OUT / "all_final_case_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

positive = cases[
    cases.label.eq(1)
].copy()

negative = cases[
    cases.label.eq(0)
].copy()

assert len(positive) == (
    len(METHODS) * 46
)


# ==================================================
# Error category summary.
# ==================================================

categories = [

    "ACCURATE",

    "MODERATE",

    "RECOVERABLE_RANKING",

    "LOCALIZATION_FAILURE"
]

category_summary = pd.crosstab(

    positive.method,

    positive.error_category

).reindex(
    columns=categories,
    fill_value=0
)

assert (
    category_summary.sum(axis=1) == 46
).all()

category_summary.to_csv(
    OUT / "localization_error_categories.csv"
)

print("\nLOCALIZATION ERROR CATEGORIES")

print(
    category_summary.to_string()
)


# ==================================================
# Top-K oracle analysis.
# ==================================================

topk_records = []

for method, frame in positive.groupby(
    "method"
):

    for k in TOP_K + ["ALL"]:

        column = (

            "oracle_iou"

            if k == "ALL"

            else f"top{k}_oracle_iou"
        )

        values = frame[
            column
        ].to_numpy()

        topk_records.append({

            "method": method,

            "top_k": str(k),

            "images": len(frame),

            "mean_oracle_iou":
                float(values.mean()),

            "iou50_count":
                int((values >= 0.50).sum()),

            "iou75_count":
                int((values >= 0.75).sum()),

            "iou50_rate":
                float((values >= 0.50).mean()),

            "iou75_rate":
                float((values >= 0.75).mean())
        })

topk = pd.DataFrame(topk_records)

topk.to_csv(
    OUT / "topk_oracle_analysis.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nFULL HYBRID - TOP-K ORACLE")

print(
    topk.loc[
        topk.method.eq("FULL_HYBRID"),

        [
            "top_k",
            "mean_oracle_iou",
            "iou50_count",
            "iou75_count",
            "iou50_rate",
            "iou75_rate"
        ]

    ].round(5).to_string(index=False)
)

print("\nALL METHODS - TOP-K MEAN IOU")

print(
    topk.pivot(

        index="method",

        columns="top_k",

        values="mean_oracle_iou"

    ).reindex(
        columns=["1", "2", "3", "5", "10", "ALL"]
    ).round(5).to_string()
)


# ==================================================
# Model and MIX complementarity.
# ==================================================

wide = positive.pivot(

    index="sha256",

    columns="method",

    values="top1_iou"
)

comparison_records = []

FULL = wide["FULL_HYBRID"]

for method in METHODS:

    if method == "FULL_HYBRID":
        continue

    other = wide[method]

    delta = other - FULL

    comparison_records.append({

        "alternative": method,

        "alternative_better":
            int((delta > 1e-8).sum()),

        "hybrid_better":
            int((delta < -1e-8).sum()),

        "equal":
            int((np.abs(delta) <= 1e-8).sum()),

        "alternative_recovers_hybrid_iou50":
            int(
                (
                    (FULL < 0.50)
                    & (other >= 0.50)
                ).sum()
            ),

        "alternative_recovers_hybrid_iou75":
            int(
                (
                    (FULL < 0.75)
                    & (other >= 0.75)
                ).sum()
            ),

        "hybrid_recovers_alternative_iou50":
            int(
                (
                    (other < 0.50)
                    & (FULL >= 0.50)
                ).sum()
            ),

        "mean_top1_oracle_iou":
            float(
                np.maximum(
                    FULL,
                    other
                ).mean()
            )
    })

complementarity = pd.DataFrame(
    comparison_records
)

complementarity.to_csv(
    OUT / "hybrid_alternative_complementarity.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nHYBRID ALTERNATIVE COMPLEMENTARITY")

print(
    complementarity.round(5)
    .to_string(index=False)
)


# ==================================================
# Combined candidate pool oracle.
#
# Diagnostic only. GT is used exclusively
# to measure the available localization potential.
# ==================================================

POOL_CONFIGS = {

    "HYBRID_ONLY": [
        "FULL_HYBRID"
    ],

    "HYBRID_RAW": [
        "FULL_HYBRID",
        "FULL_RAW"
    ],

    "HYBRID_RAW_PRE": [
        "FULL_HYBRID",
        "FULL_RAW",
        "FULL_PRE"
    ],

    "HYBRID_RAW_NO_ANATOMY": [
        "FULL_HYBRID",
        "FULL_RAW",
        "FULL_NO_ANATOMY"
    ],

    "ALL_MIX": [
        "FULL_HYBRID",
        "FULL_RAW",
        "FULL_PRE",
        "FULL_NO_ANATOMY",
        "FAST_MIX"
    ],

    "HYBRID_INDIVIDUALS": [
        "FULL_HYBRID",
        "YOLO11",
        "YOLO26",
        "YOLOV8",
        "FASTER_RCNN"
    ]
}

pool_records = []

for name, members in POOL_CONFIGS.items():

    for k in [1, 3, 5, "ALL"]:

        per_image = []

        candidate_counts = []

        for digest in wide.index:

            gt = ground_truth[digest]

            candidates = []

            for method in members:

                boxes = (
                    predictions[method][digest][0]
                )

                if k != "ALL":

                    boxes = boxes[:k]

                if len(boxes):

                    candidates.append(boxes)

            if candidates:

                boxes = np.concatenate(
                    candidates,
                    axis=0
                )

                candidate_counts.append(
                    len(boxes)
                )

                value = float(
                    iou_matrix(boxes, gt).max()
                )

            else:

                value = 0.0

                candidate_counts.append(0)

            per_image.append(value)

        values = np.asarray(per_image)

        pool_records.append({

            "pool": name,

            "members": ";".join(members),

            "top_k_per_method": str(k),

            "mean_candidates":
                float(np.mean(candidate_counts)),

            "mean_oracle_iou":
                float(values.mean()),

            "iou50_count":
                int((values >= 0.50).sum()),

            "iou75_count":
                int((values >= 0.75).sum())
        })

pool = pd.DataFrame(pool_records)

pool.to_csv(
    OUT / "combined_candidate_pool_oracle.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nCOMBINED CANDIDATE POOL ORACLE")

print(
    pool[[
        "pool",
        "top_k_per_method",
        "mean_candidates",
        "mean_oracle_iou",
        "iou50_count",
        "iou75_count"
    ]].round(5).to_string(index=False)
)


# ==================================================
# Localization errors by data source and GT size.
# ==================================================

strata_records = []

for variable in [
    "source",
    "size_group"
]:

    for (method, stratum), frame in (
        positive.groupby(
            ["method", variable]
        )
    ):

        strata_records.append({

            "method": method,

            "stratification": variable,

            "stratum": stratum,

            "images": len(frame),

            "mean_top1_iou":
                float(frame.top1_iou.mean()),

            "mean_oracle_iou":
                float(frame.oracle_iou.mean()),

            "mean_oracle_gap":
                float(frame.oracle_gap.mean()),

            "top1_iou50_count":
                int(
                    frame.top1_iou.ge(0.50).sum()
                ),

            "top1_iou75_count":
                int(
                    frame.top1_iou.ge(0.75).sum()
                )
        })

strata = pd.DataFrame(
    strata_records
)

strata.to_csv(
    OUT / "localization_by_source_and_size.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nFULL HYBRID - SOURCE AND SIZE")

print(
    strata.loc[
        strata.method.eq("FULL_HYBRID")
    ].round(5).to_string(index=False)
)


# ==================================================
# Image-level detector discrimination.
#
# Maximum score is not a calibrated fracture
# probability. No decision threshold is optimized.
# ==================================================

image_score_records = []

for method, frame in cases.groupby(
    "method"
):

    y = frame.label.to_numpy(
        dtype=int
    )

    scores = frame.max_confidence.to_numpy(
        dtype=float
    )

    image_score_records.append({

        "method": method,

        "roc_auc":
            float(roc_auc_score(y, scores)),

        "pr_auc_ap":
            float(
                average_precision_score(
                    y, scores
                )
            ),

        "positive_median_score":
            float(np.median(scores[y == 1])),

        "negative_median_score":
            float(np.median(scores[y == 0])),

        "negative_max_score":
            float(scores[y == 0].max()),

        "negative_images_with_candidates":
            int(
                (
                    frame.label.eq(0)
                    & frame.predicted_boxes.gt(0)
                ).sum()
            )
    })

image_scores = pd.DataFrame(
    image_score_records
).sort_values(
    "roc_auc",
    ascending=False
)

image_scores.to_csv(
    OUT / "image_level_score_discrimination.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nIMAGE LEVEL SCORE DISCRIMINATION")

print(
    image_scores.round(5)
    .to_string(index=False)
)


# ==================================================
# Identify cases for later Fusion V6 analysis.
# ==================================================

hybrid_positive = positive[
    positive.method.eq("FULL_HYBRID")
].copy()

hybrid_negative = negative[
    negative.method.eq("FULL_HYBRID")
].copy()

hard_cases = hybrid_positive[
    hybrid_positive.top1_iou.lt(0.75)
].copy()

hard_cases = hard_cases.merge(

    wide.reset_index()[[
        "sha256",
        "FULL_RAW",
        "FULL_PRE",
        "FULL_NO_ANATOMY",
        "FAST_MIX",
        "YOLO11"
    ]],

    on="sha256",

    validate="one_to_one"
)

hard_cases = hard_cases.sort_values(
    "top1_iou"
)

hard_cases.to_csv(
    OUT / "hybrid_hard_positive_cases.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nHYBRID LOCALIZATION FAILURES")

print(
    hard_cases.loc[
        hard_cases.top1_iou.lt(0.50),

        [
            "sha256",
            "source",
            "top1_iou",
            "oracle_iou",
            "oracle_rank",
            "first_iou50_rank",
            "FULL_RAW",
            "FULL_PRE",
            "FAST_MIX",
            "error_category"
        ]

    ].round(5).to_string(index=False)
)

# These are suspicious negative cases ranked
# by score, not threshold-defined false positives.

hard_negative = hybrid_negative.sort_values(
    "max_confidence",
    ascending=False
).head(15)

hard_negative.to_csv(
    OUT / "highest_score_negative_cases.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nHIGHEST SCORE NEGATIVE CASES")

print(
    hard_negative[[
        "sha256",
        "source",
        "max_confidence",
        "predicted_boxes"
    ]].head(5).round(5).to_string(index=False)
)


# ==================================================
# Create visual error audit.
#
# Use only the frozen VALID image paths.
# No TEST pixels are opened.
# ==================================================

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.patches import Rectangle

from PIL import Image

VIS = OUT / "visual_audit"
VIS.mkdir(exist_ok=True)


def draw_boxes(ax, boxes, color, limit):

    for i, box in enumerate(
        boxes[:limit]
    ):

        x1, y1, x2, y2 = box

        patch = Rectangle(

            (x1, y1),

            x2 - x1,

            y2 - y1,

            linewidth=1.5,

            edgecolor=color,

            facecolor="none"
        )

        ax.add_patch(patch)


visual_jobs = []

# All seven cases below IoU 0.50.

for row in hard_cases[
    hard_cases.top1_iou.lt(0.50)
].itertuples(index=False):

    visual_jobs.append({

        "sha256": row.sha256,

        "category":
            row.error_category
    })

# Largest remaining ranking gaps.

ranking = hybrid_positive[
    hybrid_positive.top1_iou.ge(0.50)
].sort_values(
    "oracle_gap",
    ascending=False
).head(5)

for row in ranking.itertuples(
    index=False
):

    visual_jobs.append({

        "sha256": row.sha256,

        "category": "HIGH_ORACLE_GAP"
    })

# Highest-score negative cases.

for row in hard_negative.head(6).itertuples(
    index=False
):

    visual_jobs.append({

        "sha256": row.sha256,

        "category": "HIGH_SCORE_NEGATIVE"
    })

seen = set()

visual_jobs = [

    job

    for job in visual_jobs

    if not (

        job["sha256"] in seen

        or seen.add(job["sha256"])
    )
]

visual_records = []

for index, job in enumerate(
    visual_jobs,
    1
):

    digest = job["sha256"]

    assert digest in eligible

    info = metadata[digest]

    image_path = Path(
        info["image_path"]
    )

    assert image_path.is_file()

    assert sha256_file(image_path) == digest

    with Image.open(image_path) as image:

        pixels = np.asarray(
            image.convert("RGB")
        )

    assert pixels.shape[1] == int(info["width"])
    assert pixels.shape[0] == int(info["height"])

    gt = ground_truth[digest]

    display_methods = [

        "FULL_HYBRID",

        "FULL_RAW",

        "FULL_PRE",

        "FAST_MIX"
    ]

    fig, axes = plt.subplots(
        1, 5,
        figsize=(15, 4)
    )

    for ax in axes:

        ax.imshow(
            pixels,
            extent=(0, 1, 1, 0)
        )

        ax.set_aspect(
            pixels.shape[0]
            / pixels.shape[1]
        )

        ax.set_xlim(0, 1)
        ax.set_ylim(1, 0)

        ax.axis("off")

    draw_boxes(
        axes[0],
        gt,
        "lime",
        len(gt)
    )

    axes[0].set_title(
        "Ground truth"
    )

    for ax, method in zip(
        axes[1:],
        display_methods
    ):

        boxes, scores = (
            predictions[method][digest]
        )

        draw_boxes(
            ax,
            gt,
            "lime",
            len(gt)
        )

        draw_boxes(
            ax,
            boxes,
            "red",
            1
        )

        if len(boxes) > 1:

            draw_boxes(
                ax,
                boxes[1:3],
                "orange",
                2
            )

        if len(gt) and len(boxes):

            top1 = float(
                iou_matrix(
                    boxes[:1],
                    gt
                ).max()
            )

            title = (
                f"{method}\n"
                f"Top-1 IoU: {top1:.3f}"
            )

        else:

            score = (
                float(scores[0])

                if len(scores)

                else 0.0
            )

            title = (
                f"{method}\n"
                f"Score: {score:.3f}"
            )

        ax.set_title(
            title,
            fontsize=10
        )

    fig.suptitle(

        f"VALID error audit {index:02d}"
        f" | {info['source']}"
        f" | {job['category']}",

        fontsize=12
    )

    fig.text(

        0.5,
        0.02,

        "Green: GT | Red: Top-1 | Orange: Top-2/3",

        ha="center",
        fontsize=10
    )

    fig.tight_layout(
        rect=[0, 0.05, 1, 0.92]
    )

    filename = (
        f"CASE_{index:02d}_"
        f"{job['category']}.png"
    )

    fig.savefig(

        VIS / filename,

        dpi=300,

        bbox_inches="tight"
    )

    plt.close(fig)

    visual_records.append({

        "case": index,

        "sha256": digest,

        "source": info["source"],

        "category": job["category"],

        "figure": filename
    })

pd.DataFrame(
    visual_records
).to_csv(

    VIS / "visual_audit_manifest.csv",

    index=False,

    encoding="utf-8-sig"
)

print(
    "\nVisual audit cases:",
    len(visual_records)
)


# ==================================================
# Thesis-ready Top-K comparison figure.
# ==================================================

fig, ax = plt.subplots(
    figsize=(8, 5)
)

display_methods = [

    "FULL_HYBRID",

    "FULL_RAW",

    "FAST_MIX",

    "YOLO11"
]

order = ["1", "2", "3", "5", "10", "ALL"]

for method in display_methods:

    frame = topk[
        topk.method.eq(method)
    ].set_index(
        "top_k"
    ).reindex(order)

    ax.plot(

        np.arange(len(order)),

        100 * frame.mean_oracle_iou,

        marker="o",

        linewidth=1.8,

        label=method
    )

ax.set_xticks(
    np.arange(len(order))
)

ax.set_xticklabels(order)

ax.set_xlabel(
    "Number of retained candidates"
)

ax.set_ylabel(
    "Mean oracle IoU (%)"
)

ax.set_title(
    "Localization potential of Top-K candidates"
)

ax.grid(alpha=0.25)

ax.legend()

fig.tight_layout()

fig.savefig(

    OUT / "topk_localization_potential.png",

    dpi=600,

    bbox_inches="tight"
)

fig.savefig(

    OUT / "topk_localization_potential.svg",

    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# Final compact report.
# ==================================================

hybrid_categories = {

    str(k): int(v)

    for k, v in (
        category_summary.loc[
            "FULL_HYBRID"
        ].items()
    )
}

hybrid_topk = topk[
    topk.method.eq("FULL_HYBRID")
]

best_pool = pool.sort_values(
    "mean_oracle_iou",
    ascending=False
).iloc[0]

report = {

    "status":
        "DETECTOR_FINAL_ERROR_ANALYSIS_COMPLETE",

    "images": len(valid),

    "positive_images": 46,

    "negative_images": 108,

    "methods": len(METHODS),

    "case_records": len(cases),

    "hybrid_error_categories":
        hybrid_categories,

    "hybrid_topk": [

        json.loads(row.to_json())

        for _, row in hybrid_topk.iterrows()
    ],

    "hybrid_mean_top1_iou":
        float(
            hybrid_positive.top1_iou.mean()
        ),

    "hybrid_mean_oracle_iou":
        float(
            hybrid_positive.oracle_iou.mean()
        ),

    "hybrid_raw_top1_oracle_iou":
        float(
            np.maximum(

                wide["FULL_HYBRID"],

                wide["FULL_RAW"]

            ).mean()
        ),

    "best_combined_candidate_pool":

        json.loads(best_pool.to_json()),

    "visual_audit_cases":
        len(visual_records),

    "control_reproduction_pass": True,

    "candidate_pool_oracle_uses_gt": True,

    "topk_analysis_is_diagnostic": True,

    "size_groups_descriptive": True,

    "threshold_optimized": False,

    "new_model_training": False,

    "new_gpu_inference": False,

    "configuration_parameters_retuned": False,

    "test_images_used": False,

    "validation_lock_sha256": lock_hash,

    "runtime_seconds":
        time.perf_counter() - started
}

(OUT / "final_error_analysis_report.json").write_text(

    json.dumps(
        report,
        indent=2
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(
    json.dumps(
        report,
        indent=2
    )
)

print("\nRESULTS:", OUT)

