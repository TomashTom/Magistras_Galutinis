from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

P = Path(__file__).resolve().parent
R = P / "results/fusion_v6/final_test_evaluation"

T289 = R / "TEST_EXTENSION/TEST_EXTENSION289"
T515 = R / "TEST515"

OUT = R / "TEST1016/component_analysis/detector_analysis"
FIG = OUT / "figures"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

INDIVIDUAL = [
    "YOLOv8s_V5_C",
    "YOLO11s_V5_C",
    "YOLO26s_V5_C",
    "FasterRCNN_V5_A",
]

MIX = "MIX_FULL_HYBRID"
METHODS = INDIVIDUAL + [MIX]

DISPLAY = {
    "YOLOv8s_V5_C": "YOLOv8s",
    "YOLO11s_V5_C": "YOLO11s",
    "YOLO26s_V5_C": "YOLO26s",
    "FasterRCNN_V5_A": "Faster R-CNN",
    MIX: "Detector MIX",
}

LOCK = P / (
    "results/fusion_v6/final_component/"
    "fusion_v6_FROZEN.json"
)

LOCK_SHA = (
    "8f3071e3c20c5986842101ad81cd50c7d"
    "3102152d73abb6ad9c2adc6422937d1"
)

def sha(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

assert sha(LOCK) == LOCK_SHA

print("=" * 75)
print("FUSION V6 - FINAL DETECTOR COMPONENT ANALYSIS")
print("=" * 75)

# ============================================================
# 1. LOAD AND VERIFY INPUTS
# ============================================================

paths = {
    "manifest289": (
        R / "TEST_EXTENSION/TEST_EXTENSION289_preparation/"
        "TEST_EXTENSION289_preliminary_manifest.csv"
    ),
    "manifest515": (
        T515 / "end_to_end_preparation/"
        "test515_end_to_end_manifest.csv"
    ),
    "cases289": (
        T289 / "individual_detector_evaluation/"
        "case_predictions.csv"
    ),
    "candidates289": (
        T289 / "individual_detector_evaluation/"
        "candidate_predictions.csv"
    ),
    "cases515": (
        T515 / "detector_evaluation/case_predictions.csv"
    ),
    "candidates515": (
        T515 / "detector_evaluation/"
        "candidate_predictions.csv"
    ),
    "live289": (
        T289 / "live_evaluation/case_predictions.csv"
    ),
    "live515": (
        T515 / "live_evaluation/case_predictions.csv"
    ),
    "manifest514": (
        T515 / "test514_evaluation_manifest.csv"
    ),
    "historical_metrics": (
        T515 / "detector_final_metrics/"
        "complete_detection_metrics.csv"
    ),
}

hashes = {
    key: sha(path)
    for key, path in paths.items()
}

tables = {
    key: pd.read_csv(path, low_memory=False)
    for key, path in paths.items()
}

m289 = tables["manifest289"].copy()
m515 = tables["manifest515"].copy()

m289["dataset"] = "TEST289"
m515["dataset"] = "TEST515"

assert len(m289) == 289
assert len(m515) == 515

assert m289.sha256.is_unique
assert m515.sha256.is_unique

assert not set(m289.sha256) & set(m515.sha256)

assert m289.label.sum() == 63
assert m515.label.sum() == 255

assert m289.bbox_count.sum() == 66
assert m515.bbox_count.sum() == 260

manifest = pd.concat(
    [
        m289[[
            "sha256", "dataset", "source",
            "label", "bbox_count", "boxes_json"
        ]],
        m515[[
            "sha256", "dataset", "source",
            "label", "bbox_count", "boxes_json"
        ]],
    ],
    ignore_index=True
)

assert len(manifest) == 804
assert manifest.sha256.is_unique

keep514 = set(tables["manifest514"].sha256)

assert len(keep514) == 514
assert keep514 < set(m515.sha256)

manifest["excluded_from_TEST514"] = (
    manifest.dataset.eq("TEST515")
    & ~manifest.sha256.isin(keep514)
)

assert manifest.excluded_from_TEST514.sum() == 1

GT = {}

for row in manifest.itertuples(index=False):

    raw = json.loads(row.boxes_json)

    boxes = np.asarray(
        [item["xyxy"] for item in raw],
        dtype=float
    ).reshape(-1, 4)

    assert len(boxes) == row.bbox_count
    assert np.isfinite(boxes).all()
    assert (boxes >= -1e-6).all()
    assert (boxes <= 1 + 1e-6).all()
    assert (boxes[:, 2] > boxes[:, 0]).all()
    assert (boxes[:, 3] > boxes[:, 1]).all()
    assert bool(len(boxes)) == bool(row.label)

    GT[row.sha256] = boxes

print("Images:", len(manifest))
print("Positive images:", manifest.label.sum())
print("Negative images:", (manifest.label == 0).sum())
print("GT boxes:", manifest.bbox_count.sum())

# ============================================================
# 2. IOU
# ============================================================

def iou_matrix(a, b):

    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)

    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))

    lt = np.maximum(
        a[:, None, :2],
        b[None, :, :2]
    )

    rb = np.minimum(
        a[:, None, 2:],
        b[None, :, 2:]
    )

    wh = np.maximum(rb - lt, 0)

    inter = wh[..., 0] * wh[..., 1]

    area_a = np.prod(
        a[:, 2:] - a[:, :2],
        axis=1
    )

    area_b = np.prod(
        b[:, 2:] - b[:, :2],
        axis=1
    )

    union = (
        area_a[:, None]
        + area_b[None, :]
        - inter
    )

    return np.divide(
        inter,
        union,
        out=np.zeros_like(inter),
        where=union > 0
    )

# ============================================================
# 3. VERIFY AND COLLECT CANDIDATES
# ============================================================

candidate_store = {}
case_store = {}

for dataset, suffix, source_manifest in [
    ("TEST289", "289", m289),
    ("TEST515", "515", m515),
]:

    cases = tables["cases" + suffix]
    candidates = tables["candidates" + suffix]

    selected = INDIVIDUAL.copy()

    if dataset == "TEST515":
        selected.append(MIX)

    for method in selected:

        c = cases[cases.method == method].copy()
        p = candidates[
            candidates.method == method
        ].copy()

        assert c.sha256.is_unique
        assert set(c.sha256) == set(source_manifest.sha256)

        assert not p.duplicated(
            ["sha256", "rank"]
        ).any()

        assert set(p.sha256) <= set(c.sha256)

        grouped = {
            key: group.sort_values("rank")
            for key, group in p.groupby("sha256")
        }

        for row in c.itertuples(index=False):

            group = grouped.get(row.sha256)

            if group is None:

                boxes = np.empty((0, 4))
                scores = np.empty(0)

            else:

                boxes = group[
                    ["x1", "y1", "x2", "y2"]
                ].to_numpy(float)

                scores = group.score.to_numpy(float)

                assert np.array_equal(
                    group["rank"].to_numpy(),
                    np.arange(1, len(group) + 1)
                )

            assert len(boxes) == row.candidate_count

            assert np.isfinite(boxes).all()
            assert np.isfinite(scores).all()
            assert (boxes >= -1e-6).all()
            assert (boxes <= 1 + 1e-6).all()
            assert (boxes[:, 2] > boxes[:, 0]).all()
            assert (boxes[:, 3] > boxes[:, 1]).all()
            assert (scores >= 0).all()
            assert (scores <= 1).all()

            candidate_store[
                (row.sha256, method)
            ] = (boxes, scores)

            case_store[
                (row.sha256, method)
            ] = row

print("Individual candidate integrity: PASS")

# ============================================================
# 4. FULL FUSION TOP-1 PREDICTIONS
# ============================================================

live = pd.concat(
    [tables["live289"], tables["live515"]],
    ignore_index=True
)

assert len(live) == 804
assert live.sha256.is_unique
assert set(live.sha256) == set(manifest.sha256)

live_store = {
    row.sha256: row
    for row in live.itertuples(index=False)
}

# ============================================================
# 5. PER-IMAGE LOCALIZATION METRICS
# ============================================================

records = []

for row in manifest.itertuples(index=False):

    gt = GT[row.sha256]

    for method in METHODS:

        if method == MIX:

            item = live_store[row.sha256]

            raw = np.asarray([
                item.bbox_x1,
                item.bbox_y1,
                item.bbox_x2,
                item.bbox_y2,
            ], dtype=float)

            boxes = (
                raw.reshape(1, 4)
                if np.isfinite(raw).all()
                else np.empty((0, 4))
            )

            scores = (
                np.asarray([item.detection_confidence])
                if len(boxes)
                else np.empty(0)
            )

            candidate_count = item.detector_candidate_count

            provenance = "FULL_FUSION_V6_LIVE_TOP1"

            topk_available = False

        else:

            boxes, scores = candidate_store[
                (row.sha256, method)
            ]

            candidate_count = len(boxes)

            provenance = (
                "FROZEN_INDIVIDUAL_COMPONENT"
            )

            topk_available = True

        mat = iou_matrix(boxes, gt)

        values = (
            mat.max(axis=1)
            if len(boxes) and len(gt)
            else np.zeros(len(boxes))
        )

        top1 = float(values[0]) if len(values) else 0.0

        top3 = (
            float(values[:3].max())
            if len(values) else 0.0
        )

        top5 = (
            float(values[:5].max())
            if len(values) else 0.0
        )

        oracle = (
            float(values.max())
            if len(values) else 0.0
        )

        if method == MIX and row.label == 1:

            assert abs(
                top1 - float(item.top1_iou)
            ) < 1e-5, (
                row.sha256,
                top1,
                item.top1_iou
            )

        records.append({
            "sha256": row.sha256,
            "dataset": row.dataset,
            "source": row.source,
            "label": row.label,
            "method": method,
            "gt_bbox_count": len(gt),
            "candidate_count": candidate_count,
            "top1_available": bool(len(boxes)),
            "maximum_score": (
                float(scores.max())
                if len(scores) else 0.0
            ),
            "top1_iou": top1 if row.label else np.nan,
            "hit50": top1 >= 0.5 if row.label else np.nan,
            "hit75": top1 >= 0.75 if row.label else np.nan,
            "top3_iou": (
                top3
                if row.label and topk_available
                else np.nan
            ),
            "top5_iou": (
                top5
                if row.label and topk_available
                else np.nan
            ),
            "oracle_iou": (
                oracle
                if row.label and topk_available
                else np.nan
            ),
            "top3_hit50": (
                top3 >= 0.5
                if row.label and topk_available
                else np.nan
            ),
            "top5_hit50": (
                top5 >= 0.5
                if row.label and topk_available
                else np.nan
            ),
            "oracle_hit50": (
                oracle >= 0.5
                if row.label and topk_available
                else np.nan
            ),
            "excluded_from_TEST514": (
                row.excluded_from_TEST514
            ),
            "provenance": provenance,
        })

per = pd.DataFrame(records)

assert len(per) == 804 * 5

assert not per.duplicated(
    ["sha256", "method"]
).any()

per.to_csv(
    OUT / "detector_per_image_metrics.csv",
    index=False
)

print("Per-image evaluation rows:", len(per))
print("Live Fusion MIX IoU reproduction: PASS")

# ============================================================
# 6. DATASET DEFINITIONS
# ============================================================

subsets = {
    "TEST289": per.dataset.eq("TEST289"),
    "TEST515": per.dataset.eq("TEST515"),
    "TEST514": (
        per.dataset.eq("TEST515")
        & ~per.excluded_from_TEST514
    ),
    "POOLED804": pd.Series(True, index=per.index),
    "POOLED803": ~per.excluded_from_TEST514,
}

def summarize(group):

    pos = group[group.label == 1]
    neg = group[group.label == 0]

    return {
        "images": len(group),
        "positive_images": len(pos),
        "negative_images": len(neg),
        "gt_boxes": int(pos.gt_bbox_count.sum()),
        "mean_iou": pos.top1_iou.mean(),
        "median_iou": pos.top1_iou.median(),
        "hit50": pos.hit50.mean(),
        "hit75": pos.hit75.mean(),
        "hit50_count": int(pos.hit50.sum()),
        "hit75_count": int(pos.hit75.sum()),
        "top3_hit50": pos.top3_hit50.mean(),
        "top5_hit50": pos.top5_hit50.mean(),
        "oracle_hit50": pos.oracle_hit50.mean(),
        "positive_no_prediction": int(
            (~pos.top1_available).sum()
        ),
        "negative_candidate_presence": (
            neg.top1_available.mean()
        ),
        "mean_candidates": group.candidate_count.mean(),
    }

summary_rows = []
source_rows = []

for name, mask in subsets.items():

    subset = per[mask]

    for method, group in subset.groupby("method"):

        summary_rows.append({
            "dataset": name,
            "method": method,
            **summarize(group),
        })

    for (source, method), group in subset.groupby(
        ["source", "method"]
    ):

        source_rows.append({
            "dataset": name,
            "source": source,
            "method": method,
            **summarize(group),
        })

summary = pd.DataFrame(summary_rows)
source_metrics = pd.DataFrame(source_rows)

summary.to_csv(
    OUT / "detector_metrics_comparison.csv",
    index=False
)

source_metrics.to_csv(
    OUT / "detector_source_specific_metrics.csv",
    index=False
)

# ============================================================
# 7. DETECTOR COMPLEMENTARITY
# ============================================================

complementarity = []
pairwise = []
rescued_cases = []

for name, mask in subsets.items():

    positive = per[
        mask & per.label.eq(1)
    ]

    pivot = positive.pivot(
        index="sha256",
        columns="method",
        values="top1_iou"
    )[METHODS]

    assert not pivot.isna().any().any()

    hit = pivot >= 0.5

    individual_hit = hit[INDIVIDUAL]

    oracle = individual_hit.any(axis=1)

    all_correct = individual_hit.all(axis=1)

    all_wrong = ~oracle

    mix_hit = hit[MIX]

    complementarity.append({
        "dataset": name,
        "positive_images": len(pivot),
        "individual_oracle_hit50": oracle.mean(),
        "individual_oracle_count": int(oracle.sum()),
        "all_individual_correct": int(all_correct.sum()),
        "all_individual_wrong": int(all_wrong.sum()),
        "mix_hit50": mix_hit.mean(),
        "mix_rescues_all_individual_failures": int(
            (mix_hit & all_wrong).sum()
        ),
        "mix_misses_individual_success": int(
            (~mix_hit & oracle).sum()
        ),
        "mix_and_individual_oracle_success": int(
            (mix_hit & oracle).sum()
        ),
    })

    for method in INDIVIDUAL:

        others = [
            m for m in INDIVIDUAL
            if m != method
        ]

        unique = (
            hit[method]
            & ~hit[others].any(axis=1)
        )

        pairwise.append({
            "dataset": name,
            "method": method,
            "unique_successes": int(unique.sum()),
            "mix_rescues_method": int(
                (mix_hit & ~hit[method]).sum()
            ),
            "method_rescues_mix": int(
                (hit[method] & ~mix_hit).sum()
            ),
            "both_successful": int(
                (mix_hit & hit[method]).sum()
            ),
            "both_failed": int(
                (~mix_hit & ~hit[method]).sum()
            ),
            "mean_iou_delta_mix_minus_model": (
                pivot[MIX] - pivot[method]
            ).mean(),
        })

    if name == "POOLED804":

        for key in pivot.index:

            rescued_cases.append({
                "sha256": key,
                **{
                    m: float(pivot.loc[key, m])
                    for m in METHODS
                },
                "individual_oracle_hit50": bool(
                    oracle.loc[key]
                ),
                "mix_hit50": bool(mix_hit.loc[key]),
                "mix_rescue": bool(
                    mix_hit.loc[key]
                    and all_wrong.loc[key]
                ),
                "individual_rescue": bool(
                    oracle.loc[key]
                    and not mix_hit.loc[key]
                ),
            })

comp = pd.DataFrame(complementarity)
pair = pd.DataFrame(pairwise)

comp.to_csv(
    OUT / "detector_complementarity.csv",
    index=False
)

pair.to_csv(
    OUT / "detector_pairwise_complementarity.csv",
    index=False
)

pd.DataFrame(rescued_cases).to_csv(
    OUT / "detector_complementarity_per_image.csv",
    index=False
)

# ============================================================
# 8. HISTORICAL TEST515 ABLATION AND AP
# ============================================================

historical = tables["historical_metrics"]

ablation_methods = METHODS + [
    "MIX_FULL_PRE",
    "MIX_FULL_RAW",
    "MIX_FULL_NO_ANATOMY",
    "MIX_FAST",
]

ablation = historical[
    historical.method.isin(ablation_methods)
].copy()

ablation.to_csv(
    OUT / "test515_test514_historical_ablation.csv",
    index=False
)

historical.to_csv(
    OUT / "historical_52_detector_metrics.csv",
    index=False
)

# ============================================================
# 9. FIGURES
# ============================================================

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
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

for metric, ylabel, name in [
    ("mean_iou", "Mean IoU", "01_mean_iou"),
    ("hit50", "Hit@IoU 0.50", "02_hit50"),
    ("hit75", "Hit@IoU 0.75", "03_hit75"),
]:

    fig, ax = plt.subplots(figsize=(10, 5))

    x = np.arange(len(METHODS))
    width = 0.24

    for j, dataset in enumerate([
        "TEST289", "TEST515", "POOLED804"
    ]):

        s = summary[
            summary.dataset.eq(dataset)
        ].set_index("method").loc[METHODS]

        bars = ax.bar(
            x + (j - 1) * width,
            s[metric],
            width,
            label=dataset
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            fontsize=8,
            padding=2
        )

    ax.set_xticks(
        x,
        [DISPLAY[m] for m in METHODS]
    )

    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.10)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, name)

# IoU distribution.

positive = per[per.label == 1]

fig, ax = plt.subplots(figsize=(10, 5))

ax.boxplot(
    [
        positive.loc[
            positive.method.eq(m),
            "top1_iou"
        ].to_numpy()
        for m in METHODS
    ],
    tick_labels=[DISPLAY[m] for m in METHODS],
    showmeans=True
)

ax.set_ylabel("Top-1 IoU")
ax.set_ylim(-0.03, 1.03)
ax.grid(axis="y", alpha=0.2)

save_figure(fig, "04_pooled_iou_distribution")

# Empirical IoU success curves.

fig, ax = plt.subplots(figsize=(9, 5))

thresholds = np.linspace(0.05, 0.95, 91)

for method in METHODS:

    values = positive.loc[
        positive.method.eq(method),
        "top1_iou"
    ].to_numpy()

    success = [
        np.mean(values >= threshold)
        for threshold in thresholds
    ]

    ax.plot(
        thresholds,
        success,
        label=DISPLAY[method]
    )

ax.set_xlabel("IoU threshold")
ax.set_ylabel("Fraction of localized positive images")
ax.legend()
ax.grid(alpha=0.2)

save_figure(fig, "05_iou_success_curves")

# Complementarity.

fig, ax = plt.subplots(figsize=(9, 5))

c = pair[pair.dataset.eq("POOLED804")].set_index(
    "method"
).loc[INDIVIDUAL]

x = np.arange(len(INDIVIDUAL))

ax.bar(
    x - 0.18,
    c.mix_rescues_method,
    0.36,
    label="MIX succeeds, individual fails"
)

ax.bar(
    x + 0.18,
    c.method_rescues_mix,
    0.36,
    label="Individual succeeds, MIX fails"
)

ax.set_xticks(
    x,
    [DISPLAY[m] for m in INDIVIDUAL]
)

ax.set_ylabel("Positive images")
ax.legend()
ax.grid(axis="y", alpha=0.2)

save_figure(fig, "06_detector_complementarity")

# Source-specific localization.

fig, ax = plt.subplots(figsize=(11, 5))

s = source_metrics[
    source_metrics.dataset.eq("POOLED804")
    & source_metrics.positive_images.gt(0)
]

pivot = s.pivot(
    index="source",
    columns="method",
    values="hit50"
)[METHODS]

pivot.columns = [DISPLAY[m] for m in METHODS]

pivot.plot.bar(ax=ax)

ax.set_ylabel("Hit@IoU 0.50")
ax.set_xlabel("Data source")
ax.set_ylim(0, 1.05)
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.2)

save_figure(fig, "07_source_specific_localization")

# Historical ablation.

fig, ax = plt.subplots(figsize=(11, 6))

a = ablation[
    ablation.dataset.eq("TEST515")
    & ablation.method.str.startswith("MIX")
].sort_values("mean_top1_iou")

ax.barh(
    a.method,
    a.mean_top1_iou
)

ax.set_xlabel("Mean Top-1 IoU")
ax.set_xlim(0, 1)
ax.grid(axis="x", alpha=0.2)

save_figure(fig, "08_test515_detector_ablation")

# Historical AP.

fig, ax = plt.subplots(figsize=(11, 6))

a = ablation[
    ablation.dataset.eq("TEST515")
].set_index("method").loc[ablation_methods]

a[[
    "mAP50",
    "mAP75",
    "mAP50_95"
]].plot.barh(ax=ax)

ax.set_xlabel("Average precision")
ax.set_xlim(0, 1)
ax.grid(axis="x", alpha=0.2)

save_figure(fig, "09_test515_average_precision")

# ============================================================
# 10. FINAL INTEGRITY AND REPORT
# ============================================================

for key, path in paths.items():
    assert sha(path) == hashes[key]

assert sha(LOCK) == LOCK_SHA

report = {
    "status": "FINAL_DETECTOR_TOP1_ANALYSIS_COMPLETE",
    "datasets": list(subsets),
    "pooled_images": 804,
    "pooled_positive_images": 318,
    "pooled_negative_images": 486,
    "pooled_gt_boxes": 326,
    "methods": METHODS,
    "per_image_rows": len(per),
    "test212_excluded_from_bbox_metrics": True,
    "mix_top1_source": "FULL_FUSION_V6_LIVE",
    "mix_full_candidate_metrics_test289_available": False,
    "mix_top3_top5_pooled_available": False,
    "historical_test515_ap_preserved": True,
    "new_pooled_ap_computed": False,
    "model_training": False,
    "parameter_optimization": False,
    "test_based_model_selection": False,
    "new_inference": False,
    "original_results_modified": False,
    "frozen_lock_sha256": LOCK_SHA,
    "input_hashes": hashes,
    "clinical_validation_completed": False,
    "pooled_test_is_new_independent_test": False,
}

(OUT / "evaluation_audit.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

cols = [
    "method",
    "positive_images",
    "mean_iou",
    "median_iou",
    "hit50",
    "hit75",
    "top3_hit50",
    "top5_hit50",
]

for name in subsets:

    print("\n[" + name + "]")

    print(
        summary.loc[
            summary.dataset.eq(name),
            cols
        ].round(4).to_string(index=False)
    )

print("\n[COMPLEMENTARITY]")
print(comp.round(4).to_string(index=False))

print("\n[POOLED804 PAIRWISE COMPLEMENTARITY]")

print(
    pair[
        pair.dataset.eq("POOLED804")
    ].round(4).to_string(index=False)
)

print("\n[POOLED804 SOURCE-SPECIFIC RESULTS]")

print(
    source_metrics.loc[
        source_metrics.dataset.eq("POOLED804"),
        [
            "source",
            "method",
            "positive_images",
            "mean_iou",
            "hit50",
            "hit75",
        ]
    ].round(4).to_string(index=False)
)

print("\n[FINAL INTEGRITY]")
print("Input files unchanged: True")
print("Frozen lock unchanged: True")
print("New inference: False")
print("Model training: False")
print("Parameter optimization: False")
print("Test-based model selection: False")
print("PNG figures:", len(list(FIG.glob("*.png"))))
print("PDF figures:", len(list(FIG.glob("*.pdf"))))
print("Output:", OUT)

print("\nFINAL DETECTOR TOP1 ANALYSIS COMPLETE")
