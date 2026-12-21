import ast
import json
import time
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent

DET = EXP / "results/detector_mix_v1"
ANA = DET / "anatomy_integration"

VALID = ANA / "validation_final"
ABL = ANA / "ablation_analysis"

OUT = ANA / "statistical_analysis"
OUT.mkdir(parents=True, exist_ok=True)

N_BOOTSTRAP = 5000
SEED = 20261216

IOU_THRESHOLDS = np.linspace(
    0.50, 0.95, 10
)

RECALL_POINTS = np.linspace(
    0, 1, 101
)

started = time.perf_counter()

print("=" * 90)
print("DETECTOR MIX - PAIRED PATIENT BOOTSTRAP")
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
# Verify frozen validation and ablation results
# ==================================================

lock_path = VALID / "_FROZEN.json"

lock = read_json(lock_path)

assert lock["status"] == "FROZEN"

lock_hash = sha256_file(lock_path)

group = lock["primary_group"]
entry = lock["groups"][group]

valid_path = Path(entry["path"])

assert sha256_file(valid_path) == (
    entry["sha256"]
)

valid = pd.read_csv(
    valid_path,
    dtype={"sha256": str}
).sort_values(
    "sha256"
).reset_index(drop=True)

assert len(valid) == 154
assert valid.sha256.is_unique

labels = valid.label.astype(int).to_numpy()

assert labels.sum() == 46

report = read_json(
    ABL / "ablation_report.json"
)

assert report["status"] == (
    "DETECTOR_MIX_ABLATION_COMPLETE"
)

assert report["validation_lock_sha256"] == (
    lock_hash
)

ablation = pd.read_csv(
    ABL / "all_ablation_results.csv"
)

assert len(ablation) == 22

assert ablation.method.is_unique

eligible = set(valid.sha256)

digests = valid.sha256.tolist()

image_index = {
    digest: i
    for i, digest in enumerate(digests)
}

patient_groups = (
    valid.patient_group.astype(str)
    .to_numpy()
)

assert (
    valid.groupby("patient_group")
    .fold.nunique().max() == 1
)

known_patient = (
    valid.patient_known.astype(str)
    .str.lower()
    .isin(["true", "1", "yes"])
    .to_numpy()
)

assert known_patient.sum() == 125

print("Frozen validation: PASS")
print("Ablation provenance: PASS")
print("Images:", len(valid))
print("Positive:", labels.sum())

print(
    "Patient groups:",
    len(np.unique(patient_groups))
)

print(
    "Known-patient images:",
    known_patient.sum()
)

print("Bootstrap iterations:", N_BOOTSTRAP)


# ==================================================
# Ground truth geometry
# ==================================================

ground_truth = {}

for row in valid.itertuples(index=False):

    gt = np.asarray(
        json.loads(
            row.evaluation_boxes_json
        ),
        dtype=float
    ).reshape(-1, 4)

    boxes = np.empty_like(gt)

    if len(gt):

        boxes[:, :2] = (
            gt[:, :2]
            - gt[:, 2:] / 2
        )

        boxes[:, 2:] = (
            gt[:, :2]
            + gt[:, 2:] / 2
        )

    ground_truth[row.sha256] = boxes

gt_counts = np.asarray([
    len(ground_truth[digest])
    for digest in digests
])

assert gt_counts.sum() == 49


# ==================================================
# Reuse original metric functions
# ==================================================

source_path = (
    EXP / "run_detector_mix_reliability.py"
)

tree = ast.parse(
    source_path.read_text(
        encoding="utf-8-sig"
    )
)

functions = [
    node for node in tree.body

    if isinstance(node, ast.FunctionDef)
    and node.name in {
        "iou_matrix",
        "evaluate"
    }
]

assert len(functions) == 2

namespace = {
    "np": np,
    "ground_truth": ground_truth,

    "labels": dict(
        zip(digests, labels)
    ),

    "AP_IOUS": IOU_THRESHOLDS,

    "RECALL_POINTS": RECALL_POINTS
}

exec(
    compile(
        ast.Module(
            body=functions,
            type_ignores=[]
        ),
        str(source_path),
        "exec"
    ),
    namespace
)

iou_matrix = namespace["iou_matrix"]
evaluate = namespace["evaluate"]


# ==================================================
# Candidate methods
# ==================================================

FULL = "A0_FULL_HYBRID"

comparators = {
    "INDIVIDUAL_YOLO11":
        "A18_INDIVIDUAL_YOLO11s_V5_C",

    "NO_ANATOMY":
        "A1_NO_ANATOMY",

    "NO_PRE_ANATOMY":
        "A2_NO_PRE_ANATOMY",

    "NO_POST_ANATOMY":
        "A3_NO_POST_ANATOMY",

    "NO_BETA_CALIBRATION":
        "A4_NO_BETA_CALIBRATION",

    "NO_EXPECTED_IOU":
        "A5_NO_EXPECTED_IOU",

    "NO_CONSENSUS":
        "A6_NO_CONSENSUS",

    "NO_ARCH_BALANCE":
        "A7_NO_ARCH_BALANCE",

    "WITHOUT_YOLO11":
        "A8_WITHOUT_YOLO11s_V5_C",

    "WITHOUT_YOLO26":
        "A9_WITHOUT_YOLO26s_V5_C",

    "WITHOUT_YOLOV8":
        "A10_WITHOUT_YOLOv8s_V5_C",

    "WITHOUT_FASTER_RCNN":
        "A11_WITHOUT_FasterRCNN_V5_A",

    "FAST_TWO_MODEL":
        "A13_TWO_MODELS"
}

methods = [
    FULL,
    *comparators.values()
]

assert len(set(methods)) == 14

METRICS = [
    "mAP50",
    "mAP75",
    "mAP50_95",
    "mean_top1_iou",
    "mean_oracle_iou"
]


# ==================================================
# Prediction loader
# ==================================================

def load_predictions(method):

    path = (
        ABL / "predictions"
        / f"{method}.jsonl"
    )

    predictions = {}

    with path.open(
        encoding="utf-8"
    ) as f:

        for line in f:

            row = json.loads(line)

            digest = row["sha256"]

            assert digest in eligible

            assert digest not in predictions

            assert row["coordinate_frame"] == (
                "NORMALIZED_XYXY"
            )

            boxes = np.asarray(
                row["boxes"],
                dtype=float
            ).reshape(-1, 4)

            scores = np.asarray(
                row["scores"],
                dtype=float
            )

            assert len(boxes) == len(scores)

            assert np.isfinite(boxes).all()
            assert np.isfinite(scores).all()

            order = np.argsort(
                -scores, kind="stable"
            )

            predictions[digest] = (
                boxes[order],
                scores[order]
            )

    assert set(predictions) == eligible

    return predictions


# ==================================================
# Efficient image-level matching cache
#
# Matching is independent between image copies.
# Repeated bootstrap images receive independent
# copies of their GT and prediction matches.
# ==================================================

def prepare_cache(predictions):

    image_ids = []

    all_scores = []

    all_tp = []

    top1 = np.zeros(len(valid))

    oracle = np.zeros(len(valid))

    for digest in digests:

        index = image_index[digest]

        boxes, scores = predictions[digest]

        gt = ground_truth[digest]

        n = len(boxes)

        if n and len(gt):

            ious = iou_matrix(
                boxes,
                gt
            )

            top1[index] = float(
                ious[0].max()
            )

            oracle[index] = float(
                ious.max()
            )

        else:

            ious = np.zeros(
                (n, len(gt))
            )

        tp = np.zeros(
            (n, len(IOU_THRESHOLDS)),
            dtype=np.int8
        )

        # Confidence-ordered, one-to-one
        # matching for each IoU threshold.

        for j, threshold in enumerate(
            IOU_THRESHOLDS
        ):

            matched = np.zeros(
                len(gt),
                dtype=bool
            )

            for k in range(n):

                if not len(gt):
                    break

                candidates = np.where(
                    ~matched,
                    ious[k],
                    -1.0
                )

                best = int(
                    np.argmax(candidates)
                )

                if candidates[best] >= threshold:

                    matched[best] = True
                    tp[k, j] = 1

        image_ids.extend(
            [index] * n
        )

        all_scores.extend(
            scores.tolist()
        )

        all_tp.append(tp)

    image_ids = np.asarray(
        image_ids, dtype=int
    )

    all_scores = np.asarray(
        all_scores, dtype=float
    )

    all_tp = np.concatenate(
        all_tp,
        axis=0
    )

    order = np.argsort(
        -all_scores,
        kind="stable"
    )

    return {
        "image_ids":
            image_ids[order],

        "scores":
            all_scores[order],

        "tp":
            all_tp[order],

        "top1": top1,

        "oracle": oracle
    }


# ==================================================
# Weighted bootstrap evaluation
# ==================================================

def evaluate_counts(cache, counts):

    counts = np.asarray(
        counts,
        dtype=np.int64
    )

    total_gt = int(
        counts @ gt_counts
    )

    positive_count = int(
        counts @ labels
    )

    if (
        total_gt == 0
        or positive_count == 0
    ):

        return np.full(
            len(METRICS),
            np.nan
        )

    weights = counts[
        cache["image_ids"]
    ]

    active = weights > 0

    weights = weights[active]

    tp = cache["tp"][active]

    ap = np.zeros(
        len(IOU_THRESHOLDS)
    )

    if len(weights):

        cumulative_tp = np.cumsum(
            tp * weights[:, None],
            axis=0
        )

        cumulative_predictions = (
            np.cumsum(weights)
        )

        for j in range(
            len(IOU_THRESHOLDS)
        ):

            recall = (
                cumulative_tp[:, j]
                / total_gt
            )

            precision = (
                cumulative_tp[:, j]
                / cumulative_predictions
            )

            precision = (
                np.maximum.accumulate(
                    precision[::-1]
                )[::-1]
            )

            indices = np.searchsorted(
                recall,
                RECALL_POINTS,
                side="left"
            )

            interpolated = np.zeros(
                len(RECALL_POINTS)
            )

            inside = indices < len(
                precision
            )

            interpolated[inside] = (
                precision[indices[inside]]
            )

            ap[j] = interpolated.mean()

    top1 = float(
        (
            counts
            * labels
            * cache["top1"]
        ).sum()
        / positive_count
    )

    oracle = float(
        (
            counts
            * labels
            * cache["oracle"]
        ).sum()
        / positive_count
    )

    return np.asarray([
        ap[0],
        ap[5],
        ap.mean(),
        top1,
        oracle
    ])


# ==================================================
# Validate accelerated evaluation against original
# ==================================================

caches = {}

point_estimates = {}

input_hashes = {}

print("\nMETRIC REPRODUCTION")

for method in methods:

    predictions = load_predictions(
        method
    )

    original = evaluate(
        predictions
    )

    cache = prepare_cache(
        predictions
    )

    accelerated = evaluate_counts(
        cache,
        np.ones(
            len(valid),
            dtype=int
        )
    )

    expected = np.asarray([
        original[m]
        for m in METRICS
    ])

    previous = ablation.loc[
        ablation.method.eq(method)
    ].iloc[0]

    previous_values = np.asarray([
        previous[m]
        for m in METRICS
    ])

    assert np.allclose(
        expected,
        previous_values,
        atol=1e-8,
        rtol=0
    )

    difference = float(
        np.max(
            np.abs(
                accelerated - expected
            )
        )
    )

    print(
        f"{method}: "
        f"mAP50-95={accelerated[2]:.8f}"
        f" | Max diff={difference:.3e}"
    )

    assert difference <= 1e-6, (
        f"Metric mismatch: {method}. "
        "Bootstrap stopped to avoid using "
        "a different evaluation definition."
    )

    caches[method] = cache

    point_estimates[method] = expected

    input_hashes[method] = sha256_file(
        ABL / "predictions"
        / f"{method}.jsonl"
    )

print("All metric reproductions: PASS")


# ==================================================
# Generate paired patient-group resamples
# ==================================================

def generate_counts(mask, n_iterations, seed):

    rng = np.random.default_rng(
        seed
    )

    active_indices = np.flatnonzero(
        mask
    )

    active_groups = patient_groups[
        active_indices
    ]

    groups, inverse = np.unique(
        active_groups,
        return_inverse=True
    )

    n_groups = len(groups)

    output = np.zeros(
        (n_iterations, len(valid)),
        dtype=np.int32
    )

    for b in range(n_iterations):

        while True:

            sampled = rng.integers(
                0,
                n_groups,
                size=n_groups
            )

            frequencies = np.bincount(
                sampled,
                minlength=n_groups
            )

            counts = np.zeros(
                len(valid),
                dtype=np.int32
            )

            counts[active_indices] = (
                frequencies[inverse]
            )

            if (
                counts @ labels > 0
                and counts @ (1 - labels) > 0
            ):

                output[b] = counts

                break

    return output, n_groups


all_mask = np.ones(
    len(valid),
    dtype=bool
)

all_counts, all_groups = generate_counts(
    all_mask,
    N_BOOTSTRAP,
    SEED
)

known_counts, known_groups = generate_counts(
    known_patient,
    N_BOOTSTRAP,
    SEED + 1
)

np.savez_compressed(
    OUT / "paired_bootstrap_resamples.npz",

    all_counts=all_counts,

    known_patient_counts=known_counts,

    image_sha256=np.asarray(digests)
)

print("\nBOOTSTRAP POPULATIONS")

print(
    "All images:",
    len(valid),
    "| Groups:",
    all_groups
)

print(
    "Known patient images:",
    known_patient.sum(),
    "| Groups:",
    known_groups,
    "| Positive:",
    labels[known_patient].sum()
)


# ==================================================
# Bootstrap all methods on shared resamples
# ==================================================

def run_bootstrap(
    population,
    counts,
    selected_methods
):

    output = {}

    print(
        "\nBOOTSTRAP:",
        population
    )

    for method in selected_methods:

        t0 = time.perf_counter()

        values = np.asarray([
            evaluate_counts(
                caches[method],
                row
            )

            for row in counts
        ])

        assert values.shape == (
            len(counts),
            len(METRICS)
        )

        assert np.isfinite(values).all()

        output[method] = values

        print(
            f"{method}: "
            f"{len(values)} iterations"
            f" | "
            f"{time.perf_counter() - t0:.2f} s",
            flush=True
        )

    return output


all_bootstrap = run_bootstrap(
    "ALL_IMAGES",
    all_counts,
    methods
)

# Targeted sensitivity analysis.
# All known-patient comparisons use
# the same 5000 resamples.

sensitivity_methods = [
    FULL,

    comparators["INDIVIDUAL_YOLO11"],

    comparators["NO_ANATOMY"],

    comparators["NO_POST_ANATOMY"],

    comparators["NO_CONSENSUS"],

    comparators["FAST_TWO_MODEL"]
]

known_bootstrap = run_bootstrap(
    "KNOWN_PATIENTS_ONLY",
    known_counts,
    sensitivity_methods
)


# ==================================================
# Save complete bootstrap distributions
# ==================================================

np.savez_compressed(
    OUT / "all_bootstrap_metrics.npz",

    methods=np.asarray(methods),

    metrics=np.asarray(METRICS),

    values=np.stack([
        all_bootstrap[m]
        for m in methods
    ])
)

np.savez_compressed(
    OUT / "known_patient_bootstrap_metrics.npz",

    methods=np.asarray(
        sensitivity_methods
    ),

    metrics=np.asarray(METRICS),

    values=np.stack([
        known_bootstrap[m]
        for m in sensitivity_methods
    ])
)


# ==================================================
# Paired confidence intervals
# ==================================================

def summarize(
    population,
    bootstrap,
    mask
):

    rows = []

    counts = mask.astype(int)

    full_point = evaluate_counts(
        caches[FULL],
        counts
    )

    for name, method in (
        comparators.items()
    ):

        if method not in bootstrap:
            continue

        comparator_point = (
            evaluate_counts(
                caches[method],
                counts
            )
        )

        differences = (
            bootstrap[FULL]
            - bootstrap[method]
        )

        for j, metric in enumerate(
            METRICS
        ):

            delta = differences[:, j]

            low, high = np.percentile(
                delta,
                [2.5, 97.5]
            )

            rows.append({
                "population": population,

                "comparison": name,

                "reference": FULL,

                "comparator": method,

                "metric": metric,

                "reference_value":
                    float(full_point[j]),

                "comparator_value":
                    float(comparator_point[j]),

                "delta_pp":
                    100 * float(
                        full_point[j]
                        - comparator_point[j]
                    ),

                "bootstrap_mean_delta_pp":
                    100 * float(delta.mean()),

                "ci95_low_pp":
                    100 * float(low),

                "ci95_high_pp":
                    100 * float(high),

                "bootstrap_positive_fraction":
                    float(
                        np.mean(delta > 0)
                    ),

                "bootstrap_tie_fraction":
                    float(
                        np.mean(
                            np.abs(delta) <= 1e-12
                        )
                    ),

                "ci_excludes_zero":
                    bool(
                        low > 0
                        or high < 0
                    ),

                "bootstrap_iterations":
                    len(delta)
            })

    return pd.DataFrame(rows)


all_summary = summarize(
    "ALL_IMAGES",
    all_bootstrap,
    all_mask
)

known_summary = summarize(
    "KNOWN_PATIENTS_ONLY",
    known_bootstrap,
    known_patient
)

summary = pd.concat(
    [
        all_summary,
        known_summary
    ],
    ignore_index=True
)

summary.to_csv(
    OUT / "paired_bootstrap_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Individual method intervals
# ==================================================

absolute_records = []

for population, bootstrap, mask in [
    (
        "ALL_IMAGES",
        all_bootstrap,
        all_mask
    ),

    (
        "KNOWN_PATIENTS_ONLY",
        known_bootstrap,
        known_patient
    )
]:

    for method, values in (
        bootstrap.items()
    ):

        point = evaluate_counts(
            caches[method],
            mask.astype(int)
        )

        for j, metric in enumerate(
            METRICS
        ):

            low, high = np.percentile(
                values[:, j],
                [2.5, 97.5]
            )

            absolute_records.append({
                "population": population,
                "method": method,
                "metric": metric,

                "point_estimate":
                    float(point[j]),

                "ci95_low":
                    float(low),

                "ci95_high":
                    float(high)
            })

absolute = pd.DataFrame(
    absolute_records
)

absolute.to_csv(
    OUT / "absolute_metric_intervals.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Terminal summary
# ==================================================

columns = [
    "comparison",
    "delta_pp",
    "ci95_low_pp",
    "ci95_high_pp",
    "bootstrap_positive_fraction",
    "ci_excludes_zero"
]

primary = all_summary[
    all_summary.metric.eq(
        "mAP50_95"
    )
]

print("\nPAIRED BOOTSTRAP - MAP50-95")

print(
    primary[columns]
    .round(5)
    .to_string(index=False)
)

print("\nPAIRED BOOTSTRAP - TOP1 IOU")

print(
    all_summary[
        all_summary.metric.eq(
            "mean_top1_iou"
        )
    ][columns]
    .round(5)
    .to_string(index=False)
)

print("\nKNOWN PATIENT SENSITIVITY - MAP50-95")

print(
    known_summary[
        known_summary.metric.eq(
            "mAP50_95"
        )
    ][columns]
    .round(5)
    .to_string(index=False)
)

full_intervals = absolute[
    absolute.population.eq(
        "ALL_IMAGES"
    )
    & absolute.method.eq(FULL)
]

print("\nFULL HYBRID - ABSOLUTE 95% INTERVALS")

print(
    full_intervals[[
        "metric",
        "point_estimate",
        "ci95_low",
        "ci95_high"
    ]]
    .round(5)
    .to_string(index=False)
)


# ==================================================
# Generate thesis-ready confidence interval plot
# ==================================================

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

plot = primary.sort_values(
    "delta_pp"
).reset_index(drop=True)

fig, ax = plt.subplots(
    figsize=(10, 7)
)

y = np.arange(len(plot))

ax.hlines(
    y,
    plot.ci95_low_pp,
    plot.ci95_high_pp,
    color="#315B7D",
    linewidth=1.6
)

ax.scatter(
    plot.delta_pp,
    y,
    color="#18456A",
    s=30,
    zorder=3
)

ax.axvline(
    0,
    color="black",
    linestyle="--",
    linewidth=1
)

ax.set_yticks(y)

ax.set_yticklabels([
    v.replace("_", " ")
    for v in plot.comparison
])

ax.set_xlabel(
    "Difference in mAP50-95 "
    "(percentage points)"
)

ax.set_title(
    "Hybrid Detector MIX: "
    "paired patient-group bootstrap"
)

ax.grid(
    axis="x",
    alpha=0.20
)

fig.tight_layout()

fig.savefig(
    OUT / "paired_bootstrap_map50_95.png",
    dpi=600,
    bbox_inches="tight"
)

fig.savefig(
    OUT / "paired_bootstrap_map50_95.svg",
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# Final report
# ==================================================

def comparison_summary(name, population):

    frame = summary[
        summary.population.eq(population)
        & summary.comparison.eq(name)
        & summary.metric.eq("mAP50_95")
    ]

    assert len(frame) == 1

    return json.loads(
        frame.iloc[0].to_json()
    )


final_report = {
    "status":
        "PAIRED_PATIENT_BOOTSTRAP_COMPLETE",

    "group": group,

    "images": len(valid),

    "positive_images":
        int(labels.sum()),

    "patient_groups":
        int(all_groups),

    "known_patient_images":
        int(known_patient.sum()),

    "known_patient_positive_images":
        int(labels[known_patient].sum()),

    "known_patient_groups":
        int(known_groups),

    "bootstrap_iterations_per_population":
        N_BOOTSTRAP,

    "confidence_level":
        0.95,

    "methods":
        len(methods),

    "paired_comparisons":
        len(comparators),

    "primary_metric":
        "mAP50_95",

    "full_vs_individual":
        comparison_summary(
            "INDIVIDUAL_YOLO11",
            "ALL_IMAGES"
        ),

    "full_vs_no_anatomy":
        comparison_summary(
            "NO_ANATOMY",
            "ALL_IMAGES"
        ),

    "full_vs_no_post":
        comparison_summary(
            "NO_POST_ANATOMY",
            "ALL_IMAGES"
        ),

    "full_vs_fast":
        comparison_summary(
            "FAST_TWO_MODEL",
            "ALL_IMAGES"
        ),

    "known_patient_full_vs_no_anatomy":
        comparison_summary(
            "NO_ANATOMY",
            "KNOWN_PATIENTS_ONLY"
        ),

    "paired_patient_group_sampling":
        True,

    "metric_reproduction_pass":
        True,

    "percentile_bootstrap_intervals":
        True,

    "fixed_prediction_bootstrap":
        True,

    "model_selection_uncertainty_included":
        False,

    "multiple_comparison_adjustment":
        False,

    "fully_nested_evaluation":
        False,

    "test_images_used":
        False,

    "new_gpu_inference":
        False,

    "new_neural_network_training":
        False,

    "validation_lock_sha256":
        lock_hash,

    "prediction_sha256":
        input_hashes,

    "runtime_seconds":
        time.perf_counter() - started
}

(OUT / "paired_bootstrap_report.json").write_text(
    json.dumps(
        final_report,
        indent=2
    ),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")

compact = {
    key: value

    for key, value in final_report.items()

    if key != "prediction_sha256"
}

print(
    json.dumps(
        compact,
        indent=2
    )
)

print("\nRESULTS:", OUT)

