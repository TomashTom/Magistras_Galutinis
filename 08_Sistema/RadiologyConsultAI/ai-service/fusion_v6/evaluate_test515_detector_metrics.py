import ast
import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"
FUSION = RESULTS / "fusion_v6"
FINAL = FUSION / "final_component"

TEST = FUSION / "final_test_evaluation/TEST515"
EVAL = TEST / "detector_evaluation_complete"

OUT = TEST / "detector_final_metrics"
OUT.mkdir(parents=True, exist_ok=True)

PRIMARY = "MIX_FULL_HYBRID"

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
RECALL_POINTS = np.linspace(0, 1, 101)

N_BOOTSTRAP = 5000
SEED = 20261216

METRICS = [
    "mAP50",
    "mAP75",
    "mAP50_95",
    "mean_top1_iou",
    "mean_oracle_iou"
]

CONFIDENCE_LEVELS = [
    0.01, 0.05, 0.10, 0.25, 0.50
]

COMPARATORS = [
    "YOLO11s_V5_C",
    "YOLO26s_V5_C",
    "YOLOv8s_V5_C",
    "FasterRCNN_V5_A",
    "MIX_FULL_PRE",
    "MIX_FULL_RAW",
    "MIX_FULL_NO_ANATOMY",
    "MIX_FAST"
]

START = time.perf_counter()

print("=" * 75)
print("TEST515 - FINAL DETECTOR METRICS")
print("=" * 75)


def sha(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def entry(path):

    path = Path(path).resolve()

    return {
        "path": str(path),
        "sha256": sha(path)
    }


def verify(item):

    path = Path(item["path"])

    assert path.is_file(), path
    assert sha(path) == item["sha256"], path

    return path


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def save_csv(frame, name):

    path = OUT / f"{name}.csv"

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    frame.to_csv(
        temporary,
        index=False,
        encoding="utf-8-sig"
    )

    temporary.replace(path)

    return entry(path)


# ==================================================
# 1. Verify complete Fusion V6 freeze.
# ==================================================

lock_path = FINAL / "fusion_v6_FROZEN.json"
lock = read_json(lock_path)

assert lock["status"] == "FULL_FUSION_V6_FROZEN"


def verify_frozen():

    assert sha(lock_path) == (
        FINAL / "fusion_v6_FROZEN.sha256"
    ).read_text(
        encoding="utf-8-sig"
    ).split()[0]

    verify(lock["configuration"])
    verify(lock["source_code"])

    for component in lock["frozen_components"].values():

        for item in component.values():
            verify(item)

    for item in lock["algorithm_dependencies"].values():
        verify(item)

    for item in lock["model_artifacts"].values():
        verify(item)


verify_frozen()

print("Full Fusion V6 FROZEN: PASS")


# ==================================================
# 2. Verify previously measured predictions.
# ==================================================

report_path = EVAL / "complete_detector_inference_report.json"
report = read_json(report_path)

assert report["status"] == (
    "TEST515_ALL_DETECTOR_INFERENCE_COMPLETE"
)

assert report["total_methods"] == 52

assert not report["parameter_optimization"]
assert not report["test_based_model_selection"]

for item in report["outputs"].values():
    verify(item)

manifest_path = verify(
    report["detection_manifest"]
)

manifest = pd.read_csv(
    manifest_path,
    keep_default_na=False
).sort_values("sha256").reset_index(drop=True)

case_frame = pd.read_csv(
    verify(
        report["outputs"]["all_case_predictions"]
    )
)

candidate_frame = pd.read_csv(
    verify(
        report["outputs"]["all_candidate_predictions"]
    )
)

gt_frame = pd.read_csv(
    verify(
        report["outputs"]["ground_truth_boxes"]
    )
)

localization = pd.read_csv(
    verify(
        report["outputs"]["localization_summary"]
    )
)

assert len(manifest) == 515
assert manifest.sha256.is_unique

assert len(case_frame) == 26780
assert len(candidate_frame) == 357562
assert len(gt_frame) == 260

assert case_frame.method.nunique() == 52

assert not candidate_frame.duplicated([
    "method", "sha256", "rank"
]).any()

assert not case_frame.duplicated([
    "method", "sha256"
]).any()

assert len(candidate_frame) == int(
    case_frame.candidate_count.sum()
)

prep = read_json(
    TEST / "detector_preparation"
    / "test515_detector_preparation_report.json"
)

DUPLICATE_SHA = prep["known_duplicate_sha256"]

assert DUPLICATE_SHA in set(manifest.sha256)

protected = pd.read_csv(
    verify(lock["protected_test_registry"]),
    dtype=str
)

protected_ids = set(

    protected.loc[
        protected.test_set.eq("TEST515"),
        "sha256"
    ]
)

assert protected_ids == set(manifest.sha256)

print("Existing TEST515 predictions: PASS")
print("Candidate boxes:", len(candidate_frame))
print("Ground-truth boxes:", len(gt_frame))


# ==================================================
# 3. Reuse original VALID metric implementations.
# ==================================================

def extract_functions(path, names, namespace):

    tree = ast.parse(
        Path(path).read_text(encoding="utf-8-sig")
    )

    selected = [

        node for node in tree.body

        if isinstance(node, ast.FunctionDef)

        and node.name in names
    ]

    assert {node.name for node in selected} == set(names)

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


metric_source = (
    EXP / "evaluate_detector_mix_individual.py"
)

baseline_source = (
    EXP / "run_detector_mix_baseline.py"
)

bootstrap_source = (
    EXP / "run_detector_mix_patient_bootstrap.py"
)

metric_ns = extract_functions(

    metric_source,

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

    baseline_source,

    ["iou_matrix"],

    {"np": np}
)

detection_ap = metric_ns["detection_ap"]

detection_metrics = metric_ns["detection_metrics"]

iou_matrix = iou_ns["iou_matrix"]

print("Original AP functions: LOADED")
print("Original IoU function: LOADED")
print("AP interpolation points:", len(RECALL_POINTS))
print("IoU thresholds:", IOU_THRESHOLDS.tolist())


# ==================================================
# 4. Prepare original normalized bounding boxes.
# ==================================================

digests = manifest.sha256.tolist()

labels = manifest.label.to_numpy(dtype=np.int64)

assert labels.sum() == 255

image_index = {

    digest: i

    for i, digest in enumerate(digests)
}

ground_truth = {}

for digest, group in gt_frame.groupby("sha256"):

    ground_truth[digest] = group[
        ["x1", "y1", "x2", "y2"]
    ].to_numpy(dtype=float)

for digest in digests:

    if digest not in ground_truth:

        ground_truth[digest] = np.empty((0, 4))

gt_counts = np.asarray([

    len(ground_truth[digest])

    for digest in digests

], dtype=np.int64)

assert gt_counts.sum() == 260

assert np.array_equal(
    gt_counts > 0,
    labels == 1
)

method_ids = sorted(case_frame.method.unique())

assert PRIMARY in method_ids
assert set(COMPARATORS).issubset(method_ids)

prepared = {}

print("\nPREPARING DETECTION CASES")

for method in method_ids:

    candidates = candidate_frame[
        candidate_frame.method.eq(method)
    ].sort_values(["sha256", "rank"])

    by_image = {

        digest: group

        for digest, group in candidates.groupby(
            "sha256",
            sort=False
        )
    }

    cases = []

    for digest in digests:

        group = by_image.get(digest)

        if group is None:

            boxes = np.empty((0, 4))
            scores = np.empty(0)

        else:

            boxes = group[
                ["x1", "y1", "x2", "y2"]
            ].to_numpy(dtype=float)

            scores = group.score.to_numpy(dtype=float)

        assert np.isfinite(boxes).all()
        assert np.isfinite(scores).all()

        assert len(boxes) == len(scores)

        order = np.argsort(
            -scores,
            kind="stable"
        )

        boxes = boxes[order]
        scores = scores[order]

        gt = ground_truth[digest]

        cases.append({

            "sha256": digest,

            "gt": gt,

            "boxes": boxes,

            "scores": scores,

            "ious": iou_matrix(boxes, gt)
        })

    assert len(cases) == 515

    assert sum(
        len(case["scores"]) for case in cases
    ) == len(candidates)

    prepared[method] = cases

print("Prepared methods:", len(prepared))


# ==================================================
# 5. Original AP and fixed-confidence metrics.
# ==================================================

mask515 = np.ones(515, dtype=bool)

mask514 = manifest.sha256.ne(
    DUPLICATE_SHA
).to_numpy()

assert mask514.sum() == 514

populations = {

    "TEST515": mask515,

    "TEST514": mask514
}

ap_records = []
threshold_records = []
source_records = []

for dataset, mask in populations.items():

    print("\nEVALUATING:", dataset)

    indices = np.flatnonzero(mask)

    for number, method in enumerate(method_ids, 1):

        cases = [
            prepared[method][i]
            for i in indices
        ]

        measured = detection_ap(cases)

        ap_records.append({

            "dataset": dataset,

            "method": method,

            "images": len(cases),

            "positive_images":
                int(labels[indices].sum()),

            **measured
        })

        for confidence in CONFIDENCE_LEVELS:

            for iou_threshold in [0.50, 0.75]:

                result = detection_metrics(

                    cases,

                    confidence=confidence,

                    iou_threshold=iou_threshold
                )

                assert (

                    result["detection_tp"]

                    + result["detection_fn"]

                    == measured["ground_truth_boxes"]
                )

                threshold_records.append({

                    "dataset": dataset,

                    "method": method,

                    "confidence": confidence,

                    "iou_threshold": iou_threshold,

                    "images": len(cases),

                    **result,

                    "fp_per_image":

                        result["detection_fp"]

                        / len(cases)
                })

        for source in sorted(manifest.source.unique()):

            source_mask = (

                mask

                & manifest.source.eq(source).to_numpy()
            )

            source_indices = np.flatnonzero(source_mask)

            source_cases = [

                prepared[method][i]

                for i in source_indices
            ]

            if not len(source_cases):
                continue

            total_gt = sum(

                len(c["gt"])

                for c in source_cases
            )

            if total_gt:

                result = detection_ap(source_cases)

            else:

                result = {

                    "mAP50": np.nan,

                    "mAP75": np.nan,

                    "mAP50_95": np.nan,

                    "ground_truth_boxes": 0,

                    "cached_prediction_boxes":

                        sum(
                            len(c["scores"])
                            for c in source_cases
                        )
                }

            source_records.append({

                "dataset": dataset,

                "method": method,

                "source": source,

                "images": len(source_cases),

                **result
            })

        if number % 10 == 0 or number == 52:

            print(
                f"  METHODS {number}/52",
                flush=True
            )

ap_summary = pd.DataFrame(ap_records)

threshold_summary = pd.DataFrame(threshold_records)

source_summary = pd.DataFrame(source_records)

assert len(ap_summary) == 104

assert len(threshold_summary) == (

    2 * 52 * len(CONFIDENCE_LEVELS) * 2
)

combined = ap_summary.merge(

    localization,

    on=["dataset", "method"],

    suffixes=("", "_localization"),

    validate="one_to_one"
)

assert len(combined) == 104

outputs = {}

outputs["ap_summary"] = save_csv(

    ap_summary,

    "all_52_detection_ap"
)

outputs["fixed_threshold_summary"] = save_csv(

    threshold_summary,

    "fixed_confidence_detection_metrics"
)

outputs["source_specific_ap"] = save_csv(

    source_summary,

    "source_specific_detection_ap"
)

outputs["combined_metrics"] = save_csv(

    combined,

    "complete_detection_metrics"
)

print("\nTEST515 - ALL 52 DETECTION METHODS")

print(

    combined[
        combined.dataset.eq("TEST515")
    ][[

        "method",

        "mAP50",

        "mAP75",

        "mAP50_95",

        "mean_top1_iou",

        "top1_hit50"

    ]].sort_values(

        "mAP50_95",

        ascending=False

    ).round(5).to_string(index=False)
)


# ==================================================
# 6. Precision-recall coordinates and lesion matching.
# ==================================================

pr_records = []
lesion_records = []

for method in method_ids:

    cases = prepared[method]

    for dataset, mask in populations.items():

        indices = np.flatnonzero(mask)

        total_gt = int(gt_counts[indices].sum())

        detections = []

        for i in indices:

            for j, score in enumerate(
                cases[i]["scores"]
            ):

                detections.append(

                    (float(score), int(i), int(j))
                )

        detections.sort(key=lambda x: -x[0])

        for threshold in [0.50, 0.75]:

            matched = [

                np.zeros(len(case["gt"]), dtype=bool)

                for case in cases
            ]

            matched_score = [

                np.full(len(case["gt"]), np.nan)

                for case in cases
            ]

            matched_iou = [

                np.full(len(case["gt"]), np.nan)

                for case in cases
            ]

            tp = np.zeros(len(detections), dtype=float)

            for index, (score, i, j) in enumerate(
                detections
            ):

                if not len(cases[i]["gt"]):
                    continue

                values = cases[i]["ious"][j].copy()

                values[matched[i]] = -1

                best = int(np.argmax(values))

                if values[best] >= threshold:

                    tp[index] = 1

                    matched[i][best] = True

                    matched_score[i][best] = score

                    matched_iou[i][best] = values[best]

            cumulative_tp = np.cumsum(tp)

            if len(tp):

                recall = cumulative_tp / total_gt

                precision = cumulative_tp / np.arange(
                    1, len(tp)+1
                )

                envelope = np.maximum.accumulate(
                    precision[::-1]
                )[::-1]

                positions = np.searchsorted(

                    recall,

                    RECALL_POINTS,

                    side="left"
                )

                interpolated = np.zeros(101)

                inside = positions < len(envelope)

                interpolated[inside] = (
                    envelope[positions[inside]]
                )

            else:

                interpolated = np.zeros(101)

            metric = (
                "mAP50"
                if threshold == 0.50
                else "mAP75"
            )

            expected_ap = ap_summary.loc[

                ap_summary.dataset.eq(dataset)

                & ap_summary.method.eq(method),

                metric
            ].iloc[0]

            assert abs(

                interpolated.mean()

                - expected_ap

            ) < 1e-10

            for recall_value, precision_value in zip(

                RECALL_POINTS,

                interpolated
            ):

                pr_records.append({

                    "dataset": dataset,

                    "method": method,

                    "iou_threshold": threshold,

                    "recall": recall_value,

                    "interpolated_precision":
                        precision_value
                })

            for i in indices:

                for j in range(len(cases[i]["gt"])):

                    lesion_records.append({

                        "dataset": dataset,

                        "method": method,

                        "sha256": digests[i],

                        "gt_index": j,

                        "iou_threshold": threshold,

                        "matched": bool(matched[i][j]),

                        "matched_score":
                            matched_score[i][j],

                        "matched_iou":
                            matched_iou[i][j]
                    })

pr_frame = pd.DataFrame(pr_records)

lesions = pd.DataFrame(lesion_records)

outputs["pr_curve_coordinates"] = save_csv(

    pr_frame,

    "all_52_interpolated_pr_curves"
)

outputs["lesion_level_matching"] = save_csv(

    lesions,

    "lesion_level_one_to_one_matching"
)

print("\nPR curves and one-to-one lesion matching: PASS")


# ==================================================
# 7. TEST514 sensitivity analysis.
# ==================================================

full = combined[
    combined.dataset.eq("TEST515")
].set_index("method")

reduced = combined[
    combined.dataset.eq("TEST514")
].set_index("method")

sensitivity_records = []

for method in method_ids:

    for metric in [

        "mAP50",

        "mAP75",

        "mAP50_95",

        "mean_top1_iou",

        "top1_hit50",

        "top1_hit75",

        "oracle_hit50"
    ]:

        a = float(full.loc[method, metric])

        b = float(reduced.loc[method, metric])

        sensitivity_records.append({

            "method": method,

            "metric": metric,

            "TEST515": a,

            "TEST514": b,

            "difference": b-a
        })

sensitivity = pd.DataFrame(sensitivity_records)

outputs["test514_sensitivity"] = save_csv(

    sensitivity,

    "TEST514_detector_sensitivity_analysis"
)

print("\nPRIMARY MIX - TEST514 SENSITIVITY")

print(

    sensitivity[
        sensitivity.method.eq(PRIMARY)
    ].round(6).to_string(index=False)
)


# ==================================================
# 8. Prepare exact original bootstrap cache.
# ==================================================

bootstrap_ns = extract_functions(

    bootstrap_source,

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


def prepare_bootstrap_cache(cases):

    detections = []

    top1 = np.zeros(len(cases), dtype=float)

    oracle = np.zeros(len(cases), dtype=float)

    for i, case in enumerate(cases):

        if case["ious"].size:

            top1[i] = case["ious"][0].max()

            oracle[i] = case["ious"].max()

        for j, score in enumerate(case["scores"]):

            detections.append(

                (float(score), i, j)
            )

    detections.sort(key=lambda x: -x[0])

    image_ids = np.asarray([

        x[1] for x in detections

    ], dtype=np.int64)

    tp = np.zeros(

        (len(detections), len(IOU_THRESHOLDS)),

        dtype=np.float64
    )

    for k, threshold in enumerate(IOU_THRESHOLDS):

        matched = [

            np.zeros(len(c["gt"]), dtype=bool)

            for c in cases
        ]

        for index, (_, i, j) in enumerate(detections):

            case = cases[i]

            if not len(case["gt"]):
                continue

            values = case["ious"][j].copy()

            values[matched[i]] = -1

            best = int(np.argmax(values))

            if values[best] >= threshold:

                tp[index, k] = 1

                matched[i][best] = True

    return {

        "image_ids": image_ids,

        "tp": tp,

        "top1": top1,

        "oracle": oracle
    }


bootstrap_methods = [PRIMARY] + COMPARATORS

bootstrap_caches = {

    method: prepare_bootstrap_cache(
        prepared[method]
    )

    for method in bootstrap_methods
}

print("\nBOOTSTRAP METRIC REPRODUCTION")

for method in bootstrap_methods:

    for dataset, mask in populations.items():

        actual = evaluate_counts(

            bootstrap_caches[method],

            mask.astype(np.int64)
        )

        reference = combined.loc[

            combined.dataset.eq(dataset)

            & combined.method.eq(method),

            METRICS

        ].iloc[0].to_numpy(dtype=float)

        difference = np.max(

            np.abs(actual-reference)
        )

        assert difference < 1e-8, (

            method,

            dataset,

            actual,

            reference
        )

print("Original bootstrap metric reproduction: PASS")


# ==================================================
# 9. Paired patient-group bootstrap.
# ==================================================

patient_group = (

    manifest.patient_group.astype(str)

    .str.strip()
)

unknown = patient_group.str.lower().isin([

    "", "unknown", "nan", "none", "n/a"
])

group_ids = np.where(

    unknown,

    "UNKNOWN_IMAGE:" + manifest.sha256,

    patient_group
)

print("\nPatient/image groups:", len(set(group_ids)))

print("Unknown patient identities:", int(unknown.sum()))

bootstrap_populations = {

    "TEST515_ALL": mask515,

    "TEST515_KNOWN_PATIENTS": (

        mask515 & ~unknown.to_numpy()
    ),

    "TEST514_ALL": mask514
}


def generate_counts(mask, seed):

    indices = np.flatnonzero(mask)

    active_groups = sorted(

        set(group_ids[indices])
    )

    group_positions = {

        group: i

        for i, group in enumerate(active_groups)
    }

    group_index = np.asarray([

        group_positions[group_ids[i]]

        for i in indices

    ], dtype=np.int64)

    n_groups = len(active_groups)

    rng = np.random.default_rng(seed)

    sampled_groups = rng.integers(

        0,

        n_groups,

        size=(N_BOOTSTRAP, n_groups)
    )

    result = np.zeros(

        (N_BOOTSTRAP, len(manifest)),

        dtype=np.int16
    )

    for iteration in range(N_BOOTSTRAP):

        multiplicity = np.bincount(

            sampled_groups[iteration],

            minlength=n_groups
        )

        result[iteration, indices] = (

            multiplicity[group_index]
        )

    return result, n_groups


bootstrap_records = []

for pop_index, (population, mask) in enumerate(

    bootstrap_populations.items()
):

    print("\nBOOTSTRAP POPULATION:", population)

    assert int(gt_counts[mask].sum()) > 0

    counts, n_groups = generate_counts(

        mask,

        SEED + pop_index
    )

    actual = {}

    point = {}

    for method in bootstrap_methods:

        cache = bootstrap_caches[method]

        point[method] = evaluate_counts(

            cache,

            mask.astype(np.int64)
        )

        measured = np.empty(

            (N_BOOTSTRAP, len(METRICS)),

            dtype=np.float64
        )

        for iteration in range(N_BOOTSTRAP):

            measured[iteration] = evaluate_counts(

                cache,

                counts[iteration]
            )

        actual[method] = measured

        print(

            method,

            "| bootstrap iterations:", N_BOOTSTRAP,

            flush=True
        )

    np.savez_compressed(

        OUT / f"bootstrap_{population}.npz",

        methods=np.asarray(bootstrap_methods),

        metrics=np.asarray(METRICS),

        values=np.stack([

            actual[m]

            for m in bootstrap_methods
        ]),

        sampling_counts=counts
    )

    for comparator in COMPARATORS:

        differences = (

            actual[PRIMARY]

            - actual[comparator]
        )

        observed = (

            point[PRIMARY]

            - point[comparator]
        )

        for j, metric in enumerate(METRICS):

            values = differences[:, j]

            values = values[np.isfinite(values)]

            assert len(values) > 0

            lower, upper = np.quantile(

                values,

                [0.025, 0.975]
            )

            bootstrap_records.append({

                "population": population,

                "images": int(mask.sum()),

                "positive_images":
                    int(labels[mask].sum()),

                "patient_or_image_groups": n_groups,

                "primary": PRIMARY,

                "comparator": comparator,

                "metric": metric,

                "iterations": len(values),

                "difference": float(observed[j]),

                "ci95_lower": float(lower),

                "ci95_upper": float(upper),

                "bootstrap_positive_fraction":

                    float((values > 0).mean()),

                "ci_excludes_zero":

                    bool(lower > 0 or upper < 0)
            })

bootstrap = pd.DataFrame(bootstrap_records)

assert len(bootstrap) == 3*8*5

outputs["paired_bootstrap"] = save_csv(

    bootstrap,

    "paired_detector_patient_bootstrap"
)

print("\nPRIMARY DETECTOR MIX - PAIRED BOOTSTRAP mAP50-95")

print(

    bootstrap[

        bootstrap.population.eq("TEST515_ALL")

        & bootstrap.metric.eq("mAP50_95")

    ][[

        "comparator",

        "difference",

        "ci95_lower",

        "ci95_upper",

        "ci_excludes_zero"

    ]].round(5).to_string(index=False)
)


# ==================================================
# 10. Detector MIX anatomy and calibration ablation.
# ==================================================

ablation_methods = [

    PRIMARY,

    "MIX_FULL_PRE",

    "MIX_FULL_RAW",

    "MIX_FULL_NO_ANATOMY",

    "MIX_FAST"
]

ablation = combined[

    combined.method.isin(ablation_methods)
].copy()

outputs["detector_mix_ablation"] = save_csv(

    ablation,

    "detector_mix_test_ablation"
)

print("\nTEST515 - FROZEN DETECTOR MIX METHODS")

print(

    ablation[
        ablation.dataset.eq("TEST515")
    ][[

        "method",

        "mAP50",

        "mAP75",

        "mAP50_95",

        "mean_top1_iou",

        "top1_hit50",

        "mean_component_ms"

    ]].sort_values(

        "mAP50_95", ascending=False

    ).round(5).to_string(index=False)
)


# ==================================================
# 11. Primary method fixed-threshold results.
#
# All thresholds are descriptive.
# No selection or optimization is performed.
# ==================================================

primary_thresholds = threshold_summary[

    threshold_summary.dataset.eq("TEST515")

    & threshold_summary.method.eq(PRIMARY)

    & threshold_summary.iou_threshold.eq(0.50)
]

print("\nPRIMARY MIX - FIXED CONFIDENCE METRICS")

print(

    primary_thresholds[[

        "confidence",

        "detection_tp",

        "detection_fp",

        "detection_fn",

        "detection_precision",

        "detection_recall",

        "detection_f1",

        "fp_per_image"

    ]].round(5).to_string(index=False)
)


# ==================================================
# 12. Verify original results and FROZEN integrity.
# ==================================================

verify_frozen()

for item in report["outputs"].values():
    verify(item)

print("\nPOST-TEST FROZEN INTEGRITY: PASS")

for path in OUT.glob("bootstrap_*.npz"):

    outputs[path.stem] = entry(path)

final_report = {

    "status": "TEST515_FINAL_DETECTOR_METRICS_COMPLETE",

    "individual_detectors": 47,

    "frozen_mix_methods": 5,

    "total_methods": 52,

    "test515_images": 515,

    "test514_images": 514,

    "test515_ground_truth_boxes": 260,

    "test514_ground_truth_boxes":
        int(gt_counts[mask514].sum()),

    "candidate_prediction_rows":
        len(candidate_frame),

    "ap_summary_rows":
        len(ap_summary),

    "fixed_threshold_rows":
        len(threshold_summary),

    "source_specific_ap_rows":
        len(source_summary),

    "pr_curve_points":
        len(pr_frame),

    "lesion_matching_rows":
        len(lesions),

    "ap_interpolation_points":
        len(RECALL_POINTS),

    "iou_thresholds":
        IOU_THRESHOLDS.tolist(),

    "fixed_confidence_thresholds":
        CONFIDENCE_LEVELS,

    "bootstrap_iterations":
        N_BOOTSTRAP,

    "bootstrap_populations":
        len(bootstrap_populations),

    "bootstrap_methods":
        len(bootstrap_methods),

    "bootstrap_comparisons":
        len(bootstrap),

    "bootstrap_metric_reproduction_pass":
        True,

    "known_patient_images":
        int((~unknown).sum()),

    "unknown_patient_images":
        int(unknown.sum()),

    "multiple_comparison_adjustment":
        False,

    "primary_method":
        PRIMARY,

    "full_ap_evaluation_completed":
        True,

    "new_model_inference":
        False,

    "new_model_training":
        False,

    "parameter_optimization":
        False,

    "test_based_model_selection":
        False,

    "original_results_modified":
        False,

    "frozen_integrity_verified":
        True,

    "metric_source":
        entry(metric_source),

    "iou_source":
        entry(baseline_source),

    "bootstrap_source":
        entry(bootstrap_source),

    "original_inference_report":
        entry(report_path),

    "fusion_frozen_lock":
        entry(lock_path),

    "outputs": outputs,

    "runtime_seconds":
        time.perf_counter()-START
}

(OUT / "final_detector_metrics_report.json").write_text(

    json.dumps(

        final_report,

        indent=2,

        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in final_report.items()

    if not isinstance(value, dict)

}, indent=2))

print("\nRESULTS:", OUT)

