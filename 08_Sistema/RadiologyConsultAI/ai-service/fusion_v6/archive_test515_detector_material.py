import ast
import json
import hashlib
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image
from matplotlib.patches import Rectangle

from docx import Document
from docx.shared import Inches, Pt

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"
FUSION = RESULTS / "fusion_v6"

TEST = FUSION / "final_test_evaluation/TEST515"

EVAL = TEST / "detector_evaluation_complete"
METRIC = TEST / "detector_final_metrics"
MODERN = TEST / "detector_evaluation"

OUT = (
    RESULTS / "thesis_results_archive"
    / "final_test_results/TEST515/detection"
)

TABLES = OUT / "tables"
FIGURES = OUT / "figures"
FORMULAS = OUT / "mathematical_formulas"
SOURCE = OUT / "original_artifacts"
METHODS = OUT / "methodology"
WORD = OUT / "word_ready"
VISUALS = OUT / "visual_examples"

for path in [
    TABLES, FIGURES, FORMULAS, SOURCE,
    METHODS, WORD, VISUALS
]:
    path.mkdir(parents=True, exist_ok=True)

PRIMARY = "MIX_FULL_HYBRID"

SELECTED = [
    PRIMARY,
    "MIX_FULL_PRE",
    "MIX_FULL_RAW",
    "MIX_FULL_NO_ANATOMY",
    "MIX_FAST",
    "YOLO11s_V5_C",
    "YOLO26s_V5_C",
    "YOLOv8s_V5_C",
    "FasterRCNN_V5_A"
]

print("=" * 75)
print("TEST515 - DETECTOR SCIENTIFIC AND MATHEMATICAL ARCHIVE")
print("=" * 75)


def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def verify(item):
    path = Path(item["path"])
    assert path.is_file(), path
    assert sha(path) == item["sha256"], path
    return path


def copy_verified(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    assert sha(src) == sha(dst)


def save_table(frame, name, folder=TABLES):
    path = folder / f"{name}.csv"

    frame.to_csv(
        path, index=False, encoding="utf-8-sig"
    )

    return path


def save_figure(fig, name, folder=FIGURES):

    for extension in ["png", "svg", "pdf"]:

        fig.savefig(
            folder / f"{name}.{extension}",
            dpi=600,
            bbox_inches="tight"
        )

    plt.close(fig)


# ==================================================
# 1. Verify completed detector evaluation.
# ==================================================

report_path = METRIC / "final_detector_metrics_report.json"
report = read_json(report_path)

assert report["status"] == (
    "TEST515_FINAL_DETECTOR_METRICS_COMPLETE"
)

assert report["total_methods"] == 52
assert report["candidate_prediction_rows"] == 357562

assert report["bootstrap_metric_reproduction_pass"]

assert not report["new_model_inference"]
assert not report["parameter_optimization"]
assert not report["test_based_model_selection"]

lock_path = verify(report["fusion_frozen_lock"])
lock = read_json(lock_path)

assert lock["status"] == "FULL_FUSION_V6_FROZEN"


def verify_frozen():

    assert sha(lock_path) == (
        lock_path.parent / "fusion_v6_FROZEN.sha256"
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

for item in report["outputs"].values():
    verify(item)

inference = read_json(
    verify(report["original_inference_report"])
)

for item in inference["outputs"].values():
    verify(item)

modern_report = read_json(
    verify(inference["modern_inference_report"])
)

for item in modern_report["outputs"].values():
    verify(item)

print("Research integrity: PASS")


# ==================================================
# 2. Load measured results.
# ==================================================

summary = pd.read_csv(
    verify(report["outputs"]["combined_metrics"])
)

thresholds = pd.read_csv(
    verify(report["outputs"]["fixed_threshold_summary"])
)

source_summary = pd.read_csv(
    verify(report["outputs"]["source_specific_ap"])
)

bootstrap = pd.read_csv(
    verify(report["outputs"]["paired_bootstrap"])
)

pr = pd.read_csv(
    verify(report["outputs"]["pr_curve_coordinates"])
)

lesions = pd.read_csv(
    verify(report["outputs"]["lesion_level_matching"])
)

sensitivity = pd.read_csv(
    verify(report["outputs"]["test514_sensitivity"])
)

cases = pd.read_csv(
    verify(inference["outputs"]["all_case_predictions"])
)

candidates = pd.read_csv(
    verify(inference["outputs"]["all_candidate_predictions"])
)

gt = pd.read_csv(
    verify(inference["outputs"]["ground_truth_boxes"])
)

registry = pd.read_csv(
    verify(inference["outputs"]["complete_detector_registry"]),
    keep_default_na=False
)

fn_summary = pd.read_csv(
    verify(
        inference["outputs"]["classifier_fn_complementarity"]
    )
)

manifest = pd.read_csv(
    verify(inference["detection_manifest"]),
    keep_default_na=False
)

assert len(summary) == 104
assert len(cases) == 26780
assert len(candidates) == 357562
assert len(gt) == 260
assert len(registry) == 47

full = summary[
    summary.dataset.eq("TEST515")
].copy()

full = full.sort_values(
    "mAP50_95", ascending=False
)

indexed = full.set_index("method")

print("All 52 detector methods: PASS")


# ==================================================
# 3. Preserve original experimental artifacts.
# ==================================================

copied = 0

for root, name in [
    (EVAL, "complete_inference"),
    (METRIC, "final_metrics"),
    (
        TEST / "detector_preparation",
        "detector_preparation"
    ),
    (MODERN, "frozen_inference")
]:

    for path in root.rglob("*"):

        if not path.is_file():
            continue

        copy_verified(
            path,
            SOURCE / name / path.relative_to(root)
        )

        copied += 1

exposure = pd.read_csv(
    verify(
        inference["outputs"]["exposure_evidence_index"]
    )
)

for row in exposure.itertuples(index=False):

    path = Path(row.path)

    assert sha(path) == row.sha256

    copy_verified(
        path,
        SOURCE / "exposure_evidence" / row.file
    )

    copied += 1

print("Original artifacts copied:", copied)


# ==================================================
# 4. Preserve exact FROZEN mathematical configuration.
# ==================================================

config_path = verify(
    lock["frozen_components"]["DETECTOR"]["configuration"]
)

config = read_json(config_path)

copy_verified(
    config_path,
    FORMULAS / "frozen_detector_mix_config.json"
)

copy_verified(
    lock_path,
    FORMULAS / "fusion_v6_FROZEN.json"
)

config_registry = []

for component, entries in lock["frozen_components"].items():

    for kind, item in entries.items():

        path = verify(item)

        destination = (
            FORMULAS / "frozen_components"
            / component / path.name
        )

        copy_verified(path, destination)

        config_registry.append({
            "component": component,
            "kind": kind,
            "source": str(path),
            "archived_path": str(destination),
            "sha256": sha(path)
        })

for name, item in lock["algorithm_dependencies"].items():

    path = verify(item)

    destination = (
        FORMULAS / "algorithm_dependencies" / path.name
    )

    copy_verified(path, destination)

    config_registry.append({
        "component": "FUSION_DEPENDENCY",
        "kind": name,
        "source": str(path),
        "archived_path": str(destination),
        "sha256": sha(path)
    })

save_table(
    pd.DataFrame(config_registry),
    "frozen_mathematical_source_registry",
    FORMULAS
)

# Detector calibration artifacts.

calibrator_name = config["calibrator_file"]
calibrator_path = Path(calibrator_name)

if not calibrator_path.is_absolute():

    calibrator_path = config_path.parent / calibrator_path

assert calibrator_path.is_file(), calibrator_path

assert sha(calibrator_path) == config["calibrator_sha256"]

copy_verified(
    calibrator_path,
    FORMULAS / calibrator_path.name
)

print("Frozen mathematical configurations: SAVED")


# ==================================================
# 5. Preserve original mathematical source functions.
#
# Extract actual source code instead of reconstructing
# formulas from memory or inventing coefficients.
# ==================================================

source_names = [

    "detector_mix_final.py",

    "evaluate_detector_mix_individual.py",

    "run_detector_mix_baseline.py",

    "run_detector_mix_patient_bootstrap.py",

    "run_detector_mix_reliability.py",

    "fusion_v6_calibration.py",

    "fusion_v6_final.py",

    "anatomy_mix_final.py",

    "classifier_mix_final.py",

    "gradcam_mix_final.py",

    "build_final_zone_fusion_features.py",

    "evaluate_final_fusion_v6_zones.py",

    "run_detector_mix_inference.py",

    "evaluate_test515_detector_metrics.py",

    "evaluate_test515_frozen_detectors.py",

    "evaluate_test515_historical_detectors.py"
]

formula_source = FORMULAS / "original_algorithm_code"
formula_source.mkdir(exist_ok=True)

function_records = []
missing_sources = []

for filename in source_names:

    path = EXP / filename

    if not path.is_file():

        missing_sources.append(filename)
        continue

    destination = formula_source / filename

    copy_verified(path, destination)

    text = path.read_text(
        encoding="utf-8-sig"
    )

    tree = ast.parse(text)

    for node in ast.walk(tree):

        if not isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            continue

        body = ast.get_source_segment(
            text, node
        )

        if body is None:
            continue

        function_records.append({

            "source_file": filename,

            "function": node.name,

            "start_line": node.lineno,

            "end_line": node.end_lineno,

            "source_sha256": sha(path),

            "implementation": body
        })

function_frame = pd.DataFrame(function_records)

save_table(
    function_frame,
    "original_mathematical_function_catalog",
    FORMULAS
)

print(
    "Original function implementations:",
    len(function_frame)
)

print("Missing mathematical sources:", missing_sources)


# ==================================================
# 6. Document actual frozen Detector MIX coefficients.
# ==================================================

method_records = []

for name, method in config["methods"].items():

    method_records.append({

        "method": name,

        "members": json.dumps(method["members"]),

        "score_mode": method["score_mode"],

        "coordinate_mode": method["coordinate_mode"],

        "architecture_balance":
            method["architecture_balance"],

        "consensus_power":
            method["consensus_power"],

        "input_threshold":
            method["input_threshold"],

        "top_k_per_model":
            method["top_k_per_model"],

        "fusion_iou":
            method["fusion_iou"],

        "pre_anatomy":
            method["pre_anatomy"],

        "pre_anatomy_feature":
            method["pre_anatomy_feature"],

        "pre_anatomy_mode":
            method["pre_anatomy_mode"],

        "pre_anatomy_alpha":
            method["pre_anatomy_alpha"],

        "post_anatomy":
            method["post_anatomy"],

        "post_anatomy_feature":
            method["post_anatomy_feature"],

        "post_anatomy_mode":
            method["post_anatomy_mode"],

        "post_anatomy_alpha":
            method["post_anatomy_alpha"]
    })

math_config = pd.DataFrame(method_records)

save_table(
    math_config,
    "all_frozen_detector_mix_coefficients",
    FORMULAS
)


# ==================================================
# 7. Mathematical evaluation formulas.
# ==================================================

equations = [

    (
        "Bounding-box intersection",
        r"I=\max(0,\min(x_2^p,x_2^g)-\max(x_1^p,x_1^g))"
        r"\max(0,\min(y_2^p,y_2^g)-\max(y_1^p,y_1^g))"
    ),

    (
        "Bounding-box IoU",
        r"IoU=\frac{I}{A_p+A_g-I}"
    ),

    (
        "YOLO center to corner coordinates",
        r"x_1=c_x-\frac{w}{2},\quad"
        r"x_2=c_x+\frac{w}{2},\quad"
        r"y_1=c_y-\frac{h}{2},\quad"
        r"y_2=c_y+\frac{h}{2}"
    ),

    (
        "Normalized coordinates",
        r"\hat{x}=\frac{x}{W},\quad"
        r"\hat{y}=\frac{y}{H}"
    ),

    (
        "Greedy one-to-one ground truth matching",
        r"j^*=\arg\max_{j\in U_i}IoU(B_p,B_j^g)"
    ),

    (
        "True-positive condition",
        r"TP_p=\mathbf{1}[IoU(B_p,B_{j^*}^g)\geq t]"
    ),

    (
        "False-positive condition",
        r"FP_p=1-TP_p"
    ),

    (
        "Cumulative precision",
        r"P_k=\frac{\sum_{i=1}^{k}TP_i}{k}"
    ),

    (
        "Cumulative recall",
        r"R_k=\frac{\sum_{i=1}^{k}TP_i}{N_{GT}}"
    ),

    (
        "Interpolated precision",
        r"P_{\mathrm{interp}}(r)="
        r"\max_{\tilde r\geq r}P(\tilde r)"
    ),

    (
        "101-point average precision",
        r"AP_t=\frac{1}{101}"
        r"\sum_{j=0}^{100}P_{\mathrm{interp},t}(j/100)"
    ),

    (
        "mAP50-95",
        r"mAP_{50:95}=\frac{1}{10}"
        r"\sum_{k=0}^{9}AP_{0.50+0.05k}"
    ),

    (
        "Detection precision",
        r"Precision=\frac{TP}{TP+FP}"
    ),

    (
        "Detection recall",
        r"Recall=\frac{TP}{TP+FN}"
    ),

    (
        "Detection F1",
        r"F_1=\frac{2TP}{2TP+FP+FN}"
    ),

    (
        "False positives per image",
        r"FPPI=\frac{FP}{N_{\mathrm{images}}}"
    ),

    (
        "Image-level Top-K IoU",
        r"IoU_i^{(K)}="
        r"\max_{1\leq k\leq K,\;j}IoU(B_{ik},G_{ij})"
    ),

    (
        "Mean Top-1 IoU",
        r"\overline{IoU}_{Top1}="
        r"\frac{1}{N_+}\sum_{i=1}^{N_+}IoU_i^{(1)}"
    ),

    (
        "Hit rate",
        r"Hit@t=\frac{1}{N_+}"
        r"\sum_{i=1}^{N_+}"
        r"\mathbf{1}[IoU_i^{(1)}\geq t]"
    ),

    (
        "Oracle IoU",
        r"IoU_i^{oracle}="
        r"\max_{k,j}IoU(B_{ik},G_{ij})"
    ),

    (
        "Paired metric difference",
        r"\Delta_b=M_b^{HYBRID}-M_b^{comparator}"
    ),

    (
        "Bootstrap confidence interval",
        r"CI_{95\%}="
        r"[Q_{0.025}(\Delta_b),Q_{0.975}(\Delta_b)]"
    ),

    (
        "TEST514 sensitivity difference",
        r"\Delta M=M_{TEST514}-M_{TEST515}"
    ),

    (
        "Estimated detector component runtime",
        r"T_{\mathrm{component}}="
        r"\sum_j T_j+T_{\mathrm{fusion}}+T_{\mathrm{anatomy}}"
    )
]

markdown = [
    "# TEST515 detection mathematical methodology",
    "",
    "Evaluation formulas derived from the verified original code.",
    "",
    "Missing predictions on positive images contribute zero "
    "to image-level localization metrics.",
    "",
    "If no unmatched ground-truth box exists, the prediction "
    "is a false positive.",
    ""
]

latex = []

for title, equation in equations:

    markdown.extend([
        "## " + title,
        "",
        "$$",
        equation,
        "$$",
        ""
    ])

    latex.extend([
        "% " + title,
        r"\[",
        equation,
        r"\]",
        ""
    ])

(FORMULAS / "Detection_Evaluation_Formulas.md").write_text(
    "\n".join(markdown),
    encoding="utf-8"
)

(FORMULAS / "Detection_Evaluation_Formulas.tex").write_text(
    "\n".join(latex),
    encoding="utf-8"
)

# Mathematical algorithm explanations use verified
# source and exact config references.

algorithm_notes = """
DETECTOR MIX MATHEMATICAL IMPLEMENTATION

The final detector combines four individual detectors.

Primary configuration:
MIX_FULL_HYBRID.

Score mode:
RAW_BETA_50.

Coordinate mode:
EXPECTED_IOU.

Architecture balance:
Enabled.

Consensus power:
1.5.

Input threshold:
0.01.

Maximum candidates per model:
10.

Fusion IoU:
0.15.

PRE anatomy:
ANATOMY_IOU_X2, LOGIT, alpha=0.75.

POST anatomy:
ANATOMY_IOU, LOGIT, alpha=0.20.

All values are preserved in the frozen configuration.

The exact algorithms for calibration, architecture
balancing, candidate preparation, coordinate fusion,
consensus scoring and anatomy adjustment are retained
in original_algorithm_code and in the function catalog.

The symbolic transcription of these complete algorithms
must be checked against the exact saved source before
inclusion in the final thesis.

No coefficients have been fitted or selected using TEST515.
"""

(FORMULAS / "Detector_MIX_Algorithm_Notes.txt").write_text(
    algorithm_notes,
    encoding="utf-8"
)

print("Detection evaluation equations:", len(equations))


# ==================================================
# 8. Word-ready measured tables.
# ==================================================

table_full = full[[
    "method",
    "mAP50",
    "mAP75",
    "mAP50_95",
    "mean_top1_iou",
    "top1_hit50",
    "top1_hit75",
    "top5_hit50",
    "oracle_hit50"
]].copy()

for col in table_full.columns[1:]:
    table_full[col] *= 100

table_full = table_full.round(3)

table_mix = table_full[
    table_full.method.isin(config["methods"])
]

table_bootstrap = bootstrap[
    bootstrap.population.eq("TEST515_ALL")
    & bootstrap.metric.eq("mAP50_95")
].copy()

for col in [
    "difference", "ci95_lower", "ci95_upper"
]:
    table_bootstrap[col] *= 100

table_bootstrap = table_bootstrap.round(4)

primary_thresholds = thresholds[
    thresholds.dataset.eq("TEST515")
    & thresholds.method.eq(PRIMARY)
    & thresholds.iou_threshold.eq(0.50)
].copy()

for name, frame in {

    "Table_All_52_Detectors": table_full,

    "Table_Detector_MIX": table_mix,

    "Table_Paired_Bootstrap": table_bootstrap,

    "Table_Primary_Confidence_Metrics":
        primary_thresholds,

    "Table_TEST514_Sensitivity":
        sensitivity,

    "Table_Source_Specific_AP":
        source_summary,

    "Table_Classifier_FN_Complementarity":
        fn_summary,

    "Table_Detector_Mathematical_Parameters":
        math_config

}.items():

    save_table(frame, name, WORD)


# ==================================================
# 9. All-model comparison figures.
# ==================================================

for metric in [
    "mAP50",
    "mAP75",
    "mAP50_95",
    "mean_top1_iou",
    "top1_hit50",
    "oracle_hit50"
]:

    frame = full.sort_values(metric)

    colors = [

        "#176B87" if m == PRIMARY

        else "#62A8AC" if m.startswith("MIX_")

        else "#AAB7C4" if "_V4_" in m or "_V5_" in m

        else "#C6A36B"

        for m in frame.method
    ]

    fig, ax = plt.subplots(figsize=(13,16))

    ax.barh(
        frame.method,
        frame[metric]*100,
        color=colors
    )

    ax.set_xlabel(metric + " (%)")
    ax.set_xlim(0,105)

    ax.set_title(
        "TEST515 - retrospective comparison of 52 methods"
    )

    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    save_figure(fig, f"All_52_{metric}")


# ==================================================
# 10. Detector MIX comparison.
# ==================================================

frame = full[
    full.method.isin(SELECTED)
].copy()

frame = frame.sort_values(
    "mAP50_95", ascending=False
)

x = np.arange(len(frame))

fig, ax = plt.subplots(figsize=(12,6))

for offset,metric in [
    (-0.25,"mAP50"),
    (0,"mAP75"),
    (0.25,"mAP50_95")
]:

    ax.bar(
        x+offset,
        frame[metric]*100,
        width=0.25,
        label=metric
    )

ax.set_xticks(
    x,frame.method,
    rotation=35,ha="right"
)

ax.set_ylim(0,100)
ax.set_ylabel("AP (%)")
ax.legend()

fig.tight_layout()

save_figure(fig,"Detector_MIX_AP_Comparison")


# ==================================================
# 11. Precision-recall figures.
# ==================================================

for threshold in [0.50,0.75]:

    fig,ax = plt.subplots(figsize=(8,7))

    for method in SELECTED:

        frame = pr[
            pr.dataset.eq("TEST515")
            & pr.method.eq(method)
            & pr.iou_threshold.eq(threshold)
        ]

        ax.plot(

            frame.recall,

            frame.interpolated_precision,

            label=method,

            linewidth=2.5 if method == PRIMARY else 1.2
        )

    ax.set_xlim(0,1)
    ax.set_ylim(0,1.02)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Interpolated precision")

    ax.set_title(
        f"TEST515 PR curves, IoU={threshold:.2f}"
    )

    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    fig.tight_layout()

    save_figure(
        fig,
        f"PR_IoU_{int(threshold*100)}"
    )


# ==================================================
# 12. Bootstrap figures.
# ==================================================

for population in bootstrap.population.unique():

    frame = bootstrap[
        bootstrap.population.eq(population)
        & bootstrap.metric.eq("mAP50_95")
    ].sort_values("difference")

    point = frame.difference.to_numpy()*100
    lower = frame.ci95_lower.to_numpy()*100
    upper = frame.ci95_upper.to_numpy()*100

    fig,ax = plt.subplots(figsize=(10,6))

    ax.errorbar(
        point,
        np.arange(len(frame)),
        xerr=[
            point-lower,
            upper-point
        ],
        fmt="o",
        capsize=4
    )

    ax.axvline(0,linestyle="--",color="black")

    ax.set_yticks(
        np.arange(len(frame)),
        frame.comparator
    )

    ax.set_xlabel(
        "HYBRID minus comparator (percentage points)"
    )

    ax.set_title(population + " - paired bootstrap")

    fig.tight_layout()

    save_figure(
        fig,
        f"Bootstrap_{population}"
    )


# ==================================================
# 13. IoU distributions.
# ==================================================

positive = cases[
    cases.label.eq(1)
    & cases.method.isin(SELECTED)
]

fig,ax = plt.subplots(figsize=(12,6))

values = [
    positive[
        positive.method.eq(method)
    ].top1_iou.to_numpy()

    for method in SELECTED
]

ax.boxplot(values)

ax.set_xticks(
    np.arange(1,len(SELECTED)+1),
    SELECTED,
    rotation=35,
    ha="right"
)

ax.set_ylabel("Top-1 IoU")
ax.set_ylim(0,1.02)

ax.grid(axis="y",alpha=0.2)

fig.tight_layout()

save_figure(fig,"Top1_IoU_Distributions")


# ==================================================
# 14. Top-K and oracle comparison.
# ==================================================

frame = full[
    full.method.isin(SELECTED)
].set_index("method").loc[SELECTED]

x = np.arange(len(frame))

fig,ax = plt.subplots(figsize=(13,6))

for offset,metric in [

    (-0.30,"top1_hit50"),

    (-0.10,"top3_hit50"),

    (0.10,"top5_hit50"),

    (0.30,"oracle_hit50")
]:

    ax.bar(
        x+offset,
        frame[metric]*100,
        width=0.20,
        label=metric
    )

ax.set_xticks(
    x,frame.index,
    rotation=35,ha="right"
)

ax.set_ylim(0,105)
ax.set_ylabel("Image-level Hit@50 (%)")

ax.legend()

fig.tight_layout()

save_figure(fig,"TopK_Oracle_Comparison")


# ==================================================
# 15. Classifier false-negative complementarity.
# ==================================================

frame = fn_summary[
    fn_summary.method.isin(SELECTED)
].set_index("method").loc[SELECTED]

x = np.arange(len(frame))

fig,ax = plt.subplots(figsize=(13,6))

for offset,metric in [

    (-0.25,"localized_top1_hit50"),

    (0,"localized_top3_hit50"),

    (0.25,"localized_oracle_hit50")
]:

    ax.bar(
        x+offset,
        frame[metric],
        width=0.25,
        label=metric
    )

ax.set_xticks(
    x,frame.index,
    rotation=35,ha="right"
)

ax.set_ylim(0,21)

ax.set_ylabel(
    "Localized cases among 20 classifier false negatives"
)

ax.legend()

fig.tight_layout()

save_figure(
    fig,
    "Classifier_Detector_Complementarity"
)


# ==================================================
# 16. Confidence-threshold tradeoff.
# ==================================================

frame = primary_thresholds.sort_values("confidence")

fig,ax = plt.subplots(figsize=(8,6))

for metric in [
    "detection_precision",
    "detection_recall",
    "detection_f1"
]:

    ax.plot(
        frame.confidence,
        frame[metric],
        marker="o",
        label=metric
    )

ax.set_xlabel("Confidence threshold")
ax.set_ylabel("Metric")
ax.set_ylim(0,1.02)
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

save_figure(
    fig,
    "Fixed_Confidence_Precision_Recall_F1"
)


# ==================================================
# 17. V4 versus V5 matched models.
# ==================================================

pairs = []

for architecture in [

    "YOLOv8s",

    "YOLO11s",

    "YOLO26s",

    "FasterRCNN"
]:

    for variant in ["A","B","C"]:

        v4 = f"{architecture}_V4_{variant}"
        v5 = f"{architecture}_V5_{variant}"

        for metric in [

            "mAP50",

            "mAP75",

            "mAP50_95",

            "mean_top1_iou"
        ]:

            a = float(indexed.loc[v4,metric])
            b = float(indexed.loc[v5,metric])

            pairs.append({

                "architecture": architecture,

                "variant": variant,

                "metric": metric,

                "V4": a,

                "V5": b,

                "V5_minus_V4": b-a
            })

pairs = pd.DataFrame(pairs)

save_table(
    pairs,
    "V4_V5_Matched_Detector_Comparison"
)

frame = pairs[
    pairs.metric.eq("mAP50_95")
]

x = np.arange(len(frame))

fig,ax = plt.subplots(figsize=(12,6))

ax.bar(x-0.18,frame.V4*100,0.36,label="V4")
ax.bar(x+0.18,frame.V5*100,0.36,label="V5")

ax.set_xticks(

    x,

    frame.architecture+"_"+frame.variant,

    rotation=35,ha="right"
)

ax.set_ylabel("mAP50-95 (%)")
ax.legend()

fig.tight_layout()

save_figure(fig,"V4_V5_Detector_Comparison")


# ==================================================
# 18. All TEST515 primary detector visualizations.
#
# GT: green.
# Top-1 prediction: red.
# Other top-5 candidates: orange.
# ==================================================

primary_cases = cases[
    cases.method.eq(PRIMARY)
].set_index("sha256")

primary_candidates = candidates[
    candidates.method.eq(PRIMARY)
]

pred_by_image = {

    digest: frame.sort_values("rank")

    for digest,frame in primary_candidates.groupby(
        "sha256"
    )
}

gt_by_image = {

    digest: frame

    for digest,frame in gt.groupby("sha256")
}

visual_records = []

for index,row in enumerate(
    manifest.itertuples(index=False),1
):

    assert sha(row.image_path) == row.sha256

    with Image.open(row.image_path) as image:

        rgb = image.convert("RGB")

    width,height = rgb.size

    measured = primary_cases.loc[row.sha256]

    fig,ax = plt.subplots(figsize=(6,6))

    ax.imshow(rgb)
    ax.axis("off")

    def draw_box(box,color,label,width_line):

        x1,y1,x2,y2 = [

            float(getattr(box,c))

            for c in ["x1","y1","x2","y2"]
        ]

        patch = Rectangle(

            (x1*width,y1*height),

            (x2-x1)*width,

            (y2-y1)*height,

            fill=False,

            edgecolor=color,

            linewidth=width_line
        )

        ax.add_patch(patch)

        ax.text(

            x1*width,

            max(0,y1*height-3),

            label,

            color=color,

            fontsize=7,

            bbox={
                "facecolor":"black",
                "alpha":0.65,
                "pad":1
            }
        )

    reference = gt_by_image.get(row.sha256)

    if reference is not None:

        for box in reference.itertuples(index=False):

            draw_box(
                box,"lime","GT",2.0
            )

    prediction = pred_by_image.get(row.sha256)

    if prediction is not None:

        for box in prediction.head(5).itertuples(
            index=False
        ):

            draw_box(

                box,

                "red" if box.rank == 1 else "orange",

                f"#{box.rank}: {box.score:.3f}",

                2.0 if box.rank == 1 else 0.8
            )

    if row.label == 1:

        category = (

            "POSITIVE_HIT50"

            if measured.top1_iou >= 0.5

            else "POSITIVE_MISS50"
        )

        title = (
            f"{row.source} | Top-1 IoU="
            f"{measured.top1_iou:.3f}"
        )

    else:

        category = "NEGATIVE"

        title = (
            f"{row.source} | Negative image | "
            f"Candidates={int(measured.candidate_count)}"
        )

    ax.set_title(title,fontsize=10)

    folder = VISUALS / category
    folder.mkdir(exist_ok=True)

    path = folder / f"{row.sha256}.jpg"

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    visual_records.append({

        "sha256": row.sha256,

        "source": row.source,

        "label": row.label,

        "category": category,

        "top1_iou": measured.top1_iou,

        "candidate_count": measured.candidate_count,

        "classifier_prediction":
            measured.classifier_prediction,

        "visualization": str(path.relative_to(OUT)),

        "sha256_visualization": sha(path)
    })

    if index % 100 == 0 or index == 515:

        print(
            f"Visual examples: {index}/515",
            flush=True
        )

visual_registry = pd.DataFrame(visual_records)

save_table(
    visual_registry,
    "visualization_registry"
)


# ==================================================
# 19. Methodology and limitations.
# ==================================================

primary = indexed.loc[PRIMARY]

methodology = f"""
TEST515 DETECTOR RESEARCH

515 radiographs.
255 positive images.
260 negative images.
260 ground-truth fracture boxes.

47 individual detectors and 5 frozen MIX methods.
357562 cached candidate boxes.

Primary method: MIX_FULL_HYBRID.

AP50: {primary.mAP50:.6f}
AP75: {primary.mAP75:.6f}
mAP50-95: {primary.mAP50_95:.6f}
Mean Top-1 IoU: {primary.mean_top1_iou:.6f}
Top-1 Hit50: {primary.top1_hit50:.6f}

AP is computed using 101 recall points and
10 IoU thresholds between 0.50 and 0.95.

One-to-one greedy matching is applied to ground truth.

Image-level Hit50 means that at least one annotated
fracture is localized within the image.

Oracle metrics use ground-truth annotations and do
not represent deployable candidate selection.

Candidate presence on negative images is not the
same as an automatic false-positive diagnosis.

Historical models have different data exposure.
Their results are retrospective comparisons.

200 images have unknown patient identities.
Patient bootstrap confidence intervals are unadjusted
for multiple comparisons.

TEST514 removes one confirmed visual duplicate and
one ground-truth fracture box.

No automatic diagnostic override was performed.
No TEST-based model selection or optimization occurred.

The component latency is the sum of relevant measured
inference and fusion stages, not end-to-end wall time.

No clinical validation has been completed.
"""

(METHODS / "TEST515_Detection_Methodology.txt").write_text(
    methodology,
    encoding="utf-8"
)


# ==================================================
# 20. Word research material.
# ==================================================

doc = Document()

doc.styles["Normal"].font.name = "Times New Roman"
doc.styles["Normal"].font.size = Pt(11)

doc.add_heading(
    "TEST515 detekcijos tyrimas",0
)

doc.add_paragraph(
    "47 individualūs detektoriai ir "
    "5 užfiksuoti Detector MIX metodai."
)


def add_table(frame):

    frame = frame.fillna("-")

    table = doc.add_table(
        rows=1,
        cols=len(frame.columns)
    )

    table.style = "Table Grid"

    for cell,value in zip(
        table.rows[0].cells,frame.columns
    ):

        cell.text = str(value)

    for values in frame.itertuples(
        index=False,name=None
    ):

        for cell,value in zip(
            table.add_row().cells,values
        ):

            cell.text = str(value)


doc.add_heading(
    "1. Visų detektorių rezultatai",level=1
)

add_table(
    table_full[[
        "method",
        "mAP50",
        "mAP75",
        "mAP50_95",
        "mean_top1_iou"
    ]]
)

doc.add_heading(
    "2. Detector MIX metodai",level=1
)

add_table(
    table_mix[[
        "method",
        "mAP50",
        "mAP75",
        "mAP50_95",
        "mean_top1_iou"
    ]]
)

doc.add_heading(
    "3. Statistinis palyginimas",level=1
)

add_table(
    table_bootstrap[[
        "comparator",
        "difference",
        "ci95_lower",
        "ci95_upper"
    ]]
)

doc.add_heading(
    "4. Tyrimo paveikslai",level=1
)

for name in [

    "Detector_MIX_AP_Comparison",

    "PR_IoU_50",

    "PR_IoU_75",

    "Bootstrap_TEST515_ALL",

    "Top1_IoU_Distributions",

    "TopK_Oracle_Comparison",

    "Classifier_Detector_Complementarity",

    "V4_V5_Detector_Comparison"
]:

    doc.add_picture(
        str(FIGURES / f"{name}.png"),
        width=Inches(6)
    )

    doc.add_paragraph(name)

doc.add_heading(
    "5. Matematinės vertinimo formulės",level=1
)

for title,equation in equations:

    doc.add_heading(title,level=2)

    doc.add_paragraph(equation)

doc.add_heading(
    "6. Detector MIX matematiniai algoritmai",level=1
)

doc.add_paragraph(algorithm_notes)

doc.add_heading(
    "7. Metodika ir apribojimai",level=1
)

doc.add_paragraph(methodology)

doc.save(
    WORD / "TEST515_Detector_Research_Material.docx"
)


# ==================================================
# 21. Final integrity and archive registry.
# ==================================================

verify_frozen()

for item in report["outputs"].values():
    verify(item)

for item in inference["outputs"].values():
    verify(item)

records = []

for path in sorted(OUT.rglob("*")):

    if not path.is_file():
        continue

    if path.name in [
        "archive_manifest.csv",
        "archive_summary.json"
    ]:
        continue

    records.append({

        "file": str(path.relative_to(OUT)),

        "size_bytes": path.stat().st_size,

        "sha256": sha(path)
    })

save_table(
    pd.DataFrame(records),
    "archive_manifest",
    OUT
)

final_report = {

    "status": "TEST515_DETECTOR_ARCHIVE_COMPLETE",

    "individual_detectors": 47,

    "total_methods": 52,

    "candidate_predictions": 357562,

    "original_artifacts_copied": copied,

    "bootstrap_comparisons": len(bootstrap),

    "bootstrap_iterations": 5000,

    "mathematical_equations": len(equations),

    "original_function_implementations":
        len(function_frame),

    "frozen_mathematical_components":
        len(config_registry),

    "frozen_detector_mix_configurations":
        len(math_config),

    "calibration_artifacts_preserved": True,

    "missing_mathematical_sources":
        missing_sources,

    "complete_symbolic_algorithm_transcription":
        False,

    "figure_files": len([
        p for p in FIGURES.rglob("*")
        if p.is_file()
    ]),

    "visual_examples": len(visual_registry),

    "word_ready_tables": len(
        list(WORD.glob("*.csv"))
    ),

    "word_document_created": True,

    "archived_files": len(records),

    "archive_size_mb": round(

        sum(r["size_bytes"] for r in records)
        / 1024**2,

        2
    ),

    "new_model_inference": False,

    "parameter_optimization": False,

    "frozen_integrity_verified": True
}

(OUT / "archive_summary.json").write_text(

    json.dumps(
        final_report,
        indent=2,
        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(final_report,indent=2))

print("\nRESULTS:",OUT)

