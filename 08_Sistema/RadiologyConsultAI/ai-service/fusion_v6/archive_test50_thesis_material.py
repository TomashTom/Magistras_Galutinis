import json
import shutil
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"

TEST = (
    RESULTS / "fusion_v6/final_test_evaluation/TEST50"
)

EVAL = TEST / "evaluation"

OUT = (
    RESULTS / "thesis_results_archive"
    / "final_test_results/TEST50"
)

TABLES = OUT / "tables"
FIGURES = OUT / "figures"
FORMULAS = OUT / "mathematical_formulas"
METHODS = OUT / "methodology"
DIAGRAMS = OUT / "diagrams"
REPORTS = OUT / "reports"
VISUALS = OUT / "visual_examples"
WORD = OUT / "word_ready"
MASKS = OUT / "prediction_masks"

for folder in [
    TABLES, FIGURES, FORMULAS, METHODS,
    DIAGRAMS, REPORTS, VISUALS, WORD, MASKS
]:
    folder.mkdir(parents=True, exist_ok=True)

print("=" * 75)
print("TEST50 - MASTER THESIS SCIENTIFIC MATERIAL")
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


def copy_verified(source, destination):

    destination.parent.mkdir(
        parents=True, exist_ok=True
    )

    shutil.copy2(source, destination)

    assert sha(source) == sha(destination)

    return destination


def save_csv(frame, filename, folder=TABLES):

    path = folder / filename

    frame.to_csv(
        path, index=False, encoding="utf-8-sig"
    )

    return path


# ==================================================
# 1. Verify TEST50 research integrity.
# ==================================================

report_path = EVAL / "test50_evaluation_report.json"

report = read_json(report_path)

assert report["status"] == (
    "FUSION_V6_TEST50_EVALUATION_COMPLETE"
)

assert report["frozen_integrity_verified"]
assert report["images"] == 50
assert report["total_methods"] == 12
assert report["zone_evaluation_rows"] == 1800

assert not report["model_weights_modified"]
assert not report["parameter_optimization"]
assert not report["test_based_model_selection"]

verify(report["fusion_frozen_lock"])

for item in report["outputs"].values():
    verify(item)

for item in report["figures"].values():
    verify(item)

print("TEST50 research integrity: PASS")


# ==================================================
# 2. Copy original results and all visual examples.
# ==================================================

copied = []

for path in EVAL.rglob("*"):

    if not path.is_file():
        continue

    suffix = path.suffix.lower()

    if suffix == ".csv":
        destination = TABLES / path.name

    elif suffix == ".json":
        destination = REPORTS / path.name

    elif path.parent.name == "visual_examples":
        destination = VISUALS / path.name

    elif suffix == ".npz":
        destination = MASKS / path.name

    elif suffix in [".png", ".svg", ".pdf"]:
        destination = FIGURES / path.name

    else:
        continue

    copy_verified(path, destination)
    copied.append(destination)

for path in TEST.glob("*"):

    if not path.is_file():
        continue

    if path.suffix.lower() not in [".csv", ".json"]:
        continue

    destination = REPORTS / path.name

    copy_verified(path, destination)
    copied.append(destination)

print("Original TEST50 artifacts copied:", len(copied))


# ==================================================
# 3. Load original measured results.
# ==================================================

summary = pd.read_csv(
    verify(report["outputs"]["overall_summary"])
)

regional = pd.read_csv(
    verify(report["outputs"]["regional_summary"])
)

cases = pd.read_csv(
    verify(report["outputs"]["case_level_metrics"])
)

bootstrap = pd.read_csv(
    verify(report["outputs"]["bootstrap"])
)

timing = pd.read_csv(
    verify(report["outputs"]["timing_summary"])
)

assert len(summary) == 12

summary = summary.sort_values(
    "macro_iou", ascending=False
)

indexed = summary.set_index("model")

primary = indexed.loc["MIX_E"]
previous = indexed.loc["A2_V2"]


# ==================================================
# 4. Word-ready tables.
# ==================================================

word_summary = summary[[
    "model",
    "macro_iou",
    "macro_dice",
    "zone_recall",
    "false_zone_rate",
    "missed_zones",
    "false_zones",
    "mean_inference_ms"
]].copy()

for column in [
    "macro_iou",
    "macro_dice",
    "zone_recall",
    "false_zone_rate"
]:
    word_summary[column] *= 100

word_summary = word_summary.round(2)

word_summary.columns = [
    "Method",
    "Macro IoU (%)",
    "Macro Dice (%)",
    "Zone Recall (%)",
    "False Zone Rate (%)",
    "Missed Zones",
    "False Zones",
    "Inference (ms)"
]

save_csv(
    word_summary,
    "Table_TEST50_Overall.csv",
    WORD
)

zone_columns = [
    "Distal_iou", "Proximal_iou", "Shaft_iou",
    "Distal_dice", "Proximal_dice", "Shaft_dice"
]

word_zones = summary[["model"] + zone_columns].copy()

word_zones[zone_columns] *= 100

save_csv(
    word_zones.round(2),
    "Table_TEST50_Anatomical_Zones.csv",
    WORD
)

comparison = []

for metric in [
    "macro_iou", "macro_dice",
    "Distal_iou", "Proximal_iou", "Shaft_iou",
    "zone_recall", "false_zone_rate"
]:

    comparison.append({
        "metric": metric,
        "Anatomy_V2_percent": previous[metric]*100,
        "Anatomy_MIX_E_percent": primary[metric]*100,
        "difference_percentage_points":
            (primary[metric]-previous[metric])*100
    })

save_csv(
    pd.DataFrame(comparison).round(2),
    "Table_Previous_vs_New_Anatomy.csv",
    WORD
)

word_bootstrap = bootstrap.copy()

for column in [
    "difference", "ci95_lower", "ci95_upper"
]:
    word_bootstrap[column] *= 100

save_csv(
    word_bootstrap.round(3),
    "Table_TEST50_Bootstrap.csv",
    WORD
)

save_csv(
    regional.round(5),
    "Table_TEST50_Regional_Results.csv",
    WORD
)

save_csv(
    timing.round(3),
    "Table_TEST50_Performance.csv",
    WORD
)

print("Word-ready tables: SAVED")


# ==================================================
# 5. Figure helpers.
# ==================================================

def save_figure(fig, name):

    for extension in ["png", "svg", "pdf"]:

        fig.savefig(
            FIGURES / f"{name}.{extension}",
            dpi=600,
            bbox_inches="tight"
        )

    plt.close(fig)


def style(ax):

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)


# ==================================================
# 6. Anatomy model evolution.
# ==================================================

order = [
    "A1_V1", "A2_V2", "A3_V3",
    "A4_V4", "A5_V5_Original",
    "A6_V5_Refined", "A7_V5_Refined_V2",
    "MIX_E"
]

evolution = indexed.loc[order]

labels = [
    "V1", "V2", "V3", "V4",
    "V5 Original", "V5 Refined",
    "V5 Refined V2", "MIX E"
]

x = np.arange(len(order))

fig, ax = plt.subplots(figsize=(11, 5))

ax.bar(
    x-0.18,
    evolution.macro_iou*100,
    width=0.36,
    label="Macro IoU"
)

ax.bar(
    x+0.18,
    evolution.macro_dice*100,
    width=0.36,
    label="Macro Dice"
)

ax.set_xticks(
    x, labels, rotation=25, ha="right"
)

ax.set_ylim(0, 100)
ax.set_ylabel("Score (%)")
ax.set_title("Anatomical segmentation model evolution on TEST50")
ax.legend()
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

save_figure(
    fig, "TEST50_Anatomy_Model_Evolution"
)


# ==================================================
# 7. Anatomical zone heatmap.
# ==================================================

frame = summary.set_index("model")

values = frame[[
    "Distal_iou", "Proximal_iou", "Shaft_iou"
]].to_numpy()*100

fig, ax = plt.subplots(figsize=(8, 8))

im = ax.imshow(
    values,
    cmap="YlGnBu",
    vmin=0,
    vmax=100,
    aspect="auto"
)

ax.set_xticks(
    range(3), ["Distal", "Proximal", "Shaft"]
)

ax.set_yticks(
    range(len(frame)), frame.index
)

for i in range(len(frame)):
    for j in range(3):

        ax.text(
            j, i,
            f"{values[i,j]:.1f}",
            ha="center",
            va="center",
            color="white" if values[i,j] > 65 else "black"
        )

fig.colorbar(
    im, ax=ax, label="IoU (%)"
)

ax.set_title("TEST50 anatomical zone segmentation")

fig.tight_layout()

save_figure(
    fig, "TEST50_Zone_IoU_Heatmap"
)


# ==================================================
# 8. Paired bootstrap forest plot.
# ==================================================

boot = bootstrap[
    bootstrap.metric.eq("macro_iou")
].copy()

boot = boot.sort_values("difference")

x = boot.difference.to_numpy()*100

lower = boot.ci95_lower.to_numpy()*100
upper = boot.ci95_upper.to_numpy()*100

fig, ax = plt.subplots(figsize=(10, 7))

ax.errorbar(
    x,
    np.arange(len(boot)),
    xerr=[x-lower, upper-x],
    fmt="o",
    capsize=4
)

ax.axvline(
    0, color="black", linestyle="--"
)

ax.set_yticks(
    np.arange(len(boot)),
    boot.alternative
)

ax.set_xlabel(
    "MIX_E minus comparator (percentage points)"
)

ax.set_title(
    "Paired patient-group bootstrap: Macro IoU"
)

style(ax)

fig.tight_layout()

save_figure(
    fig, "TEST50_Bootstrap_Forest_Plot"
)


# ==================================================
# 9. Accuracy / latency trade-off.
# ==================================================

fig, ax = plt.subplots(figsize=(10, 6))

for row in summary.itertuples(index=False):

    primary_method = row.model == "MIX_E"

    ax.scatter(
        row.mean_inference_ms,
        row.macro_iou*100,
        s=100 if primary_method else 45,
        marker="*" if primary_method else "o",
        color="#176B87" if primary_method else "#777777"
    )

    if row.model in [
        "MIX_E", "MIX_A", "A2_V2", "A4_V4",
        "A5_V5_Original", "A3_V3", "A1_V1"
    ]:

        ax.annotate(
            row.model,
            (
                row.mean_inference_ms,
                row.macro_iou*100
            ),
            xytext=(5, 6),
            textcoords="offset points",
            fontsize=9
        )

ax.set_xlabel("Mean inference time (ms)")
ax.set_ylabel("Macro IoU (%)")

ax.set_title(
    "TEST50 segmentation accuracy and inference time"
)

ax.grid(alpha=0.2)

fig.tight_layout()

save_figure(
    fig, "TEST50_Accuracy_Latency"
)


# ==================================================
# 10. Roboflow project history.
#
# Counts represent project image records,
# not verified unique images across projects.
# ==================================================

history = pd.DataFrame([
    {
        "project": "Humerus-Anatomy-YOLOv8",
        "images": 298,
        "annotation_type": "Object Detection",
        "period": "2026-06",
        "purpose": "Early anatomical localization",
        "provenance_status":
            "Purpose requires historical source confirmation"
    },
    {
        "project": "YOLO_Tomas",
        "images": 497,
        "annotation_type": "Instance Segmentation",
        "period": "2026-10",
        "purpose": "Anatomical polygon annotation and review",
        "provenance_status":
            "Exact training lineage requires confirmation"
    },
    {
        "project": "Humerus_Anatomy_V4_Review",
        "images": 125,
        "annotation_type": "Instance Segmentation",
        "period": "2026-12-03",
        "purpose": "Anatomical annotation review",
        "provenance_status":
            "Exact training lineage requires confirmation"
    },
    {
        "project": "Humerus_Anatomy_V4_Expansion_Rev",
        "images": 129,
        "annotation_type": "Instance Segmentation",
        "period": "2026-12-03",
        "purpose": "Anatomical dataset expansion and review",
        "provenance_status":
            "Exact training lineage requires confirmation"
    },
    {
        "project": "v5",
        "images": 84,
        "annotation_type": "Instance Segmentation",
        "period": "2026-12-09",
        "purpose": "Additional anatomy annotations",
        "provenance_status":
            "Exact training lineage requires confirmation"
    },
    {
        "project": "v5_test",
        "images": 50,
        "annotation_type": "Instance Segmentation",
        "period": "2026-12-09",
        "purpose": "Protected anatomy TEST50",
        "provenance_status":
            "Verified against Roboflow export and TEST50 manifest"
    }
])

save_csv(
    history,
    "Roboflow_Project_History.csv",
    METHODS
)

fig, ax = plt.subplots(figsize=(11, 6))

labels = [
    "Initial detection\n298 images",
    "Polygon segmentation\n497 images",
    "V4 review\n125 images",
    "V4 expansion\n129 images",
    "V5 annotations\n84 images",
    "TEST50\n50 images"
]

y = np.arange(6)[::-1]

ax.plot(
    np.zeros(6), y,
    color="#B5C5D0",
    linewidth=2
)

for i, row in history.iterrows():

    ax.scatter(
        0, y[i], s=160, color="#176B87",
        zorder=3
    )

    ax.text(
        0.12, y[i],
        labels[i],
        va="center", fontsize=11
    )

    ax.text(
        -0.12, y[i],
        row.period,
        ha="right", va="center",
        fontsize=10
    )

ax.set_xlim(-0.65, 1.8)
ax.set_ylim(-0.6, 5.6)
ax.axis("off")

ax.set_title(
    "Anatomical annotation project chronology",
    fontsize=15
)

ax.text(
    0, -0.5,
    "Project records may overlap; chronology is not a data lineage graph.",
    fontsize=9
)

fig.tight_layout()

for extension in ["png", "svg", "pdf"]:

    fig.savefig(
        DIAGRAMS / f"Roboflow_Annotation_Chronology.{extension}",
        dpi=600,
        bbox_inches="tight"
    )

plt.close(fig)


# ==================================================
# 11. Mathematical formulas.
#
# Based on the actual TEST50 metric implementation.
# ==================================================

formula_text = r"""
# TEST50 anatomical segmentation metrics

## 1. Intersection over Union

\[
IoU_{i,c} =
\frac{TP_{i,c}}
{TP_{i,c}+FP_{i,c}+FN_{i,c}}
\]

## 2. Dice coefficient

\[
Dice_{i,c} =
\frac{2TP_{i,c}}
{2TP_{i,c}+FP_{i,c}+FN_{i,c}}
\]

## 3. Mean IoU per anatomical zone

\[
\overline{IoU}_c =
\frac{1}{N_c}
\sum_{i \in S_c} IoU_{i,c}
\]

Here S_c contains images in which the ground-truth
anatomical zone c is present.

## 4. Macro IoU

\[
MacroIoU =
\frac{1}{3}
\sum_{c=1}^{3}\overline{IoU}_c
\]

## 5. Macro Dice

\[
MacroDice =
\frac{1}{3}
\sum_{c=1}^{3}
\frac{1}{N_c}
\sum_{i \in S_c}Dice_{i,c}
\]

## 6. Zone recall

\[
R_{zone} =
\frac{\sum_{i,c}G_{i,c}P_{i,c}}
{\sum_{i,c}G_{i,c}}
\]

For TEST50 the denominator is 140.

## 7. False zone rate

\[
FZR =
\frac{\sum_{i,c}(1-G_{i,c})P_{i,c}}
{\sum_{i,c}(1-G_{i,c})}
\]

For TEST50 the denominator is 10.

## 8. Micro pixel precision

\[
Precision_{micro} =
\frac{\sum_{i,c}TP_{i,c}}
{\sum_{i,c}(TP_{i,c}+FP_{i,c})}
\]

## 9. Micro pixel recall

\[
Recall_{micro} =
\frac{\sum_{i,c}TP_{i,c}}
{\sum_{i,c}(TP_{i,c}+FN_{i,c})}
\]

## 10. Paired bootstrap difference

\[
\Delta =
MacroIoU_{\mathrm{MIX_E}} -
MacroIoU_{\mathrm{comparator}}
\]

Patient groups are sampled with replacement.
All images belonging to the sampled group are retained.

The confidence interval is calculated using the
2.5th and 97.5th empirical percentiles.

## Symbols

- i: image index
- c: anatomical zone
- TP: correctly segmented pixels
- FP: incorrectly included pixels
- FN: incorrectly excluded pixels
- N_c: number of images containing anatomical zone c
- G: ground-truth zone presence indicator
- P: predicted zone presence indicator

Classes: Distal, Proximal, Shaft.

Source: run_anatomy_mix_inference.py and
evaluate_fusion_v6_test50.py.

Zero denominator handling follows the original safe_div
implementation. Zone overlap metrics must be documented
separately from their original source implementation.
"""

(FORMULAS / "TEST50_Mathematical_Formulas.md").write_text(
    formula_text,
    encoding="utf-8"
)

import re

latex_blocks = re.findall(
    r"\\\[(.*?)\\\]",
    formula_text,
    flags=re.S
)

(FORMULAS / "TEST50_Equations.tex").write_text(
    "\n\n".join(
        "\\[\n" + block.strip() + "\n\\]"
        for block in latex_blocks
    ),
    encoding="utf-8"
)


# ==================================================
# 12. Methodology and factual conclusions.
# ==================================================

methodology = f"""
# TEST50 anatomical segmentation evaluation

## Dataset

Images: 50
Source: MURA
XR_HUMERUS: 41
XR_SHOULDER: 9
Patient groups: 30
Anatomical polygons: 141
Present anatomical zones: 140
Absent anatomical zones: 10

Present zones:
- Distal: 41
- Proximal: 49
- Shaft: 50

All image identities were matched to the protected TEST50
registry. Exported images and annotations matched the
Roboflow export.

## Evaluation

Seven individual segmentation models and five frozen
ensemble methods were evaluated using identical inference
settings.

Image size: 640
Confidence: 0.25
NMS IoU: 0.70
Retina masks: enabled
Test-time augmentation: disabled

Evaluation rows: 1800
Bootstrap iterations: 10000
Bootstrap unit: patient group

## Primary method

MIX_E was selected before TEST50 evaluation.
No threshold, weight or method optimization was performed
using TEST50 results.

## Results

MIX_E Macro IoU: {primary.macro_iou:.6f}
MIX_E Macro Dice: {primary.macro_dice:.6f}
MIX_E Zone Recall: {primary.zone_recall:.6f}
MIX_E False Zone Rate: {primary.false_zone_rate:.6f}

Previous Anatomy V2 Macro IoU: {previous.macro_iou:.6f}
Macro IoU improvement: {(primary.macro_iou-previous.macro_iou)*100:.2f} percentage points.

The five ensemble methods achieved higher observed Macro
IoU than the seven individual models.

MIX_A obtained the highest observed Macro IoU.
However, the paired confidence interval for MIX_E versus
MIX_A includes zero.

The primary method remains MIX_E.

## Limitations

- Historical model-specific dataset exposure must be
  documented separately.
- Bootstrap intervals were not corrected for multiple
  comparisons.
- Only 10 ground-truth absent-zone cases were available.
- Zero false zones does not establish a zero population
  false-zone rate.
- Geometric image checks do not constitute expert
  validation of all anatomical annotations.
- Roboflow project image counts are not counts of unique
  images across all projects.
- No clinical validation has been completed.
"""

(METHODS / "TEST50_Methodology_and_Conclusions.md").write_text(
    methodology,
    encoding="utf-8"
)


# ==================================================
# 13. Editable Word document.
# ==================================================

word_created = False

try:

    from docx import Document
    from docx.shared import Inches, Pt

    doc = Document()

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)

    doc.add_heading(
        "TEST50 anatomijos segmentavimo tyrimas", 0
    )

    doc.add_paragraph(
        "50 rentgenogramu; 30 pacientu grupiu; "
        "7 individualus modeliai ir 5 MIX metodai."
    )

    doc.add_heading(
        "1. Bendrieji rezultatai", level=1
    )

    def add_table(frame):

        table = doc.add_table(
            rows=1,
            cols=len(frame.columns)
        )

        table.style = "Table Grid"

        for cell, value in zip(
            table.rows[0].cells, frame.columns
        ):
            cell.text = str(value)

        for row in frame.itertuples(
            index=False, name=None
        ):

            cells = table.add_row().cells

            for cell, value in zip(cells, row):
                cell.text = str(value)

    add_table(word_summary)

    doc.add_heading(
        "2. Anatominiu zonu rezultatai", level=1
    )

    add_table(word_zones.round(2))

    doc.add_heading(
        "3. Ankstesnes ir naujos sistemos palyginimas",
        level=1
    )

    add_table(
        pd.DataFrame(comparison).round(2)
    )

    doc.add_heading(
        "4. Statistiniai palyginimai", level=1
    )

    add_table(
        word_bootstrap[[
            "alternative", "metric",
            "difference", "ci95_lower", "ci95_upper"
        ]].round(3)
    )

    doc.add_heading(
        "5. Tyrimo paveikslai", level=1
    )

    for name in [
        "TEST50_Anatomy_Model_Evolution",
        "TEST50_Zone_IoU_Heatmap",
        "TEST50_Bootstrap_Forest_Plot",
        "TEST50_Accuracy_Latency"
    ]:

        doc.add_picture(
            str(FIGURES / f"{name}.png"),
            width=Inches(6.0)
        )

        doc.add_paragraph(name)

    doc.add_heading(
        "6. Metodika ir apribojimai", level=1
    )

    doc.add_paragraph(methodology)

    doc.save(
        WORD / "TEST50_Thesis_Research_Material.docx"
    )

    word_created = True

except ImportError:

    print(
        "python-docx unavailable: "
        "CSV and Markdown materials preserved."
    )


# ==================================================
# 14. Archive manifest and final verification.
# ==================================================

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

pd.DataFrame(records).to_csv(
    OUT / "archive_manifest.csv",
    index=False,
    encoding="utf-8-sig"
)

assert len(list(VISUALS.glob("*.png"))) == 50
assert len(list(MASKS.glob("*.npz"))) == 50

verify(report["fusion_frozen_lock"])

for item in report["outputs"].values():
    verify(item)

archive_report = {
    "status": "TEST50_THESIS_ARCHIVE_COMPLETE",
    "archived_files": len(records),
    "original_artifacts_copied": len(copied),
    "word_ready_tables": len(list(WORD.glob("*.csv"))),
    "figures": len(list(FIGURES.glob("*"))),
    "diagrams": len(list(DIAGRAMS.glob("*"))),
    "visual_examples": 50,
    "prediction_mask_archives": 50,
    "documented_equation_blocks": len(latex_blocks),
    "roboflow_projects_documented": len(history),
    "roboflow_full_lineage_verified": False,
    "word_document_created": word_created,
    "new_model_inference": False,
    "parameter_optimization": False,
    "frozen_configuration_modified": False,
    "original_results_modified": False,
    "archive_size_mb": round(
        sum(x["size_bytes"] for x in records)/1024**2, 2
    )
}

(OUT / "archive_summary.json").write_text(
    json.dumps(archive_report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(archive_report, indent=2))

print("\nRESULTS:", OUT)

