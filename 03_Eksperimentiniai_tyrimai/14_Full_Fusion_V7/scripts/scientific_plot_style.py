from pathlib import Path
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd
import json
import re
import textwrap

V7 = Path(__file__).resolve().parents[1]
OUT = V7 / "results/scientific_design/style_preview"

OUT.mkdir(parents=True, exist_ok=True)

PALETTE = [
    "#0072B2",
    "#009E73",
    "#E69F00",
    "#CC79A7",
    "#D55E00",
    "#56B4E9",
    "#666666"
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "semibold",
    "axes.labelsize": 11,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.prop_cycle": plt.cycler(color=PALETTE),
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "svg.fonttype": "none"
})

METRICS = {
    "accuracy": ("Tikslumas", "Accuracy"),
    "sensitivity": ("Jautrumas", "Sensitivity"),
    "specificity": ("Specifiškumas", "Specificity"),
    "precision": ("Teigiama prognostinė vertė", "Precision"),
    "balanced_accuracy": ("Subalansuotas tikslumas", "Balanced accuracy"),
    "f1": ("F1 rodiklis", "F1 score"),
    "roc_auc": ("ROC-AUC", "ROC-AUC"),
    "pr_auc": ("PR-AUC", "PR-AUC"),
    "source_macro_f1": ("Šaltinių F1 vidurkis", "Mean source-level F1"),
    "e2e_accuracy": ("Visos grandinės tikslumas", "End-to-end accuracy")
}

ARCHITECTURES = {
    "DenseNet": "DenseNet",
    "DenseNet161": "DenseNet161",
    "ConvNeXtTiny": "ConvNeXt-T",
    "EfficientNetV2S": "EffNetV2-S",
    "ResNet50": "ResNet50",
    "SwinTiny": "Swin-T",
    "FasterRCNN": "Faster R-CNN"
}

def metric_name(value, language="LT"):
    key = str(value).lower()
    if key in METRICS:
        return METRICS[key][0 if language == "LT" else 1]
    return str(value)

def compact_model(value):
    value = str(value)

    m = re.fullmatch(
        r"(V[2-7][A-Za-z]?)_"
        r"(DenseNet161|DenseNet|ConvNeXtTiny|"
        r"EfficientNetV2S|ResNet50|SwinTiny)"
        r"(?:_([A-Z]))?",
        value
    )

    if m:
        version, architecture, variant = m.groups()
        architecture = ARCHITECTURES[architecture]

        suffix = version
        if variant:
            suffix += "-" + variant

        return f"{architecture} ({suffix})"

    m = re.fullmatch(
        r"(YOLOv8s|YOLO11s|YOLO26s|FasterRCNN)"
        r"_(V[2-7])(?:_([A-Z]))?",
        value
    )

    if m:
        architecture, version, variant = m.groups()
        architecture = ARCHITECTURES.get(
            architecture, architecture
        )

        suffix = version
        if variant:
            suffix += "-" + variant

        return f"{architecture} ({suffix})"

    return value

def wrap_text(value, width=70):
    return "\n".join(
        textwrap.wrap(
            str(value),
            width=width,
            break_long_words=False,
            break_on_hyphens=False
        )
    )

def create_comparison_figure(
    labels,
    series,
    title,
    subtitle,
    xlabel,
    language="LT"
):
    labels = [compact_model(x) for x in labels]

    n = len(labels)
    k = len(series)

    width = max(
        10.5,
        min(15.0, 9.0 + max(map(len, labels)) * 0.065)
    )

    height = max(
        5.2,
        2.8 + n * max(0.35, 0.095 * k)
    )

    fig = plt.figure(figsize=(width, height))

    gs = fig.add_gridspec(
        3, 1,
        height_ratios=[1.0, max(4.0, n * 0.43), 0.75],
        left=0.25,
        right=0.96,
        top=0.98,
        bottom=0.035,
        hspace=0.32
    )

    header = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1])
    footer = fig.add_subplot(gs[2])

    header.axis("off")
    footer.axis("off")

    header.text(
        0.5, 0.78,
        wrap_text(title, 65),
        ha="center",
        va="center",
        fontsize=15,
        fontweight="semibold",
        transform=header.transAxes
    )

    header.text(
        0.5, 0.23,
        wrap_text(subtitle, 85),
        ha="center",
        va="center",
        fontsize=10.5,
        color="#444444",
        transform=header.transAxes
    )

    y = np.arange(n)
    bar_height = 0.78 / k

    handles = []

    for i, (metric, values) in enumerate(series.items()):

        offset = (i - (k - 1) / 2) * bar_height

        bars = ax.barh(
            y + offset,
            values,
            height=bar_height * 0.91,
            label=metric_name(metric, language),
            color=PALETTE[i % len(PALETTE)]
        )

        handles.append(bars)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()

    ax.set_xlabel(xlabel, labelpad=12)

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.22,
        linewidth=0.7
    )

    ax.tick_params(axis="y", length=0, pad=8)

    footer.legend(
        handles=handles,
        labels=[
            metric_name(x, language)
            for x in series
        ],
        loc="center",
        ncol=min(4, k),
        columnspacing=1.5,
        handlelength=1.8
    )

    # Automatically reserve sufficient space for model labels.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    tick_boxes = [
        t.get_window_extent(renderer)
        for t in ax.get_yticklabels()
        if t.get_visible()
    ]

    if tick_boxes:
        max_width = max(b.width for b in tick_boxes)

        left = max(
            0.19,
            (max_width + 40) / fig.bbox.width
        )

        gs.update(left=min(left, 0.48))

    return fig, ax

def inspect_layout(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    bounds = fig.bbox
    issues = []
    objects = []

    from matplotlib.text import Text

    for t in fig.findobj(match=Text):

        if not t.get_visible():
            continue

        content = t.get_text().strip()

        if not content:
            continue

        box = t.get_window_extent(renderer)

        if box.width <= 0 or box.height <= 0:
            continue

        objects.append((content, box))

        if (
            box.x0 < bounds.x0 - 2
            or box.y0 < bounds.y0 - 2
            or box.x1 > bounds.x1 + 2
            or box.y1 > bounds.y1 + 2
        ):
            issues.append({
                "type": "TEXT_OUTSIDE_FIGURE",
                "text": content
            })

    for i, (a, ba) in enumerate(objects):

        for b, bb in objects[i + 1:]:

            overlap_w = min(ba.x1, bb.x1) - max(ba.x0, bb.x0)
            overlap_h = min(ba.y1, bb.y1) - max(ba.y0, bb.y0)

            if overlap_w > 2 and overlap_h > 2:

                area = overlap_w * overlap_h
                smaller = min(
                    ba.width * ba.height,
                    bb.width * bb.height
                )

                if smaller > 0 and area / smaller > 0.15:

                    issues.append({
                        "type": "POSSIBLE_TEXT_OVERLAP",
                        "text_a": a,
                        "text_b": b
                    })

    return issues

def export_figure(fig, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)

    for ext in ["png", "svg", "pdf"]:

        fig.savefig(
            target.with_suffix("." + ext),
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.22
        )

def preview():

    # Synthetic layout test only.
    # These are NOT experimental results.

    labels = [
        f"V{v}_{architecture}"
        for v in [4, 5]
        for architecture in [
            "DenseNet_A",
            "DenseNet_B",
            "DenseNet_C",
            "DenseNet_D",
            "DenseNet_E",
            "DenseNet_F",
            "EfficientNetV2S",
            "ConvNeXtTiny",
            "ResNet50",
            "SwinTiny"
        ]
    ]

    rng = np.random.default_rng(42)

    series = {
        metric: rng.uniform(0.70, 0.98, len(labels))
        for metric in [
            "accuracy",
            "sensitivity",
            "specificity",
            "f1"
        ]
    }

    report = []

    for lang in ["LT", "EN"]:

        if lang == "LT":
            title = "Klasifikavimo modelių rezultatų palyginimas"
            subtitle = "Dizaino bandymas: sintetiniai duomenys, 20 modelių"
            xlabel = "Vertinimo rodiklio reikšmė"
        else:
            title = "Comparison of classification models"
            subtitle = "Layout test: synthetic data, 20 models"
            xlabel = "Evaluation metric value"

        fig, ax = create_comparison_figure(
            labels,
            series,
            title,
            subtitle,
            xlabel,
            lang
        )

        ax.set_xlim(0, 1.0)

        issues = inspect_layout(fig)

        export_figure(
            fig,
            OUT / f"DESIGN_PREVIEW_{lang}"
        )

        report.append({
            "language": lang,
            "models": len(labels),
            "metrics": len(series),
            "layout_issues": issues,
            "synthetic_data": True
        })

        plt.close(fig)

    (OUT / "layout_report.json").write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("=" * 60)
    print("SCIENTIFIC PLOT STYLE PREVIEW")
    print("=" * 60)

    for item in report:
        print(
            item["language"],
            "| Models:", item["models"],
            "| Metrics:", item["metrics"],
            "| Layout issues:",
            len(item["layout_issues"])
        )

        for issue in item["layout_issues"][:5]:
            print(issue)

    print("Export formats: PNG 600 DPI / SVG / PDF")
    print("Original experimental results: NOT MODIFIED")
    print("Preview data: SYNTHETIC")
    print("Output:", OUT)
    print("=" * 60)

if __name__ == "__main__":
    preview()
