from pathlib import Path
from collections import defaultdict
import hashlib
import json
import ast
import re
import runpy
import sys
import time
import textwrap

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, FixedFormatter
from matplotlib.ticker import FuncFormatter, ScalarFormatter
import pandas as pd

START = time.time()

V7 = Path(__file__).resolve().parents[1]
ORIGINAL = V7 / "results/final_scientific_results"
OUT = V7 / "results/publication_quality/V7"
TERM = V7 / "results/scientific_terminology/universal/final"
SOURCE = V7 / "scripts/generate_v7_final_scientific_results.py"
LOCK = V7 / "results/final_method_selection/full_fusion_v7_final_method_lock.json"

OUT.mkdir(parents=True, exist_ok=True)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

protected = {
    p: sha(p)
    for p in ORIGINAL.rglob("*")
    if p.is_file()
}

for p in TERM.rglob("*"):
    if p.is_file():
        protected[p] = sha(p)

protected[SOURCE] = sha(SOURCE)
protected[LOCK] = sha(LOCK)

print("=" * 65)
print("V7.51.8.4 - PUBLICATION QUALITY FIGURES")
print("=" * 65)
print("Protected files:", len(protected))

# =====================================================
# 1. SCIENTIFIC STYLE
# =====================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "axes.linewidth": 0.8,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "svg.fonttype": "none"
})

# =====================================================
# 2. TERMINOLOGY
# =====================================================

registry = pd.read_csv(
    TERM / "terminology_registry.csv",
    dtype=str
).fillna("")

maps = {"LT": {}, "EN": {}}
ambiguous = []

for lang in ["LT", "EN"]:

    col = "plot_label_" + lang.lower()

    for technical_id, rows in registry.groupby("technical_id"):

        values = {
            x.strip()
            for x in rows[col]
            if x.strip()
        }

        if len(values) == 1:
            maps[lang][technical_id] = next(iter(values))

        elif len(values) > 1:
            ambiguous.append({
                "language": lang,
                "technical_id": technical_id,
                "possible_labels": sorted(values)
            })

COMMON = {
    "FUSION_V6_STANDARD": "V6",
    "MIX_G": "MIX-G",
    "MIX_G_CONTROL": "MIX-G",
    "A_CLASSIFIER": "A",
    "B_DETECTOR": "B",
    "AB_CLASSIFIER_DETECTOR": "AB",
    "ABC_ANATOMY": "ABC",
    "ABCD_FULL": "ABCD",
    "LOGISTIC_L1": "LR (L1)",
    "LOGISTIC_L2": "LR (L2)",
    "HIST_GRADIENT_BOOSTING": "HGB",
    "GRADIENT_BOOSTING": "GB",
    "RANDOM_FOREST": "RF",
    "EXTRA_TREES": "ET"
}

METRICS = {
    "accuracy": ("Tikslumas", "Accuracy"),
    "sensitivity": ("Jautrumas", "Sensitivity"),
    "specificity": ("Specifiškumas", "Specificity"),
    "precision": ("PPV", "Precision"),
    "balanced_accuracy": ("BA", "BA"),
    "f1": ("F1", "F1"),
    "roc_auc": ("ROC-AUC", "ROC-AUC"),
    "pr_auc": ("PR-AUC", "PR-AUC"),
    "source_macro_f1": (
        "Šaltinių F1 vidurkis",
        "Mean source-level F1"
    )
}

def standardize(value, lang):

    s = str(value).strip()

    if not s:
        return s

    if s in COMMON:
        return COMMON[s]

    if s.lower() in METRICS:
        return METRICS[s.lower()][0 if lang == "LT" else 1]

    if lang == "LT":
        short_metrics = {
            "Acc.": "Tikslumas",
            "Sens.": "Jautrumas",
            "Spec.": "Specifiškumas",
            "Source Macro F1": "Šaltinių F1 vidurkis"
        }

        if s in short_metrics:
            return short_metrics[s]

    candidate = re.fullmatch(r"V7_K([1-6])(?:_.*)?", s)

    if candidate:
        return "K" + candidate.group(1)

    parts = re.split(r"\s+(?:/|\+)\s+", s)

    if len(parts) == 2 and all(p in COMMON for p in parts):
        return " + ".join(COMMON[p] for p in parts)

    model = re.fullmatch(
        r"(V[2-7][A-Za-z]?)_"
        r"(DenseNet161|DenseNet|ConvNeXtTiny|"
        r"EfficientNetV2S|ResNet50|SwinTiny)"
        r"(?:_([A-Z]))?",
        s
    )

    if model:

        version, architecture, variant = model.groups()

        architecture = {
            "DenseNet161": "DenseNet161",
            "DenseNet": "DenseNet",
            "ConvNeXtTiny": "ConvNeXt-T",
            "EfficientNetV2S": "EffNetV2-S",
            "ResNet50": "ResNet50",
            "SwinTiny": "Swin-T"
        }[architecture]

        suffix = version + ("-" + variant if variant else "")

        return f"{architecture} ({suffix})"

    mapped = maps[lang].get(s, s)

    return mapped

# =====================================================
# 3. LAYOUT QUALITY CONTROL
# =====================================================

def active_texts(fig):

    texts = []
    seen = set()

    for t in fig.findobj(match=Text):

        if id(t) in seen:
            continue

        seen.add(id(t))

        if not t.get_visible() or not t.get_text().strip():
            continue

        if t.axes is not None and not t.axes.get_visible():
            continue

        texts.append(t)

    return texts

def inspect(fig):

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    issues = []
    items = []

    for t in active_texts(fig):

        b = t.get_window_extent(renderer)

        if b.width <= 0 or b.height <= 0:
            continue

        items.append((t.get_text(), b))

    for i, (a, ba) in enumerate(items):

        for b, bb in items[i + 1:]:

            w = min(ba.x1, bb.x1) - max(ba.x0, bb.x0)
            h = min(ba.y1, bb.y1) - max(ba.y0, bb.y0)

            if w <= 2 or h <= 2:
                continue

            smaller = min(
                ba.width * ba.height,
                bb.width * bb.height
            )

            if smaller and w * h / smaller > 0.15:

                issues.append({
                    "type": "POSSIBLE_TEXT_OVERLAP",
                    "a": a,
                    "b": b
                })

    return issues

# =====================================================
# 4. FIGURE PREPARATION
# =====================================================

def prepare(fig, lang):

    fig.canvas.draw()

    for ax in fig.axes:

        if not ax.get_visible():
            continue

        for axis in [ax.xaxis, ax.yaxis]:

            labels = axis.get_ticklabels()

            old = [t.get_text() for t in labels]
            new = [standardize(s, lang) for s in old]

            if old != new and len(old) == len(axis.get_ticklocs()):

                axis.set_major_locator(
                    FixedLocator(axis.get_ticklocs())
                )

                axis.set_major_formatter(
                    FixedFormatter(new)
                )

            elif lang == "LT":

                formatter = axis.get_major_formatter()

                if (
                    isinstance(formatter, ScalarFormatter)
                    and not axis.get_scale() == "log"
                ):
                    axis.set_major_formatter(
                        FuncFormatter(
                            lambda x, pos:
                            f"{x:g}".replace(".", ",")
                        )
                    )

        ax.xaxis.labelpad = 9
        ax.yaxis.labelpad = 9

        ax.tick_params(
            axis="both",
            labelsize=9,
            pad=4
        )

        title = ax.get_title()

        if title:

            title = standardize(title, lang)

            title = "\n".join(
                textwrap.wrap(
                    title,
                    width=65,
                    break_long_words=False,
                    break_on_hyphens=False
                )
            )

            ax.set_title(
                title,
                fontsize=12,
                fontweight="bold",
                pad=12
            )

    for t in active_texts(fig):

        old = t.get_text()
        new = standardize(old, lang)

        if new != old:
            t.set_text(new)

        if t.get_fontweight() == "semibold":
            t.set_fontweight("bold")

    if fig._suptitle is not None:

        title = fig._suptitle.get_text()

        fig._suptitle.set_text(
            "\n".join(
                textwrap.wrap(
                    title,
                    width=75,
                    break_long_words=False,
                    break_on_hyphens=False
                )
            )
        )

        fig._suptitle.set_fontsize(14)
        fig._suptitle.set_fontweight("bold")

    # Preserve the original chart geometry where possible.
    # Increase available space instead of shrinking text.

    width, height = fig.get_size_inches()

    if width < 7:
        width = 7

    if height < 4:
        height = 4

    for ax in fig.axes:

        labels = [
            t.get_text()
            for t in ax.get_yticklabels()
            if t.get_text()
        ]

        if len(labels) >= 8:

            height = max(
                height,
                2.0 + len(labels) * 0.34
            )

    fig.set_size_inches(width, height)

    try:
        fig.set_layout_engine("constrained")
    except Exception:
        fig.tight_layout(pad=1.5)

    fig.canvas.draw()

# =====================================================
# 5. ORIGINAL GENERATOR COPY
# =====================================================

source = SOURCE.read_text(encoding="utf-8-sig")
tree = ast.parse(source)

class RedirectOutput(ast.NodeTransformer):

    def __init__(self):
        self.changed = 0

    def visit_Assign(self, node):

        for target in node.targets:

            if isinstance(target, ast.Name) and target.id == "OUT":

                node.value = ast.Call(
                    func=ast.Name(id="Path", ctx=ast.Load()),
                    args=[ast.Constant(str(OUT))],
                    keywords=[]
                )

                self.changed += 1
                break

        return node

redirect = RedirectOutput()
tree = redirect.visit(tree)
ast.fix_missing_locations(tree)

assert redirect.changed == 1, (
    "Unexpected number of OUT assignments:",
    redirect.changed
)

copy = V7 / "scripts/generate_v7_publication_copy.py"

copy.write_text(
    ast.unparse(tree),
    encoding="utf-8"
)

# Copy only root metadata required by the generator.

import shutil

for p in ORIGINAL.iterdir():

    if p.is_file() and p.suffix.lower() in {".csv", ".json"}:

        shutil.copy2(p, OUT / p.name)

# =====================================================
# 6. EXPORT HOOK
# =====================================================

original_savefig = Figure.savefig

reports = []
prepared = set()

def publication_savefig(fig, fname, *args, **kwargs):

    target = Path(fname)

    lang = "LT" if (
        "LT" in target.parts
        or "_LT" in target.stem.upper()
    ) else "EN"

    key = (id(fig), lang)

    # Reapply on each export because a generator may
    # reuse figure objects or change their contents.

    prepare(fig, lang)

    issues = inspect(fig)

    kwargs["dpi"] = 600
    kwargs["bbox_inches"] = "tight"
    kwargs["pad_inches"] = 0.20

    target.parent.mkdir(parents=True, exist_ok=True)

    result = original_savefig(
        fig,
        fname,
        *args,
        **kwargs
    )

    reports.append({
        "file": str(target),
        "language": lang,
        "format": target.suffix.lower(),
        "layout_issues": len(issues),
        "issues": issues
    })

    return result

Figure.savefig = publication_savefig

# =====================================================
# 7. REGENERATE ACTUAL SCIENTIFIC FIGURES
# =====================================================

try:

    runpy.run_path(
        str(copy),
        run_name="__main__"
    )

finally:

    Figure.savefig = original_savefig

# =====================================================
# 8. SCIENTIFIC TABLE REGRESSION
# =====================================================

table_checks = []

for p in (ORIGINAL / "tables").rglob("*.csv"):

    target = OUT / p.relative_to(ORIGINAL)

    identical = target.exists() and sha(p) == sha(target)

    table_checks.append({
        "table": str(p.relative_to(ORIGINAL)),
        "identical": identical
    })

# =====================================================
# 9. VERIFY ORIGINAL FILES
# =====================================================

for p, digest in protected.items():

    assert p.exists() and sha(p) == digest, (
        "Protected source changed:",
        str(p)
    )

# =====================================================
# 10. REPORTS AND REVIEW GALLERY
# =====================================================

figures = [
    p for p in OUT.rglob("*")
    if p.is_file()
    and p.suffix.lower() in {".png", ".svg", ".pdf"}
]

from collections import Counter

counts = Counter(
    p.suffix.lower()
    for p in figures
)

report = {
    "status": "GENERATED_PENDING_VISUAL_REVIEW",
    "figure_counts": dict(counts),
    "export_calls": len(reports),
    "layout_flags": sum(
        x["layout_issues"] for x in reports
    ),
    "table_checks": table_checks,
    "protected_files": len(protected),
    "original_integrity": "PASS",
    "semantic_review_completed": False,
    "figures": reports
}

(OUT / "publication_quality_report.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

pd.DataFrame(ambiguous).to_csv(
    OUT / "ambiguous_terminology.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame([
    {
        "file": r["file"],
        "language": r["language"],
        "format": r["format"],
        "layout_issues": r["layout_issues"]
    }
    for r in reports
]).to_csv(
    OUT / "layout_quality.csv",
    index=False,
    encoding="utf-8-sig"
)

import html

for lang in ["LT", "EN"]:

    paths = [
        p for p in figures
        if p.suffix.lower() == ".png"
        and (
            lang in p.parts
            or p.stem.upper().endswith("_" + lang)
        )
    ]

    cards = []

    for p in sorted(paths):

        relative = p.relative_to(OUT).as_posix()

        cards.append(
            "<section><h2>"
            + html.escape(p.stem)
            + '</h2><img loading="lazy" src="'
            + html.escape(relative, quote=True)
            + '"></section>'
        )

    gallery = """
<!doctype html>
<html>
<meta charset="utf-8">
<style>
body {
    font-family: Arial, sans-serif;
    background: #edf0f3;
    margin: 30px;
}
section {
    background: white;
    padding: 25px;
    margin: 25px auto;
    max-width: 1200px;
    border-radius: 8px;
}
img {
    width: 100%;
    height: auto;
}
h2 {
    font-size: 17px;
}
</style>
<body>
<h1>Scientific figure review</h1>
""" + "\n".join(cards) + "</body></html>"

    (OUT / f"gallery_{lang}.html").write_text(
        gallery,
        encoding="utf-8"
    )

print("\n" + "=" * 65)
print("PUBLICATION QUALITY REGENERATION")
print("=" * 65)

for ext, count in sorted(counts.items()):
    print(ext.upper(), ":", count)

print("Total figure files:", len(figures))
print("Scientific tables checked:", len(table_checks))
print(
    "Identical tables:",
    sum(x["identical"] for x in table_checks)
)
print("Layout flags:", report["layout_flags"])
print("Original source integrity: PASS")
print("Visual review: PENDING")
print("Semantic review: PENDING")
print("Elapsed seconds:", round(time.time() - START, 2))
print("Output:", OUT)
print("=" * 65)

if not all(x["identical"] for x in table_checks):
    raise RuntimeError("Scientific table regression failed")

