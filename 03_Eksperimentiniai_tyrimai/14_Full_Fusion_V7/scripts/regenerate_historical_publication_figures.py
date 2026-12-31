from pathlib import Path
from collections import Counter
import ast
import json
import hashlib
import subprocess
import sys
import time
import html
import pandas as pd

START = time.time()

V7 = Path(__file__).resolve().parents[1]
OUT = V7 / "results/publication_quality/V2_V6"
WORK = OUT / "workspace"
LOGS = OUT / "logs"

LOGS.mkdir(parents=True, exist_ok=True)

PLAN = json.loads(
    (OUT / "historical_regeneration_plan.json")
    .read_text(encoding="utf-8-sig")
)

REPORT = json.loads(
    (OUT / "historical_workspace_report.json")
    .read_text(encoding="utf-8-sig")
)

SRC = Path(PLAN["source"])

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def verify_originals():

    for path, digest in PLAN["protected_files"].items():
        p = Path(path)
        assert p.is_file() and sha(p) == digest, str(p)

    for item in PLAN["generators"]:
        assert sha(Path(item["path"])) == item["sha256"]

verify_originals()

# =====================================================
# 1. SHARED SCIENTIFIC STYLE
# =====================================================

STYLE = V7 / "scripts/scientific_plot_style.py"

assert STYLE.is_file(), STYLE

WORKER = OUT / "historical_plot_worker.py"

worker_code = r"""
from pathlib import Path
import sys
import os
import runpy
import json
import re
import textwrap

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, FixedFormatter
from matplotlib.ticker import ScalarFormatter, FuncFormatter
from matplotlib.container import BarContainer
from matplotlib.lines import Line2D

import numpy as np
import pandas as pd

WORK = Path(sys.argv[1]).resolve()
GENERATOR = Path(sys.argv[2]).resolve()
V7 = Path(sys.argv[3]).resolve()
MANIFEST = Path(sys.argv[4]).resolve()

sys.path.insert(0, str(V7 / "scripts"))

from scientific_plot_style import compact_model

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "svg.fonttype": "none"
})

registry = pd.read_csv(
    V7 / "results/scientific_terminology/universal/final/terminology_registry.csv",
    dtype=str
).fillna("")

maps = {"LT": {}, "EN": {}}

for lang in maps:

    col = "plot_label_" + lang.lower()

    for technical_id, rows in registry.groupby("technical_id"):

        values = {
            x.strip()
            for x in rows[col]
            if x.strip()
        }

        if len(values) == 1:
            maps[lang][technical_id] = next(iter(values))

COMMON = {
    "FUSION_V6_STANDARD": "V6",
    "MIX_G_CONTROL": "MIX-G",
    "MIX_G": "MIX-G"
}

METRICS = {
    "accuracy": ("Tikslumas", "Accuracy", "#0072B2"),
    "sensitivity": ("Jautrumas", "Sensitivity", "#009E73"),
    "specificity": ("Specifiškumas", "Specificity", "#E69F00"),
    "f1": ("F1", "F1", "#A65E9A"),
    "roc_auc": ("ROC-AUC", "ROC-AUC", "#56B4E9"),
    "balanced_accuracy": ("Subalansuotas tikslumas", "Balanced accuracy", "#344E80"),
    "precision": ("PPV", "Precision", "#64748B"),
    "fp": ("FP", "FP", "#E69F00"),
    "fn": ("FN", "FN", "#C43C39")
}

def metric_key(value):

    s = str(value).strip().lower()

    aliases = {
        "acc.": "accuracy",
        "acc": "accuracy",
        "sens.": "sensitivity",
        "sens": "sensitivity",
        "spec.": "specificity",
        "spec": "specificity",
        "f1 score": "f1",
        "f1 rodiklis": "f1",
        "roc-auc": "roc_auc",
        "ba": "balanced_accuracy",
        "ppv": "precision"
    }

    if s in aliases:
        return aliases[s]

    for key, values in METRICS.items():

        if s in {
            key,
            values[0].lower(),
            values[1].lower()
        }:
            return key

    return None

def label(value, lang):

    s = str(value).strip()

    if not s:
        return s

    if s in COMMON:
        return COMMON[s]

    key = metric_key(s)

    if key:
        return METRICS[key][0 if lang == "LT" else 1]

    compact = compact_model(s)

    if compact != s:
        return compact

    m = re.fullmatch(
        r"(K[1-6])(?:\s*[-–—:]\s*.+)?",
        s
    )

    if m:
        return m.group(1)

    m = re.fullmatch(r"V6\s*[-–—:].+", s)

    if m:
        return "V6"

    mapped = maps[lang].get(s, s)

    return mapped

def title_text(value, lang):

    s = label(value, lang)

    replacements = {
        "evaluation_group=":
            "Vertinimo grupė: " if lang == "LT" else "Evaluation group: ",
        "evaluation_type=":
            "Vertinimo tipas: " if lang == "LT" else "Evaluation type: ",
        "positive=":
            "Teigiami: " if lang == "LT" else "Positive: ",
        "negative=":
            "Neigiami: " if lang == "LT" else "Negative: ",
        "threshold=":
            "Slenkstis: " if lang == "LT" else "Threshold: "
    }

    for old, new in replacements.items():
        s = s.replace(old, new)

    s = s.replace(" | ", " · ")

    return "\n".join(
        textwrap.wrap(
            s,
            width=75,
            break_long_words=False,
            break_on_hyphens=False
        )
    )

# =====================================================
# 2. PYTHON-LEVEL WRITE GUARD
# =====================================================

def allowed(path):

    if isinstance(path, int):
        return True

    try:
        p = Path(os.fsdecode(path)).resolve()
    except (TypeError, ValueError):
        return False

    return (
        p == WORK
        or WORK in p.parents
        or p == MANIFEST
    )

def guard(event, args):

    if event == "open":

        path, mode, flags = args

        mode = mode or ""
        flags = flags or 0

        writing = (
            any(x in mode for x in "wax+")
            or bool(flags & (
                os.O_WRONLY |
                os.O_RDWR |
                os.O_CREAT |
                os.O_TRUNC |
                os.O_APPEND
            ))
        )

        if writing and not allowed(path):
            raise PermissionError(
                "Blocked external write: " + str(path)
            )

    elif event in {
        "os.remove", "os.rmdir", "os.mkdir",
        "os.chmod", "os.utime", "os.truncate"
    }:

        if not allowed(args[0]):
            raise PermissionError(
                "Blocked external modification: " + str(args[0])
            )

    elif event in {"os.rename", "os.replace"}:

        if not all(allowed(x) for x in args[:2]):
            raise PermissionError("Blocked external rename")

    elif event in {
        "subprocess.Popen", "os.system",
        "os.link", "os.symlink"
    }:
        raise PermissionError("Blocked operation: " + event)

# Initialize font rendering before enabling the guard.

fig = plt.figure()
fig.text(0.5, 0.5, "Font initialization")
fig.canvas.draw()
plt.close(fig)

sys.dont_write_bytecode = True
sys.addaudithook(guard)

# =====================================================
# 3. FIGURE DESIGN
# =====================================================

def prepare(fig, lang):

    fig.canvas.draw()

    for ax in fig.axes:

        if not ax.get_visible():
            continue

        for axis in [ax.xaxis, ax.yaxis]:

            ticks = axis.get_ticklabels()

            old = [t.get_text() for t in ticks]
            new = [label(s, lang) for s in old]

            if old != new and len(old) == len(axis.get_ticklocs()):

                axis.set_major_locator(
                    FixedLocator(axis.get_ticklocs())
                )

                axis.set_major_formatter(
                    FixedFormatter(new)
                )

            elif (
                lang == "LT"
                and isinstance(
                    axis.get_major_formatter(),
                    ScalarFormatter
                )
                and axis.get_scale() == "linear"
            ):

                axis.set_major_formatter(
                    FuncFormatter(
                        lambda x, pos:
                            f"{x:g}".replace(".", ",")
                    )
                )

        ax.set_title(
            title_text(ax.get_title(), lang),
            fontsize=12,
            fontweight="bold",
            pad=12
        )

        ax.set_xlabel(
            label(ax.get_xlabel(), lang),
            labelpad=10
        )

        ax.set_ylabel(
            label(ax.get_ylabel(), lang),
            labelpad=10
        )

        ax.tick_params(
            axis="both",
            labelsize=10,
            pad=5
        )

        for container in ax.containers:

            if isinstance(container, BarContainer):

                key = metric_key(container.get_label())

                if key:
                    for p in container.patches:
                        p.set_facecolor(METRICS[key][2])

        for line in ax.lines:

            key = metric_key(line.get_label())

            if key:
                line.set_color(METRICS[key][2])

        legend = ax.get_legend()

        if legend is not None:

            handles = getattr(
                legend,
                "legend_handles",
                getattr(legend, "legendHandles", [])
            )

            labels = [
                label(t.get_text(), lang)
                for t in legend.get_texts()
            ]

            if len(handles) == len(labels) and labels:

                for handle, text in zip(handles, labels):

                    key = metric_key(text)

                    if key:

                        color = METRICS[key][2]

                        if hasattr(handle, "set_facecolor"):
                            handle.set_facecolor(color)

                        if isinstance(handle, Line2D):
                            handle.set_color(color)

                legend_title = legend.get_title().get_text()

                legend.remove()

                ax.legend(
                    handles,
                    labels,
                    title=label(legend_title, lang) or None,
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.22),
                    ncol=min(3, len(labels)),
                    fontsize=9,
                    frameon=False
                )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for t in fig.findobj(match=Text):

        if t.get_visible():

            t.set_text(label(t.get_text(), lang))

            if t.get_fontweight() == "semibold":
                t.set_fontweight("bold")

    if fig._suptitle is not None:

        fig._suptitle.set_text(
            title_text(
                fig._suptitle.get_text(),
                lang
            )
        )

        fig._suptitle.set_fontsize(14)
        fig._suptitle.set_fontweight("bold")

    width, height = fig.get_size_inches()

    width = max(width, 8.0)
    height = max(height, 4.5)

    for ax in fig.axes:

        labels = [
            t.get_text()
            for t in ax.get_yticklabels()
            if t.get_text()
        ]

        if len(labels) >= 8:

            height = max(
                height,
                2.5 + len(labels) * 0.36
            )

    fig.set_size_inches(width, height)

    try:
        fig.set_layout_engine("constrained")
    except Exception:
        fig.tight_layout(pad=1.5)

    fig.canvas.draw()

# =====================================================
# 4. AUTOMATIC LAYOUT CHECK
# =====================================================

def inspect(fig):

    fig.canvas.draw()

    renderer = fig.canvas.get_renderer()

    items = []
    issues = []

    for t in fig.findobj(match=Text):

        if not t.get_visible():
            continue

        if not t.get_text().strip():
            continue

        if t.axes is not None and not t.axes.get_visible():
            continue

        b = t.get_window_extent(renderer)

        if b.width > 0 and b.height > 0:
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
                    "a": a,
                    "b": b
                })

    return issues

# =====================================================
# 5. EXPORT HOOK
# =====================================================

original_savefig = Figure.savefig
exports = []

def savefig(fig, fname, *args, **kwargs):

    target = Path(fname).resolve()

    if not allowed(target):
        raise PermissionError(
            "Blocked figure export: " + str(target)
        )

    parts = [x.upper() for x in target.parts]

    lang = (
        "LT"
        if "LT" in parts or "_LT" in target.stem.upper()
        else "EN"
    )

    key = (lang, target.stem)

    if getattr(fig, "_historical_style_key", None) != key:

        prepare(fig, lang)

        fig._historical_style_key = key

    issues = inspect(fig)

    kwargs["dpi"] = 600
    kwargs["bbox_inches"] = "tight"
    kwargs["pad_inches"] = 0.22

    result = original_savefig(
        fig, fname, *args, **kwargs
    )

    exports.append({
        "path": str(target),
        "language": lang,
        "issues": issues
    })

    return result

Figure.savefig = savefig

try:

    sys.argv = [str(GENERATOR)]

    runpy.run_path(
        str(GENERATOR),
        run_name="__main__"
    )

finally:

    Figure.savefig = original_savefig

    MANIFEST.write_text(
        json.dumps(
            exports,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )
"""

WORKER.write_text(worker_code, encoding="utf-8")

# =====================================================
# 6. EXECUTE GENERATORS
# =====================================================

ORDER = [
    "generate_dataset_results.py",
    "generate_training_dataset_results.py",
    "generate_individual_model_results.py",
    "generate_mix_scientific_results.py",
    "generate_full_fusion_v6_results.py",
    "generate_whole_test212_comparison.py",
    "generate_paired_statistical_results.py",
    "generate_final_paired_statistics.py",
    "generate_error_sensitivity_results.py"
]

records = {
    r["generator"]: r
    for r in REPORT["generators"]
}

runs = []
exports = []

print("=" * 65)
print("V7.51.9.4 - HISTORICAL FIGURE REGENERATION")
print("=" * 65)

for name in ORDER:

    item = records[name]
    generator = Path(item["copy"])

    assert sha(generator) == item["copy_sha256"]

    log = LOGS / (generator.stem + ".txt")
    manifest = LOGS / (generator.stem + "_exports.json")

    if manifest.exists():
        manifest.unlink()

    start = time.time()

    with log.open("w", encoding="utf-8") as handle:

        result = subprocess.run(
            [
                sys.executable,
                str(WORKER),
                str(WORK),
                str(generator),
                str(V7),
                str(manifest)
            ],
            cwd=str(WORK),
            stdout=handle,
            stderr=subprocess.STDOUT
        )

    generated = []

    if manifest.exists():

        generated = json.loads(
            manifest.read_text(encoding="utf-8")
        )

    exports.extend(generated)

    status = "PASS" if result.returncode == 0 else "FAILED"

    runs.append({
        "generator": name,
        "status": status,
        "exports": len(generated),
        "log": str(log),
        "seconds": round(time.time() - start, 2)
    })

    print(
        name,
        "|", status,
        "| Exports:", len(generated)
    )

    if result.returncode != 0:

        lines = log.read_text(
            encoding="utf-8",
            errors="replace"
        ).splitlines()

        for line in lines[-3:]:
            print(" ", line[:180])

    verify_originals()

# =====================================================
# 7. SCIENTIFIC TABLE REGRESSION
# =====================================================

tables = []

for p in SRC.rglob("*.csv"):

    if "tables" not in p.relative_to(SRC).parts:
        continue

    target = WORK / p.relative_to(SRC)

    status = "MISSING"

    if target.exists():

        status = (
            "IDENTICAL"
            if sha(p) == sha(target)
            else "DIFFERENT_REVIEW_REQUIRED"
        )

    tables.append({
        "table": str(p.relative_to(SRC)),
        "status": status
    })

pd.DataFrame(tables).to_csv(
    OUT / "historical_table_regression.csv",
    index=False,
    encoding="utf-8-sig"
)

# =====================================================
# 8. FIGURE COVERAGE
# =====================================================

exported = {
    str(Path(r["path"]).resolve())
    for r in exports
}

figures = []

for p in SRC.rglob("*"):

    if not p.is_file():
        continue

    if p.suffix.lower() not in {".png", ".svg", ".pdf"}:
        continue

    target = WORK / p.relative_to(SRC)

    if not target.exists():
        status = "MISSING"
    elif str(target.resolve()) in exported:
        status = "REGENERATED"
    else:
        status = "ORIGINAL_COPY_NOT_REGENERATED"

    figures.append({
        "figure": str(p.relative_to(SRC)),
        "format": p.suffix.lower(),
        "status": status
    })

pd.DataFrame(figures).to_csv(
    OUT / "historical_figure_coverage.csv",
    index=False,
    encoding="utf-8-sig"
)

# =====================================================
# 9. DEDUPLICATE LAYOUT FLAGS
# =====================================================

issues = set()

for r in exports:

    p = Path(r["path"])

    for issue in r["issues"]:

        issues.add((
            str(p.relative_to(WORK).with_suffix("")),
            *sorted([issue["a"], issue["b"]])
        ))

pd.DataFrame(
    sorted(issues),
    columns=["figure", "text_a", "text_b"]
).to_csv(
    OUT / "historical_layout_issues.csv",
    index=False,
    encoding="utf-8-sig"
)

# =====================================================
# 10. REVIEW GALLERIES
# =====================================================

for lang in ["LT", "EN"]:

    cards = []

    for r in figures:

        if r["format"] != ".png":
            continue

        p = WORK / r["figure"]

        if not p.exists():
            continue

        is_lt = (
            "LT" in [x.upper() for x in p.parts]
            or "_LT" in p.stem.upper()
        )

        if is_lt != (lang == "LT"):
            continue

        relative = p.relative_to(OUT).as_posix()

        cards.append(
            "<section><h2>"
            + html.escape(r["figure"])
            + "</h2><p>"
            + html.escape(r["status"])
            + '</p><img loading="lazy" src="'
            + html.escape(relative, quote=True)
            + '"></section>'
        )

    page = """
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
}
img {
    width: 100%;
    height: auto;
}
h2 {
    font-size: 16px;
}
p {
    color: #64748b;
    font-size: 13px;
}
</style>
<body>
<h1>Historical scientific figure review</h1>
""" + "\n".join(cards) + "</body></html>"

    (OUT / f"gallery_{lang}.html").write_text(
        page,
        encoding="utf-8"
    )

# =====================================================
# 11. FINAL REPORT
# =====================================================

verify_originals()

coverage = Counter(r["status"] for r in figures)
table_status = Counter(r["status"] for r in tables)

summary = {
    "generator_runs": runs,
    "figure_coverage": dict(coverage),
    "table_regression": dict(table_status),
    "unique_layout_flags": len(issues),
    "original_integrity": "PASS",
    "visual_review": "PENDING",
    "semantic_review": "PARTIAL"
}

(OUT / "historical_publication_report.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("-" * 65)
print("Generators passed:", sum(r["status"] == "PASS" for r in runs))
print("Generators failed:", sum(r["status"] == "FAILED" for r in runs))
print("Original figure files:", len(figures))
print("Regenerated:", coverage["REGENERATED"])
print("Original copies:", coverage["ORIGINAL_COPY_NOT_REGENERATED"])
print("Missing figures:", coverage["MISSING"])
print("Identical tables:", table_status["IDENTICAL"])
print("Different tables:", table_status["DIFFERENT_REVIEW_REQUIRED"])
print("Missing tables:", table_status["MISSING"])
print("Unique layout flags:", len(issues))
print("Original integrity: PASS")
print("Visual review: PENDING")
print("Elapsed seconds:", round(time.time() - START, 2))
print("Output:", OUT)
print("=" * 65)
