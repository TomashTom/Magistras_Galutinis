from pathlib import Path
import ast
import hashlib
import subprocess
import sys
import json
import shutil
from collections import defaultdict

V7 = Path(__file__).resolve().parents[1]

SOURCE = V7 / "scripts/regenerate_publication_quality_release.py"
TARGET = V7 / "scripts/regenerate_publication_professional.py"

PREVIOUS = V7 / "results/publication_quality/V7_release"
OUT = V7 / "results/publication_quality/V7_professional"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

source_hash = sha(SOURCE)

tree = ast.parse(
    SOURCE.read_text(encoding="utf-8-sig")
)

# =====================================================
# 1. PROFESSIONAL SCIENTIFIC DESIGN
# =====================================================

design_code = '''
import numpy as np
from matplotlib.container import BarContainer
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D

METRIC_COLORS = {
    "accuracy": "#0072B2",
    "sensitivity": "#009E73",
    "specificity": "#E69F00",
    "f1": "#A65E9A",
    "roc_auc": "#56B4E9",
    "balanced_accuracy": "#344E80",
    "precision": "#64748B",
    "positive_e2e": "#D55E00",
    "fp": "#E69F00",
    "fn": "#C43C39",
    "tp": "#009E73",
    "tn": "#0072B2"
}

def identify_metric(label):

    s = str(label).lower().strip()
    s = s.replace("-", " ").replace("_", " ")

    if s in {"fp", "fn", "tp", "tn"}:
        return s

    if "klaidingai teigiam" in s or "false positive" in s:
        return "fp"

    if "klaidingai neigiam" in s or "false negative" in s:
        return "fn"

    if "teigiam" in s and "e2e" in s:
        return "positive_e2e"

    if "positive" in s and "e2e" in s:
        return "positive_e2e"

    if "subalansuot" in s or "balanced accuracy" in s:
        return "balanced_accuracy"

    if s == "ba":
        return "balanced_accuracy"

    if "jautrum" in s or "sensitivity" in s:
        return "sensitivity"

    if "specifi" in s:
        return "specificity"

    if "roc" in s and "auc" in s:
        return "roc_auc"

    if "f1" in s:
        return "f1"

    if "precision" in s or s == "ppv":
        return "precision"

    if "tikslum" in s or "accuracy" in s:
        return "accuracy"

    return None

def format_number(value, lang, decimals=2):

    result = f"{value:.{decimals}f}"

    if lang == "LT":
        result = result.replace(".", ",")

    return result

def compact_final_label(value, lang):

    s = str(value).strip()

    if re.fullmatch(r"V6\\\\s*[-–—:].+", s):
        return "V6"

    replacements = {
        "E2E Macro F1": "E2E makro F1",
        "E2E tikslumas": "Tikslumas",
        "E2E subalansuotas tikslumas": "Subalansuotas tikslumas",
        "Teigiamų atvejų E2E": "Teigiamų atvejų tikslumas"
    }

    if lang == "LT":
        return replacements.get(s, s)

    return s

def convert_ranked_bars(ax, lang):

    containers = [
        c for c in ax.containers
        if isinstance(c, BarContainer)
    ]

    if len(containers) != 1:
        return False

    container = containers[0]

    if getattr(container, "orientation", None) != "horizontal":
        return False

    if getattr(container, "errorbar", None) is not None:
        return False

    bars = list(container.patches)

    if len(bars) < 4:
        return False

    values = np.asarray(
        [p.get_width() for p in bars],
        dtype=float
    )

    if not np.all(np.isfinite(values)):
        return False

    if not all(abs(p.get_x()) < 1e-10 for p in bars):
        return False

    positions = np.asarray([
        p.get_y() + p.get_height() / 2
        for p in bars
    ])

    if len(np.unique(positions)) != len(positions):
        return False

    minimum = float(values.min())
    maximum = float(values.max())
    spread = maximum - minimum

    # Only use a zoomed dot plot for closely grouped scores.

    if minimum < 0:
        return False

    if maximum > 1.001 and maximum <= 100.001:
        unit = 100.0
        decimals = 2
    elif maximum <= 1.001:
        unit = 1.0
        decimals = 4
    else:
        return False

    if spread > 0.12 * unit:
        return False

    if minimum < 0.50 * unit:
        return False

    for p in bars:
        p.set_visible(False)

    margin = max(
        spread * 0.12,
        unit * 0.002
    )

    left = max(0.0, minimum - margin)
    right = maximum + margin * 4

    ax.set_xlim(left, right)

    ax.scatter(
        values,
        positions,
        s=38,
        color="#0072B2",
        edgecolors="white",
        linewidths=0.65,
        zorder=5
    )

    ax.grid(
        axis="x",
        linestyle="--",
        linewidth=0.65,
        alpha=0.25
    )

    ax.grid(
        axis="y",
        linestyle="-",
        linewidth=0.4,
        alpha=0.12
    )

    for value, y in zip(values, positions):

        ax.annotate(
            format_number(value, lang, decimals),
            xy=(value, y),
            xytext=(7, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=9,
            color="#263746",
            annotation_clip=False
        )

    ax.xaxis.set_major_locator(
        MaxNLocator(nbins=6)
    )

    ax.xaxis.set_major_formatter(
        FuncFormatter(
            lambda x, pos:
                format_number(
                    x,
                    lang,
                    2 if unit == 100 else 3
                )
        )
    )

    xlabel = ax.get_xlabel()

    note = (
        "Padidintas ašies intervalas"
        if lang == "LT"
        else "Expanded view of score differences"
    )

    ax.set_xlabel(
        xlabel + "\\\\n" + note,
        labelpad=9
    )

    fig = ax.figure

    w, h = fig.get_size_inches()

    fig.set_size_inches(
        max(w, 9.0),
        max(h, 2.0 + len(values) * 0.30)
    )

    return True

def move_legend(ax):

    legend = ax.get_legend()

    if legend is None:
        return

    labels = [
        t.get_text()
        for t in legend.get_texts()
    ]

    handles = getattr(
        legend,
        "legend_handles",
        None
    )

    if handles is None:
        handles = getattr(
            legend,
            "legendHandles",
            None
        )

    if handles is None:
        return

    handles = list(handles)

    if len(handles) != len(labels):
        return

    title = legend.get_title().get_text()

    legend.remove()

    columns = min(3, max(1, len(labels)))

    ax.legend(
        handles,
        labels,
        title=title or None,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=columns,
        fontsize=9,
        frameon=False,
        borderaxespad=0,
        columnspacing=1.3,
        handletextpad=0.5,
        handlelength=1.7,
        labelspacing=0.8
    )

def apply_professional_design(fig, lang, target):

    name = Path(target).stem.lower()

    for ax in fig.axes:

        if not ax.get_visible():
            continue

        for axis in [ax.xaxis, ax.yaxis]:

            labels = axis.get_ticklabels()

            old = [t.get_text() for t in labels]

            new = [
                compact_final_label(x, lang)
                for x in old
            ]

            if old != new and len(old) == len(axis.get_ticklocs()):

                axis.set_major_locator(
                    FixedLocator(axis.get_ticklocs())
                )

                axis.set_major_formatter(
                    FixedFormatter(new)
                )

        # Preserve colors for unknown series.
        # Apply fixed colors only to recognized metrics.

        for c in ax.containers:

            if not isinstance(c, BarContainer):
                continue

            metric = identify_metric(c.get_label())

            if metric in METRIC_COLORS:

                for p in c.patches:

                    p.set_facecolor(
                        METRIC_COLORS[metric]
                    )

        for line in ax.lines:

            metric = identify_metric(
                line.get_label()
            )

            if metric in METRIC_COLORS:

                line.set_color(
                    METRIC_COLORS[metric]
                )

        # Ranked mathematical and learned methods:
        # replace close horizontal bars with exact dot plots.

        if name.startswith(("01_", "02_")):

            convert_ranked_bars(ax, lang)

        # Keep grouped bars on their original scale.
        # Add exact values for the feature-group comparison.

        if name.startswith("03_"):

            containers = [
                c for c in ax.containers
                if isinstance(c, BarContainer)
            ]

            count = sum(
                len(c.patches)
                for c in containers
            )

            if 0 < count <= 24:

                maximum = max(
                    p.get_height()
                    for c in containers
                    for p in c.patches
                )

                if maximum > 0:

                    low, high = ax.get_ylim()

                    ax.set_ylim(
                        low,
                        max(high, maximum * 1.12)
                    )

                    for c in containers:

                        for p in c.patches:

                            value = p.get_height()

                            if not np.isfinite(value):
                                continue

                            ax.annotate(
                                format_number(
                                    value,
                                    lang,
                                    2
                                ),
                                xy=(
                                    p.get_x()
                                    + p.get_width() / 2,
                                    value
                                ),
                                xytext=(0, 4),
                                textcoords="offset points",
                                ha="center",
                                va="bottom",
                                fontsize=8,
                                rotation=90
                            )

                    w, h = fig.get_size_inches()

                    fig.set_size_inches(
                        max(w, 10.5),
                        max(h, 5.5)
                    )

        # Update existing legend colors before relocating it.

        legend = ax.get_legend()

        if legend is not None:

            handles = getattr(
                legend,
                "legend_handles",
                getattr(legend, "legendHandles", [])
            )

            for handle, label in zip(
                handles,
                legend.get_texts()
            ):

                original = label.get_text()

                metric = identify_metric(original)

                label.set_text(
                    compact_final_label(original, lang)
                )

                if metric in METRIC_COLORS:

                    color = METRIC_COLORS[metric]

                    if hasattr(handle, "set_facecolor"):
                        handle.set_facecolor(color)

                    if isinstance(handle, Line2D):
                        handle.set_color(color)

            move_legend(ax)

        ax.tick_params(
            axis="both",
            labelsize=10
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    try:
        fig.set_layout_engine("constrained")
    except Exception:
        pass

    fig.canvas.draw()
'''

design_nodes = ast.parse(design_code).body

# =====================================================
# 2. PATCH EXISTING GENERATOR
# =====================================================

class Upgrade(ast.NodeTransformer):

    def __init__(self):
        self.output = 0
        self.hook = 0

    def visit_Assign(self, node):

        if any(
            isinstance(t, ast.Name) and t.id == "OUT"
            for t in node.targets
        ):

            node.value = ast.Call(
                func=ast.Name(
                    id="Path",
                    ctx=ast.Load()
                ),
                args=[ast.Constant(str(OUT))],
                keywords=[]
            )

            self.output += 1

        return self.generic_visit(node)

    def visit_FunctionDef(self, node):

        if node.name == "publication_savefig":

            for i, statement in enumerate(node.body):

                if (
                    isinstance(statement, ast.Expr)
                    and isinstance(statement.value, ast.Call)
                    and isinstance(
                        statement.value.func,
                        ast.Name
                    )
                    and statement.value.func.id == "prepare"
                ):

                    hook = ast.parse(
                        "apply_professional_design(fig, lang, target)"
                    ).body[0]

                    node.body.insert(i + 1, hook)

                    self.hook += 1

                    break

        return self.generic_visit(node)

upgrade = Upgrade()
tree = upgrade.visit(tree)

assert upgrade.output == 1
assert upgrade.hook == 1

# Insert the new design functions before the export hook.

for i, node in enumerate(tree.body):

    if (
        isinstance(node, ast.FunctionDef)
        and node.name == "publication_savefig"
    ):

        tree.body[i:i] = design_nodes
        break
else:
    raise RuntimeError("Export hook not found")

# =====================================================
# 3. PREVENT REPEATED GEOMETRY CHANGES
# =====================================================

for node in tree.body:

    if (
        isinstance(node, ast.FunctionDef)
        and node.name == "apply_professional_design"
    ):

        guard = ast.parse(
            """
key = (lang, Path(target).stem)

if getattr(fig, "_professional_design_key", None) == key:
    return

fig._professional_design_key = key
"""
        ).body

        node.body[0:0] = guard

ast.fix_missing_locations(tree)

TARGET.write_text(
    ast.unparse(tree),
    encoding="utf-8"
)

# =====================================================
# 4. REGENERATE REAL RESULTS
# =====================================================

subprocess.run(
    [sys.executable, str(TARGET)],
    check=True
)

# =====================================================
# 5. PRESERVE METHOD EXPLANATIONS
# =====================================================

for p in PREVIOUS.glob("*glossary*.csv"):

    shutil.copy2(
        p,
        OUT / p.name
    )

# =====================================================
# 6. QUALITY CONTROL
# =====================================================

report = json.loads(
    (OUT / "publication_quality_report.json")
    .read_text(encoding="utf-8-sig")
)

issues = defaultdict(set)

for item in report["figures"]:

    key = (
        Path(item["file"]).stem,
        item["language"]
    )

    for issue in item["issues"]:

        issues[key].add(
            tuple(sorted([
                issue.get("a", ""),
                issue.get("b", "")
            ]))
        )

assert sha(SOURCE) == source_hash

assert len(report["table_checks"]) == 24

assert all(
    x["identical"]
    for x in report["table_checks"]
)

for ext in [".png", ".svg", ".pdf"]:

    assert report["figure_counts"].get(ext) == 50

summary = {
    "distinct_figures": 25,
    "figure_files": 150,
    "identical_scientific_tables": 24,
    "unique_layout_flags": sum(map(len, issues.values())),
    "affected_figure_versions": len(issues),
    "original_integrity": "PASS",
    "visual_review": "PENDING",
    "semantic_review": "PARTIAL"
}

(OUT / "professional_quality_summary.json").write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("V7.51.8.7 - PROFESSIONAL SCIENTIFIC DESIGN")
print("=" * 65)

print("Distinct figures: 25")
print("Figure files: 150")
print("Identical scientific tables: 24/24")
print("Unique layout flags:", summary["unique_layout_flags"])
print("Affected figure versions:", len(issues))

for key, values in sorted(
    issues.items(),
    key=lambda x: -len(x[1])
)[:8]:

    print(key[0], "| Issues:", len(values))

    for a, b in sorted(values)[:1]:

        print(" ", a[:65], "<->", b[:65])

print("Original integrity: PASS")
print("Visual review: PENDING")
print("Semantic review: PARTIAL")
print("Output:", OUT)
print("=" * 65)
