
# Portable experiment workspace paths
import os as _v7_os
from pathlib import Path as _V7Path

_v7_script = _V7Path(__file__).resolve()

_v7_default_root = (
    _v7_script.parents[4]
    if _v7_script.parents[1].name == "14_Full_Fusion_V7"
    else _v7_script.parents[3]
)

_V7_ROOT = _V7Path(
    _v7_os.environ.get(
        "MAGISTRAS_ROOT",
        str(_v7_default_root)
    )
).resolve()

_V7_HISTORY = _V7Path(
    _v7_os.environ.get(
        "MAGISTRAS_HISTORY",
        str(_V7_ROOT.parent / "Magistras_Galutinis")
    )
).resolve()


from pathlib import Path
import ast
import hashlib
import json
import re
import subprocess
import sys
import time

V7 = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas/Full_Fusion_V7_Experimental'))

SOURCE = V7 / "scripts/generate_v7_final_scientific_results.py"
COPY = V7 / "scripts/generate_v7_final_scientific_results_standardized.py"

ORIGINAL = V7 / "results/final_scientific_results"
DEST = V7 / "results/standardized_scientific_results/V7_regenerated"
TERM = V7 / "results/scientific_terminology/universal/final"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

started = time.time()

report = json.loads(
    (TERM / "final_report.json").read_text(
        encoding="utf-8-sig"
    )
)

lock = V7 / "results/final_method_selection/full_fusion_v7_final_method_lock.json"

assert sha(lock) == report["final_method_lock_sha256"]

for name, digest in report["artifacts"].items():
    assert sha(TERM / name) == digest, name

source_hash = sha(SOURCE)

original_hashes = {
    p: sha(p)
    for p in ORIGINAL.rglob("*")
    if p.is_file()
}

code = SOURCE.read_text(encoding="utf-8-sig")
tree = ast.parse(code)

# =====================================================
# BILINGUAL CANDIDATE LABELS
# =====================================================

LABELS = {
    "LT": {
        "V6": "V6\nTinklų derinimas",
        "MIX_G": "MIX-G\n2 klasifikatoriai",
        "K1": "K1\nAdaptyvusis svėrimas",
        "K2": "K2\nDetektoriai + LR (L1)",
        "K3": "K3\nKlasif. ir aptik. + LR (L2)",
        "K4": "K4\nKlasif., aptik., anat. + HGB",
        "K5": "K5\nVisi požymiai + HGB",
        "K6": "K6\nVisi požymiai + RF"
    },
    "EN": {
        "V6": "V6\nNetwork fusion",
        "MIX_G": "MIX-G\n2 classifiers",
        "K1": "K1\nAdaptive weighting",
        "K2": "K2\nDetectors + LR (L1)",
        "K3": "K3\nClass. and det. + LR (L2)",
        "K4": "K4\nClass., det., anat. + HGB",
        "K5": "K5\nAll features + HGB",
        "K6": "K6\nAll features + RF"
    }
}

ALIASES = {
    "V6_STANDARD": "V6",
    "CONTROL_MIX_G": "MIX_G",
    "MIX-G": "MIX_G",
    "V7_K1_ADAPTIVE": "K1",
    "V7_K2_DETECTOR_L1": "K2",
    "V7_K3_AB_L2": "K3",
    "V7_K4_ABC_HGB": "K4",
    "V7_K5_ABCD_HGB": "K5",
    "V7_K6_ABCD_RF": "K6"
}

# =====================================================
# REDIRECT OUTPUT WITHOUT CHANGING SOURCE DATA
# =====================================================

redirects = 0

for node in tree.body:

    if not isinstance(node, ast.Assign):
        continue

    names = [
        target.id
        for target in node.targets
        if isinstance(target, ast.Name)
    ]

    if "OUT" not in names:
        continue

    expression = ast.unparse(node.value)

    if "final_scientific_results" not in expression:
        continue

    node.value = ast.parse(
        f"Path({str(DEST)!r})",
        mode="eval"
    ).body

    redirects += 1

assert redirects == 1, (
    "Expected exactly one verified OUT assignment; "
    f"found {redirects}. Original generator unchanged."
)

# =====================================================
# INJECT PRESENTATION-ONLY MATPLOTLIB HOOK
# =====================================================

hook = r'''
import matplotlib
import matplotlib.figure
import matplotlib.text
import matplotlib.pyplot as plt
from pathlib import Path

_STANDARD_LABELS = __LABELS__
_STANDARD_ALIASES = __ALIASES__

_STANDARD_SAVEFIG = matplotlib.figure.Figure.savefig

_STANDARD_STATS = {
    "saved_files": 0,
    "changed_text_objects": 0
}

matplotlib.rcParams["svg.fonttype"] = "none"

def _standardize_text(value, lang):

    if not isinstance(value, str):
        return value

    clean = value.strip()
    key = _STANDARD_ALIASES.get(clean, clean)

    return _STANDARD_LABELS[lang].get(key, value)

def _standardized_savefig(fig, fname, *args, **kwargs):

    if not isinstance(fname, (str, Path)):
        return _STANDARD_SAVEFIG(
            fig, fname, *args, **kwargs
        )

    path = Path(fname)

    parts = {p.upper() for p in path.parts}

    if "LT" in parts or path.stem.upper().endswith("_LT"):
        lang = "LT"
    elif "EN" in parts or path.stem.upper().endswith("_EN"):
        lang = "EN"
    else:
        raise RuntimeError(
            f"Cannot determine figure language: {path}"
        )

    # Materialize tick labels before updating text.
    fig.canvas.draw()

    changes = []
    formatters = []

    from matplotlib.ticker import FixedLocator, FixedFormatter

    for ax in fig.axes:

        for axis in (ax.xaxis, ax.yaxis):

            ticks = axis.get_ticklabels()

            old = [t.get_text() for t in ticks]

            new = [
                _standardize_text(t, lang)
                for t in old
            ]

            if old == new:
                continue

            positions = axis.get_ticklocs()

            if len(positions) != len(new):
                continue

            formatters.append((
                axis,
                axis.get_major_locator(),
                axis.get_major_formatter()
            ))

            axis.set_major_locator(
                FixedLocator(positions)
            )

            axis.set_major_formatter(
                FixedFormatter(new)
            )

            _STANDARD_STATS["changed_text_objects"] += sum(
                a != b for a, b in zip(old, new)
            )

    for obj in fig.findobj(matplotlib.text.Text):

        old = obj.get_text()
        new = _standardize_text(old, lang)

        if old != new:
            changes.append((obj, old))
            obj.set_text(new)

    _STANDARD_STATS["changed_text_objects"] += len(changes)

    kwargs.setdefault("bbox_inches", "tight")
    kwargs.setdefault("pad_inches", 0.18)

    if path.suffix.lower() == ".png":
        kwargs["dpi"] = 600

    try:
        result = _STANDARD_SAVEFIG(
            fig, fname, *args, **kwargs
        )

        _STANDARD_STATS["saved_files"] += 1

        return result

    finally:
        for obj, old in changes:
            obj.set_text(old)

        for axis, locator, formatter in formatters:
            axis.set_major_locator(locator)
            axis.set_major_formatter(formatter)

matplotlib.figure.Figure.savefig = _standardized_savefig

import atexit

@atexit.register
def _print_standardization_stats():
    print("Presentation export statistics:", _STANDARD_STATS)
'''

hook = hook.replace("__LABELS__", repr(LABELS))
hook = hook.replace("__ALIASES__", repr(ALIASES))

# Insert after initial imports, preserving future imports.
index = 0

for i, node in enumerate(tree.body):

    if isinstance(node, (ast.Import, ast.ImportFrom)):
        index = i + 1
        continue

    if i == 0 and isinstance(node, ast.Expr):
        if isinstance(node.value, ast.Constant):
            if isinstance(node.value.value, str):
                index = 1
                continue

    break

tree.body[index:index] = ast.parse(hook).body

ast.fix_missing_locations(tree)

new_code = ast.unparse(tree)

compile(new_code, str(COPY), "exec")

COPY.write_text(
    new_code + "\n",
    encoding="utf-8"
)

# =====================================================
# RUN ORIGINAL GENERATION LOGIC IN NEW OUTPUT LOCATION
# =====================================================

print("=" * 65)
print("V7.51.7.1 - REGENERATE STANDARDIZED FIGURES")
print("=" * 65)
print("Registry integrity: PASS")
print("Final V7 method lock: PASS")
print("Output redirect: PASS")
print("Generator syntax: PASS")
print("Running generator...", flush=True)

DEST.mkdir(parents=True, exist_ok=True)

run = subprocess.run(
    [sys.executable, str(COPY)],
    cwd=str(V7),
    capture_output=True,
    text=True,
    encoding="utf-8",
    errors="replace"
)

log = DEST / "generation_log.txt"

log.write_text(
    run.stdout + "\n" + run.stderr,
    encoding="utf-8"
)

if run.returncode != 0:
    print("\n".join(
        (run.stdout + "\n" + run.stderr).splitlines()[-25:]
    ))
    raise RuntimeError(
        f"Generator failed. Log: {log}"
    )

# =====================================================
# VERIFY GENERATED FIGURES
# =====================================================

from collections import Counter
from PIL import Image
import xml.etree.ElementTree as ET
import pandas as pd

figures = DEST / "figures"

counts = Counter()
catalog = []

for p in sorted(figures.rglob("*")):

    if not p.is_file():
        continue

    fmt = p.suffix.lower().lstrip(".")

    if fmt not in {"png", "svg", "pdf"}:
        continue

    assert p.stat().st_size > 0

    if fmt == "png":

        with Image.open(p) as im:
            dpi = im.info.get("dpi", (0, 0))

            assert abs(dpi[0] - 600) < 2, p
            assert abs(dpi[1] - 600) < 2, p

            im.verify()

    elif fmt == "svg":
        ET.parse(p)

    elif fmt == "pdf":
        assert p.read_bytes().startswith(b"%PDF-")

    counts[fmt] += 1

    catalog.append({
        "path": str(p),
        "format": fmt,
        "bytes": p.stat().st_size,
        "sha256": sha(p)
    })

pd.DataFrame(catalog).to_csv(
    DEST / "standardized_figure_catalog.csv",
    index=False,
    encoding="utf-8-sig"
)

# Compare regenerated CSV tables with original tables.
table_checks = 0
table_issues = []

for original in (ORIGINAL / "tables").rglob("*.csv"):

    relative = original.relative_to(ORIGINAL)
    generated = DEST / relative

    if not generated.exists():
        table_issues.append(str(relative))
        continue

    a = pd.read_csv(
        original,
        dtype=str,
        keep_default_na=False
    )

    b = pd.read_csv(
        generated,
        dtype=str,
        keep_default_na=False
    )

    if not a.equals(b):
        table_issues.append(str(relative))
    else:
        table_checks += 1

# Verify original files and locked method.
assert sha(SOURCE) == source_hash

for p, digest in original_hashes.items():
    assert sha(p) == digest, p

assert sha(lock) == report["final_method_lock_sha256"]

for name, digest in report["artifacts"].items():
    assert sha(TERM / name) == digest, name

complete = (
    counts["png"] == 50
    and counts["svg"] == 50
    and counts["pdf"] == 50
    and not table_issues
)

summary = {
    "status": (
        "V7_FIGURES_REGENERATED"
        if complete
        else "V7_FIGURES_REVIEW_REQUIRED"
    ),
    "figure_counts": dict(counts),
    "identical_scientific_tables": table_checks,
    "table_issues": table_issues,
    "original_generator_preserved": True,
    "original_results_preserved": True,
    "visual_review_completed": False,
    "elapsed_seconds": round(time.time() - started, 2),
    "final_method_lock_sha256": sha(lock)
}

(DEST / "regeneration_report.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n[RESULTS]")
print("PNG 600 DPI:", counts["png"])
print("SVG:", counts["svg"])
print("PDF:", counts["pdf"])
print("Total figure files:", len(catalog))
print("Identical scientific tables:", table_checks)
print("Table differences or missing:", len(table_issues))

for line in run.stdout.splitlines():
    if "Presentation export statistics:" in line:
        print(line)

print("\n[INTEGRITY]")
print("Original generator: PASS")
print("Original results: PASS")
print("Terminology registry: PASS")
print("Final V7 method lock: PASS")
print("Elapsed seconds:", summary["elapsed_seconds"])
print("Output:", DEST)
print("=" * 65)
print(summary["status"])
print("=" * 65)
