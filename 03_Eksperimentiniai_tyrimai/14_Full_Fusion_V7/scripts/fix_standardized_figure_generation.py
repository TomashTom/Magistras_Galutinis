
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
import shutil
import hashlib
import json
import subprocess
import sys
import re

V7 = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas/Full_Fusion_V7_Experimental'))

ORIGINAL = V7 / "results/final_scientific_results"
DEST = V7 / "results/standardized_scientific_results/V7_regenerated"

WRAPPER = V7 / "scripts/regenerate_v7_standardized_figures.py"

FIXED = V7 / "scripts/regenerate_v7_compact_figures.py"

TERM = V7 / "results/scientific_terminology/universal/final"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

DEST.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("V7.51.7.2 - COMPACT SCIENTIFIC FIGURES")
print("=" * 65)

# =====================================================
# 1. PRESERVE ORIGINAL FILES
# =====================================================

original_hashes = {
    p: sha(p)
    for p in ORIGINAL.rglob("*")
    if p.is_file()
}

wrapper_hash = sha(WRAPPER)

# =====================================================
# 2. COPY REQUIRED INPUT METADATA
# =====================================================

metadata = []

for p in ORIGINAL.iterdir():

    if not p.is_file():
        continue

    if p.suffix.lower() not in {
        ".csv", ".json"
    }:
        continue

    target = DEST / p.name

    shutil.copy2(p, target)

    assert sha(p) == sha(target)

    metadata.append(p.name)

assert (
    DEST / "scientific_inventory_report.json"
).exists()

print("Input metadata copied:", len(metadata))
print("Required inventory: PASS")

# =====================================================
# 3. COMPACT CANDIDATE LABELS
# =====================================================

labels = {
    "V6": "V6",
    "MIX_G": "MIX-G",
    "K1": "K1",
    "K2": "K2",
    "K3": "K3",
    "K4": "K4",
    "K5": "K5",
    "K6": "K6"
}

bilingual = {
    "LT": labels.copy(),
    "EN": labels.copy()
}

code = WRAPPER.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(code)

replaced = 0

for node in tree.body:

    if not isinstance(node, ast.Assign):
        continue

    if any(
        isinstance(t, ast.Name)
        and t.id == "LABELS"
        for t in node.targets
    ):

        node.value = ast.parse(
            repr(bilingual),
            mode="eval"
        ).body

        replaced += 1

assert replaced == 1

# =====================================================
# 4. IMPROVE EXPORT LAYOUT
# =====================================================

layout_changes = 0

for node in tree.body:

    if not isinstance(node, ast.Assign):
        continue

    if not any(
        isinstance(t, ast.Name)
        and t.id == "hook"
        for t in node.targets
    ):
        continue

    if not isinstance(node.value, ast.Constant):
        continue

    hook = node.value.value

    old = (
        'kwargs.setdefault("bbox_inches", "tight")'
    )

    new = '''
    # Keep compact labels and allow sufficient margins.
    for ax in fig.axes:

        ax.tick_params(
            axis="both",
            labelsize=9
        )

        legend = ax.get_legend()

        if legend is not None:

            for text in legend.get_texts():
                text.set_fontsize(9)

    kwargs["bbox_inches"] = "tight"
    kwargs["pad_inches"] = 0.22
'''

    assert old in hook

    hook = hook.replace(old, new)

    hook = hook.replace(
        'kwargs.setdefault("pad_inches", 0.18)',
        ''
    )

    node.value = ast.Constant(hook)

    layout_changes += 1

assert layout_changes == 1

ast.fix_missing_locations(tree)

fixed_code = ast.unparse(tree)

compile(
    fixed_code,
    str(FIXED),
    "exec"
)

FIXED.write_text(
    fixed_code + "\n",
    encoding="utf-8"
)

print("Compact candidate labels: PASS")
print("Export layout adjustment: PASS")
print("Generator syntax: PASS")

# =====================================================
# 5. BILINGUAL METHOD ABBREVIATION TABLES
# =====================================================

import pandas as pd

definitions = [
    (
        "V6",
        "Heterogeninis neuroninių tinklų rezultatų derinimas",
        "Heterogeneous neural network output fusion"
    ),
    (
        "MIX-G",
        "Dviejų klasifikatorių tikimybių vidurkinimo ansamblis",
        "Two-classifier probability averaging ensemble"
    ),
    (
        "K1",
        "Adaptyvusis klasifikatorių rezultatų svėrimas",
        "Adaptive classifier output weighting"
    ),
    (
        "K2",
        "Detektorių požymiai ir logistinė regresija su L1 reguliarizacija",
        "Detector features and L1-regularized logistic regression"
    ),
    (
        "K3",
        "Klasifikatorių ir detektorių požymiai bei logistinė regresija su L2 reguliarizacija",
        "Classifier and detector features with L2-regularized logistic regression"
    ),
    (
        "K4",
        "Klasifikavimo, aptikimo ir anatomijos požymiai bei HGB",
        "Classification, detection and anatomical features with HGB"
    ),
    (
        "K5",
        "Visų keturių komponentų požymiai ir HGB",
        "All four component feature groups with HGB"
    ),
    (
        "K6",
        "Visų keturių komponentų požymiai ir atsitiktinių miškų algoritmas",
        "All four component feature groups with random forest"
    ),
    (
        "LR",
        "Logistinė regresija",
        "Logistic regression"
    ),
    (
        "HGB",
        "Histogramomis pagrįstas gradientinis stiprinimas",
        "Histogram-based gradient boosting"
    ),
    (
        "RF",
        "Atsitiktinių miškų algoritmas",
        "Random forest"
    )
]

df = pd.DataFrame(
    definitions,
    columns=["Code", "LT", "EN"]
)

df[["Code", "LT"]].rename(
    columns={
        "Code": "Žymuo",
        "LT": "Paaiškinimas"
    }
).to_csv(
    DEST / "method_abbreviations_LT.csv",
    index=False,
    encoding="utf-8-sig"
)

df[["Code", "EN"]].rename(
    columns={
        "Code": "Abbreviation",
        "EN": "Description"
    }
).to_csv(
    DEST / "method_abbreviations_EN.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Bilingual abbreviation tables: PASS")

# =====================================================
# 6. RUN CORRECTED GENERATOR
# =====================================================

print("\nGenerating figures...", flush=True)

run = subprocess.run(
    [sys.executable, str(FIXED)],
    cwd=str(V7)
)

# =====================================================
# 7. VERIFY ORIGINAL FILE INTEGRITY
# =====================================================

assert sha(WRAPPER) == wrapper_hash

for p, digest in original_hashes.items():
    assert sha(p) == digest, p

print("\nOriginal results: PRESERVED")
print("Previous wrapper: PRESERVED")

if run.returncode != 0:
    raise RuntimeError(
        "Corrected generator did not complete."
    )

print("=" * 65)
print("COMPACT FIGURE GENERATION COMPLETE")
print("=" * 65)
