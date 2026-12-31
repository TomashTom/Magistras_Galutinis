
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
import subprocess
import sys
import hashlib
import pandas as pd

V7 = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas/Full_Fusion_V7_Experimental'))

SOURCE = V7 / "scripts/regenerate_v7_compact_figures.py"
TARGET = V7 / "scripts/regenerate_v7_final_design.py"

OUT = V7 / "results/standardized_scientific_results/V7_regenerated"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

original_hash = sha(SOURCE)

tree = ast.parse(
    SOURCE.read_text(encoding="utf-8-sig")
)

replacement = r'''
def _standardize_text(value, lang):

    if not isinstance(value, str):
        return value

    clean = value.strip()
    key = _STANDARD_ALIASES.get(clean, clean)

    if key in _STANDARD_LABELS[lang]:
        return _STANDARD_LABELS[lang][key]

    import re

    groups = {
        "A_CLASSIFIER": "A",
        "B_DETECTOR": "B",
        "AB_CLASSIFIER_DETECTOR": "AB",
        "ABC_ANATOMY": "ABC",
        "ABCD_FULL": "ABCD"
    }

    algorithms = {
        "LOGISTIC_L1": "LR (L1)",
        "LOGISTIC_L2": "LR (L2)",
        "HIST_GRADIENT_BOOSTING": "HGB",
        "GRADIENT_BOOSTING": "GB",
        "RANDOM_FOREST": "RF",
        "EXTRA_TREES": "ET",
        "MIX_G_CONTROL": "MIX-G"
    }

    if re.fullmatch(
        r"CONTROL\s*[/+]\s*MIX_G_CONTROL",
        clean
    ):
        return "MIX-G"

    parts = re.split(r"\s*[/+]\s*", clean)

    if len(parts) == 2:

        group, algorithm = parts

        if group in groups and algorithm in algorithms:
            return (
                groups[group] + " + " +
                algorithms[algorithm]
            )

    if clean in groups:
        return groups[clean]

    if clean in algorithms:
        return algorithms[clean]

    return value
'''

changes = 0

for node in tree.body:

    if not isinstance(node, ast.Assign):
        continue

    if not any(
        isinstance(t, ast.Name) and t.id == "hook"
        for t in node.targets
    ):
        continue

    if not isinstance(node.value, ast.Constant):
        continue

    hook = node.value.value
    hook_tree = ast.parse(hook)

    for i, item in enumerate(hook_tree.body):

        if (
            isinstance(item, ast.FunctionDef)
            and item.name == "_standardize_text"
        ):
            hook_tree.body[i] = ast.parse(
                replacement
            ).body[0]

            changes += 1

    ast.fix_missing_locations(hook_tree)
    node.value = ast.Constant(
        ast.unparse(hook_tree)
    )

assert changes == 1

ast.fix_missing_locations(tree)

code = ast.unparse(tree)

compile(code, str(TARGET), "exec")

TARGET.write_text(
    code + "\n",
    encoding="utf-8"
)

print("=" * 65)
print("V7.51.7.4 - COMPOUND LABEL STANDARDIZATION")
print("=" * 65)
print("Compound label rules: PASS")
print("Generator syntax: PASS")

# Update the common abbreviation tables.

definitions = [
    ("A", "Klasifikatorių požymiai",
     "Classifier features"),

    ("B", "Detektorių požymiai",
     "Detector features"),

    ("AB", "Klasifikatorių ir detektorių požymiai",
     "Classifier and detector features"),

    ("ABC", "Klasifikavimo, aptikimo ir anatomijos požymiai",
     "Classification, detection and anatomical features"),

    ("ABCD", "Visų keturių komponentų požymiai",
     "All four component feature groups"),

    ("LR (L1)", "Logistinė regresija su L1 reguliarizacija",
     "L1-regularized logistic regression"),

    ("LR (L2)", "Logistinė regresija su L2 reguliarizacija",
     "L2-regularized logistic regression"),

    ("GB", "Gradientinis stiprinimas",
     "Gradient boosting"),

    ("ET", "Itin atsitiktinių medžių ansamblis",
     "Extremely randomized trees")
]

for lang in ("LT", "EN"):

    path = OUT / f"method_abbreviations_{lang}.csv"

    df = pd.read_csv(path)

    extra = pd.DataFrame(
        [
            (code, lt if lang == "LT" else en)
            for code, lt, en in definitions
        ],
        columns=df.columns
    )

    df = pd.concat(
        [df, extra],
        ignore_index=True
    ).drop_duplicates(
        subset=[df.columns[0]]
    )

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

print("Abbreviation tables updated: PASS")
print("Regenerating figures...", flush=True)

subprocess.run(
    [sys.executable, str(TARGET)],
    cwd=str(V7),
    check=True
)

assert sha(SOURCE) == original_hash

print("\nUpdating visual gallery...")

subprocess.run(
    [
        sys.executable,
        str(V7 / "scripts/review_standardized_figures.py")
    ],
    cwd=str(V7),
    check=True
)

print("=" * 65)
print("COMPOUND LABEL STANDARDIZATION COMPLETE")
print("Previous generator preserved: PASS")
print("=" * 65)
