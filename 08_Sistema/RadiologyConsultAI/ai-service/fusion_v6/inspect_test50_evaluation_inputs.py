import ast
import json
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent
RESULTS = EXP / "results"

OUT = RESULTS / "fusion_v6/final_test_evaluation/TEST50"

print("=" * 75)
print("TEST50 - ANNOTATION AND MODEL INPUT INSPECTION")
print("=" * 75)

# --------------------------------------------------
# 1. TEST50 selected images.
# --------------------------------------------------

folder = RESULTS / "anatomy_test50_final_selection"

manifest_path = folder / "test50_selected_candidates.csv"

manifest = pd.read_csv(
    manifest_path,
    keep_default_na=False
)

assert len(manifest) == 50
assert manifest.sha256.nunique() == 50

print("\nTEST50 SOURCE DISTRIBUTION")
print(manifest.source.value_counts().to_string())

print("\nTEST50 REGION DISTRIBUTION")
print(manifest.region.value_counts().to_string())

print("\nFIRST MANIFEST ROW")
print(manifest.iloc[0].to_json(indent=2))

# --------------------------------------------------
# 2. Locate annotation directories.
# --------------------------------------------------

print("\nTEST50 DIRECTORIES")

candidate_dirs = []

for root in [EXP / "data", RESULTS]:

    if not root.exists():
        continue

    for path in sorted(root.glob("*")):

        if not path.is_dir():
            continue

        name = path.name.lower()

        if "test50" in name or "test_50" in name:

            candidate_dirs.append(path)

            print("\nDIRECTORY:", path)

            for child in sorted(path.iterdir()):

                if child.is_dir():

                    files = [
                        f for f in child.rglob("*")
                        if f.is_file()
                    ]

                    suffixes = {}

                    for file in files:
                        ext = file.suffix.lower()
                        suffixes[ext] = suffixes.get(ext, 0) + 1

                    print(
                        "  DIR:", child.name,
                        "| files:", len(files),
                        "| formats:", suffixes
                    )

                else:
                    print("  FILE:", child.name)

# --------------------------------------------------
# 3. Find exact annotation preparation logic.
# --------------------------------------------------

print("\nTEST50 ANNOTATION PREPARATION SOURCE")

for name in [
    "prepare_anatomy_test50_roboflow.py",
    "audit_anatomy_test50_final.py"
]:

    path = EXP / name

    if not path.is_file():
        continue

    print("\nSCRIPT:", name)

    source = path.read_text(encoding="utf-8-sig")

    lines = source.splitlines()

    keywords = [
        "roboflow",
        "data.yaml",
        "labels",
        "annotation",
        "mask",
        "polygon",
        "export",
        "test50"
    ]

    relevant = []

    for i, line in enumerate(lines, 1):

        if any(
            key in line.lower()
            for key in keywords
        ):
            relevant.append((i, line))

    for i, line in relevant[:60]:
        print(f"{i:4d}: {line}")

# --------------------------------------------------
# 4. Anatomy MIX inventory.
# --------------------------------------------------

mix_dir = RESULTS / "anatomy_mix_v1"

print("\nANATOMY MODEL REGISTRY FILES")

registry_files = []

for path in sorted(mix_dir.glob("*")):

    if path.is_file():

        print(path.name)

        if path.suffix.lower() in [".json", ".csv"]:
            registry_files.append(str(path))

print("\nANATOMY INVENTORY DIRECTORIES")

for path in sorted(mix_dir.glob("*")):

    if path.is_dir():
        print(path.name)

# --------------------------------------------------
# 5. Original individual inference implementation.
# --------------------------------------------------

path = EXP / "anatomy_mix_final.py"

tree = ast.parse(
    path.read_text(encoding="utf-8-sig")
)

print("\nFROZEN ANATOMY INFERENCE FUNCTIONS")

for node in ast.walk(tree):

    if isinstance(node, ast.FunctionDef):

        if node.name in [
            "predict_individual",
            "fuse"
        ]:

            print("\n" + ast.unparse(node))

# --------------------------------------------------
# 6. Historical individual model paths.
# --------------------------------------------------

print("\nHISTORICAL ANATOMY MODEL SOURCE")

path = EXP / "prepare_anatomy_mix_inventory.py"

source = path.read_text(encoding="utf-8-sig")

for i, line in enumerate(source.splitlines(), 1):

    lower = line.lower()

    if any(key in lower for key in [
        "best.pt",
        "a1_",
        "a2_",
        "a3_",
        "a4_",
        "a5_",
        "a6_",
        "a7_",
        "model_registry",
        "model_inventory"
    ]):

        print(f"{i:4d}: {line}")

# --------------------------------------------------
# 7. Original validation metric implementation.
# --------------------------------------------------

print("\nORIGINAL ANATOMY EVALUATION FUNCTIONS")

for name in [
    "run_anatomy_mix_inference.py",
    "run_anatomy_mix_baselines.py"
]:

    path = EXP / name

    if not path.is_file():
        continue

    tree = ast.parse(
        path.read_text(encoding="utf-8-sig")
    )

    print("\nSCRIPT:", name)

    for node in tree.body:

        if isinstance(node, ast.FunctionDef):

            print(
                node.name,
                "(" + ast.unparse(node.args) + ")"
            )

report = {
    "status": "TEST50_INPUT_INSPECTION_COMPLETE",
    "selected_images": len(manifest),
    "candidate_annotation_directories": [
        str(p) for p in candidate_dirs
    ],
    "anatomy_registry_files": registry_files,
    "test_inference_performed": False,
    "parameter_optimization": False,
    "frozen_component_modified": False
}

OUT.mkdir(parents=True, exist_ok=True)

(OUT / "test50_input_inspection.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))

