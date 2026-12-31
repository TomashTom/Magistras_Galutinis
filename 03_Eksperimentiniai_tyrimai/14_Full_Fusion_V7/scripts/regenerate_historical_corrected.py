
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
import json
import hashlib
import subprocess
import sys

V7 = Path(__file__).resolve().parents[1]
OUT = V7 / "results/publication_quality/V2_V6"

SOURCE = V7 / "scripts/regenerate_historical_publication_figures.py"
TARGET = V7 / "scripts/regenerate_historical_publication_corrected.py"

N = Path(str(_V7_HISTORY))

PLAN = json.loads(
    (OUT / "historical_regeneration_plan.json")
    .read_text(encoding="utf-8-sig")
)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def verify_originals():

    for path, digest in PLAN["protected_files"].items():
        p = Path(path)
        assert p.is_file() and sha(p) == digest, str(p)

    for item in PLAN["generators"]:
        assert sha(Path(item["path"])) == item["sha256"]

assert N.is_dir(), N

assert (
    N / "reproduce/datasets/image_registry.csv"
).is_file()

assert (
    N / "reproduce/datasets/classification_membership_final.csv"
).is_file()

assert (
    N / "reproduce/experiments/diagnostic_predictions/TEST212.csv"
).is_file()

verify_originals()

source_hash = sha(SOURCE)

tree = ast.parse(
    SOURCE.read_text(encoding="utf-8-sig")
)

class FixWorkingDirectory(ast.NodeTransformer):

    def __init__(self):
        self.changes = 0

    def visit_Call(self, node):

        node = self.generic_visit(node)

        if ast.unparse(node.func) != "subprocess.run":
            return node

        for keyword in node.keywords:

            if (
                keyword.arg == "cwd"
                and ast.unparse(keyword.value) == "str(WORK)"
            ):

                keyword.value = ast.Constant(str(N))
                self.changes += 1

        return node

fix = FixWorkingDirectory()

tree = fix.visit(tree)
ast.fix_missing_locations(tree)

assert fix.changes == 1, fix.changes

code = ast.unparse(tree)

compile(code, str(TARGET), "exec")

TARGET.write_text(
    code,
    encoding="utf-8"
)

print("=" * 65)
print("V7.51.9.8 - CORRECTED HISTORICAL REGENERATION")
print("=" * 65)
print("Input root:", N)
print("Output root:", OUT / "workspace")
print("Working directory correction: PASS")
print("Required input checks: PASS")
print("Original integrity before execution: PASS")
print("=" * 65, flush=True)

try:

    subprocess.run(
        [sys.executable, str(TARGET)],
        cwd=str(N),
        check=True
    )

finally:

    verify_originals()
    assert sha(SOURCE) == source_hash

print("\nOriginal generator preserved: PASS")
print("Original scientific results preserved: PASS")
