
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
import shutil

V7 = Path(__file__).resolve().parents[1]
OUT = V7 / "results/publication_quality/V2_V6"
WORK = OUT / "workspace"
N = Path(str(_V7_HISTORY))

REPORT_PATH = OUT / "historical_workspace_report.json"

PLAN = json.loads(
    (OUT / "historical_regeneration_plan.json")
    .read_text(encoding="utf-8-sig")
)

REPORT = json.loads(
    REPORT_PATH.read_text(encoding="utf-8-sig")
)

BACKUP = OUT / "generator_backups_relative_paths"
BACKUP.mkdir(parents=True, exist_ok=True)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def verify_originals():

    for path, digest in PLAN["protected_files"].items():
        assert sha(Path(path)) == digest, path

    for item in PLAN["generators"]:
        assert sha(Path(item["path"])) == item["sha256"]

verify_originals()

HELPER = '''
def _historical_relative_to(path, *args, **kwargs):

    from pathlib import Path

    try:
        return path.relative_to(*args, **kwargs)

    except ValueError:

        if len(args) != 1:
            raise

        p = Path(path).resolve()
        root = Path(args[0]).resolve()

        workspace = Path(WORKSPACE_PATH).resolve()
        original_root = Path(ORIGINAL_ROOT_PATH).resolve()

        if (
            root == original_root
            and p.is_relative_to(workspace)
        ):

            relative = p.relative_to(workspace)

            return (
                Path("results/final_scientific_results")
                / relative
            )

        raise
'''

HELPER = HELPER.replace(
    "WORKSPACE_PATH",
    repr(str(WORK))
).replace(
    "ORIGINAL_ROOT_PATH",
    repr(str(N))
)

class RelativePathFix(ast.NodeTransformer):

    def __init__(self):
        self.changes = 0

    def visit_Call(self, node):

        node = self.generic_visit(node)

        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "relative_to"
        ):

            self.changes += 1

            return ast.copy_location(
                ast.Call(
                    func=ast.Name(
                        id="_historical_relative_to",
                        ctx=ast.Load()
                    ),
                    args=[
                        node.func.value,
                        *node.args
                    ],
                    keywords=node.keywords
                ),
                node
            )

        return node

print("=" * 65)
print("V7.51.9.9 - RELATIVE PATH CORRECTION")
print("=" * 65)

total_changes = 0

for record in REPORT["generators"]:

    copy = Path(record["copy"])

    assert sha(copy) == record["copy_sha256"]

    backup = BACKUP / copy.name

    if not backup.exists():
        shutil.copy2(copy, backup)

    tree = ast.parse(
        copy.read_text(encoding="utf-8-sig")
    )

    already_fixed = any(
        isinstance(node, ast.FunctionDef)
        and node.name == "_historical_relative_to"
        for node in tree.body
    )

    if already_fixed:

        print(copy.name, "| ALREADY_FIXED")
        continue

    fix = RelativePathFix()
    tree = fix.visit(tree)

    insertion = 0

    for i, statement in enumerate(tree.body):

        if (
            i == 0
            and isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
            and isinstance(statement.value.value, str)
        ):
            insertion = 1

        if (
            isinstance(statement, ast.ImportFrom)
            and statement.module == "__future__"
        ):
            insertion = i + 1

    helper_nodes = ast.parse(HELPER).body

    tree.body[insertion:insertion] = helper_nodes

    ast.fix_missing_locations(tree)

    code = ast.unparse(tree)

    compile(code, str(copy), "exec")

    copy.write_text(code, encoding="utf-8")

    record["copy_sha256"] = sha(copy)
    record["relative_path_fixes"] = fix.changes

    total_changes += fix.changes

    print(
        copy.name,
        "| Relative path fixes:",
        fix.changes
    )

REPORT_PATH.write_text(
    json.dumps(
        REPORT,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

verify_originals()

print("-" * 65)
print("Total corrected calls:", total_changes)
print("Original integrity: PASS")
print("Starting corrected regeneration...", flush=True)

RUNNER = (
    V7 / "scripts"
    / "regenerate_historical_publication_corrected.py"
)

assert RUNNER.is_file()

try:

    subprocess.run(
        [sys.executable, str(RUNNER)],
        cwd=str(N),
        check=True
    )

finally:

    verify_originals()

print("Original scientific results: PASS")
print("Original generators: PASS")
print("=" * 65)
