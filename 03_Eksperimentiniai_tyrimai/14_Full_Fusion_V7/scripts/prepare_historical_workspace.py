from pathlib import Path
import ast
import json
import hashlib
import shutil
import pandas as pd

V7 = Path(__file__).resolve().parents[1]
OUT = V7 / "results/publication_quality/V2_V6"
WORK = OUT / "workspace"
COPIES = OUT / "workspace_generators"

plan = json.loads(
    (OUT / "historical_regeneration_plan.json")
    .read_text(encoding="utf-8-sig")
)

SRC = Path(plan["source"])

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def verify_originals():

    for path, digest in plan["protected_files"].items():
        p = Path(path)
        assert p.is_file() and sha(p) == digest, str(p)

    for item in plan["generators"]:
        assert sha(Path(item["path"])) == item["sha256"]

verify_originals()

assert WORK.resolve() != SRC.resolve()
assert SRC.resolve() not in WORK.resolve().parents

WORK.mkdir(parents=True, exist_ok=True)
COPIES.mkdir(parents=True, exist_ok=True)

# Preserve original tables, metadata and figures
# in an independent workspace.

shutil.copytree(
    SRC,
    WORK,
    dirs_exist_ok=True
)

copied_files = 0

for path, digest in plan["protected_files"].items():

    original = Path(path)
    target = WORK / original.relative_to(SRC)

    assert target.is_file()
    assert sha(target) == digest

    copied_files += 1

EXCLUDED = {
    "find_original_v2_results.py",
    "generate_final_scientific_catalog.py"
}

records = []

for item in plan["generators"]:

    source = Path(item["path"])

    if source.name in EXCLUDED:
        continue

    tree = ast.parse(
        source.read_text(encoding="utf-8-sig")
    )

    class Redirect(ast.NodeTransformer):

        def __init__(self):
            self.changes = []

        def visit_Constant(self, node):

            if not isinstance(node.value, str):
                return node

            value = node.value

            normalized = value.replace("\\", "/")
            original = SRC.as_posix()

            if normalized.lower() == original.lower():

                self.changes.append({
                    "line": getattr(node, "lineno", 0),
                    "original": value,
                    "replacement": str(WORK)
                })

                return ast.copy_location(
                    ast.Constant(str(WORK)),
                    node
                )

            return node

        def visit_BinOp(self, node):

            node = self.generic_visit(node)

            if not isinstance(node.op, ast.Div):
                return node

            if not isinstance(node.right, ast.Constant):
                return node

            if not isinstance(node.right.value, str):
                return node

            value = node.right.value.replace("\\", "/")

            if value.rstrip("/") not in {
                "results/final_scientific_results",
                "final_scientific_results"
            }:
                return node

            self.changes.append({
                "line": getattr(node, "lineno", 0),
                "original": ast.unparse(node),
                "replacement": str(WORK)
            })

            replacement = ast.Call(
                func=ast.Name(
                    id="Path",
                    ctx=ast.Load()
                ),
                args=[ast.Constant(str(WORK))],
                keywords=[]
            )

            return ast.copy_location(
                replacement,
                node
            )

    redirect = Redirect()

    tree = redirect.visit(tree)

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

    tree.body.insert(
        insertion,
        ast.Assign(
            targets=[
                ast.Name(
                    id="__file__",
                    ctx=ast.Store()
                )
            ],
            value=ast.Constant(str(source))
        )
    )

    ast.fix_missing_locations(tree)

    code = ast.unparse(tree)

    compile(code, source.name, "exec")

    target = COPIES / source.name

    target.write_text(
        code,
        encoding="utf-8"
    )

    records.append({
        "generator": source.name,
        "original": str(source),
        "copy": str(target),
        "copy_sha256": sha(target),
        "redirected_paths": len(redirect.changes),
        "changes": redirect.changes,
        "status": (
            "REDIRECTED_PENDING_SAFETY_CHECK"
            if redirect.changes
            else "PATH_REVIEW_REQUIRED"
        )
    })

verify_originals()

report = {
    "workspace": str(WORK),
    "original_files_verified": copied_files,
    "generators": records,
    "original_integrity": "PASS",
    "generators_executed": 0
}

(OUT / "historical_workspace_report.json").write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

pd.DataFrame([
    {
        "generator": r["generator"],
        "redirected_paths": r["redirected_paths"],
        "status": r["status"]
    }
    for r in records
]).to_csv(
    OUT / "historical_workspace_generators.csv",
    index=False,
    encoding="utf-8-sig"
)

print("=" * 65)
print("V7.51.9.3 - HISTORICAL WORKSPACE")
print("=" * 65)
print("Verified workspace files:", copied_files)
print("Generator copies:", len(records))

for r in records:

    print(
        r["generator"],
        "| Redirected:", r["redirected_paths"],
        "|", r["status"]
    )

print("-" * 65)
print(
    "Redirected generators:",
    sum(r["redirected_paths"] > 0 for r in records)
)
print(
    "Pending path review:",
    sum(r["redirected_paths"] == 0 for r in records)
)
print("Original integrity: PASS")
print("Generators executed: 0")
print("Workspace:", WORK)
print("=" * 65)
