import ast
import json
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
SERVICE = APP / "ai-service"
FUSION = SERVICE / "fusion_v6"
TOOLS = APP / "deployment_tools"

print("=" * 65)
print("11.93.4.1 - ACTIVE RUNTIME INSPECTION")
print("=" * 65)

adapter = SERVICE / "fusion_v6_adapter.py"

print("\n[1] ADAPTER IMPORTS")

source = adapter.read_text(encoding="utf-8-sig")
tree = ast.parse(source)

for node in tree.body:
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        print(ast.unparse(node))

print("\n[2] FUSION V6 CLASS")

found = []

for path in sorted(FUSION.rglob("*.py")):

    if "__pycache__" in path.parts:
        continue

    source = path.read_text(
        encoding="utf-8-sig",
        errors="replace"
    )

    if "class FusionV6" not in source:
        continue

    try:
        tree = ast.parse(source)
    except SyntaxError:
        continue

    for node in ast.walk(tree):

        if not isinstance(node, ast.ClassDef):
            continue

        if node.name != "FusionV6":
            continue

        methods = []

        for method in node.body:

            if isinstance(
                method,
                (ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                methods.append({
                    "name": method.name,
                    "line": method.lineno,
                    "source": ast.get_source_segment(
                        source, method
                    )
                })

        found.append({
            "file": str(path.relative_to(APP)),
            "methods": methods,
            "source": source
        })

        print("File:", path.relative_to(APP))
        print("Methods:", len(methods))

        for method in methods:
            print(
                method["line"],
                method["name"]
            )

print("\n[3] INTEGRITY AND LOADING LOGIC")

keywords = (
    "verify_hashes",
    "frozen_locks",
    "config_path",
    "sha256",
    "load_models",
    "resolve_path"
)

shown = 0

for item in found:

    for i, line in enumerate(
        item["source"].splitlines(), 1
    ):

        if any(k in line.lower() for k in keywords):

            if shown < 22:
                print(f"{i}: {line.strip()}")

            shown += 1

print("\n[4] SUMMARY")

report = {
    "adapter_source": adapter.read_text(
        encoding="utf-8-sig"
    ),
    "fusion_classes": found,
    "integrity_related_lines": shown
}

output = TOOLS / "active_runtime_inspection.json"

output.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("FusionV6 class definitions:", len(found))
print("Integrity-related lines:", shown)
print("Report:", output.name)
print("Files: UNCHANGED")
print("STATUS: INSPECTION COMPLETED")
print("=" * 65)
