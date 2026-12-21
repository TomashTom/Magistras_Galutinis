import ast
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
FUSION = APP / "ai-service/fusion_v6"

path = FUSION / "classifier_mix_final.py"

source = path.read_text(encoding="utf-8-sig")
tree = ast.parse(source)

print("=" * 65)
print("11.93.5.2.2 - CLASSIFIER FILE LOADING")
print("=" * 65)

print("\n[1] MODULE IMPORTS")

for node in tree.body:

    if isinstance(node, (ast.Import, ast.ImportFrom)):
        print(ast.unparse(node))

print("\n[2] MODULE PATH CONSTANTS")

for node in tree.body:

    if isinstance(node, (ast.Assign, ast.AnnAssign)):

        value = ast.unparse(node)

        if any(
            term in value.lower()
            for term in (
                "path",
                "final",
                "config",
                "frozen",
                "lock",
                "results"
            )
        ):
            print(value)

print("\n[3] FILE LOADING OPERATIONS")

cls = next(
    node for node in tree.body
    if isinstance(node, ast.ClassDef)
    and node.name == "ClassifierMIX"
)

keywords = (
    "path",
    "final",
    "config",
    "sha256",
    "verify",
    "load",
    "open",
    "read",
    "frozen",
    "lock",
    "checkpoint",
    "artifact"
)

for method in cls.body:

    if not isinstance(method, ast.FunctionDef):
        continue

    if method.name not in ("__init__", "load_method"):
        continue

    print("\nMETHOD:", method.name)

    matches = []

    for node in ast.walk(method):

        if not isinstance(
            node,
            (
                ast.Assign,
                ast.AnnAssign,
                ast.Call,
                ast.Assert
            )
        ):
            continue

        text = ast.unparse(node)

        if any(
            term in text.lower()
            for term in keywords
        ):
            matches.append((node.lineno, text))

    shown = set()

    for line, text in sorted(matches):

        if (line, text) in shown:
            continue

        shown.add((line, text))

        print(f"{line}: {text}")

print("\n" + "=" * 65)
print("Source files: UNCHANGED")
print("STATUS: CLASSIFIER LOADING INSPECTED")
print("=" * 65)
