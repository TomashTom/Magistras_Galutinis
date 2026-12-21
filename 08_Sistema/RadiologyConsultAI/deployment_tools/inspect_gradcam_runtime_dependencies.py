import ast
import sys
import json
import hashlib
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
FUSION = APP / "ai-service/fusion_v6"
DEPLOYMENT = FUSION / "deployment"
TOOLS = APP / "deployment_tools"

sys.path.insert(0, str(FUSION))

from deployment_paths import resolve_local

path = FUSION / "gradcam_mix_final.py"

source = path.read_text(encoding="utf-8-sig")
tree = ast.parse(source)

def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )

def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()

print("=" * 65)
print("11.93.5.2.11 - GRADCAM RUNTIME DEPENDENCIES")
print("=" * 65)

# 1. Resolve the actual blocked dependency.
test = read_json(
    TOOLS / "gradcam_standalone_load_test.json"
)

blocked = test["blocked_research_access"]

print("\n[1] BLOCKED DEPENDENCY")

for original in blocked:

    local = resolve_local(original)

    print("File:", Path(original).name)
    print("Local:", local.relative_to(FUSION))
    print("Local SHA256:", sha256(local))

# 2. Check frozen source-code references.
print("\n[2] FROZEN SOURCE REFERENCES")

source_hash = sha256(path)
references = []

for lock_path in FUSION.rglob("_FROZEN.json"):

    lock = read_json(lock_path)

    def walk(value, location=""):

        if isinstance(value, dict):

            for key, item in value.items():

                yield from walk(
                    item,
                    f"{location}/{key}"
                )

        elif isinstance(value, list):

            for index, item in enumerate(value):

                yield from walk(
                    item,
                    f"{location}/{index}"
                )

        else:

            yield location, value

    for location, value in walk(lock):

        if (
            value == source_hash
            or path.name in location
            or (
                isinstance(value, str)
                and path.name in value
            )
        ):

            references.append({
                "lock": str(
                    lock_path.relative_to(FUSION)
                ),
                "location": location,
                "value": value
            })

print("Grad-CAM source SHA256:", source_hash)
print("Frozen references:", len(references))

for row in references[:5]:
    print(row["lock"], "|", row["location"])

# 3. Inspect exact loading operations.
print("\n[3] FILE LOADING OPERATIONS")

functions = {}

for node in tree.body:

    if isinstance(node, ast.FunctionDef):
        functions[node.name] = node

    elif isinstance(node, ast.ClassDef):

        for method in node.body:

            if isinstance(method, ast.FunctionDef):

                functions[
                    f"{node.name}.{method.name}"
                ] = method

operations = []

for name, node in functions.items():

    for call in ast.walk(node):

        if not isinstance(call, ast.Call):
            continue

        function = ast.unparse(call.func)

        relevant = (
            function in (
                "Path",
                "read_json",
                "sha256_file",
                "YOLO",
                "load_faster",
                "AnatomyMIX",
                "torch.load",
                "open"
            )
            or function.endswith((
                ".read_text",
                ".read_bytes",
                ".is_file",
                ".exists",
                ".open",
                ".load"
            ))
        )

        if relevant:

            operations.append({
                "function": name,
                "line": call.lineno,
                "code": ast.unparse(call)
            })

operations.sort(key=lambda row: row["line"])

for row in operations[:35]:

    print(
        f'{row["line"]} | '
        f'{row["function"]} | '
        f'{row["code"]}'
    )

print("Total loading operations:", len(operations))

report = {
    "source_sha256": source_hash,
    "frozen_references": references,
    "blocked_dependencies": blocked,
    "loading_operations": operations,
    "function_sources": {
        name: ast.get_source_segment(source, node)
        for name, node in functions.items()
    }
}

output = TOOLS / "gradcam_runtime_dependency_analysis.json"

output.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("Report:", output.name)
print("Grad-CAM source code: UNCHANGED")
print("Frozen files: UNCHANGED")
print("Model weights: UNCHANGED")
print("Original research: UNCHANGED")
print("STATUS: DEPENDENCIES INSPECTED")
print("=" * 65)
