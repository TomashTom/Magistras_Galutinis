import ast
import json
import hashlib
from pathlib import Path

APP = Path.cwd()
FUSION = APP / "ai-service/fusion_v6"
TOOLS = APP / "deployment_tools"

path = FUSION / "fusion_v6_final.py"

source = path.read_text(encoding="utf-8-sig")
tree = ast.parse(source)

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

print("=" * 65)
print("11.93.5.3.1 - FULL FUSION INTEGRATION PREPARATION")
print("=" * 65)

print("\n[1] COMPONENT IMPORTS")

imports = []

for node in ast.walk(tree):

    if isinstance(node, (ast.Import, ast.ImportFrom)):

        code = ast.unparse(node)

        if any(
            key in code.lower()
            for key in (
                "classifier_mix",
                "anatomy_mix",
                "detector_mix",
                "gradcam_mix",
                "deployment_paths"
            )
        ):

            imports.append({
                "line": node.lineno,
                "code": code
            })

for row in sorted(
    imports,
    key=lambda row: row["line"]
):

    print(row["line"], "|", row["code"])

print("\n[2] ZONE FUNCTION LOADER")

zone = functions["load_zone_functions"]

zone_source = ast.get_source_segment(
    source,
    zone
)

print(zone_source)

print("\n[3] ZONE LOADER HELPER CALLS")

helper_names = sorted({
    node.func.id
    for node in ast.walk(zone)
    if isinstance(node, ast.Call)
    and isinstance(node.func, ast.Name)
    and node.func.id in functions
})

for name in helper_names:

    print(
        name,
        "| line:", functions[name].lineno
    )

print("\n[4] DEPLOYMENT ADAPTERS")

adapters = {}

for filename in (
    "detector_mix_deployment.py",
    "gradcam_mix_deployment.py"
):

    file = FUSION / filename

    assert file.is_file()

    digest = hashlib.sha256(
        file.read_bytes()
    ).hexdigest()

    adapters[filename] = digest

    print(filename, "| EXISTS")

report = {
    "fusion_source_sha256": hashlib.sha256(
        path.read_bytes()
    ).hexdigest(),
    "component_imports": imports,
    "zone_loader": zone_source,
    "zone_helpers": {
        name: ast.get_source_segment(
            source,
            functions[name]
        )
        for name in helper_names
    },
    "adapter_sha256": adapters,
    "source_modified": False
}

output = (
    TOOLS / "full_fusion_integration_preparation.json"
)

output.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("Report:", output.name)
print("Fusion source: UNCHANGED")
print("Component sources: UNCHANGED")
print("STATUS: INTEGRATION INSPECTED")
print("=" * 65)
