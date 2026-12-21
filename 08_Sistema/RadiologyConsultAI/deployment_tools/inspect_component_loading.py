import ast
import json
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
FUSION = APP / "ai-service/fusion_v6"
TOOLS = APP / "deployment_tools"

components = {
    "classifier_mix_final.py": "ClassifierMIX",
    "anatomy_mix_final.py": "AnatomyMIX",
    "detector_mix_final.py": "DetectorMIX",
    "gradcam_mix_final.py": "GradCAMMIX"
}

report = {}

print("=" * 65)
print("11.93.4.3 - COMPONENT LOADING INSPECTION")
print("=" * 65)

for filename, classname in components.items():

    path = FUSION / filename

    assert path.is_file(), path

    source = path.read_text(encoding="utf-8-sig")
    tree = ast.parse(source)

    cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == classname
    )

    methods = {
        node.name: node
        for node in cls.body
        if isinstance(node, ast.FunctionDef)
    }

    init = methods["__init__"]

    constants = []

    for node in tree.body:

        if isinstance(node, (ast.Assign, ast.AnnAssign)):

            text = ast.unparse(node)

            if any(
                word in text.upper()
                for word in (
                    "CONFIG",
                    "LOCK",
                    "FROZEN",
                    "FINAL",
                    "ROOT",
                    "EXP =",
                    "PATH"
                )
            ):
                constants.append(text)

    relevant_methods = {}

    for name, node in methods.items():

        text = ast.get_source_segment(source, node)

        if name == "__init__" or any(
            term in text
            for term in (
                "verify_hashes",
                "sha256",
                "_FROZEN",
                "read_json",
                "torch.load",
                "config_path",
                "sys.path"
            )
        ):
            relevant_methods[name] = text

    helpers = {}

    for node in tree.body:

        if isinstance(node, ast.FunctionDef):

            text = ast.get_source_segment(source, node)

            if any(
                term in node.name.lower()
                for term in (
                    "verify",
                    "hash",
                    "resolve",
                    "load",
                    "read_json"
                )
            ):
                helpers[node.name] = text

    report[classname] = {
        "file": str(path.relative_to(APP)),
        "constants": constants,
        "constructor": ast.unparse(init.args),
        "methods": relevant_methods,
        "helpers": helpers,
        "full_source": source
    }

    print("\n" + classname)
    print("-" * 50)

    print("Constructor:", ast.unparse(init.args))

    for constant in constants[:5]:
        print(constant[:220])

    print("Integrity/loading methods:",
          ", ".join(relevant_methods))

    print("Helpers:", ", ".join(helpers))

output = TOOLS / "component_loading_inspection.json"

output.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("Components inspected:", len(report))
print("Report:", output.name)
print("Source files: UNCHANGED")
print("Configurations: UNCHANGED")
print("STATUS: INSPECTION COMPLETED")
print("=" * 65)
