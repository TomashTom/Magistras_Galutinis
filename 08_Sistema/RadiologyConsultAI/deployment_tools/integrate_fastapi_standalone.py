import ast
import json
import shutil
import hashlib
from datetime import datetime
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
SERVICE = APP / "ai-service"
FUSION = SERVICE / "fusion_v6"
TOOLS = APP / "deployment_tools"
DEPLOYMENT = FUSION / "deployment"

def sha256(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()

def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )

print("=" * 65)
print("11.93.5.4.2 - FASTAPI STANDALONE INTEGRATION")
print("=" * 65)

regression = read_json(
    TOOLS / "full_fusion_regression_summary.json"
)

assert regression["status"] == "PASS"
assert regression["passed_checks"] == 35

inspection = read_json(
    TOOLS / "fastapi_adapter_inspection.json"
)

integration = read_json(
    TOOLS / "full_fusion_integration.json"
)

registry = read_json(
    DEPLOYMENT / "runtime_config_registry.json"
)

adapter = SERVICE / "fusion_v6_adapter.py"
main = SERVICE / "main.py"

original_bytes = adapter.read_bytes()
original_hash = sha256(adapter)
main_hash = sha256(main)

assert original_hash == (
    inspection["fusion_v6_adapter.py"]["sha256"]
)

assert main_hash == inspection["main.py"]["sha256"]

print("\n[1] PREREQUISITES")

print("Regression: 35/35 PASS")
print("FastAPI source SHA256: PASS")
print("Adapter source SHA256: PASS")

# Build the deployment integrity manifest.

files = {
    "fusion_v6_final.py":
        integration["deployment_fusion_sha256"]
}

files.update(integration["adapter_sha256"])
files.update(integration["zone_algorithm_sha256"])

config = registry["fusion"]

files[config["relative_path"]] = config["sha256"]

for relative_path, expected in files.items():

    path = (FUSION / relative_path).resolve()

    assert path.is_relative_to(FUSION.resolve())
    assert path.is_file()
    assert sha256(path) == expected

print("\n[2] RUNTIME INTEGRITY")

print("Verified runtime files:", len(files))

manifest = {
    "version": "6.0",
    "configuration": config,
    "files": files,
    "regression_cases": 5,
    "regression_checks": 35
}

manifest_path = (
    DEPLOYMENT / "fastapi_runtime_integrity.json"
)

source = original_bytes.decode("utf-8-sig")
tree = ast.parse(source)

assignments = {}

for node in tree.body:

    if isinstance(node, ast.Assign):

        for target in node.targets:

            if isinstance(target, ast.Name):
                assignments[target.id] = node

assert "RESEARCH_ROOT" in assignments
assert "CONFIG_PATH" in assignments

research_node = assignments["RESEARCH_ROOT"]
config_node = assignments["CONFIG_PATH"]

lines = source.splitlines(keepends=True)

changes = [
    (
        research_node.lineno - 1,
        research_node.end_lineno,
        ""
    ),
    (
        config_node.lineno - 1,
        config_node.end_lineno,
        (
            "CONFIG_PATH = FUSION_ROOT / "
            + repr(config["relative_path"])
            + "\n"
        )
    )
]

for start, end, replacement in sorted(
    changes, reverse=True
):
    lines[start:end] = [replacement]

updated = "".join(lines)

# Add a startup integrity verifier.

helper = '''
def verify_deployment_runtime():

    import hashlib
    import json
    import sys

    if sys.flags.optimize != 0:
        raise RuntimeError(
            "Python optimization disables integrity assertions."
        )

    manifest_path = (
        FUSION_ROOT
        / "deployment"
        / "fastapi_runtime_integrity.json"
    )

    manifest_bytes = manifest_path.read_bytes()

    if hashlib.sha256(manifest_bytes).hexdigest() != (
        EXPECTED_DEPLOYMENT_MANIFEST_SHA256
    ):
        raise RuntimeError(
            "Deployment integrity manifest mismatch."
        )

    manifest = json.loads(
        manifest_bytes.decode("utf-8-sig")
    )

    root = FUSION_ROOT.resolve()

    for relative_path, expected in manifest["files"].items():

        path = (root / relative_path).resolve()

        if not path.is_relative_to(root):
            raise RuntimeError(
                f"External runtime path: {path}"
            )

        digest = hashlib.sha256()

        with path.open("rb") as stream:

            for block in iter(
                lambda: stream.read(1024 * 1024),
                b""
            ):
                digest.update(block)

        if digest.hexdigest() != expected:
            raise RuntimeError(
                f"Runtime integrity mismatch: {path}"
            )

'''

manifest_bytes = json.dumps(
    manifest,
    ensure_ascii=False,
    indent=2
).encode("utf-8")

manifest_hash = hashlib.sha256(
    manifest_bytes
).hexdigest()

helper = (
    "\nEXPECTED_DEPLOYMENT_MANIFEST_SHA256 = "
    + repr(manifest_hash)
    + "\n\n"
    + helper
)

updated_tree = ast.parse(updated)

pipeline_class = next(
    node for node in updated_tree.body
    if isinstance(node, ast.ClassDef)
    and node.name == "FusionV6Pipeline"
)

lines = updated.splitlines(keepends=True)

lines.insert(
    pipeline_class.lineno - 1,
    helper + "\n"
)

updated = "".join(lines)

# Insert verification before the original constructor body.

updated_tree = ast.parse(updated)

pipeline_class = next(
    node for node in updated_tree.body
    if isinstance(node, ast.ClassDef)
    and node.name == "FusionV6Pipeline"
)

constructor = next(
    node for node in pipeline_class.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "__init__"
)

first = constructor.body[0]

if (
    isinstance(first, ast.Expr)
    and isinstance(first.value, ast.Constant)
    and isinstance(first.value.value, str)
):
    first = constructor.body[1]

lines = updated.splitlines(keepends=True)

indent = " " * first.col_offset

lines.insert(
    first.lineno - 1,
    indent + "verify_deployment_runtime()\n"
)

updated = "".join(lines)

compile(updated, str(adapter), "exec")

assert "RESEARCH_ROOT" not in updated
assert "Magistras_Naujas_Nepriklausomas_Tyrimas" not in updated

# Ensure analyze() and close() remain unchanged.

def methods(text):

    parsed = ast.parse(text)

    cls = next(
        node for node in parsed.body
        if isinstance(node, ast.ClassDef)
        and node.name == "FusionV6Pipeline"
    )

    return {
        node.name: ast.dump(
            node, include_attributes=False
        )
        for node in cls.body
        if isinstance(node, ast.FunctionDef)
    }

before = methods(source)
after = methods(updated)

assert set(before) == set(after)

changed = sorted(
    name for name in before
    if before[name] != after[name]
)

assert changed == ["__init__"]

print("\n[3] SOURCE VALIDATION")

print("External research root: REMOVED")
print("Local configuration: READY")
print("Startup integrity verification: ADDED")
print("Changed class methods:", ", ".join(changed))
print("Analyze method: UNCHANGED")
print("Close method: UNCHANGED")
print("Python syntax: PASS")

backup = (
    TOOLS / "backups"
    / (
        "fastapi_standalone_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
)

backup.mkdir(parents=True, exist_ok=False)

shutil.copy2(adapter, backup / adapter.name)

assert sha256(backup / adapter.name) == original_hash

previous_manifest = (
    manifest_path.read_bytes()
    if manifest_path.exists()
    else None
)

try:

    manifest_path.write_bytes(manifest_bytes)

    adapter.write_text(
        updated,
        encoding="utf-8"
    )

    assert sha256(main) == main_hash

    report = {
        "original_adapter_sha256": original_hash,
        "deployment_adapter_sha256": sha256(adapter),
        "main_sha256": main_hash,
        "runtime_manifest_sha256": manifest_hash,
        "verified_runtime_files": files,
        "changed_methods": changed,
        "backup": str(backup),
        "runtime_test_completed": False,
        "api_regression_completed": False
    }

    output = TOOLS / "fastapi_standalone_integration.json"

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

except Exception:

    adapter.write_bytes(original_bytes)

    if previous_manifest is None:
        manifest_path.unlink(missing_ok=True)
    else:
        manifest_path.write_bytes(previous_manifest)

    raise

print("\n" + "=" * 65)
print("Backup:", backup.name)
print("FastAPI main.py: UNCHANGED")
print("Visualization code: UNCHANGED")
print("Original research: UNCHANGED")
print("API runtime test: NOT YET")
print("STATUS: FASTAPI STANDALONE INTEGRATED")
print("=" * 65)
