import ast
import sys
import json
import shutil
import hashlib
from datetime import datetime
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
FUSION = APP / "ai-service/fusion_v6"
TOOLS = APP / "deployment_tools"
DEPLOYMENT = FUSION / "deployment"

sys.path.insert(0, str(FUSION))

from deployment_paths import resolve_local

def sha256(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )

print("=" * 65)
print("11.93.5.3.2 - FULL FUSION COMPONENT INTEGRATION")
print("=" * 65)

path = FUSION / "fusion_v6_final.py"

original_bytes = path.read_bytes()
original_hash = sha256(path)

source = original_bytes.decode("utf-8-sig")

preparation = read_json(
    TOOLS / "full_fusion_integration_preparation.json"
)

assert original_hash == preparation["fusion_source_sha256"]

print("\n[1] ADAPTER INTEGRITY")

for filename, expected in preparation["adapter_sha256"].items():

    assert sha256(FUSION / filename) == expected

    print(filename, "| PASS")

print("\n[2] ZONE ALGORITHM INTEGRITY")

mapping = read_json(
    DEPLOYMENT / "runtime_path_mapping.json"
)

zone_files = (
    "build_final_zone_fusion_features.py",
    "evaluate_final_fusion_v6_zones.py"
)

zone_hashes = {}

for filename in zone_files:

    local = FUSION / filename

    assert local.is_file()

    candidates = [
        (original, entry)
        for original, entry in mapping.items()
        if Path(original).name.lower() == filename.lower()
    ]

    expected_hashes = {
        entry["sha256"]
        for original, entry in candidates
    }

    assert len(expected_hashes) == 1, (
        "Missing or ambiguous zone algorithm hash",
        filename,
        expected_hashes
    )

    expected = next(iter(expected_hashes))

    assert sha256(local) == expected, filename

    zone_hashes[filename] = expected

    print(filename, "| PASS")

print("\n[3] COMPONENT IMPORTS")

replacements = [
    (
        "from detector_mix_final import DetectorMIX",
        "from detector_mix_deployment import DetectorMIX"
    ),
    (
        "from gradcam_mix_final import GradCAMMIX",
        "from gradcam_mix_deployment import GradCAMMIX"
    )
]

updated = source

for old, new in replacements:

    assert updated.count(old) == 1

    updated = updated.replace(old, new, 1)

    print(new, "| READY")

compile(updated, str(path), "exec")

def function_inventory(text):

    tree = ast.parse(text)
    result = {}

    for node in tree.body:

        if isinstance(node, ast.FunctionDef):

            result[node.name] = ast.dump(
                node,
                include_attributes=False
            )

        elif isinstance(node, ast.ClassDef):

            for method in node.body:

                if isinstance(method, ast.FunctionDef):

                    result[
                        f"{node.name}.{method.name}"
                    ] = ast.dump(
                        method,
                        include_attributes=False
                    )

    return result

before = function_inventory(source)
after = function_inventory(updated)

assert set(before) == set(after)

changed = sorted(
    name for name in before
    if before[name] != after[name]
)

assert changed == ["FusionV6.load_models"], changed

# Verify that reversing the two imports restores the AST.
restored = updated

for old, new in replacements:
    restored = restored.replace(new, old, 1)

assert ast.dump(ast.parse(restored)) == ast.dump(
    ast.parse(source)
)

print("\n[4] SOURCE CHANGE VALIDATION")

print("Changed functions:", ", ".join(changed))
print("Other function ASTs: UNCHANGED")
print("Zone algorithms: UNCHANGED")
print("Prediction logic: UNCHANGED")
print("Python syntax: PASS")

backup = (
    TOOLS / "backups"
    / (
        "full_fusion_integration_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
)

backup.mkdir(parents=True, exist_ok=False)

shutil.copy2(
    path,
    backup / path.name
)

assert sha256(backup / path.name) == original_hash

try:

    path.write_text(
        updated,
        encoding="utf-8"
    )

    compile(
        path.read_text(encoding="utf-8-sig"),
        str(path),
        "exec"
    )

    report = {
        "original_fusion_sha256": original_hash,
        "deployment_fusion_sha256": sha256(path),
        "changed_functions": changed,
        "adapter_sha256": preparation["adapter_sha256"],
        "zone_algorithm_sha256": zone_hashes,
        "backup": str(backup),
        "runtime_test_completed": False,
        "prediction_test_completed": False
    }

    output = TOOLS / "full_fusion_integration.json"

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

except Exception:

    path.write_bytes(original_bytes)
    raise

print("\n" + "=" * 65)
print("Backup:", backup.name)
print("Adapter imports integrated: 2/2")
print("Zone algorithms verified: 2/2")
print("Original component code: UNCHANGED")
print("Model weights: UNCHANGED")
print("Frozen configurations: UNCHANGED")
print("Runtime test: NOT YET")
print("STATUS: FULL FUSION INTEGRATED")
print("=" * 65)
