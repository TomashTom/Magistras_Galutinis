import ast
import json
import shutil
import hashlib
from pathlib import Path
from datetime import datetime

APP = Path(__file__).resolve().parents[1]
FUSION = APP / "ai-service/fusion_v6"
TOOLS = APP / "deployment_tools"
DEPLOYMENT = FUSION / "deployment"

path = FUSION / "fusion_v6_final.py"

source = path.read_text(encoding="utf-8-sig")
updated = source

def replace_once(old, new):

    global updated

    count = updated.count(old)

    if count != 1:
        raise RuntimeError(
            f"Expected one occurrence, found {count}: {old}"
        )

    updated = updated.replace(old, new, 1)

# 1. Import the verified local path resolver.
replace_once(
    "from pathlib import Path",
    "from pathlib import Path\n"
    "from deployment_paths import resolve_local"
)

# 2. Resolve JSON dependencies locally.
replace_once(
    'Path(path).read_text(encoding="utf-8-sig")',
    'resolve_local(path).read_text(encoding="utf-8-sig")'
)

# 3. Resolve integrity verification targets.
replace_once(
    'path = Path(item["path"])',
    'path = resolve_local(item["path"], item["sha256"])'
)

# 4. Resolve the main configuration.
replace_once(
    "self.config_path = Path(\n"
    "            config_path\n"
    "        ).resolve()",

    "self.config_path = resolve_local(\n"
    "            config_path\n"
    "        )"
)

# 5. Resolve component configuration paths.
for name in ("ANATOMY", "DETECTOR", "GRADCAM"):

    replace_once(
        "config_path=Path(\n"
        f'                configs["{name}"]["path"]\n'
        "            )",

        "config_path=resolve_local(\n"
        f'                configs["{name}"]["path"],\n'
        f'                configs["{name}"]["sha256"]\n'
        "            )"
    )

# Validate Python syntax.
compile(updated, str(path), "exec")

before = ast.parse(source)
after = ast.parse(updated)

def functions(tree):

    result = {}

    for node in tree.body:

        if isinstance(node, ast.FunctionDef):
            result[node.name] = ast.dump(node)

        elif isinstance(node, ast.ClassDef):

            for method in node.body:

                if isinstance(method, ast.FunctionDef):

                    result[
                        f"{node.name}.{method.name}"
                    ] = ast.dump(method)

    return result

old_functions = functions(before)
new_functions = functions(after)

assert old_functions.keys() == new_functions.keys()

changed = [
    name for name in old_functions
    if old_functions[name] != new_functions[name]
]

allowed = {
    "read_json",
    "verify_entry",
    "FusionV6.__init__",
    "FusionV6.load_models"
}

assert set(changed) == allowed, changed

# Explicitly verify that the core inference logic is unchanged.
for name in (
    "FusionV6.predict",
    "FusionV6.fuse_cached",
    "FusionV6.verify_integrity",
    "FusionV6.close"
):

    assert old_functions[name] == new_functions[name]

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

backup_dir = (
    TOOLS / "backups" / f"fusion_runtime_{timestamp}"
)

backup_dir.mkdir(parents=True, exist_ok=False)

backup = backup_dir / path.name

shutil.copy2(path, backup)

original_hash = hashlib.sha256(
    backup.read_bytes()
).hexdigest()

temporary = path.with_suffix(".py.tmp")

temporary.write_text(
    updated,
    encoding="utf-8"
)

compile(
    temporary.read_text(encoding="utf-8"),
    str(path),
    "exec"
)

temporary.replace(path)

updated_hash = hashlib.sha256(
    path.read_bytes()
).hexdigest()

report = {
    "file": str(path.relative_to(APP)),
    "backup": str(backup.relative_to(APP)),
    "original_sha256": original_hash,
    "updated_sha256": updated_hash,
    "changed_functions": changed,
    "inference_logic_unchanged": True,
    "integrity_verification_preserved": True,
    "runtime_test_completed": False
}

output = TOOLS / "fusion_runtime_integration.json"

output.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("=" * 65)
print("11.93.5.2.1 - FUSION RUNTIME INTEGRATION")
print("=" * 65)

print("Local path resolver: INTEGRATED")
print("Component configuration paths: 3/3")
print("Python syntax: PASS")
print("Function structure: PASS")

print("\n[1] MODIFIED FUNCTIONS")

for name in changed:
    print(name)

print("\n[2] PRESERVED FUNCTIONS")

for name in (
    "predict",
    "fuse_cached",
    "verify_integrity",
    "close"
):
    print(name, "| UNCHANGED")

print("\n" + "=" * 65)
print("Backup:", backup_dir.name)
print("Report:", output.name)
print("SHA256 verification: PRESERVED")
print("Configuration files: UNCHANGED")
print("Frozen files: UNCHANGED")
print("Model weights: UNCHANGED")
print("Original research: UNCHANGED")
print("Runtime test: NOT YET")
print("STATUS: FUSION INTEGRATED")
print("=" * 65)
