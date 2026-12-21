import ast
import json
import hashlib

from pathlib import Path
from datetime import datetime
from collections import Counter, defaultdict

APP = Path.cwd().resolve()
TOOLS = APP / "deployment_tools"
FUSION = APP / "ai-service/fusion_v6"

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as stream:

        for block in iter(
            lambda: stream.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()

def normalize(value):

    value = str(value).lower()

    while "\\\\" in value:
        value = value.replace("\\\\", "\\")

    return value.replace("\\", "/")


print("=" * 65)
print("11.93.9.2 - EXTERNAL REFERENCE ANALYSIS")
print("=" * 65)

print("\n[1] INVENTORY VERIFICATION")

inventory_path = (
    TOOLS / "external_dependency_inventory.json"
)

inventory = read_json(inventory_path)

assert inventory["status"] == "INVENTORY_COMPLETE"

findings = inventory["findings"]

assert len(findings) == inventory["reference_occurrences"]

mapping_path = (
    FUSION / "deployment/runtime_path_mapping.json"
)

assert sha256(mapping_path) == inventory["mapping_sha256"]

mapping = read_json(mapping_path)

print("Inventory references:", len(findings))
print("Mapping integrity: PASS")

print("\n[2] LOCAL MAPPED FILE INTEGRITY")

verified = []
failures = []
hash_cache = {}

for original, entry in mapping.items():

    try:

        relative = Path(entry["relative_path"])

        if relative.is_absolute():
            raise ValueError("Absolute deployment path")

        local = (FUSION / relative).resolve()

        if not local.is_relative_to(FUSION.resolve()):
            raise ValueError("Path escapes Fusion directory")

        if not local.is_file():
            raise FileNotFoundError(local)

        if local not in hash_cache:
            hash_cache[local] = sha256(local)

        actual = hash_cache[local]
        expected = entry["sha256"].lower()

        if actual != expected:
            raise ValueError("SHA256 mismatch")

        verified.append({
            "original_path": original,
            "local_path": str(local.relative_to(FUSION)),
            "sha256": actual
        })

    except Exception as exc:

        failures.append({
            "original_path": original,
            "error": str(exc)
        })

print("Mapping entries:", len(mapping))
print("Verified entries:", len(verified))
print("Unique local files:", len(hash_cache))
print("Integrity failures:", len(failures))

if failures:

    for item in failures[:5]:
        print(item)

    raise RuntimeError("Deployment mapping integrity failed")

print("\n[3] REFERENCE CLASSIFICATION")

active_runtime_names = {
    "fusion_v6_final.py",
    "classifier_mix_final.py",
    "detector_mix_final.py",
    "anatomy_mix_final.py",
    "gradcam_mix_final.py",
    "detector_mix_deployment.py",
    "gradcam_mix_deployment.py",
    "deployment_paths.py"
}

mapping_names = {
    "runtime_path_mapping.json",
    "model_path_mapping.json",
    "runtime_config_registry.json"
}

categories = Counter()
by_file = defaultdict(list)
classified = []

normalized_keys = [
    normalize(key)
    for key in mapping
]

for finding in findings:

    item = dict(finding)

    relative = Path(item["file"])
    name = relative.name.lower()
    suffix = relative.suffix.lower()

    if name in mapping_names:

        category = "PATH_MAPPING_REGISTRY"

    elif suffix == ".json":

        category = "CONFIG_OR_METADATA"

    elif suffix == ".py":

        if name in active_runtime_names:

            category = "PRIMARY_RUNTIME_SOURCE"

        else:

            category = "OTHER_PYTHON_SOURCE"

    else:

        category = "OTHER_REFERENCE"

    text = normalize(item["text"])

    matched_keys = [
        key for key in normalized_keys
        if key in text
    ]

    item["analysis_category"] = category
    item["mapped_path_text_match"] = bool(matched_keys)
    item["matched_mapping_keys"] = matched_keys

    categories[category] += 1
    by_file[item["file"]].append(item)
    classified.append(item)

for category, count in sorted(categories.items()):

    print(f"{category}: {count}")

print("Files containing references:", len(by_file))

print("\n[4] PYTHON REFERENCE REVIEW")

python_review = []
syntax_errors = []

for relative, items in sorted(by_file.items()):

    path = APP / relative

    if path.suffix.lower() != ".py":
        continue

    source = path.read_text(
        encoding="utf-8-sig"
    )

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:

        syntax_errors.append({
            "file": relative,
            "error": str(exc)
        })

        continue

    functions = [
        node for node in ast.walk(tree)
        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef)
        )
    ]

    for item in items:

        line = item["line"]

        enclosing = [
            node for node in functions
            if node.lineno <= line <= node.end_lineno
        ]

        if enclosing:

            node = min(
                enclosing,
                key=lambda n: n.end_lineno - n.lineno
            )

            scope = node.name

        else:

            scope = "MODULE_OR_CLASS_SCOPE"

        python_review.append({
            "file": relative,
            "line": line,
            "scope": scope,
            "category": item["analysis_category"],
            "text": item["text"],
            "mapped_path_text_match":
                item["mapped_path_text_match"]
        })

primary = [
    item for item in python_review
    if item["category"] == "PRIMARY_RUNTIME_SOURCE"
]

print("Python references reviewed:", len(python_review))
print("Primary runtime references:", len(primary))
print("Python syntax errors:", len(syntax_errors))

print("\n[5] PRIMARY RUNTIME REFERENCE PREVIEW")

for item in primary[:12]:

    print(
        f'{Path(item["file"]).name}:'
        f'{item["line"]} | {item["scope"]}'
    )

    print(" ", item["text"][:150])

if len(primary) > 12:
    print("Additional references saved in report.")

if not primary:
    print("No primary runtime references found.")

print("\n[6] REFERENCE SUMMARY")

mapped_count = sum(
    item["mapped_path_text_match"]
    for item in classified
)

print("References with mapped path text:", mapped_count)
print("Other references:", len(classified) - mapped_count)

report = {
    "status": "ANALYSIS_COMPLETE",
    "completed_at": datetime.now().isoformat(),
    "application_root": str(APP),
    "inventory_sha256": sha256(inventory_path),
    "mapping_sha256": sha256(mapping_path),
    "mapping_entries": len(mapping),
    "verified_mapping_entries": len(verified),
    "unique_local_files": len(hash_cache),
    "mapping_integrity_failures": failures,
    "verified_mapping": verified,
    "reference_occurrences": len(classified),
    "reference_files": len(by_file),
    "reference_categories": dict(categories),
    "mapped_path_text_matches": mapped_count,
    "classified_references": classified,
    "python_reference_review": python_review,
    "primary_runtime_references": primary,
    "python_syntax_errors": syntax_errors,
    "runtime_dependency_verification_completed": False,
    "old_environment_guard_verified": False,
    "full_system_independence_verified": False
}

output = TOOLS / "external_reference_analysis.json"

output.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("Local mapped file integrity: PASS")
print("Reference classification: COMPLETE")
print("Application source modifications: NONE")
print("Original project modifications: NONE")
print("Runtime independence: PENDING")
print("Report:", output.name)
print("STATUS: PASS")
print("=" * 65)
