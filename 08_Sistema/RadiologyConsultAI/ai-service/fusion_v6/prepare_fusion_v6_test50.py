import ast
import json
import hashlib
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

RESULTS = EXP / "results"
FUSION = RESULTS / "fusion_v6"
FINAL = FUSION / "final_component"

OUT = FUSION / "final_test_evaluation" / "TEST50"
OUT.mkdir(parents=True, exist_ok=True)

LOCK = FINAL / "fusion_v6_FROZEN.json"

print("=" * 75)
print("FUSION V6 - TEST50 EVALUATION PREPARATION")
print("=" * 75)

def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )

def sha256_file(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()

def verify(item):
    path = Path(item["path"])
    assert path.is_file(), path
    assert sha256_file(path) == item["sha256"], path
    return path

def entry(path):
    path = Path(path).resolve()
    return {
        "path": str(path),
        "sha256": sha256_file(path)
    }

# --------------------------------------------------
# 1. Verify complete Fusion V6 freeze.
# --------------------------------------------------

lock = read_json(LOCK)

assert lock["status"] == "FULL_FUSION_V6_FROZEN"

expected = (
    FINAL / "fusion_v6_FROZEN.sha256"
).read_text(encoding="utf-8-sig").split()[0]

assert sha256_file(LOCK) == expected

verify(lock["configuration"])
verify(lock["source_code"])

for component in lock["frozen_components"].values():
    for item in component.values():
        verify(item)

for item in lock["algorithm_dependencies"].values():
    verify(item)

for item in lock["model_artifacts"].values():
    verify(item)

print("FULL FUSION V6 FROZEN integrity: PASS")
print("Frozen model artifacts:", len(lock["model_artifacts"]))

# --------------------------------------------------
# 2. Protected TEST50 identity registry.
# --------------------------------------------------

protected_path = verify(
    lock["protected_test_registry"]
)

protected = pd.read_csv(
    protected_path,
    dtype=str
)

test50 = protected[
    protected.test_set.eq("TEST50")
].copy()

assert len(test50) == 50
assert test50.sha256.nunique() == 50

print("Protected TEST50 identities: PASS")

# --------------------------------------------------
# 3. Frozen Anatomy component.
# --------------------------------------------------

anatomy = lock["frozen_components"]["ANATOMY"]

config_path = verify(
    anatomy["configuration"]
)

anatomy_config = read_json(config_path)

print("\nANATOMY CONFIGURATION KEYS")
print(list(anatomy_config))

for key in [
    "model_registry",
    "models",
    "methods",
    "mix_methods",
    "default_method",
    "zone_order"
]:
    if key not in anatomy_config:
        continue

    value = anatomy_config[key]

    if isinstance(value, dict):
        print(f"{key}: {list(value)}")
    elif isinstance(value, list):
        print(f"{key}: {value}")
    else:
        print(f"{key}: {value}")

# --------------------------------------------------
# 4. Locate exact historical TEST50 manifest.
# --------------------------------------------------

manifest_candidates = [
    MAIN / "results/anatomy_test50_final_selection"
    / "test50_selected_candidates.csv",

    EXP / "results/anatomy_test50_final_selection"
    / "test50_selected_candidates.csv"
]

manifest_candidates = [
    p for p in manifest_candidates
    if p.is_file()
]

if not manifest_candidates:

    for root in [MAIN / "results", EXP / "results"]:

        if root.exists():
            manifest_candidates.extend(
                root.rglob("test50_selected_candidates.csv")
            )

manifest_candidates = sorted({
    p.resolve() for p in manifest_candidates
})

print("\nTEST50 MANIFEST CANDIDATES")

manifest_registry = []

for path in manifest_candidates:

    frame = pd.read_csv(
        path,
        keep_default_na=False
    )

    columns = list(frame.columns)

    identity_match = None

    if "sha256" in frame.columns:

        identity_match = (
            set(frame.sha256.astype(str))
            == set(test50.sha256)
        )

    print("\nPATH:", path)
    print("ROWS:", len(frame))
    print("COLUMNS:", columns)
    print("IDENTITY MATCH:", identity_match)

    manifest_registry.append({
        "file": entry(path),
        "rows": len(frame),
        "columns": columns,
        "protected_identity_match": identity_match
    })

# --------------------------------------------------
# 5. Locate original TEST50 evaluation scripts.
# --------------------------------------------------

script_registry = []

keywords = [
    "test50",
    "test_50",
    "anatomy_mix",
    "evaluate_anatomy",
    "anatomy_evaluation"
]

for root in [MAIN, EXP]:

    for path in sorted(root.glob("*.py")):

        if not any(
            key in path.name.lower()
            for key in keywords
        ):
            continue

        source = path.read_text(
            encoding="utf-8-sig"
        )

        tree = ast.parse(source)

        functions = [
            node.name
            for node in ast.walk(tree)
            if isinstance(
                node,
                (ast.FunctionDef, ast.AsyncFunctionDef)
            )
        ]

        script_registry.append({
            "file": entry(path),
            "functions": functions
        })

print("\nHISTORICAL EVALUATION SCRIPTS")

for item in script_registry:

    print(
        Path(item["file"]["path"]).name,
        "| functions:", len(item["functions"])
    )

# --------------------------------------------------
# 6. Inspect existing Anatomy runtime interface.
# --------------------------------------------------

runtime_path = verify(
    anatomy["source_code"]
)

tree = ast.parse(
    runtime_path.read_text(encoding="utf-8-sig")
)

interfaces = {}

for node in tree.body:

    if isinstance(node, ast.ClassDef):

        methods = {}

        for method in node.body:

            if isinstance(method, ast.FunctionDef):

                if (
                    method.name.startswith("_")
                    and method.name != "__init__"
                ):
                    continue

                methods[method.name] = ast.unparse(
                    method.args
                )

        interfaces[node.name] = methods

print("\nANATOMY RUNTIME INTERFACE")

for cls, methods in interfaces.items():

    print("CLASS:", cls)

    for name, args in methods.items():
        print(f"  {name}({args})")

# --------------------------------------------------
# 7. Save preparation registry.
# --------------------------------------------------

report = {
    "status": "TEST50_PREPARATION_INVENTORY_COMPLETE",
    "fusion_frozen_lock": entry(LOCK),
    "protected_images": len(test50),
    "anatomy_configuration": entry(config_path),
    "manifest_candidates": manifest_registry,
    "historical_evaluation_scripts": script_registry,
    "runtime_interfaces": interfaces,
    "model_weights_modified": False,
    "new_model_training": False,
    "parameter_optimization": False,
    "test_inference_performed": False
}

report_path = OUT / "test50_preparation_report.json"

report_path.write_text(
    json.dumps(report, indent=2, allow_nan=False),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({
    "status": report["status"],
    "protected_test50_images": len(test50),
    "manifest_candidates": len(manifest_registry),
    "historical_scripts": len(script_registry),
    "frozen_model_artifacts": len(lock["model_artifacts"]),
    "frozen_integrity_verified": True,
    "test_inference_performed": False,
    "parameter_optimization": False
}, indent=2))

print("\nRESULTS:", OUT)

