import ast
import sys
import json
import importlib.metadata as md

from pathlib import Path
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

APP = Path(__file__).resolve().parents[1]
TOOLS = APP / "deployment_tools"
SERVICE = APP / "ai-service"
FUSION = SERVICE / "fusion_v6"

inventory = json.loads(
    (TOOLS / "python_environment_inventory.json")
    .read_text(encoding="utf-8-sig")
)

assert inventory["pip_check_passed"]
assert inventory["cuda_available"]

installed = {
    canonicalize_name(d.metadata["Name"]): d
    for d in md.distributions()
}

roots = {
    canonicalize_name(name)
    for name, version in inventory["packages"].items()
    if version is not None
}

print("=" * 65)
print("11.93.6.2 - DEPENDENCY SELECTION")
print("=" * 65)

# Inspect imports in the primary runtime modules.

runtime_files = [
    SERVICE / "main.py",
    SERVICE / "fusion_v6_adapter.py",
    SERVICE / "fusion_v6_visualization.py",
    FUSION / "fusion_v6_final.py",
    FUSION / "classifier_mix_final.py",
    FUSION / "anatomy_mix_final.py",
    FUSION / "detector_mix_final.py",
    FUSION / "detector_mix_deployment.py",
    FUSION / "gradcam_mix_final.py",
    FUSION / "gradcam_mix_deployment.py",
    FUSION / "deployment_paths.py",
    FUSION / "build_final_zone_fusion_features.py",
    FUSION / "evaluate_final_fusion_v6_zones.py"
]

module_mapping = md.packages_distributions()

imports = set()
missing_files = []
additional = set()
unresolved = set()

for path in runtime_files:

    if not path.is_file():
        missing_files.append(path.name)
        continue

    tree = ast.parse(
        path.read_text(encoding="utf-8-sig")
    )

    for node in ast.walk(tree):

        if isinstance(node, ast.Import):

            for alias in node.names:
                imports.add(alias.name.split(".")[0])

        elif isinstance(node, ast.ImportFrom):

            if node.module and node.level == 0:
                imports.add(node.module.split(".")[0])

local_modules = {
    p.stem for p in FUSION.glob("*.py")
}

local_modules.update(
    p.stem for p in SERVICE.glob("*.py")
)

for module in sorted(imports):

    if (
        module in sys.stdlib_module_names
        or module in local_modules
    ):
        continue

    distributions = module_mapping.get(module, [])

    if not distributions:
        unresolved.add(module)
        continue

    for name in distributions:

        name = canonicalize_name(name)

        if name in installed and name not in roots:
            additional.add(name)

roots.update(additional)

# Resolve all active mandatory dependencies.

required = set()
pending = list(roots)
missing_dependencies = set()

while pending:

    name = canonicalize_name(pending.pop())

    if name in required:
        continue

    if name not in installed:
        missing_dependencies.add(name)
        continue

    required.add(name)

    distribution = installed[name]

    for raw in distribution.requires or []:

        requirement = Requirement(raw)

        if requirement.marker:

            if not requirement.marker.evaluate(
                {"extra": ""}
            ):
                continue

        dependency = canonicalize_name(
            requirement.name
        )

        if dependency not in required:
            pending.append(dependency)

assert not missing_dependencies, missing_dependencies

# Preserve exact versions from the tested environment.

selected = {
    name: installed[name].version
    for name in sorted(required)
}

gpu_packages = {
    name: version
    for name, version in selected.items()
    if name in {"torch", "torchvision", "torchaudio"}
}

standard_packages = {
    name: version
    for name, version in selected.items()
    if name not in gpu_packages
}

excluded = {
    name: installed[name].version
    for name in sorted(set(installed) - required)
}

def write_requirements(path, packages):

    text = "\n".join(
        f"{name}=={version}"
        for name, version in sorted(packages.items())
    )

    path.write_text(
        text + "\n",
        encoding="utf-8"
    )

write_requirements(
    TOOLS / "requirements_gpu_locked.txt",
    gpu_packages
)

write_requirements(
    TOOLS / "requirements_runtime_locked.txt",
    standard_packages
)

write_requirements(
    TOOLS / "requirements_all_locked.txt",
    selected
)

report = {
    "source_packages": len(installed),
    "selected_packages": len(selected),
    "direct_packages": sorted(roots),
    "additional_import_packages": sorted(additional),
    "gpu_packages": gpu_packages,
    "standard_packages": standard_packages,
    "excluded_packages": excluded,
    "unresolved_imports": sorted(unresolved),
    "missing_runtime_files": missing_files,
    "missing_dependencies": sorted(missing_dependencies),
    "runtime_files_inspected":
        len(runtime_files) - len(missing_files),
    "environment_created": False,
    "runtime_verified": False
}

(TOOLS / "python_dependency_selection.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n[1] RUNTIME IMPORT ANALYSIS")
print("Runtime files inspected:", report["runtime_files_inspected"])
print("Direct package requirements:", len(roots))
print("Additional import packages:", len(additional))
print("Missing runtime files:", len(missing_files))
print("Unresolved imports:", len(unresolved))

for name in sorted(unresolved):
    print("UNRESOLVED:", name)

for name in missing_files:
    print("FILE NOT FOUND:", name)

print("\n[2] GPU PACKAGES")

for name, version in gpu_packages.items():
    print(name, "|", version)

print("\n[3] DEPENDENCY SUMMARY")
print("Source packages:", len(installed))
print("Selected packages:", len(selected))
print("GPU packages:", len(gpu_packages))
print("Standard packages:", len(standard_packages))
print("Excluded packages:", len(excluded))
print("Missing dependencies:", len(missing_dependencies))

print("\n[4] EXCLUDED PACKAGES")

for name, version in excluded.items():
    print(name, "|", version)

print("\n[5] GENERATED FILES")
print("requirements_gpu_locked.txt")
print("requirements_runtime_locked.txt")
print("requirements_all_locked.txt")
print("python_dependency_selection.json")

print("\n" + "=" * 65)
print("Original environment: UNCHANGED")
print("Package installation: NOT STARTED")
print("STATUS: DEPENDENCY SELECTION COMPLETE")
print("=" * 65)
