
# Portable experiment workspace paths
import os as _v7_os
from pathlib import Path as _V7Path

_v7_script = _V7Path(__file__).resolve()

_v7_default_root = (
    _v7_script.parents[4]
    if _v7_script.parents[1].name == "14_Full_Fusion_V7"
    else _v7_script.parents[3]
)

_V7_ROOT = _V7Path(
    _v7_os.environ.get(
        "MAGISTRAS_ROOT",
        str(_v7_default_root)
    )
).resolve()

_V7_HISTORY = _V7Path(
    _v7_os.environ.get(
        "MAGISTRAS_HISTORY",
        str(_V7_ROOT.parent / "Magistras_Galutinis")
    )
).resolve()


from pathlib import Path
import ast
import json
import hashlib
import os
from collections import defaultdict

V7 = Path(__file__).resolve().parents[1]
P = V7.parent
ROOT = P.parent
N = Path(str(_V7_HISTORY))

OUT = V7 / "results/publication_quality/V2_V6"

plan = json.loads(
    (OUT / "historical_regeneration_plan.json")
    .read_text(encoding="utf-8-sig")
)

diagnosis = json.loads(
    (OUT / "historical_path_diagnosis.json")
    .read_text(encoding="utf-8-sig")
)

def sha(p):
    h = hashlib.sha256()

    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)

    return h.hexdigest()

wanted = {
    Path(r["missing_path"]).name.lower()
    for r in diagnosis
}

index = defaultdict(list)

excluded = {
    ".venv", "venv", ".git",
    "__pycache__", "node_modules",
    "images", "labels", "weights",
    "publication_quality",
    "standardized_scientific_results"
}

for root in [N, ROOT]:

    for directory, dirs, files in os.walk(root):

        dirs[:] = [
            d for d in dirs
            if d.lower() not in excluded
        ]

        for name in files:

            if name.lower() in wanted:

                p = Path(directory) / name

                index[name.lower()].append(p)

records = []

print("=" * 65)
print("V7.51.9.6 - ORIGINAL INPUT RESOLUTION")
print("=" * 65)

for item in diagnosis:

    missing = Path(item["missing_path"])
    name = missing.name.lower()

    candidates = sorted(
        set(index[name]),
        key=str
    )

    versions = defaultdict(list)

    for p in candidates:

        versions[sha(p)].append(str(p))

    if not candidates:
        status = "NOT_FOUND"
    elif len(versions) == 1:
        status = "UNIQUE_CONTENT"
    else:
        status = "MULTIPLE_CONTENT_VERSIONS"

    record = {
        "generator": item["generator"],
        "missing_path": str(missing),
        "filename": missing.name,
        "status": status,
        "candidates": [
            {
                "sha256": digest,
                "paths": paths
            }
            for digest, paths in versions.items()
        ]
    }

    records.append(record)

    print(
        missing.name,
        "| Files:", len(candidates),
        "| Versions:", len(versions),
        "|", status
    )

    for paths in list(versions.values())[:2]:

        p = Path(paths[0])

        if p.is_relative_to(N):
            display = "FINAL/" + str(p.relative_to(N))
        elif p.is_relative_to(ROOT):
            display = "ROOT/" + str(p.relative_to(ROOT))
        else:
            display = str(p)

        print(" ", display)

# Extract original root and input path logic.

pending = {
    r["generator"] + ".py"
    for r in diagnosis
}

path_logic = []

for item in plan["generators"]:

    if item["generator"] not in pending:
        continue

    source = Path(item["path"])

    tree = ast.parse(
        source.read_text(encoding="utf-8-sig")
    )

    definitions = []

    for node in ast.walk(tree):

        if isinstance(node, ast.Assign):

            names = [
                t.id
                for t in node.targets
                if isinstance(t, ast.Name)
            ]

            expression = ast.unparse(node.value)

            if any(
                n.lower() in {
                    "root", "base", "out", "project",
                    "source", "src", "repo",
                    "archive", "results", "research"
                }
                for n in names
            ) or "find_source" in expression:

                definitions.append({
                    "names": names,
                    "expression": expression,
                    "line": node.lineno
                })

        elif isinstance(node, ast.FunctionDef):

            if node.name in {
                "find_source",
                "resolve_source",
                "find_file",
                "main"
            }:

                definitions.append({
                    "function": node.name,
                    "source": ast.unparse(node)
                })

    path_logic.append({
        "generator": source.name,
        "original_path": str(source),
        "definitions": definitions
    })

report = {
    "inputs": records,
    "original_path_logic": path_logic
}

target = OUT / "historical_input_resolution.json"

target.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

for path, digest in plan["protected_files"].items():
    assert sha(Path(path)) == digest, path

for item in plan["generators"]:
    assert sha(Path(item["path"])) == item["sha256"]

print("-" * 65)

for status in [
    "UNIQUE_CONTENT",
    "MULTIPLE_CONTENT_VERSIONS",
    "NOT_FOUND"
]:

    print(
        status + ":",
        sum(r["status"] == status for r in records)
    )

print("Original results: PASS")
print("Original generators: PASS")
print("Report:", target)
print("=" * 65)
