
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
from collections import defaultdict
import json
import ast
import re
import hashlib
import os
import pandas as pd

V7 = Path(__file__).resolve().parents[1]
P = V7.parent
ROOT = P.parent
N = Path(str(_V7_HISTORY))

OUT = V7 / "results/scientific_terminology/method_definitions"
TERM = V7 / "results/scientific_terminology/universal/final"

OUT.mkdir(parents=True, exist_ok=True)

pending = pd.read_csv(
    TERM / "algorithm_definitions_pending.csv",
    dtype=str
).fillna("")

ids = set(pending["technical_id"])

aliases = ids | {
    "MIX_A", "MIX_B", "MIX_C", "MIX_D",
    "MIX_E", "MIX_F", "MIX_G", "MIX_H"
}

pattern = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    + "|".join(
        re.escape(x)
        for x in sorted(aliases, key=len, reverse=True)
    )
    + r")(?![A-Za-z0-9_])"
)

excluded = {
    ".venv", "venv", ".git", "__pycache__",
    "node_modules", "images", "labels", "weights",
    "publication_quality", "scientific_terminology",
    "standardized_scientific_results",
    "scientific_design"
}

records = []
seen = set()
errors = []
scanned = 0

def add_record(path, digest, kind, identifier, location, content):

    signature = (
        digest,
        kind,
        identifier,
        location
    )

    if signature in seen:
        return

    seen.add(signature)

    records.append({
        "identifier": identifier,
        "source": str(path),
        "sha256": digest,
        "kind": kind,
        "location": location,
        "definition": content
    })

def walk_json(obj, path, digest, location=()):

    if isinstance(obj, dict):

        for key, value in obj.items():

            if key in aliases and isinstance(value, dict):

                add_record(
                    path, digest,
                    "JSON_METHOD_OBJECT",
                    key,
                    "/".join(location + (key,)),
                    value
                )

        for field in [
            "id", "name", "candidate",
            "method", "method_id", "mix_id"
        ]:

            value = obj.get(field)

            if isinstance(value, str) and value in aliases:

                if len(obj) > 2:

                    add_record(
                        path, digest,
                        "JSON_METHOD_RECORD",
                        value,
                        "/".join(location),
                        obj
                    )

        for key, value in obj.items():

            walk_json(
                value, path, digest,
                location + (str(key),)
            )

    elif isinstance(obj, list):

        for i, value in enumerate(obj):

            walk_json(
                value, path, digest,
                location + (str(i),)
            )

def inspect_python(source, path, digest):

    tree = ast.parse(source)

    for node in ast.walk(tree):

        if isinstance(node, ast.Dict):

            for key, value in zip(node.keys, node.values):

                if (
                    isinstance(key, ast.Constant)
                    and isinstance(key.value, str)
                    and key.value in aliases
                ):

                    add_record(
                        path, digest,
                        "PYTHON_DICTIONARY_DEFINITION",
                        key.value,
                        str(node.lineno),
                        ast.unparse(value)
                    )

        elif isinstance(node, ast.Call):

            matched = {
                n.value
                for n in ast.walk(node)
                if isinstance(n, ast.Constant)
                and isinstance(n.value, str)
                and n.value in aliases
            }

            for identifier in matched:

                add_record(
                    path, digest,
                    "PYTHON_CALL",
                    identifier,
                    str(node.lineno),
                    ast.unparse(node)
                )

        elif isinstance(node, ast.If):

            condition = ast.unparse(node.test)

            matched = set(pattern.findall(condition))

            for identifier in matched:

                add_record(
                    path, digest,
                    "PYTHON_CONDITIONAL",
                    identifier,
                    str(node.lineno),
                    ast.unparse(node)
                )

        elif isinstance(node, ast.Assign):

            matched = {
                n.value
                for n in ast.walk(node.value)
                if isinstance(n, ast.Constant)
                and isinstance(n.value, str)
                and n.value in aliases
            }

            for identifier in matched:

                add_record(
                    path, digest,
                    "PYTHON_ASSIGNMENT",
                    identifier,
                    str(node.lineno),
                    ast.unparse(node)
                )


import time

started = time.time()

roots = [
    P / "results/classifier_mix_v1",
    P / "results/anatomy_mix_v1",
    P / "results/detector_mix_v1",
    P / "results/gradcam_mix_v1",
    P / "scripts",
    ROOT / "scripts",
    N / "03_Eksperimentiniai_tyrimai",
    N / "reproduce/experiments"
]

roots = [
    p for p in roots
    if p.is_dir()
]

print("=" * 65, flush=True)
print("OPTIMIZED METHOD CONFIGURATION SEARCH", flush=True)
print("Search directories:", len(roots), flush=True)

for root in roots:


    for directory, dirs, files in os.walk(root):

        dirs[:] = [
            d for d in dirs
            if d.lower() not in excluded
        ]

        dirs[:] = [
            d for d in dirs
            if not any(
                token in d.lower()
                for token in (
                    "backup", "checkpoint", "cache",
                    "prediction", "heatmap", "visualization"
                )
            )
        ]

        for name in files:

            path = Path(directory) / name

            if path.suffix.lower() not in {".json", ".py"}:
                continue

            try:

                if path.stat().st_size > 5 * 1024 * 1024:
                    continue

                raw = path.read_bytes()
                source = raw.decode("utf-8-sig")

                scanned += 1

                if scanned % 500 == 0:
                    print(
                        "Scanned:", scanned,
                        "| Candidates:", len(records),
                        "| Seconds:", round(time.time() - started, 1),
                        flush=True
                    )

                if not any(key in source for key in aliases):
                    continue

                if not pattern.search(source):
                    continue

                digest = hashlib.sha256(raw).hexdigest()

                if path.suffix.lower() == ".json":

                    walk_json(
                        json.loads(source),
                        path, digest
                    )

                else:

                    inspect_python(
                        source, path, digest
                    )

            except Exception as exc:

                errors.append({
                    "path": str(path),
                    "error": str(exc)
                })

summary = []

for identifier in sorted(ids):

    matches = [
        r for r in records
        if r["identifier"] == identifier
    ]

    summary.append({
        "identifier": identifier,
        "json_definitions": sum(
            r["kind"].startswith("JSON")
            for r in matches
        ),
        "python_definitions": sum(
            r["kind"].startswith("PYTHON")
            for r in matches
        ),
        "source_files": len({
            r["source"] for r in matches
        }),
        "status": (
            "REVIEW_REQUIRED"
            if matches
            else "DEFINITION_NOT_FOUND"
        )
    })

package = OUT / "exact_method_configurations.json"

package.write_text(
    json.dumps({
        "definitions": records,
        "summary": summary,
        "read_errors": errors,
        "semantic_verification": "PENDING"
    }, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

pd.DataFrame(summary).to_csv(
    OUT / "exact_method_configuration_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("=" * 65)
print("V7.51.10.2 - EXACT METHOD CONFIGURATIONS")
print("=" * 65)

for r in summary:

    print(
        r["identifier"],
        "| JSON:", r["json_definitions"],
        "| Python:", r["python_definitions"],
        "|", r["status"]
    )

print("-" * 65)
print("Scanned files:", scanned)
print("Definition candidates:", len(records))
print("Read errors:", len(errors))
print("Package MiB:", round(package.stat().st_size / 1048576, 3))
print("Semantic verification: PENDING")
print("Original results modified: 0")
print("Package:", package)
print("=" * 65)
