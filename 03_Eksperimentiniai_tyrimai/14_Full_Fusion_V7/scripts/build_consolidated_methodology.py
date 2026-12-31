import ast
import csv
import json
import re
import hashlib
from pathlib import Path
from collections import Counter

ROOT = Path.home() / "Documents" / "Magistras_v2"
P = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"
V7 = P / "Full_Fusion_V7_Experimental"

OUT = V7 / "results" / "scientific_methodology_final"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("CONSOLIDATED SCIENTIFIC METHODOLOGY")
print("=" * 65)

# Search only previously generated scientific metadata.
search_dirs = [
    V7 / "results" / "scientific_terminology",
    V7 / "results" / "scientific_design",
    V7 / "results" / "scientific_methodology",
]

packages = []

for folder in search_dirs:
    if not folder.exists():
        continue

    for path in folder.rglob("*.json"):
        try:
            if path.stat().st_size < 1000:
                continue

            data = json.loads(
                path.read_text(encoding="utf-8-sig")
            )

            if not isinstance(data, dict):
                continue

            sources = data.get("sources")

            if (
                isinstance(sources, list)
                and sources
                and isinstance(sources[0], dict)
                and "source" in sources[0]
            ):
                packages.append((path, data))

        except (OSError, ValueError, UnicodeError):
            continue

if not packages:
    raise RuntimeError(
        "Previously collected source package not found."
    )

packages.sort(
    key=lambda item: len(item[1]["sources"]),
    reverse=True
)

print(f"Existing source packages: {len(packages)}")
print(f"Largest package: {packages[0][0].name}")

unique = {}

for path, data in packages:
    for item in data["sources"]:
        source = item.get("source", "")

        if not isinstance(source, str):
            continue

        key = hashlib.sha256(
            source.encode("utf-8")
        ).hexdigest()

        if key not in unique:
            unique[key] = {
                "content_sha256": key,
                "original_sha256": item.get("sha256"),
                "paths": set(),
                "groups": set(),
                "type": item.get("type", ""),
                "source": source,
            }

        unique[key]["paths"].update(
            item.get("paths", [])
        )

        unique[key]["groups"].update(
            item.get("groups", [])
        )

print(f"Unique source contents: {len(unique)}")

ID_PATTERN = re.compile(
    r"\b(?:"
    r"MIX_[A-Z0-9_]+|"
    r"\d{2}_MIX_[A-Z0-9_]+|"
    r"CAM_[A-Z0-9_]+|"
    r"Z\d{2}_[A-Z0-9_]+|"
    r"V7_K\d_[A-Z0-9_]+|"
    r"Ensemble_[A-Za-z0-9_]+|"
    r"V[2-5]_[A-Za-z0-9_]+|"
    r"A[1-9]_V[2-5]_[A-Za-z0-9_]+|"
    r"YOLO[A-Za-z0-9_]+_V[2-5]_[A-Za-z0-9_]+|"
    r"FasterRCNN_V[2-5]_[A-Za-z0-9_]+"
    r")\b"
)

PARAM_PATTERN = re.compile(
    r"epoch|batch|lr|learning_rate|optimizer|"
    r"weight_decay|dropout|loss|augment|"
    r"threshold|weight|alpha|beta|gamma|"
    r"iou|confidence|consensus|reliability|"
    r"architecture|backbone|imgsz|image_size|"
    r"freeze|scheduler|patience|seed|"
    r"feature|calibration|normalization|"
    r"model|method|strategy|fusion|gate",
    re.I
)

configs = []
functions = []
assignments = []
method_evidence = []
source_index = []
parse_errors = []
source_contents = []

def dump_json(name, data):
    path = OUT / name
    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            default=str
        ),
        encoding="utf-8"
    )
    return path

def walk_config(obj, prefix=""):
    if isinstance(obj, dict):
        for key, value in obj.items():
            current = f"{prefix}.{key}" if prefix else key

            if PARAM_PATTERN.search(str(key)):
                yield current, value

            yield from walk_config(value, current)

    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            if isinstance(value, (dict, list)):
                yield from walk_config(
                    value, f"{prefix}[{i}]"
                )

for number, (sha, item) in enumerate(
    unique.items(), start=1
):
    sid = f"S{number:04d}"
    source = item["source"]
    paths = sorted(item["paths"])
    groups = sorted(item["groups"])

    identifiers = sorted(set(ID_PATTERN.findall(source)))

    meta = {
        "source_id": sid,
        "content_sha256": sha,
        "original_sha256": item["original_sha256"],
        "paths": paths,
        "groups": groups,
        "type": item["type"],
        "characters": len(source),
        "identifiers": identifiers,
    }

    source_index.append(meta)

    source_contents.append({
        **meta,
        "source": source
    })

    suffix = item["type"].lower()

    if suffix == ".json":
        try:
            obj = json.loads(source)

            parameters = [
                {"key": key, "value": value}
                for key, value in walk_config(obj)
            ]

            configs.append({
                "source_id": sid,
                "groups": groups,
                "paths": paths,
                "identifiers": identifiers,
                "parameters": parameters,
                "full_configuration": obj,
            })

        except ValueError as exc:
            parse_errors.append({
                "source_id": sid,
                "error": str(exc)
            })

    elif suffix == ".py":
        try:
            tree = ast.parse(source)

            for node in ast.walk(tree):
                if isinstance(
                    node,
                    (ast.FunctionDef, ast.AsyncFunctionDef)
                ):
                    code = ast.get_source_segment(
                        source, node
                    ) or ""

                    functions.append({
                        "source_id": sid,
                        "groups": groups,
                        "paths": paths,
                        "function": node.name,
                        "line": node.lineno,
                        "identifiers": sorted(
                            set(ID_PATTERN.findall(code))
                        ),
                        "code": code,
                    })

                elif isinstance(node, ast.ClassDef):
                    code = ast.get_source_segment(
                        source, node
                    ) or ""

                    functions.append({
                        "source_id": sid,
                        "groups": groups,
                        "paths": paths,
                        "class": node.name,
                        "line": node.lineno,
                        "code": code,
                    })

                elif isinstance(
                    node,
                    (ast.Assign, ast.AnnAssign)
                ):
                    code = ast.get_source_segment(
                        source, node
                    ) or ""

                    if (
                        ID_PATTERN.search(code)
                        or PARAM_PATTERN.search(code)
                    ):
                        assignments.append({
                            "source_id": sid,
                            "groups": groups,
                            "line": node.lineno,
                            "code": code,
                        })

        except SyntaxError as exc:
            parse_errors.append({
                "source_id": sid,
                "error": str(exc)
            })

    # Retain exact method occurrences with surrounding context.
    lines = source.splitlines()

    for i, line in enumerate(lines):
        ids = sorted(set(ID_PATTERN.findall(line)))

        if not ids:
            continue

        method_evidence.append({
            "source_id": sid,
            "groups": groups,
            "line": i + 1,
            "identifiers": ids,
            "context": "\n".join(
                lines[max(0, i - 3):i + 4]
            ),
        })

# Load existing terminology and unresolved definitions.
terminology_files = []

term_root = V7 / "results" / "scientific_terminology"

if term_root.exists():
    for path in term_root.rglob("*.csv"):
        if path.name in {
            "terminology_registry.csv",
            "algorithm_definitions_pending.csv",
            "unresolved_identifiers.csv",
            "scientific_names_LT.csv",
            "scientific_names_EN.csv",
        }:
            try:
                with path.open(
                    encoding="utf-8-sig", newline=""
                ) as f:
                    rows = list(csv.DictReader(f))

                terminology_files.append({
                    "path": str(path),
                    "rows": rows,
                })

            except (OSError, UnicodeError):
                continue

# Build one source index, grouped by method identifier.
method_index = {}

for item in source_index:
    for identifier in item["identifiers"]:
        method_index.setdefault(identifier, []).append({
            "source_id": item["source_id"],
            "groups": item["groups"],
            "paths": item["paths"],
        })

group_counts = Counter(
    group
    for item in source_index
    for group in item["groups"]
)

report = {
    "status": "CONSOLIDATED_EVIDENCE_READY",
    "semantic_verification": "PENDING",
    "input_packages": len(packages),
    "unique_sources": len(unique),
    "configurations": len(configs),
    "functions_and_classes": len(functions),
    "parameter_assignments": len(assignments),
    "method_identifiers": len(method_index),
    "method_evidence_records": len(method_evidence),
    "terminology_files": len(terminology_files),
    "parse_errors": parse_errors,
    "groups": dict(group_counts),
    "original_results_modified": 0,
    "model_weights_modified": 0,
    "training_executed": False,
    "inference_executed": False,
}

# One complete package for analysis.
main_file = dump_json(
    "MASTER_METHODOLOGY_COMPLETE.json",
    {
        "report": report,
        "source_index": source_index,
        "method_index": method_index,
        "configurations": configs,
        "functions_and_classes": functions,
        "parameter_assignments": assignments,
        "method_evidence": method_evidence,
        "terminology": terminology_files,
        "original_source_contents": source_contents,
    }
)

# Compact index for quick navigation.
index_file = dump_json(
    "MASTER_METHODOLOGY_INDEX.json",
    {
        "report": report,
        "source_index": source_index,
        "method_index": method_index,
    }
)

dump_json("methodology_collection_report.json", report)

print("-" * 65)
print(f"Unique sources:          {len(unique)}")
print(f"Configurations:          {len(configs)}")
print(f"Functions/classes:       {len(functions)}")
print(f"Parameter assignments:   {len(assignments)}")
print(f"Method identifiers:      {len(method_index)}")
print(f"Method evidence records: {len(method_evidence)}")
print(f"Terminology files:       {len(terminology_files)}")
print(f"Parse errors:            {len(parse_errors)}")

print("\nSOURCE GROUPS:")

for group, count in sorted(group_counts.items()):
    print(f"  {group:<25} {count:>5}")

print("\nUPLOAD FILES:")

for path in [main_file, index_file]:
    size = path.stat().st_size / 1024**2
    print(f"  {path.name}: {size:.2f} MiB")

print("\nOriginal results modified: 0")
print("Model weights modified:    0")
print("Semantic verification:     PENDING")
print("=" * 65)
print("CONSOLIDATED METHODOLOGY PACKAGE READY")
print("=" * 65)
print(f"OUTPUT: {OUT}")
