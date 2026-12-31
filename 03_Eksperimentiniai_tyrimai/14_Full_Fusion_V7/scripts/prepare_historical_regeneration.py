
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
import pandas as pd

V7 = Path(__file__).resolve().parents[1]
P = V7.parent
ROOT = P.parent

N = Path(str(_V7_HISTORY))
SRC = N / "results/final_scientific_results"
OUT = V7 / "results/publication_quality/V2_V6"

CATALOG = SRC / "scientific_reproduction_scripts.csv"

OUT.mkdir(parents=True, exist_ok=True)

assert SRC.is_dir(), SRC
assert CATALOG.is_file(), CATALOG

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

protected = {
    str(p): sha(p)
    for p in SRC.rglob("*")
    if p.is_file()
}

catalog = pd.read_csv(
    CATALOG,
    dtype=str
).fillna("")

generators = {}

for row in catalog.to_dict("records"):

    for value in row.values():

        value = value.strip().strip('"')

        if not value.lower().endswith(".py"):
            continue

        candidate = Path(value)

        options = [
            candidate,
            N / candidate,
            ROOT / candidate,
            P / candidate,
            SRC / candidate
        ]

        existing = [
            p.resolve()
            for p in options
            if p.is_file()
        ]

        for path in existing:
            generators[str(path)] = path

records = []

for path in sorted(generators.values()):

    if "backup" in path.name.lower():
        continue

    if "generate_v7_" in path.name.lower():
        continue

    source = path.read_text(
        encoding="utf-8-sig",
        errors="replace"
    )

    record = {
        "generator": path.name,
        "path": str(path),
        "sha256": sha(path),
        "path_definitions": [],
        "export_calls": [],
        "status": "REVIEW_REQUIRED"
    }

    try:
        tree = ast.parse(source)

    except SyntaxError as exc:

        record["status"] = "PARSE_ERROR"
        record["error"] = str(exc)
        records.append(record)
        continue

    for node in ast.walk(tree):

        if isinstance(node, ast.Assign):

            names = [
                t.id
                for t in node.targets
                if isinstance(t, ast.Name)
            ]

            for name in names:

                upper = name.upper()

                if any(
                    token in upper
                    for token in [
                        "ROOT", "PATH", "DIR",
                        "OUT", "RESULT", "INPUT",
                        "FIGURE", "DATA", "CSV"
                    ]
                ):

                    record["path_definitions"].append({
                        "name": name,
                        "expression": ast.unparse(node.value),
                        "line": node.lineno
                    })

        if isinstance(node, ast.Call):

            function = ast.unparse(node.func)

            if function.endswith(
                ("savefig", "to_csv", "write_text",
                 "write_bytes", "save", "imwrite")
            ):

                record["export_calls"].append({
                    "function": function,
                    "expression": ast.unparse(node),
                    "line": node.lineno
                })

    record["status"] = (
        "EXPORTS_IDENTIFIED"
        if record["export_calls"]
        else "NO_DIRECT_EXPORTS"
    )

    records.append(record)

package = {
    "source": str(SRC),
    "destination": str(OUT),
    "catalog_columns": list(catalog.columns),
    "catalog_rows": len(catalog),
    "protected_files": protected,
    "generators": records
}

package_path = OUT / "historical_regeneration_plan.json"

package_path.write_text(
    json.dumps(
        package,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

pd.DataFrame([
    {
        "generator": r["generator"],
        "path": r["path"],
        "path_definitions": len(r["path_definitions"]),
        "export_calls": len(r["export_calls"]),
        "status": r["status"]
    }
    for r in records
]).to_csv(
    OUT / "historical_generator_plan.csv",
    index=False,
    encoding="utf-8-sig"
)

assert all(
    Path(p).is_file() and sha(Path(p)) == digest
    for p, digest in protected.items()
)

print("=" * 65)
print("V7.51.9 - HISTORICAL REGENERATION PREPARATION")
print("=" * 65)
print("Protected original files:", len(protected))
print("Catalog rows:", len(catalog))
print("Historical generators resolved:", len(records))

for r in records:
    print(
        r["generator"],
        "| Paths:", len(r["path_definitions"]),
        "| Exports:", len(r["export_calls"]),
        "|", r["status"]
    )

print("-" * 65)
print("Original integrity: PASS")
print("Generators executed: 0")
print("Package:", package_path)
print("Output:", OUT)
print("=" * 65)
