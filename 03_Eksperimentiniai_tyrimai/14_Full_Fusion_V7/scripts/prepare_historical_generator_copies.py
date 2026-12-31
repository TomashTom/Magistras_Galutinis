from pathlib import Path
import ast
import json
import hashlib
import pandas as pd

V7 = Path(__file__).resolve().parents[1]
OUT = V7 / "results/publication_quality/V2_V6"
PLAN = OUT / "historical_regeneration_plan.json"
COPIES = OUT / "generators"

COPIES.mkdir(parents=True, exist_ok=True)

plan = json.loads(PLAN.read_text(encoding="utf-8-sig"))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

EXCLUDED = {
    "find_original_v2_results.py",
    "generate_final_scientific_catalog.py"
}

records = []

for item in plan["generators"]:

    source = Path(item["path"])
    name = source.name

    assert sha(source) == item["sha256"]

    if name in EXCLUDED:
        records.append({
            "generator": name,
            "status": "DEFERRED_HELPER"
        })
        continue

    tree = ast.parse(
        source.read_text(encoding="utf-8-sig")
    )

    destination = OUT / "generated" / source.stem

    candidates = []

    for node in tree.body:

        if not isinstance(node, ast.Assign):
            continue

        for target in node.targets:

            if not isinstance(target, ast.Name):
                continue

            key = target.id.upper()

            if key in {
                "OUT",
                "OUT_DIR",
                "OUTPUT_DIR",
                "OUTPUT_ROOT",
                "OUT_ROOT",
                "OUTPUT",
                "RESULTS_OUT",
                "FINAL_OUT"
            }:

                candidates.append((target.id, node))

    record = {
        "generator": name,
        "original_path": str(source),
        "destination": str(destination),
        "output_candidates": [
            {
                "name": key,
                "expression": ast.unparse(node.value)
            }
            for key, node in candidates
        ]
    }

    if len(candidates) != 1:

        record["status"] = "OUTPUT_REVIEW_REQUIRED"

        records.append(record)
        continue

    key, node = candidates[0]

    node.value = ast.Call(
        func=ast.Name(id="Path", ctx=ast.Load()),
        args=[ast.Constant(str(destination))],
        keywords=[]
    )

    # Preserve the original __file__ location for
    # relative input path calculations.

    insertion = 0

    for i, statement in enumerate(tree.body):

        if (
            isinstance(statement, ast.ImportFrom)
            and statement.module == "__future__"
        ):
            insertion = i + 1

        elif (
            i == 0
            and isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
            and isinstance(statement.value.value, str)
        ):
            insertion = 1

    tree.body.insert(
        insertion,
        ast.Assign(
            targets=[
                ast.Name(
                    id="__file__",
                    ctx=ast.Store()
                )
            ],
            value=ast.Constant(str(source))
        )
    )

    ast.fix_missing_locations(tree)

    generated = ast.unparse(tree)

    compile(generated, name, "exec")

    copy = COPIES / name

    copy.write_text(
        generated,
        encoding="utf-8"
    )

    record.update({
        "status": "COPY_PREPARED",
        "redirected_variable": key,
        "copy_path": str(copy),
        "copy_sha256": sha(copy)
    })

    records.append(record)

# Verify original generators and scientific results.

for item in plan["generators"]:

    assert sha(Path(item["path"])) == item["sha256"]

for path, digest in plan["protected_files"].items():

    assert Path(path).is_file()
    assert sha(Path(path)) == digest

report = {
    "generators": records,
    "original_integrity": "PASS",
    "generators_executed": 0
}

(OUT / "historical_generator_copies.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

pd.DataFrame(records).to_csv(
    OUT / "historical_generator_copies.csv",
    index=False,
    encoding="utf-8-sig"
)

print("=" * 65)
print("V7.51.9.1 - HISTORICAL GENERATOR COPIES")
print("=" * 65)

for r in records:

    print(
        r["generator"],
        "|", r["status"],
        "|", r.get("redirected_variable", "-")
    )

    if r["status"] == "OUTPUT_REVIEW_REQUIRED":

        for c in r["output_candidates"]:

            print(
                "  ",
                c["name"],
                "=",
                c["expression"][:120]
            )

print("-" * 65)

for status in [
    "COPY_PREPARED",
    "OUTPUT_REVIEW_REQUIRED",
    "DEFERRED_HELPER"
]:

    print(
        status + ":",
        sum(r["status"] == status for r in records)
    )

print("Original generators: PASS")
print("Original scientific files: PASS")
print("Generators executed: 0")
print("Output:", OUT)
print("=" * 65)
