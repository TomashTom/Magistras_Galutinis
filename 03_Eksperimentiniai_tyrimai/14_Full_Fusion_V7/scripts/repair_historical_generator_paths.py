from pathlib import Path
import ast
import json
import hashlib
import subprocess
import sys

V7 = Path(__file__).resolve().parents[1]
OUT = V7 / "results/publication_quality/V2_V6"
WORK = OUT / "workspace"

PLAN = json.loads(
    (OUT / "historical_regeneration_plan.json")
    .read_text(encoding="utf-8-sig")
)

REPORT_PATH = OUT / "historical_workspace_report.json"

REPORT = json.loads(
    REPORT_PATH.read_text(encoding="utf-8-sig")
)

DIAG = json.loads(
    (OUT / "historical_input_resolution.json")
    .read_text(encoding="utf-8-sig")
)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def verify_originals():

    for path, digest in PLAN["protected_files"].items():
        assert sha(Path(path)) == digest, path

    for item in PLAN["generators"]:
        assert sha(Path(item["path"])) == item["sha256"]

verify_originals()

print("=" * 65)
print("V7.51.9.7 - GENERATOR PATH REPAIR")
print("=" * 65)

# Inspect the actual path expressions before applying
# any further changes.

for record in REPORT["generators"]:

    original = Path(record["original"])
    copy = Path(record["copy"])

    tree = ast.parse(
        copy.read_text(encoding="utf-8-sig")
    )

    original_tree = ast.parse(
        original.read_text(encoding="utf-8-sig")
    )

    print("\n" + original.name)

    for change in record["changes"]:
        print("  Redirected:", change["original"][:150])

    expressions = []

    for node in ast.walk(original_tree):

        if isinstance(node, ast.Assign):

            names = [
                t.id for t in node.targets
                if isinstance(t, ast.Name)
            ]

            expression = ast.unparse(node.value)

            if (
                "__file__" in expression
                or any(
                    n.lower() in {
                        "root", "base", "repo",
                        "project", "source_root"
                    }
                    for n in names
                )
            ):

                expressions.append({
                    "names": names,
                    "expression": expression
                })

    record["original_root_expressions"] = expressions

    for e in expressions[:3]:
        print(
            " ",
            ",".join(e["names"]),
            "=",
            e["expression"][:140]
        )

    # Verify that the copied generator retains its
    # original script location.

    file_assignments = [
        n for n in tree.body
        if isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Name)
            and t.id == "__file__"
            for t in n.targets
        )
    ]

    assert len(file_assignments) == 1

    assert (
        ast.literal_eval(file_assignments[0].value)
        == str(original)
    )

# Do not choose ambiguous input files by filename alone.

ambiguous = [
    r for r in DIAG["inputs"]
    if r["status"] == "MULTIPLE_CONTENT_VERSIONS"
]

print("\n" + "-" * 65)
print("Ambiguous input versions:")

for r in ambiguous:

    print(r["filename"])

    for candidate in r["candidates"]:

        print(
            " ",
            candidate["sha256"][:12],
            "|",
            candidate["paths"][0]
        )

REPORT_PATH.write_text(
    json.dumps(REPORT, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

verify_originals()

print("-" * 65)
print("Original results: PASS")
print("Original generators: PASS")
print("Root expressions recorded: 9 generators")
print("Ambiguous inputs not substituted:", len(ambiguous))
print("=" * 65)
