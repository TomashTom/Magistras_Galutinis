from pathlib import Path
import hashlib
import json
import shutil
import sys

FINAL = Path(__file__).resolve().parents[1]

if len(sys.argv) != 2:
    raise SystemExit(
        "Usage: python restore_experiment_workspace.py OUTPUT_DIRECTORY"
    )

OUT = Path(sys.argv[1]).resolve()

if OUT.exists():
    raise SystemExit("Use a new empty workspace path.")

allowed_output = (FINAL / "results/reproduction").resolve()

if OUT.is_relative_to(FINAL) and (
    OUT == allowed_output
    or not OUT.is_relative_to(allowed_output)
):
    raise SystemExit(
        "Use results/reproduction/NEW_DIRECTORY "
        "or a workspace outside the repository."
    )

registry = json.loads(
    (FINAL / "00_Darbo_eiga/v7_consolidation_registry.json")
    .read_text(encoding="utf-8-sig")
)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

plan = []

for item in registry["files"]:

    source = (
        FINAL / item.get("restoration_source", item["destination"])
    ).resolve()
    target = (OUT / item["source"]).resolve()

    if not source.is_relative_to(FINAL):
        raise ValueError(source)

    if not target.is_relative_to(OUT):
        raise ValueError(target)

    if sha(source) != item["sha256"]:
        raise ValueError(f"Integrity mismatch: {source}")

    plan.append((source, target, item["sha256"]))

if len({p[1] for p in plan}) != len(plan):
    raise ValueError("Duplicate restoration targets")

OUT.mkdir(parents=True)

for source, target, digest in plan:

    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)

    if sha(target) != digest:
        raise ValueError(target)

print("RESTORED FILES:", len(plan))
print("SHA256 VERIFICATION: PASS")
print("WORKSPACE:", OUT)
print("ADDITIONAL DATA AND MODEL DEPENDENCIES REQUIRED")
