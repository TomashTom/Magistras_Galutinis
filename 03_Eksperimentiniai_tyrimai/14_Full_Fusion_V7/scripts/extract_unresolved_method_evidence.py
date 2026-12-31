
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
from collections import defaultdict, Counter
import pandas as pd
import json
import hashlib
import re
import time

START = time.perf_counter()

ROOT = Path(str(_V7_ROOT))
FINAL = Path(str(_V7_HISTORY))
P = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"
V7 = P / "Full_Fusion_V7_Experimental"

OUT = V7 / "results/scientific_terminology/universal"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

print("=" * 70)
print("V7.51.5.4.6 - AUTOMATIC METHOD EVIDENCE EXTRACTION")
print("=" * 70)

report = read_json(OUT / "coverage_report.json")

for name, digest in report["artifacts"].items():
    assert sha(OUT / name) == digest, name

lock = V7 / "results/final_method_selection/full_fusion_v7_final_method_lock.json"

assert sha(lock) == report["final_method_lock_sha256"]

print("Universal registry integrity: PASS")
print("Final V7 method lock: PASS")

pending = pd.read_csv(
    OUT / "unresolved_identifiers.csv",
    dtype=str
).fillna("")

ids = sorted(set(pending.technical_id))

print("Identifiers requiring review:", len(ids))

# ============================================================
# 1. SOURCE FILE SELECTION
# ============================================================

excluded = {
    ".venv", "venv", ".git",
    "__pycache__", "node_modules",
    "scientific_terminology",
    "test1016_inference",
    "primary108_inference",
    "datasets", "weights",
    "checkpoints", "images", "labels"
}

roots = [
    ROOT / "scripts",
    P / "scripts",
    V7 / "scripts",
    P / "results",
    V7 / "results",
    FINAL / "reproduce"
]

files = set()

for base in roots:

    if not base.exists():
        continue

    for path in base.rglob("*"):

        if not path.is_file():
            continue

        if any(part.lower() in excluded for part in path.parts):
            continue

        if path.suffix.lower() not in {
            ".py", ".json", ".yaml", ".yml"
        }:
            continue

        if path.stat().st_size > 5_000_000:
            continue

        if path.name.startswith((
            "extract_unresolved_method_evidence",
            "generate_universal_scientific_terminology",
            "finalize_v7_scientific_terminology",
            "extend_scientific_terminology_registry",
            "build_scientific_terminology_registry"
        )):
            continue

        files.add(path.resolve())

files = sorted(files)

print("Candidate source files:", len(files))

# ============================================================
# 2. EXACT IDENTIFIER SEARCH
# ============================================================

patterns = [
    re.escape(x)
    for x in sorted(ids, key=len, reverse=True)
    if x
]

matcher = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    + "|".join(patterns)
    + r")(?![A-Za-z0-9_])"
)

evidence = defaultdict(list)
read_errors = []
matched_files = set()

def score_match(path, line, technical):

    score = 0

    if path.suffix == ".py":
        score += 20

    if path.suffix in {".json", ".yaml", ".yml"}:
        score += 10

    if "config" in path.stem.lower():
        score += 15

    if "final_component" in path.parts:
        score += 10

    if re.search(
        r"""["']""" + re.escape(technical)
        + r"""["']\s*:""",
        line
    ):
        score += 30

    if re.search(
        r"weight|fusion|strategy|algorithm|threshold|model",
        line,
        re.IGNORECASE
    ):
        score += 5

    if len(line) > 2000:
        score -= 20

    return score

for path in files:

    try:
        lines = path.read_text(
            encoding="utf-8-sig"
        ).splitlines()

    except Exception as exc:

        read_errors.append({
            "path": str(path),
            "error": str(exc)
        })

        continue

    for idx, line in enumerate(lines):

        matches = set(matcher.findall(line))

        if not matches:
            continue

        matched_files.add(str(path))

        for technical in matches:

            lo = max(0, idx - 4)
            hi = min(len(lines), idx + 7)

            snippet = "\n".join(
                f"{i + 1}: {lines[i][:700]}"
                for i in range(lo, hi)
            )

            item = {
                "technical_id": technical,
                "source_file": str(path),
                "line": idx + 1,
                "source_type": path.suffix,
                "score": score_match(
                    path, line, technical
                ),
                "snippet": snippet
            }

            evidence[technical].append(item)

            # Keep only the strongest matches.
            if len(evidence[technical]) > 24:

                evidence[technical] = sorted(
                    evidence[technical],
                    key=lambda x: (
                        -x["score"],
                        x["source_file"],
                        x["line"]
                    )
                )[:12]

# ============================================================
# 3. BUILD CONTEXTUAL REVIEW PACKAGE
# ============================================================

records = []

for technical in ids:

    contexts = pending[
        pending.technical_id.eq(technical)
    ][[
        "scope", "source_table",
        "field", "registry_context"
    ]].drop_duplicates().to_dict("records")

    matches = sorted(
        evidence.get(technical, []),
        key=lambda x: (
            -x["score"],
            x["source_file"],
            x["line"]
        )
    )[:6]

    records.append({
        "technical_id": technical,
        "contexts": contexts,
        "evidence_found": bool(matches),
        "semantic_status": "REVIEW_REQUIRED",
        "source_evidence": matches
    })

found = [
    x for x in records
    if x["evidence_found"]
]

missing = [
    x for x in records
    if not x["evidence_found"]
]

package = {
    "status": "METHOD_EVIDENCE_EXTRACTED",
    "identifiers": len(ids),
    "identifiers_with_evidence": len(found),
    "identifiers_without_evidence": len(missing),
    "semantic_review_completed": False,
    "records": records
}

package_path = OUT / "unresolved_method_evidence.json"

package_path.write_text(
    json.dumps(
        package,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

pd.DataFrame([
    {
        "technical_id": x["technical_id"],
        "contexts": len(x["contexts"]),
        "evidence_matches": len(x["source_evidence"]),
        "evidence_found": x["evidence_found"]
    }
    for x in records
]).to_csv(
    OUT / "method_evidence_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 4. FINAL INTEGRITY
# ============================================================

assert sha(lock) == report["final_method_lock_sha256"]

for name, digest in report["artifacts"].items():
    assert sha(OUT / name) == digest, name

result = {
    "status": "METHOD_EVIDENCE_EXTRACTION_COMPLETE",
    "source_files_inspected": len(files),
    "source_files_with_matches": len(matched_files),
    "identifiers": len(ids),
    "identifiers_with_evidence": len(found),
    "identifiers_without_evidence": len(missing),
    "read_errors": read_errors,
    "semantic_review_completed": False,
    "original_results_modified": False,
    "package_sha256": sha(package_path)
}

(OUT / "method_evidence_report.json").write_text(
    json.dumps(result, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n[1] EVIDENCE EXTRACTION")
print("Source files inspected:", len(files))
print("Source files with matches:", len(matched_files))
print("Identifiers:", len(ids))
print("Identifiers with evidence:", len(found))
print("Identifiers without evidence:", len(missing))
print("Read errors:", len(read_errors))

print("\n[2] EVIDENCE COVERAGE")
print(
    "Evidence coverage: {:.2f}%".format(
        100 * len(found) / max(len(ids), 1)
    )
)

print("Package size MiB:",
      round(package_path.stat().st_size / 1024**2, 2))

print("Elapsed seconds:",
      round(time.perf_counter() - START, 2))

print("\n[3] SAVED PACKAGE")
print(package_path)

print("\n" + "=" * 70)
print("METHOD EVIDENCE EXTRACTION COMPLETE")
print("SEMANTIC REVIEW REQUIRED")
print("ORIGINAL RESULTS AND MODELS UNCHANGED")
print("FINAL V7 METHOD LOCK PRESERVED")
print("=" * 70)
