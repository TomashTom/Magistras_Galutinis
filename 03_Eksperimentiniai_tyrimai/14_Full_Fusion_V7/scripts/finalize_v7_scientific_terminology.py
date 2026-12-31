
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
import pandas as pd
import json
import hashlib

V7 = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas/Full_Fusion_V7_Experimental'))
OUT = V7 / "results/scientific_terminology"

def read_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

print("=" * 70)
print("V7.51.5.4.4 - V7 SCIENTIFIC TERMINOLOGY")
print("=" * 70)

report = read_json(
    OUT / "contextual_extension_report.json"
)

for name, digest in report["artifacts"].items():
    assert sha(OUT / name) == digest, name

lock = V7 / "results/final_method_selection/full_fusion_v7_final_method_lock.json"

LOCK_SHA = report["final_method_lock_sha256"]

assert sha(lock) == LOCK_SHA

print("Extended registry integrity: PASS")
print("Final V7 method lock: PASS")

base = read_json(
    OUT / "scientific_terminology_registry_extended.json"
)

entries = {
    (e["context"], e["technical_id"]): dict(e)
    for e in base["entries"]
}

initial = len(entries)

def add(context, technical, lt, en, short=None,
        status="V7_PRESENTATION_TERM"):

    entries[(context, technical)] = {
        "context": context,
        "technical_id": technical,
        "name_lt": lt,
        "name_en": en,
        "abbreviation": short or technical,
        "plot_label_lt": short or lt,
        "plot_label_en": short or en,
        "status": status
    }

# 1. Mathematical method families

families = [
    ("ADAPTIVE",
     "Adaptyvusis derinimas",
     "Adaptive fusion"),

    ("ADDITIVE",
     "Adityvusis derinimas",
     "Additive fusion"),

    ("MULTIPLICATIVE",
     "Multiplikatyvusis derinimas",
     "Multiplicative fusion"),

    ("WEIGHTED",
     "Svertinis derinimas",
     "Weighted fusion"),

    ("LOG_ODDS",
     "Logaritminio šansų santykio derinimas",
     "Log-odds fusion"),

    ("ANATOMY_GUIDED",
     "Anatomine informacija pagrįstas derinimas",
     "Anatomy-guided fusion"),

    ("CAM_GUIDED",
     "Aktyvacijos žemėlapiais pagrįstas derinimas",
     "CAM-guided fusion"),

    ("BIDIRECTIONAL",
     "Dvikryptis derinimas",
     "Bidirectional fusion"),

    ("FULL_ADAPTIVE",
     "Visuminis adaptyvusis derinimas",
     "Full adaptive fusion"),

    ("RESCUE",
     "Diagnostinių sprendimų koregavimas",
     "Diagnostic decision rescue"),

    ("SUPPRESSION",
     "Diagnostinių sprendimų slopinimas",
     "Diagnostic decision suppression"),

    ("THRESHOLD",
     "Slenkstinis metodas",
     "Threshold-based method"),

    ("MIX_G_CONTROL",
     "Kontrolinis klasifikatorių ansamblis",
     "Control classifier ensemble")
]

for technical, lt, en in families:
    add(
        "v7_family", technical, lt, en,
        status="FAMILY_LABEL_NOT_FORMULA_DEFINITION"
    )

# 2. Complementarity analysis groups

oracle_groups = [
    ("ALL_METHODS",
     "Visi vertinami metodai",
     "All evaluated methods"),

    ("V7_CANDIDATES",
     "V7 metodų kandidatai",
     "V7 method candidates"),

    ("MIX_G_AND_K2",
     "MIX-G ir K2",
     "MIX-G and K2"),

    ("MIX_G_AND_K5",
     "MIX-G ir K5",
     "MIX-G and K5"),

    ("V6_AND_MIX_G",
     "V6 ir MIX-G",
     "V6 and MIX-G")
]

for technical, lt, en in oracle_groups:
    add("v7_family", technical, lt, en)

# 3. Evaluation endpoints

endpoints = [
    ("ALL",
     "Visi atvejai",
     "All cases"),

    ("ALL_E2E",
     "Visų atvejų galutinė klasifikacija",
     "All-case end-to-end classification"),

    ("NEGATIVE",
     "Neigiami atvejai",
     "Negative cases"),

    ("POSITIVE",
     "Teigiami atvejai",
     "Positive cases"),

    ("POSITIVE_E2E",
     "Teigiamų atvejų galutinė klasifikacija",
     "Positive-case end-to-end classification")
]

for technical, lt, en in endpoints:
    add("v7_endpoint", technical, lt, en)

# 4. Priority scenarios

scenarios = [
    ("DIAGNOSTIC_BALANCE",
     "Diagnostinių rodiklių pusiausvyra",
     "Diagnostic balance"),

    ("EQUAL",
     "Vienodi kriterijų svoriai",
     "Equal criterion weights"),

    ("FRACTURE_SAFETY",
     "Lūžių nepraleidimo prioritetas",
     "Fracture detection safety priority"),

    ("FULL_SYSTEM",
     "Visos sistemos veiksmingumo prioritetas",
     "Full-system performance priority")
]

for technical, lt, en in scenarios:
    add("v7_scenario", technical, lt, en)

# 5. Statistical analysis subsets

subsets = [
    ("ALL_AVAILABLE_GROUPS",
     "Visos prieinamos grupės",
     "All available groups"),

    ("KNOWN_PATIENTS_ONLY",
     "Atvejai su žinomais pacientų identifikatoriais",
     "Cases with known patient identifiers"),

    ("UNKNOWN_ID_ONLY",
     "Atvejai be žinomų pacientų identifikatorių",
     "Cases without known patient identifiers"),

    ("MURA_ONLY",
     "Tik MURA duomenys",
     "MURA-only data")
]

for technical, lt, en in subsets:
    add("v7_subset", technical, lt, en)

for source in [
    "BoneFract", "FracAtlas", "MURA",
    "Mendeley", "PediaSHF"
]:
    add(
        "v7_subset",
        "SOURCE_" + source,
        source + " duomenys",
        source + " data",
        source
    )

for dataset in [
    "TEST1016", "TEST212", "TEST289",
    "TEST501", "TEST515"
]:
    original = entries[("dataset", dataset)]

    add(
        "v7_subset",
        dataset,
        original["name_lt"],
        original["name_en"],
        dataset
    )

# 6. Control method alias

original = entries[
    ("diagnostic_candidate", "CONTROL_MIX_G")
]

add(
    "diagnostic_candidate",
    "MIX_G",
    original["name_lt"],
    original["name_en"],
    "MIX-G",
    "CONTEXTUAL_ALIAS"
)

# 7. Audit V7 contextual coverage

audit = pd.read_csv(
    OUT / "contextual_terminology_audit.csv"
).fillna("")

pending_before = int(
    (
        audit.scope.eq("V7")
        & audit.status.eq("SEMANTIC_REVIEW_REQUIRED")
    ).sum()
)

field_map = {
    "family": "v7_family",
    "endpoint": "v7_endpoint",
    "scenario": "v7_scenario",
    "subset": "v7_subset",
    "cohort": "v7_subset",
    "candidate": "diagnostic_candidate",
    "method": "diagnostic_candidate",
    "method_a": "diagnostic_candidate",
    "method_b": "diagnostic_candidate",
    "reference": "diagnostic_candidate"
}

for idx, row in audit.iterrows():

    if row["scope"] != "V7":
        continue

    if row["status"] != "SEMANTIC_REVIEW_REQUIRED":
        continue

    context = field_map.get(row["field"], "")

    key = (context, row["technical_id"])

    if key in entries:

        audit.at[idx, "registry_context"] = context
        audit.at[idx, "status"] = "CONTEXTUAL_MATCH"

v7_audit = audit[audit.scope.eq("V7")]

v7_pending = v7_audit[
    v7_audit.status.eq("SEMANTIC_REVIEW_REQUIRED")
]

# 8. Save new registry without modifying previous versions

df = pd.DataFrame(entries.values())

assert not df.duplicated(
    ["context", "technical_id"]
).any()

registry = {
    **base,
    "registry_version": "1.2-v7-coverage",
    "entries": list(entries.values()),
    "v7_curated_label_coverage_complete": v7_pending.empty,
    "v7_formula_semantics_verified": False,
    "full_historical_coverage_verified": False,
    "semantic_review_completed": False
}

json_path = OUT / "scientific_terminology_registry_v7.json"
csv_path = OUT / "scientific_terminology_registry_v7.csv"
audit_path = OUT / "contextual_terminology_audit_v7.csv"
pending_path = OUT / "historical_semantic_review_remaining.csv"

json_path.write_text(
    json.dumps(registry, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

df.to_csv(csv_path, index=False, encoding="utf-8-sig")

audit.to_csv(
    audit_path, index=False, encoding="utf-8-sig"
)

audit[
    audit.status.eq("SEMANTIC_REVIEW_REQUIRED")
].to_csv(
    pending_path, index=False, encoding="utf-8-sig"
)

assert sha(lock) == LOCK_SHA

result = {
    "status": (
        "V7_CURATED_LABEL_COVERAGE_COMPLETE"
        if v7_pending.empty
        else "V7_LABEL_REVIEW_REQUIRED"
    ),
    "registry_entries": len(df),
    "new_entries": len(df) - initial,
    "v7_contextual_records": len(v7_audit),
    "v7_pending_before": pending_before,
    "v7_pending_after": len(v7_pending),
    "historical_pending": int(
        (
            audit.scope.eq("V2_V6")
            & audit.status.eq("SEMANTIC_REVIEW_REQUIRED")
        ).sum()
    ),
    "formula_semantics_verified": False,
    "full_historical_coverage_verified": False,
    "source_files_modified": False,
    "final_method_lock_sha256": LOCK_SHA,
    "artifacts": {
        p.name: sha(p)
        for p in [
            json_path, csv_path,
            audit_path, pending_path
        ]
    }
}

(OUT / "v7_terminology_coverage_report.json").write_text(
    json.dumps(result, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n[1] REGISTRY")
print("Previous entries:", initial)
print("Current entries:", len(df))
print("New entries:", len(df) - initial)

print("\n[2] V7 COVERAGE")
print("Contextual records:", len(v7_audit))
print("Pending before:", pending_before)
print("Pending after:", len(v7_pending))

if not v7_pending.empty:
    print(
        v7_pending[
            ["field", "technical_id"]
        ].head(10).to_string(index=False)
    )

print("\n[3] FULL PROJECT COVERAGE")
print(
    audit.groupby(
        ["scope", "status"]
    ).size().to_string()
)

print("\n" + "=" * 70)
print(result["status"])
print("FORMULA SEMANTICS REVIEW PENDING")
print("ORIGINAL RESULTS AND MODELS UNCHANGED")
print("FINAL V7 METHOD LOCK PRESERVED")
print("=" * 70)
