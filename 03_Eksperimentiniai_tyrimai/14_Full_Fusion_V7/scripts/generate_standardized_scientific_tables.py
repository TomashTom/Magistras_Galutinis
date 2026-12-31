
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
import hashlib
import json

V7 = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas/Full_Fusion_V7_Experimental'))
FINAL = Path(str(_V7_HISTORY))

TERM = V7 / "results/scientific_terminology/universal/final"
OUT = V7 / "results/standardized_scientific_results"
OUT.mkdir(parents=True, exist_ok=True)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

report = read_json(TERM / "final_report.json")

assert report["status"] == "PRESENTATION_REGISTRY_COMPLETE"

for name, digest in report["artifacts"].items():
    assert sha(TERM / name) == digest, name

lock = V7 / "results/final_method_selection/full_fusion_v7_final_method_lock.json"

assert sha(lock) == report["final_method_lock_sha256"]

print("=" * 70)
print("V7.51.6 - STANDARDIZED SCIENTIFIC TABLES")
print("=" * 70)
print("Terminology registry integrity: PASS")
print("Final V7 method lock: PASS")

registry = pd.read_csv(
    TERM / "terminology_registry.csv",
    dtype=str
).fillna("")

assert len(registry) == 1469

keys = [
    "scope", "source_table",
    "field", "technical_id"
]

assert not registry.duplicated(keys).any()

# =====================================================
# 1. CONTEXTUAL TERMINOLOGY INDEX
# =====================================================

INDEX = defaultdict(dict)

for row in registry.to_dict("records"):

    key = (
        row["scope"],
        row["source_table"],
        row["field"]
    )

    INDEX[key][row["technical_id"]] = row

sources = {
    "V2_V6": FINAL / "results/final_scientific_results",
    "V7": V7 / "results/final_scientific_results"
}

# =====================================================
# 2. SCIENTIFIC COLUMN HEADINGS
# =====================================================

HEADERS = {
    "method": ("Metodas", "Method"),
    "model": ("Modelis", "Model"),
    "model_id": ("Modelis", "Model"),
    "candidate": ("Kandidatas", "Candidate"),
    "dataset": ("Duomenu rinkinys", "Dataset"),
    "cohort": ("Tyrimo imtis", "Cohort"),
    "source": ("Duomenu saltinis", "Data source"),
    "family": ("Metodu grupe", "Method family"),
    "variant": ("Variantas", "Variant"),
    "metric": ("Rodiklis", "Metric"),
    "reference": ("Palyginamasis metodas", "Reference method"),
    "accuracy": ("Tikslumas", "Accuracy"),
    "balanced_accuracy": ("Subalansuotas tikslumas", "Balanced accuracy"),
    "sensitivity": ("Jautrumas", "Sensitivity"),
    "specificity": ("Specifiskumas", "Specificity"),
    "precision": ("Preciziskumas", "Precision"),
    "recall": ("Jautrumas", "Recall"),
    "f1": ("F1", "F1"),
    "f1_score": ("F1", "F1"),
    "roc_auc": ("ROC-AUC", "ROC-AUC"),
    "pr_auc": ("PR-AUC", "PR-AUC"),
    "brier": ("Brier rodiklis", "Brier score"),
    "iou": ("IoU", "IoU"),
    "dice": ("Dice", "Dice"),
    "tp": ("TP", "TP"),
    "tn": ("TN", "TN"),
    "fp": ("FP", "FP"),
    "fn": ("FN", "FN"),
    "threshold": ("Slenkstis", "Threshold"),
    "n": ("Atveju skaicius", "Number of cases"),
    "positive": ("Teigiami atvejai", "Positive cases"),
    "negative": ("Neigiami atvejai", "Negative cases"),
    "e2e_accuracy": ("Visos grandines tikslumas", "End-to-end accuracy"),
    "e2e_balanced_accuracy": (
        "Visos grandines subalansuotas tikslumas",
        "End-to-end balanced accuracy"
    ),
    "e2e_macro_f1": (
        "Visos grandines macro-F1",
        "End-to-end macro-F1"
    ),
    "positive_e2e": (
        "Teigiamu atveju visos grandines tikslumas",
        "Positive-case end-to-end accuracy"
    ),
    "conditional_zone_accuracy": (
        "Saliginis zonos tikslumas",
        "Conditional zone accuracy"
    ),
    "feature_set": ("Pozymiu rinkinys", "Feature set"),
    "algorithm": ("Algoritmas", "Algorithm"),
    "scenario": ("Scenarijus", "Scenario"),
    "subset": ("Poimis", "Subset"),
    "endpoint": ("Vertinimo kriterijus", "Endpoint"),
    "rank": ("Vieta", "Rank")
}

# Lithuanian spelling.
LT_FIX = {
    "Duomenu rinkinys": "Duomenų rinkinys",
    "Duomenu saltinis": "Duomenų šaltinis",
    "Metodu grupe": "Metodų grupė",
    "Specifiskumas": "Specifiškumas",
    "Preciziskumas": "Preciziškumas",
    "Slenkstis": "Slenkstis",
    "Atveju skaicius": "Atvejų skaičius",
    "Visos grandines tikslumas": "Visos grandinės tikslumas",
    "Visos grandines subalansuotas tikslumas":
        "Visos grandinės subalansuotas tikslumas",
    "Visos grandines macro-F1": "Visos grandinės macro-F1",
    "Teigiamu atveju visos grandines tikslumas":
        "Teigiamų atvejų visos grandinės tikslumas",
    "Saliginis zonos tikslumas": "Sąlyginis zonos tikslumas",
    "Pozymiu rinkinys": "Požymių rinkinys",
    "Poimis": "Poimtis"
}

def heading(column, lang):

    pair = HEADERS.get(column.lower())

    if pair is None:
        return column

    value = pair[0 if lang == "LT" else 1]

    return LT_FIX.get(value, value) if lang == "LT" else value

# =====================================================
# 3. LOCATE EXACT SOURCE TABLES
# =====================================================

files = defaultdict(list)

for scope, root in sources.items():

    assert root.exists(), root

    for p in root.rglob("*.csv"):

        key = (scope, f"{p.parent.name}/{p.name}")

        files[key].append(p)

requested = sorted(set(
    zip(registry.scope, registry.source_table)
))

catalog = []
issues = []
changes = Counter()
unknown_headers = Counter()
original_hashes = {}

# =====================================================
# 4. TRANSLATE PRESENTATION COPIES
# =====================================================

for scope, table in requested:

    candidates = files.get((scope, table), [])

    if len(candidates) != 1:

        issues.append({
            "scope": scope,
            "source_table": table,
            "issue": "MISSING_OR_AMBIGUOUS_SOURCE",
            "details": str(len(candidates))
        })

        continue

    path = candidates[0]
    original_hashes[path] = sha(path)

    original = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )

    fields = {
        field: mapping
        for (sc, tb, field), mapping in INDEX.items()
        if sc == scope and tb == table
    }

    for lang in ("LT", "EN"):

        translated = original.copy(deep=True)
        changed_cells = 0

        for field, mapping in fields.items():

            if field not in original.columns:

                issues.append({
                    "scope": scope,
                    "source_table": table,
                    "issue": "MISSING_FIELD",
                    "details": field
                })

                continue

            replacements = {
                k: v[f"name_{lang.lower()}"]
                for k, v in mapping.items()
            }

            # Preserve identity where different technical
            # identifiers receive the same display label.
            counts = Counter(replacements.values())

            replacements = {
                k: (
                    f"{v} [{k}]"
                    if counts[v] > 1
                    else v
                )
                for k, v in replacements.items()
            }

            for value in original[field].unique():

                if value and value not in replacements:

                    issues.append({
                        "scope": scope,
                        "source_table": table,
                        "issue": "UNREGISTERED_VALUE",
                        "details": f"{field}: {value}"
                    })

            translated[field] = original[field].map(
                lambda x: replacements.get(x, x)
            )

            changed_cells += int(
                (translated[field] != original[field]).sum()
            )

        # Every non-terminology column must remain identical.
        untouched = [
            c for c in original.columns
            if c not in fields
        ]

        assert translated[untouched].equals(
            original[untouched]
        )

        assert translated.shape == original.shape

        # Translate headings without introducing duplicates.
        headings = {
            c: heading(c, lang)
            for c in translated.columns
        }

        counts = Counter(headings.values())

        headings = {
            c: (
                f"{v} [{c}]"
                if counts[v] > 1
                else v
            )
            for c, v in headings.items()
        }

        for c in original.columns:

            if c.lower() not in HEADERS:
                unknown_headers[c] += 1

        translated = translated.rename(columns=headings)

        relative = path.relative_to(sources[scope])

        destination = (
            OUT / "tables" / scope / lang / relative
        )

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        translated.to_csv(
            destination,
            index=False,
            encoding="utf-8-sig"
        )

        # Verify saved CSV contents.
        saved = pd.read_csv(
            destination,
            dtype=str,
            keep_default_na=False
        )

        assert saved.equals(translated)

        restored = saved.rename(
            columns={v: k for k, v in headings.items()}
        )

        assert restored[untouched].equals(
            original[untouched]
        )

        changes[(scope, lang)] += changed_cells

        catalog.append({
            "scope": scope,
            "language": lang,
            "source_table": table,
            "source_path": str(path),
            "output_path": str(destination),
            "rows": len(original),
            "columns": len(original.columns),
            "changed_label_cells": changed_cells,
            "source_sha256": original_hashes[path],
            "output_sha256": sha(destination),
            "unchanged_columns_verified": True
        })

# =====================================================
# 5. SAVE AUDIT RESULTS
# =====================================================

catalog_df = pd.DataFrame(catalog)

catalog_df.to_csv(
    OUT / "standardized_table_catalog.csv",
    index=False,
    encoding="utf-8-sig"
)

issue_df = pd.DataFrame(
    issues,
    columns=[
        "scope", "source_table",
        "issue", "details"
    ]
).drop_duplicates()

issue_df.to_csv(
    OUT / "table_translation_issues.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    unknown_headers.most_common(),
    columns=["technical_header", "occurrences"]
).to_csv(
    OUT / "untranslated_column_headers.csv",
    index=False,
    encoding="utf-8-sig"
)

# =====================================================
# 6. ORIGINAL FILE INTEGRITY
# =====================================================

for path, digest in original_hashes.items():
    assert sha(path) == digest, path

for name, digest in report["artifacts"].items():
    assert sha(TERM / name) == digest, name

assert sha(lock) == report["final_method_lock_sha256"]

summary = {
    "status": (
        "STANDARDIZED_TABLES_GENERATED"
        if issue_df.empty
        else "STANDARDIZED_TABLES_GENERATED_WITH_ISSUES"
    ),
    "requested_tables": len(requested),
    "source_tables_processed": len(original_hashes),
    "translated_table_files": len(catalog),
    "issues": len(issue_df),
    "untranslated_unique_headers": len(unknown_headers),
    "original_results_modified": False,
    "original_source_hashes_verified": True,
    "non_terminology_columns_verified": True,
    "formula_semantics_verified": False,
    "figures_regenerated": False,
    "final_method_lock_sha256": sha(lock)
}

(OUT / "standardized_tables_report.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n[1] TABLE GENERATION")
print("Requested tables:", len(requested))
print("Source tables processed:", len(original_hashes))
print("LT/EN table files:", len(catalog))
print("Translation issues:", len(issue_df))

if not catalog_df.empty:
    print("\n[2] GENERATED TABLES")
    print(
        catalog_df.groupby(
            ["scope", "language"]
        ).size().to_string()
    )

print("\n[3] TRANSLATED LABEL CELLS")

for key, value in sorted(changes.items()):
    print(*key, ":", value)

print("\n[4] QUALITY CONTROL")
print("Untranslated unique headers:", len(unknown_headers))
print("Original source hashes: PASS")
print("Non-terminology columns: PASS")
print("Saved CSV regression: PASS")
print("Terminology registry: PASS")
print("Final V7 method lock: PASS")

if not issue_df.empty:
    print("\nISSUE SUMMARY:")
    print(issue_df.issue.value_counts().to_string())

print("\nOutput:", OUT)
print("=" * 70)
print(summary["status"])
print("=" * 70)
