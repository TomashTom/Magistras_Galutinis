from pathlib import Path
import pandas as pd
import hashlib
import shutil
import json
from datetime import datetime

ROOT = Path.cwd()
P = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"
F = ROOT / "Magistras_Galutinis"

R = P / "results/fusion_v6"
BASE = P / "results/original_vs_fusion_v6"
TEST = R / "final_test_evaluation"
C = TEST / "TEST1016/component_analysis"

METHOD = "04_Pasiulytas_metodas"
EVALUATION = "05_End_to_End_vertinimas"

assert (F / METHOD).is_dir()
assert (F / EVALUATION).is_dir()

print("=" * 70)
print("MAGISTRAS_GALUTINIS - METHOD AND EVALUATION")
print("=" * 70)

# ============================================================
# 1. SAFE COPY AND INTEGRITY
# ============================================================

records = []
missing = []
conflicts = []
skipped = []
processed = set()

ALLOWED = {
    ".csv", ".json", ".yaml", ".yml",
    ".txt", ".md", ".py", ".png",
    ".pdf", ".svg", ".webp", ".xlsx",
    ".tsv", ".npz"
}

MAX_BYTES = 100 * 1024 * 1024

def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def copy_file(source, section, category):

    source = Path(source)

    if not source.is_file():

        missing.append({
            "section": section,
            "category": category,
            "source": str(source)
        })

        return

    if source.suffix.lower() not in ALLOWED:
        return

    if source.is_relative_to(F):
        return

    key = (str(source), section, category)

    if key in processed:
        return

    processed.add(key)

    if source.stat().st_size > MAX_BYTES:

        skipped.append({
            "section": section,
            "category": category,
            "source": str(source),
            "reason": "SIZE_LIMIT"
        })

        return

    if source.is_relative_to(P):

        generation = "NEW"
        relative = source.relative_to(P)

    elif source.is_relative_to(ROOT):

        generation = "OLD"
        relative = source.relative_to(ROOT)

    else:
        return

    target = (
        F / section / category
        / generation / relative
    )

    target.parent.mkdir(
        parents=True, exist_ok=True
    )

    source_hash = sha256(source)

    if target.exists():

        if sha256(target) != source_hash:

            conflicts.append({
                "source": str(source),
                "destination": str(target)
            })

            return

        status = "ALREADY_VERIFIED"

    else:

        shutil.copy2(source, target)

        assert sha256(target) == source_hash

        status = "COPIED"

    records.append({
        "section": section,
        "category": category,
        "generation": generation,
        "source": str(source.relative_to(ROOT)),
        "destination": str(target.relative_to(F)),
        "sha256": source_hash,
        "size_bytes": source.stat().st_size,
        "status": status
    })


def collect(folder, section, category,
            terms=None, include_npz=False):

    folder = Path(folder)

    if not folder.exists():

        missing.append({
            "section": section,
            "category": category,
            "source": str(folder)
        })

        return

    paths = (
        [folder] if folder.is_file()
        else folder.rglob("*")
    )

    for path in paths:

        if not path.is_file():
            continue

        rel = (
            path.relative_to(folder)
            if folder.is_dir()
            else Path(path.name)
        )

        parts = [x.lower() for x in rel.parts]

        if any(x in parts for x in [
            "images", "labels", "masks",
            "weights", "checkpoints",
            "cache", "caches", "__pycache__",
            "visual_error_analysis",
            "component_analysis"
        ]):
            continue

        if (
            path.suffix.lower() == ".npz"
            and not include_npz
        ):
            continue

        if terms and not any(
            t.lower() in path.name.lower()
            for t in terms
        ):
            continue

        copy_file(path, section, category)


# ============================================================
# 2. FROZEN SYSTEM INTEGRITY
# ============================================================

expected_hashes = {
    R / "final_component/fusion_v6_FROZEN.json":
        "8f3071e3c20c5986842101ad81cd50c7d3102152d73abb6ad9c2adc6422937d1",

    R / "final_component/fusion_v6_config.json":
        "7dc52f5eac67b828adc1a1645bf71869c058cf982e41c3a48c4161b0d8adbdd4",

    P / "fusion_v6_final.py":
        "c6ff71c1ec4406bba33656aa8e580fbdbb0a5dc5b31ec0b2bc98300f6af59a10"
}

integrity = []

for path, expected in expected_hashes.items():

    assert path.is_file(), f"Missing: {path}"

    actual = sha256(path)

    integrity.append({
        "file": str(path.relative_to(ROOT)),
        "expected_sha256": expected,
        "actual_sha256": actual,
        "verified": actual == expected
    })

    assert actual == expected, (
        f"FROZEN FILE HASH MISMATCH: {path}"
    )

pd.DataFrame(integrity).to_csv(
    F / METHOD / "07_Galutine_konfiguracija"
    / "frozen_integrity_verification.csv",
    index=False
)

print("[1/10] Frozen system integrity: 3/3 PASS")

# ============================================================
# 3. FINAL CONFIGURATION
# ============================================================

collect(
    R / "final_component",
    METHOD,
    "07_Galutine_konfiguracija"
)

copy_file(
    P / "fusion_v6_final.py",
    METHOD,
    "09_Programinis_kodas"
)

copy_file(
    BASE / "final_comparison/tables"
    / "architecture_comparison.csv",
    METHOD,
    "01_Architektura"
)

print("[2/10] Final configuration collected")

# ============================================================
# 4. COMPONENT CONFIGURATIONS
# ============================================================

component_categories = {
    "classifier": "02_Klasifikavimo_komponentas",
    "classification": "02_Klasifikavimo_komponentas",
    "detector": "03_Lokalizavimo_komponentas",
    "gradcam": "04_GradCAM_komponentas",
    "anatomy": "05_Anatomijos_komponentas"
}

config_terms = [
    "config", "frozen", "registry",
    "selection", "threshold", "weight",
    "final_component", "method_summary",
    "report"
]

for folder in (P / "results").iterdir():

    if not folder.is_dir():
        continue

    name = folder.name.lower()

    if "mix" not in name:
        continue

    for prefix, category in component_categories.items():

        if name.startswith(prefix):

            collect(
                folder,
                METHOD,
                category,
                config_terms
            )

            break

for folder in R.iterdir():

    if not folder.is_dir():
        continue

    name = folder.name.lower()

    if name == "final_test_evaluation":
        continue

    for prefix, category in component_categories.items():

        if prefix in name:

            collect(
                folder,
                METHOD,
                category,
                config_terms
            )

            break

print("[3/10] Component configurations collected")

# ============================================================
# 5. ZONE FUSION AND SOURCE CODE
# ============================================================

for name in [
    "final_zone_features",
    "final_zone_evaluation",
    "final_zone_statistics"
]:

    collect(
        R / name,
        METHOD,
        "06_Zonu_derinimo_algoritmas",
        [
            "registry", "summary",
            "config", "report",
            "method", "ablation"
        ]
    )

for name in [
    "build_final_zone_fusion_features.py",
    "evaluate_final_fusion_v6_zones.py"
]:

    copy_file(
        P / name,
        METHOD,
        "06_Zonu_derinimo_algoritmas"
    )

script_terms = [
    "fusion_v6",
    "classifier_mix",
    "detector_mix",
    "gradcam_mix",
    "anatomy_mix",
    "zone_fusion"
]

script_paths = set(P.glob("*.py"))

for folder in [
    P / "scripts",
    P / "src"
]:

    if folder.exists():
        script_paths.update(folder.rglob("*.py"))

for path in sorted(script_paths):

    name = path.name.lower()

    if any(x in name for x in [
        "collect_final",
        "audit_original",
        "compare_original"
    ]):
        continue

    if any(x in name for x in script_terms):

        copy_file(
            path,
            METHOD,
            "09_Programinis_kodas"
        )

print("[4/10] Zone algorithms and source code collected")

# ============================================================
# 6. MODEL WEIGHT REGISTRY
# ============================================================

AUDIT = BASE / "training_exposure_audit"

for path in [
    AUDIT / "targeted_final_model_provenance"
    / "frozen_weight_hash_registry.csv",

    AUDIT / "model_provenance_audit"
    / "frozen_weight_references.csv",

    AUDIT / "supplementary_audit"
    / "frozen_model_path_evidence.csv"
]:

    copy_file(
        path,
        METHOD,
        "08_Modeliu_svoriu_registras"
    )

print("[5/10] Model weight references collected")

# ============================================================
# 7. END-TO-END EVALUATION
# ============================================================

test_categories = {
    "TEST212": "01_TEST212",
    "TEST289": "02_TEST289",
    "TEST501": "03_TEST501",
    "TEST515": "04_TEST515",
    "TEST514": "05_TEST514",
    "TEST1016": "06_TEST1016",
    "TEST1015": "07_TEST1015"
}

evaluation_terms = [
    "metrics", "summary", "report",
    "prediction", "manifest",
    "comparison", "confusion",
    "roc", "precision_recall",
    "statistics", "evaluation",
    "sensitivity", "bootstrap",
    "timing", "performance",
    "distribution", "registry",
    "integrity", "overlap"
]

found_test_folders = []

for name, category in test_categories.items():

    folder = TEST / name

    if folder.exists():

        collect(
            folder,
            EVALUATION,
            category,
            evaluation_terms
        )

        found_test_folders.append(name)

# TEST289 has a separate extension structure.

if (TEST / "TEST_EXTENSION").exists():

    collect(
        TEST / "TEST_EXTENSION",
        EVALUATION,
        "02_TEST289",
        evaluation_terms
    )

    if "TEST289" not in found_test_folders:
        found_test_folders.append("TEST289")

# Preserve the pooled per-image component table.

copy_file(
    C / "fusion_v6_test1016_components.csv",
    EVALUATION,
    "06_TEST1016"
)

# TEST501, TEST514 and TEST1015 may be represented
# inside combined evaluation outputs rather than
# separate physical directories.

for path in TEST.iterdir():

    if path.is_file():

        copy_file(
            path,
            EVALUATION,
            "08_Bendras_palyginimas"
        )

print(
    "[6/10] End-to-end evaluation collected |",
    len(found_test_folders),
    "physical test folders"
)

# ============================================================
# 8. COMPUTATION PERFORMANCE
# ============================================================

for folder in [
    TEST / "TEST1016",
    TEST / "TEST212",
    TEST / "TEST515",
    TEST / "TEST_EXTENSION",
    C
]:

    if folder.exists():

        collect(
            folder,
            EVALUATION,
            "09_Skaiciavimo_nasumas",
            [
                "timing", "runtime",
                "latency", "speed",
                "inference_time",
                "computation", "performance"
            ]
        )

copy_file(
    BASE / "final_comparison/tables"
    / "gradcam_accuracy_timing_reference.csv",
    EVALUATION,
    "09_Skaiciavimo_nasumas"
)

print("[7/10] Computation performance evidence collected")

# ============================================================
# 9. REFERENCE METRICS
# ============================================================

# Previously recorded frozen evaluation results.
# These are reference values for documentation.
# Original evaluation files remain authoritative.

reference = pd.DataFrame([
    ["TEST212", 212, 106, 106, 73, 100, 6, 33],
    ["TEST289", 289, 63, 226, 50, 117, 109, 13],
    ["TEST501", 501, 169, 332, 123, 217, 115, 46],
    ["TEST515", 515, 255, 260, 235, 258, 2, 20],
    ["TEST514", 514, 254, 260, 234, 258, 2, 20],
    ["TEST1016", 1016, 424, 592, 358, 475, 117, 66],
    ["TEST1015", 1015, 423, 592, 357, 475, 117, 66]
], columns=[
    "dataset", "n", "positive", "negative",
    "tp", "tn", "fp", "fn"
])

assert (
    reference["tp"] + reference["fn"]
    == reference["positive"]
).all()

assert (
    reference["tn"] + reference["fp"]
    == reference["negative"]
).all()

assert (
    reference["positive"] + reference["negative"]
    == reference["n"]
).all()

reference["accuracy"] = (
    (reference["tp"] + reference["tn"])
    / reference["n"]
)

reference["sensitivity"] = (
    reference["tp"] / reference["positive"]
)

reference["specificity"] = (
    reference["tn"] / reference["negative"]
)

reference["precision"] = (
    reference["tp"]
    / (reference["tp"] + reference["fp"])
)

reference["f1"] = (
    2 * reference["tp"]
    / (
        2 * reference["tp"]
        + reference["fp"]
        + reference["fn"]
    )
)

reference["balanced_accuracy"] = (
    reference["sensitivity"]
    + reference["specificity"]
) / 2

reference["diagnostic_threshold"] = 0.56

reference["source_status"] = (
    "RECORDED_REFERENCE_REQUIRES_SOURCE_VERIFICATION"
)

reference.to_csv(
    F / EVALUATION / "08_Bendras_palyginimas"
    / "frozen_evaluation_reference_metrics.csv",
    index=False
)

roles = pd.DataFrame([
    ["TEST212", "Primary locked evaluation", False],
    ["TEST289", "Exploratory external-source evaluation", False],
    ["TEST501", "TEST212 + TEST289", True],
    ["TEST515", "Retrospective supplementary evaluation", False],
    ["TEST514", "TEST515 sensitivity subset", True],
    ["TEST1016", "TEST501 + TEST515", True],
    ["TEST1015", "Pooled sensitivity subset", True]
], columns=[
    "dataset",
    "evaluation_role",
    "derived_or_pooled"
])

roles["full_patient_independence_verified"] = False

roles.to_csv(
    F / EVALUATION / "08_Bendras_palyginimas"
    / "evaluation_dataset_roles.csv",
    index=False
)

print("[8/10] Evaluation reference tables saved")

# ============================================================
# 10. METHOD DOCUMENTATION
# ============================================================

method_readme = """# Full Fusion V6

## Galutinis metodas

1. MIX_B - astuoni heterogeniniai klasifikatoriai.
2. MIX_FULL_HYBRID - keturi luziu detektoriai.
3. CAM_A - Grad-CAM sluoksniu derinimas ir anatomine korekcija.
4. MIX_E - trys anatomijos segmentavimo modeliai.
5. Z08_FULL_EQUAL - anatomines zonos nustatymas.

## Diagnostinis sprendimas

Fiksuotas klasifikavimo slenkstis: 0.56.

Galutinis diagnostinis sprendimas priklauso
nuo klasifikavimo komponento.

Detektoriaus ir Grad-CAM rezultatai automatiskai
nepakeicia neigiamo diagnostinio sprendimo.

## Anatomines zonos nustatymas

Derinami trys informacijos saltiniai:

- BBox ir anatomines kaukes persidengimas.
- Atstumu pagrindu apskaiciuota informacija.
- CAM_A Top-1 tasko anatomine informacija.

Naudojami vienodi prieinamu nenuliniu saltiniu
svoriai, normalizuojant ju indeli.

Atstumo palaikymo mastelis: 0.05.

## Atsekamumas

Issaugoma uzfiksuota konfiguracija, vykdymo
kodas ir modeliu svoriu kontroliniu sumu registras.

Aprasymas yra dokumentacijos santrauka.
Originalus vykdymo kodas ir konfiguracija
yra pagrindiniai techniniai saltiniai.

## Apribojimai

Klinikinis validavimas neatliktas.
Ne visi mokymo rinkiniu susiejimai patvirtinti.
Modeliu svoriai siame etape nekopijuojami.
"""

evaluation_readme = """# End-to-end vertinimas

## Pagrindinis testas

TEST212 yra pagrindine fiksuota vertinimo imtis.

## Papildomas vertinimas

TEST289 - tiriamasis papildomu saltiniu testas.
TEST515 - retrospektyvus papildomas vertinimas.
TEST514 - TEST515 jautrumo analizes poimtis.

## Jungtines imtys

TEST501 = TEST212 + TEST289.
TEST1016 = TEST501 + TEST515.
TEST1015 = TEST501 + TEST514.

Jungtines imtys nera papildomi nepriklausomi
testavimo eksperimentai.

## Metodika

Naudojama ta pati uzfiksuota Fusion V6 versija.
Diagnostinis slenkstis nekeiciamas.

Testavimo rezultatai nenaudojami naujam
modeliu pasirinkimui ar optimizavimui.

## Apribojimai

Ne visoms imtims prieinamos BBox anotacijos.
Ne visoms imtims patvirtintos anatomines zonos.

TEST515 zonu metrikos nepateikiamos kaip
patvirtintas anatomines klasifikacijos vertinimas.

Visiskas pacientu ir transformuotu dublikatu
nepriklausomumas nepatvirtintas.

Atskaitos metrikos turi buti sutikrintos su
originaliais vertinimo failais.
"""

for section, content in [
    (METHOD, method_readme),
    (EVALUATION, evaluation_readme)
]:

    path = F / section / "README.md"

    if not path.exists():
        path.write_text(content, encoding="utf-8")

# ============================================================
# 11. GLOBAL REGISTRY
# ============================================================

registry = pd.DataFrame(records)

assert not registry.empty

registry = registry.drop_duplicates(
    subset=["destination"],
    keep="last"
)

for section in [METHOD, EVALUATION]:

    part = registry[
        registry["section"] == section
    ]

    part.to_csv(
        F / section / "artifact_registry.csv",
        index=False
    )

global_registry = (
    F / "00_Darbo_eiga"
    / "global_artifact_registry.csv"
)

previous = pd.read_csv(
    global_registry,
    low_memory=False
)

combined = pd.concat(
    [previous, registry],
    ignore_index=True
).drop_duplicates(
    subset=["destination"],
    keep="last"
)

combined.to_csv(
    global_registry,
    index=False
)

for name, data, columns in [
    (
        "method_evaluation_missing_sources.csv",
        missing,
        ["section", "category", "source"]
    ),
    (
        "method_evaluation_copy_conflicts.csv",
        conflicts,
        ["source", "destination"]
    ),
    (
        "method_evaluation_skipped_files.csv",
        skipped,
        ["section", "category", "source", "reason"]
    )
]:

    pd.DataFrame(
        data, columns=columns
    ).drop_duplicates().to_csv(
        F / "00_Darbo_eiga" / name,
        index=False
    )

print("[9/10] Global registry updated")

# ============================================================
# 12. FINAL REPORT
# ============================================================

report = {
    "status": "METHOD_AND_EVALUATION_COLLECTED",
    "timestamp": datetime.now().isoformat(),
    "frozen_integrity_verified": True,
    "frozen_files_verified": len(integrity),
    "registered_files": len(registry),
    "total_size_mb": round(
        registry["size_bytes"].sum() / 1024**2, 2
    ),
    "physical_test_folders_found": found_test_folders,
    "reference_evaluation_populations": len(reference),
    "reference_metrics_source_verified": False,
    "missing_source_paths": len(missing),
    "copy_conflicts": len(conflicts),
    "skipped_large_files": len(skipped),
    "global_registry_entries": len(combined),
    "original_files_modified": False,
    "model_weights_copied": False,
    "new_training": False,
    "new_inference": False,
    "thresholds_changed": False,
    "documentation_completeness_verified": False
}

(
    F / "00_Darbo_eiga"
    / "method_evaluation_documentation_report.json"
).write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n[DOCUMENTATION BY CATEGORY]")

print(
    registry.groupby(
        ["section", "category"]
    ).size().to_string()
)

print("\n[REFERENCE EVALUATION ACCURACY]")

print(
    reference[
        ["dataset", "n", "accuracy", "f1"]
    ].round(4).to_string(index=False)
)

print("\n[FINAL STATUS]")

for key, value in report.items():
    print(f"{key}: {value}")

print("\n[10/10] Documentation saved")
print("METHOD AND EVALUATION DOCUMENTATION COMPLETE")

