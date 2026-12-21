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
C = R / "final_test_evaluation/TEST1016/component_analysis"

ERROR = "06_Klaidu_analize"
COMPARE = "13_Seno_ir_naujo_tyrimo_palyginimas"

assert (F / ERROR).is_dir()
assert (F / COMPARE).is_dir()

print("=" * 70)
print("MAGISTRAS_GALUTINIS - ERRORS AND COMPARISON")
print("=" * 70)

# ============================================================
# 1. SAFE COPY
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
    ".tsv", ".npz", ".jpg", ".jpeg"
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
            "cache", "caches", "__pycache__"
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
# 2. COMPONENT ERROR ANALYSES
# ============================================================

component_categories = {
    "classifier_analysis":
        "01_Klasifikavimo_klaidos",

    "detector_final_comprehensive":
        "02_Lokalizavimo_klaidos",

    "gradcam_final_comprehensive":
        "02_Lokalizavimo_klaidos",

    "anatomy_final_comprehensive":
        "03_Anatomijos_klaidos",

    "zone_final_comprehensive":
        "04_Zonu_nustatymo_klaidos"
}

error_terms = [
    "error", "outcome", "failure",
    "false_negative", "false_positive",
    "confusion", "disagreement",
    "rescue", "regression",
    "oracle", "complement",
    "per_case", "per_image",
    "per_zone", "margin",
    "summary", "report"
]

for name, category in component_categories.items():

    collect(
        C / name,
        ERROR,
        category,
        error_terms
    )

print("[1/10] Component error analyses collected")

# ============================================================
# 3. COMPREHENSIVE ERROR ANALYSIS
# ============================================================

collect(
    C / "comprehensive_error_analysis",
    ERROR,
    "05_Kompleksine_analize",
    include_npz=True
)

collect(
    C / "fusion_complementarity_final",
    ERROR,
    "05_Kompleksine_analize",
    include_npz=True
)

copy_file(
    C / "fusion_v6_test1016_components.csv",
    ERROR,
    "05_Kompleksine_analize"
)

print("[2/10] Comprehensive error evidence collected")

# ============================================================
# 4. VISUAL ERROR ANALYSIS
# ============================================================

VISUAL = C / "visual_error_analysis"

collect(
    VISUAL,
    ERROR,
    "06_Vizualine_analize"
)

visual_png = len(list(VISUAL.rglob("*.png")))
visual_pdf = len(list(VISUAL.rglob("*.pdf")))

print(
    "[3/10] Visual evidence collected |",
    visual_png, "PNG |",
    visual_pdf, "PDF"
)

# ============================================================
# 5. RELIABILITY AND DISAGREEMENT
# ============================================================

for folder in [
    C,
    C / "comprehensive_error_analysis",
    C / "classifier_analysis"
]:

    if folder.exists():

        collect(
            folder,
            ERROR,
            "07_Modeliu_nesutarimai",
            [
                "disagreement",
                "reliability",
                "confidence",
                "margin",
                "uncertainty",
                "agreement",
                "continuous_evidence"
            ]
        )

print("[4/10] Reliability evidence collected")

# ============================================================
# 6. ANALYSIS SOURCE CODE
# ============================================================

script_map = {
    "evaluate_final_comprehensive_errors.py":
        "05_Kompleksine_analize",

    "generate_final_visual_error_analysis.py":
        "06_Vizualine_analize",

    "evaluate_final_fusion_complementarity.py":
        "05_Kompleksine_analize",

    "analyze_fusion_v6_test1016_classifiers.py":
        "01_Klasifikavimo_klaidos",

    "evaluate_final_detector_components.py":
        "02_Lokalizavimo_klaidos",

    "evaluate_final_gradcam_components.py":
        "02_Lokalizavimo_klaidos",

    "evaluate_final_anatomy_components.py":
        "03_Anatomijos_klaidos",

    "evaluate_final_zone_components.py":
        "04_Zonu_nustatymo_klaidos"
}

for name, category in script_map.items():

    copy_file(
        P / name,
        ERROR,
        category
    )

copy_file(
    BASE / "final_comparison/tables"
    / "methodological_limitations.csv",
    ERROR,
    "08_Ribotumai"
)

print("[5/10] Analysis code and limitations collected")

# ============================================================
# 7. ORIGINAL VS NEW COMPARISON
# ============================================================

copy_file(
    BASE / "final_comparison/tables"
    / "architecture_comparison.csv",
    COMPARE,
    "01_Architekturu_palyginimas"
)

collect(
    BASE / "research_evolution",
    COMPARE,
    "02_Duomenu_rinkiniu_palyginimas"
)

collect(
    BASE / "component_comparison",
    COMPARE,
    "03_Modeliu_palyginimas",
    include_npz=True
)

collect(
    BASE / "paired_test117",
    COMPARE,
    "04_SHARED117",
    include_npz=True
)

collect(
    BASE / "component_comparison",
    COMPARE,
    "05_COMMON_TP60",
    ["common_tp60"],
    include_npz=True
)

collect(
    BASE / "training_exposure_audit",
    COMPARE,
    "06_Nepriklausomumo_auditas",
    include_npz=True
)

collect(
    BASE / "final_sensitivity_analysis",
    COMPARE,
    "07_Jautrumo_analize",
    include_npz=True
)

collect(
    BASE / "final_comparison",
    COMPARE,
    "08_Galutinis_palyginimas",
    include_npz=True
)

print("[6/10] Original versus new comparison collected")

# ============================================================
# 8. ORIGINAL THESIS RESULTS
# ============================================================

old_archive = (
    ROOT / "results"
    / "MAGISTRINIO_TYRIMO_REZULTATAI_ATSISKAITYMUI"
)

old_folders = [
    old_archive / "07_END_TO_END_GALUTINIS_TESTAS",

    ROOT / "results/thesis_ready"
    / "07_END_TO_END_GALUTINIS_TESTAS"
    / "GALUTINIS_MANUAL_212_V2",

    ROOT / "results/fusion/final_holdout_v2",

    ROOT / "results/article_statistics",

    ROOT / "results/four_model_comparison_final"
]

for folder in old_folders:

    if folder.exists():

        collect(
            folder,
            COMPARE,
            "03_Modeliu_palyginimas",
            [
                "metrics", "comparison",
                "predictions", "statistics",
                "summary", "confusion",
                "report", "roc", "precision_recall"
            ]
        )

for name in [
    "compare_original_vs_fusion_v6.py",
    "evaluate_original_vs_v6_sensitivity.py",
    "build_final_original_vs_v6_comparison.py",
    "collect_research_evolution.py"
]:

    copy_file(
        P / name,
        COMPARE,
        "08_Galutinis_palyginimas"
    )

print("[7/10] Original research evidence collected")

# ============================================================
# 9. VERIFY CORE ERROR COUNTS
# ============================================================

components = pd.read_csv(
    C / "fusion_v6_test1016_components.csv",
    low_memory=False
)

assert len(components) == 1016
assert components["sha256"].nunique() == 1016

def normalize_binary(series):

    values = (
        series.astype(str)
        .str.strip()
        .str.lower()
    )

    mapping = {
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0,
        "1.0": 1,
        "0.0": 0,
        "fracture": 1,
        "no fracture": 0,
        "no_fracture": 0
    }

    result = values.map(mapping)

    assert result.notna().all(), (
        f"Unexpected labels: "
        f"{values[result.isna()].unique()}"
    )

    return result.astype(int)


gt = normalize_binary(
    components["gt_fracture"]
)

pred = normalize_binary(
    components["pred_fracture"]
)

fn = int(((gt == 1) & (pred == 0)).sum())
fp = int(((gt == 0) & (pred == 1)).sum())
tp = int(((gt == 1) & (pred == 1)).sum())
tn = int(((gt == 0) & (pred == 0)).sum())

assert (fn, fp, tp, tn) == (66, 117, 358, 475)

error_summary = pd.DataFrame([
    ["TEST1016", "False negatives", fn, 424],
    ["TEST1016", "False positives", fp, 592],
    ["TEST1016", "Diagnostic errors", fn + fp, 1016],
    ["TEST1016", "Correct diagnoses", tp + tn, 1016]
], columns=[
    "population",
    "metric",
    "count",
    "denominator"
])

error_summary["fraction"] = (
    error_summary["count"]
    / error_summary["denominator"]
)

error_summary["source"] = str(
    (C / "fusion_v6_test1016_components.csv")
    .relative_to(ROOT)
)

error_summary.to_csv(
    F / ERROR / "05_Kompleksine_analize"
    / "verified_core_error_summary.csv",
    index=False
)

# Verify paired comparison values.

paired = pd.read_csv(
    BASE / "final_comparison/tables"
    / "positive_error_decomposition.csv"
)

assert len(paired) == 2

a = paired.set_index("method")

assert int(
    a.loc["Fusion_V2", "correct_zone"]
) == 50

assert int(
    a.loc["Fusion_V6", "correct_zone"]
) == 64

assert int(
    a.loc["Fusion_V2", "zone_undetermined"]
) == 19

assert int(
    a.loc["Fusion_V6", "zone_undetermined"]
) == 0

print("[8/10] Core diagnostic and paired counts verified")

# ============================================================
# 10. DOCUMENTATION NOTES
# ============================================================

error_readme = """# Klaidu analize

## Diagnostines klaidos

TEST1016 imtyje nustatytos 183 diagnostines klaidos:

- 66 klaidingai neigiami atvejai.
- 117 klaidingai teigiami atvejai.

Skaiciai patikrinti pagal originalia
1016 vaizdu komponentu rezultatu lentele.

## Kompleksine analize

Vertinamas klasifikatoriu, detektoriu,
Grad-CAM ir anatomijos komponentu
papildomumas bei nesutarimai.

Teisingas lokalizavimo komponento rezultatas
savaime nepatvirtina teisingos diagnozes.

## Vizualine analize

Parengtos 216 atveju vizualizacijos.
Is ju 204 klaidu atvejai ir 12 kontroliniu.

Detaliai perziureta 16 reprezentatyviu atveju.
Visu 216 atveju ekspertine perziura neatlikta.

Vizualines interpretacijos nelaikomos
patvirtintomis klinikinemis klaidu priezastimis.

## Ribotumai

Klaidu rizikos ir modeliu nesutarimu rysiai
yra aprasomieji, o ne klinikiskai kalibruoti.

TEST1016 yra jungtine vertinimo imtis,
o ne papildomas nepriklausomas testas.
"""

comparison_readme = """# Senojo ir naujojo tyrimo palyginimas

## Palyginimo metodika

Senasis metodas: Fusion V2.
Naujasis metodas: Full Fusion V6.

Abu pagrindiniai 212 vaizdu testai
turi 117 identisku vaizdu.

SHARED117 sudaro 106 teigiami ir
11 neigiamu vaizdu.

## Pagrindiniai rezultatai

SHARED117 galutinis klasifikavimo tikslumas:

- Fusion V2: 52.14 procento.
- Fusion V6: 64.10 procento.

Teigiamu atveju galutinis tikslumas:

- Fusion V2: 47.17 procento.
- Fusion V6: 60.38 procento.

COMMON_TP60 anatomines zonos tikslumas:

- Fusion V2: 65 procentai.
- Fusion V6: 85 procentai.

## Diagnostikos kompromisas

Naujojo metodo pirmines diagnostikos
jautrumas SHARED117 imtyje sumazejo.

Anatomines klasifikacijos rezultatai
pagerejo, taciau negalima teigti,
kad visi sistemos komponentai
vienareiksmiskai tapo geresni.

## Statistine analize

Pagrindines SHARED117 imties galutines
klasifikacijos McNemar p = 0.0541.

Papildomu jautrumo imciu rezultatai
vertinami kaip retrospektyvus
palaikantys irodymai.

Bootstrap intervalai nekoreguoti
del daugybiniu palyginimu.

## Nepriklausomumo ribotumai

Visiskas pacientu nepriklausomumas
ir transformuotu dublikatu nebuvimas
nepatvirtinti.

Nustatyti du nauju klasifikavimo rinkiniu
pacientu persidengimo atvejai.

Desimt bendru neigiamu vaizdu turejo
istoriniu mokymo rinkiniu sutapimu.

Istorinis sutapimas savaime neirodo
konkretaus galutinio modelio ekspozicijos.
"""

for section, content in [
    (ERROR, error_readme),
    (COMPARE, comparison_readme)
]:

    path = F / section / "README.md"

    if not path.exists():

        path.write_text(
            content,
            encoding="utf-8"
        )

# ============================================================
# 11. GLOBAL ARTIFACT REGISTRY
# ============================================================

registry = pd.DataFrame(records)

assert not registry.empty

registry = registry.drop_duplicates(
    subset=["destination"],
    keep="last"
)

for section in [ERROR, COMPARE]:

    registry[
        registry["section"] == section
    ].to_csv(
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
        "errors_comparison_missing_sources.csv",
        missing,
        ["section", "category", "source"]
    ),
    (
        "errors_comparison_copy_conflicts.csv",
        conflicts,
        ["source", "destination"]
    ),
    (
        "errors_comparison_skipped_files.csv",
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

print("[9/10] Global artifact registry updated")

# ============================================================
# 12. FINAL REPORT
# ============================================================

report = {
    "status": "ERRORS_AND_COMPARISON_COLLECTED",
    "timestamp": datetime.now().isoformat(),
    "registered_files": len(registry),
    "total_size_mb": round(
        registry["size_bytes"].sum() / 1024**2, 2
    ),
    "visual_png_source_files": visual_png,
    "visual_pdf_source_files": visual_pdf,
    "diagnostic_errors_verified": fn + fp,
    "false_negatives_verified": fn,
    "false_positives_verified": fp,
    "paired_zone_counts_verified": True,
    "missing_source_paths": len(missing),
    "copy_conflicts": len(conflicts),
    "skipped_large_files": len(skipped),
    "global_registry_entries": len(combined),
    "original_files_modified": False,
    "model_weights_modified": False,
    "new_training": False,
    "new_inference": False,
    "full_visual_review_completed": False,
    "clinical_validation_completed": False,
    "documentation_completeness_verified": False
}

(
    F / "00_Darbo_eiga"
    / "errors_comparison_documentation_report.json"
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

print("\n[VERIFIED ERROR COUNTS]")

print(
    error_summary[
        ["metric", "count", "denominator"]
    ].to_string(index=False)
)

print("\n[FINAL STATUS]")

for key, value in report.items():
    print(f"{key}: {value}")

print("\n[10/10] Documentation saved")
print("ERRORS AND COMPARISON DOCUMENTATION COMPLETE")

