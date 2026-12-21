from pathlib import Path
import pandas as pd
import hashlib
import shutil
import json
from datetime import datetime

ROOT = Path.cwd()
P = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"
F = ROOT / "Magistras_Galutinis"

DEST = F / "03_Eksperimentiniai_tyrimai"
BASE = P / "results/original_vs_fusion_v6"
R = P / "results/fusion_v6"

C = (
    R / "final_test_evaluation"
    / "TEST1016/component_analysis"
)

assert DEST.is_dir()

print("=" * 70)
print("MAGISTRAS_GALUTINIS - EXPERIMENT DOCUMENTATION")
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


def copy_file(source, category):

    source = Path(source)

    if not source.is_absolute():
        source = ROOT / source

    if not source.is_file():
        return

    if source.suffix.lower() not in ALLOWED:
        return

    if source.is_relative_to(F):
        return

    if source.is_relative_to(P):

        generation = "NEW"
        relative = source.relative_to(P)

    elif source.is_relative_to(ROOT):

        generation = "OLD"
        relative = source.relative_to(ROOT)

    else:
        return

    key = (str(source), category)

    if key in processed:
        return

    processed.add(key)

    if source.stat().st_size > MAX_BYTES:

        skipped.append({
            "source": str(source),
            "category": category,
            "reason": "SIZE_LIMIT"
        })

        return

    target = (
        DEST / category / generation / relative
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
        "section": "03_Eksperimentiniai_tyrimai",
        "category": category,
        "generation": generation,
        "source": str(source.relative_to(ROOT)),
        "destination": str(target.relative_to(F)),
        "sha256": source_hash,
        "size_bytes": source.stat().st_size,
        "status": status
    })


def collect(folder, category, terms=None,
            include_npz=False):

    folder = Path(folder)

    if not folder.exists():

        missing.append({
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
            "visual_error_analysis"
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

        copy_file(path, category)


# ============================================================
# 2. INDIVIDUAL EXPERIMENTS
# ============================================================

inventory = pd.read_csv(
    BASE / "research_evolution"
    / "experiment_artifact_registry.csv",
    low_memory=False
)

component_categories = {
    "CLASSIFICATION": "01_Klasifikatoriu_eksperimentai",
    "DETECTION": "02_Detektoriu_eksperimentai",
    "GRADCAM": "03_GradCAM_eksperimentai",
    "ANATOMY": "04_Anatomijos_eksperimentai"
}

result_terms = [
    "comparison", "summary", "metrics",
    "evaluation", "ablation", "report",
    "registry", "statistics", "results",
    "prediction", "threshold", "calibration"
]

for component, category in component_categories.items():

    part = inventory[
        inventory["component"] == component
    ]

    for _, row in part.iterrows():

        path = Path(row["path"])

        if any(
            x in path.name.lower()
            for x in result_terms
        ):

            copy_file(path, category)

print("[1/9] Individual experiment tables collected")

# ============================================================
# 3. INDIVIDUAL EXPERIMENT FIGURES
# ============================================================

for project in [ROOT, P]:

    folder = project / "results"

    if not folder.exists():
        continue

    for path in folder.rglob("*"):

        if not path.is_file():
            continue

        if path.suffix.lower() not in {
            ".png", ".pdf", ".svg"
        }:
            continue

        rel = str(
            path.relative_to(folder)
        ).lower()

        if any(x in rel for x in [
            "final_test_evaluation",
            "original_vs_fusion_v6",
            "thesis_ready",
            "magistrinio_tyrimo_rezultatai_atsiskaitymui",
            "visual_error_analysis",
            "contact_sheet"
        ]):
            continue

        if not any(x in path.name.lower() for x in [
            "comparison", "ablation",
            "summary", "roc", "precision_recall",
            "confusion", "distribution",
            "performance", "tradeoff",
            "bootstrap", "metrics"
        ]):
            continue

        if any(x in rel for x in [
            "gradcam", "grad_cam", "layercam"
        ]):

            category = "03_GradCAM_eksperimentai"

        elif any(x in rel for x in [
            "anatomy", "segmentation"
        ]):

            category = "04_Anatomijos_eksperimentai"

        elif any(x in rel for x in [
            "detector", "detection",
            "fracture_yolo", "faster_rcnn"
        ]):

            category = "02_Detektoriu_eksperimentai"

        elif any(x in rel for x in [
            "classification", "classifier",
            "densenet"
        ]):

            category = "01_Klasifikatoriu_eksperimentai"

        else:
            continue

        copy_file(path, category)

print("[2/9] Individual experiment figures collected")

# ============================================================
# 4. MIX EXPERIMENTS
# ============================================================

mix_categories = {
    "classifier": "05_Classifier_MIX",
    "classification": "05_Classifier_MIX",
    "detector": "06_Detector_MIX",
    "gradcam": "07_GradCAM_MIX",
    "anatomy": "08_Anatomy_MIX"
}

for folder in (P / "results").iterdir():

    if not folder.is_dir():
        continue

    name = folder.name.lower()

    if "mix" not in name:
        continue

    for prefix, category in mix_categories.items():

        if name.startswith(prefix):

            collect(folder, category)
            break

# Fusion V6 internal MIX evidence.

if R.exists():

    for folder in R.iterdir():

        if not folder.is_dir():
            continue

        name = folder.name.lower()

        if name == "final_test_evaluation":
            continue

        if "classifier" in name:

            collect(folder, "05_Classifier_MIX")

        elif "detector" in name or "reranking" in name:

            collect(folder, "06_Detector_MIX")

        elif "gradcam" in name or "cam_" in name:

            collect(folder, "07_GradCAM_MIX")

        elif "anatomy" in name:

            collect(folder, "08_Anatomy_MIX")

print("[3/9] MIX experiment evidence collected")

# ============================================================
# 5. FINAL COMPONENT ANALYSES
# ============================================================

component_analysis = {
    "classifier_analysis":
        "05_Classifier_MIX",

    "detector_final_comprehensive":
        "06_Detector_MIX",

    "gradcam_final_comprehensive":
        "07_GradCAM_MIX",

    "anatomy_final_comprehensive":
        "08_Anatomy_MIX",

    "zone_final_comprehensive":
        "09_Zonu_nustatymo_eksperimentai",

    "fusion_complementarity_final":
        "12_Komponentu_papildomumas"
}

for name, category in component_analysis.items():

    collect(
        C / name,
        category,
        include_npz=True
    )

print("[4/9] Final component analyses collected")

# ============================================================
# 6. ZONE FUSION AND ABLATION
# ============================================================

for name in [
    "final_zone_features",
    "final_zone_evaluation",
    "final_zone_statistics"
]:

    collect(
        R / name,
        "09_Zonu_nustatymo_eksperimentai",
        include_npz=True
    )

collect(
    R / "ablation",
    "10_Abliaciju_tyrimai",
    include_npz=True
)

for folder in (P / "results").iterdir():

    if (
        folder.is_dir()
        and "ablation" in folder.name.lower()
    ):

        collect(
            folder,
            "10_Abliaciju_tyrimai"
        )

print("[5/9] Zone fusion and ablation evidence collected")

# ============================================================
# 7. STATISTICAL ANALYSIS
# ============================================================

for folder in [
    R / "final_zone_statistics",
    BASE / "paired_test117",
    BASE / "final_sensitivity_analysis"
]:

    collect(
        folder,
        "11_Statistine_analize",
        include_npz=True
    )

for name in component_analysis:

    folder = C / name

    if folder.exists():

        collect(
            folder,
            "11_Statistine_analize",
            [
                "bootstrap", "mcnemar",
                "confidence_interval",
                "statistics", "rescue",
                "regression", "paired"
            ],
            include_npz=True
        )

print("[6/9] Statistical evidence collected")

# ============================================================
# 8. METHOD SELECTION DOCUMENTATION
# ============================================================

selection = pd.DataFrame([
    {
        "component": "Classification",
        "selected_method": "MIX_B",
        "description": "8 heterogeneous classifiers",
        "selection_basis": (
            "Pre-test validation and classifier complementarity"
        ),
        "observed_strength": (
            "Robust combined diagnostic performance across datasets"
        ),
        "observed_limitation": (
            "Not the best individual method on every TEST subset"
        ),
        "selection_changed_after_test": False,
        "evidence_directory": "05_Classifier_MIX"
    },
    {
        "component": "Detection",
        "selected_method": "MIX_FULL_HYBRID",
        "description": (
            "YOLOv8s, YOLO11s, YOLO26s and Faster R-CNN"
        ),
        "selection_basis": (
            "Pre-test localization fusion experiments"
        ),
        "observed_strength": (
            "Improved localization over individual detectors"
        ),
        "observed_limitation": (
            "No clear superiority over all full MIX variants"
        ),
        "selection_changed_after_test": False,
        "evidence_directory": "06_Detector_MIX"
    },
    {
        "component": "Grad-CAM",
        "selected_method": "CAM_A",
        "description": (
            "DenseNet layer fusion with anatomical correction"
        ),
        "selection_basis": (
            "Pre-test localization accuracy and computation trade-off"
        ),
        "observed_strength": (
            "Strong Top-1 localization performance"
        ),
        "observed_limitation": (
            "Other CAM variants outperform it on some metrics"
        ),
        "selection_changed_after_test": False,
        "evidence_directory": "07_GradCAM_MIX"
    },
    {
        "component": "Anatomy",
        "selected_method": "MIX_E",
        "description": (
            "Three YOLOv8s-seg models"
        ),
        "selection_basis": (
            "Validation segmentation and reliability experiments"
        ),
        "observed_strength": (
            "Higher macro IoU than individual constituents"
        ),
        "observed_limitation": (
            "Small differences between leading MIX variants"
        ),
        "selection_changed_after_test": False,
        "evidence_directory": "08_Anatomy_MIX"
    },
    {
        "component": "Zone fusion",
        "selected_method": "Z08_FULL_EQUAL",
        "description": (
            "Equal combination of overlap, distance and CAM evidence"
        ),
        "selection_basis": (
            "Pre-test anatomical zone validation"
        ),
        "observed_strength": (
            "Complementary anatomical evidence"
        ),
        "observed_limitation": (
            "No clear superiority over Z07 on all comparisons"
        ),
        "selection_changed_after_test": False,
        "evidence_directory": "09_Zonu_nustatymo_eksperimentai"
    }
])

selection["documentation_status"] = (
    "DRAFT_REQUIRES_SOURCE_VERIFICATION"
)

selection_folder = (
    DEST / "13_Metodu_pasirinkimo_pagrindimas"
)

selection.to_csv(
    selection_folder / "method_selection_summary.csv",
    index=False
)

# Preserve evidence of frozen configuration.

for name in [
    "fusion_v6_config.json",
    "fusion_v6_FROZEN.json"
]:

    collect(
        R / "final_component" / name,
        "13_Metodu_pasirinkimo_pagrindimas"
    )

for name in [
    "priority_comparison_tables.csv",
    "comparison_table_registry.csv",
    "experiment_artifact_registry.csv"
]:

    collect(
        BASE / "research_evolution" / name,
        "13_Metodu_pasirinkimo_pagrindimas"
    )

print("[7/9] Method selection draft and evidence saved")

# ============================================================
# 9. DOCUMENTATION SUMMARY
# ============================================================

summary = """# Eksperimentiniai tyrimai

Saugomi individualiu modeliu, MIX metodu,
abliaciju, statistiniu tyrimu ir komponentu
papildomumo eksperimentu rezultatai.

## Galutinis metodas

- Classifier MIX_B
- Detector MIX_FULL_HYBRID
- Grad-CAM CAM_A
- Anatomy MIX_E
- Zone fusion Z08_FULL_EQUAL

## Metodiniai principai

Galutiniai komponentai pasirinkti pries galutini
testavima. TEST rezultatai naudojami vertinimui,
o ne naujam modeliu ar slenksciu optimizavimui.

Skirtingu duomenu rinkiniu rezultatai negali
buti laikomi tiesiogiai lygiaverciais.

Oracle rezultatai parodo teorini papildomumo
potenciala, bet ne realiai pasiekiama sistemos
diagnostini tiksluma.

Bootstrap intervalai nekoreguoti del daugybiniu
palyginimu. McNemar testai atlikti vaizdu lygmeniu.

## Metodu pasirinkimo dokumentacija

method_selection_summary.csv yra preliminari
apibendrinamoji lentele. Jos teiginius reikia
sutikrinti su originaliomis VALID lentelėmis
pries naudojant magistriniame darbe.

Originalus eksperimentu failai nekeiciami.
Modeliu svoriai ir pirminiai vaizdai nekopijuojami.
"""

readme = DEST / "README.md"

if not readme.exists():

    readme.write_text(
        summary,
        encoding="utf-8"
    )

# ============================================================
# 10. GLOBAL ARTIFACT REGISTRY
# ============================================================

registry = pd.DataFrame(records)

assert not registry.empty

registry = registry.drop_duplicates(
    subset=["destination"],
    keep="last"
)

registry.to_csv(
    DEST / "experiment_documentation_registry.csv",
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
        "missing_source_paths.csv",
        missing,
        ["category", "source"]
    ),
    (
        "copy_conflicts.csv",
        conflicts,
        ["source", "destination"]
    ),
    (
        "skipped_files.csv",
        skipped,
        ["source", "category", "reason"]
    )
]:

    pd.DataFrame(
        data, columns=columns
    ).drop_duplicates().to_csv(
        DEST / name,
        index=False
    )

print("[8/9] Global artifact registry updated")

# ============================================================
# 11. FINAL REPORT
# ============================================================

report = {
    "status": "EXPERIMENT_DOCUMENTATION_COLLECTED",
    "timestamp": datetime.now().isoformat(),
    "registered_files": len(registry),
    "unique_source_files": registry["source"].nunique(),
    "total_size_mb": round(
        registry["size_bytes"].sum() / 1024**2, 2
    ),
    "method_selection_rows": len(selection),
    "method_selection_source_verified": False,
    "missing_source_paths": len(missing),
    "copy_conflicts": len(conflicts),
    "skipped_large_files": len(skipped),
    "global_registry_entries": len(combined),
    "original_files_modified": False,
    "model_weights_copied": False,
    "new_training": False,
    "new_inference": False,
    "documentation_completeness_verified": False
}

(DEST / "experiment_documentation_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n[DOCUMENTATION BY CATEGORY]")

print(
    registry.groupby("category")
    .size()
    .to_string()
)

print("\n[FINAL STATUS]")

for key, value in report.items():

    print(f"{key}: {value}")

print("\n[9/9] Experiment documentation saved")
print("EXPERIMENT DOCUMENTATION COMPLETE")

