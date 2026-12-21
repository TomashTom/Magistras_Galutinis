from pathlib import Path
import pandas as pd
import hashlib
import shutil
import json
import re
from datetime import datetime

ROOT = Path.cwd()
P = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"
F = ROOT / "Magistras_Galutinis"

DEST = F / "02_Modeliu_mokymas"
BASE = P / "results/original_vs_fusion_v6"
EVOLUTION = BASE / "research_evolution"
AUDIT = BASE / "training_exposure_audit"

assert P.is_dir()
assert DEST.is_dir()

print("=" * 70)
print("MAGISTRAS_GALUTINIS - MODEL TRAINING DOCUMENTATION")
print("=" * 70)

# ============================================================
# 1. SAFE COPY
# ============================================================

records = []
missing = []
conflicts = []
skipped = []

ALLOWED = {
    ".csv", ".json", ".yaml", ".yml",
    ".txt", ".md", ".py", ".png",
    ".pdf", ".svg", ".webp", ".jpg",
    ".jpeg", ".xlsx", ".tsv"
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

        missing.append({
            "category": category,
            "source": str(source)
        })

        return

    if source.suffix.lower() not in ALLOWED:
        return

    if source.stat().st_size > MAX_BYTES:

        skipped.append({
            "category": category,
            "source": str(source),
            "reason": "SIZE_LIMIT"
        })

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
        "section": "02_Modeliu_mokymas",
        "category": category,
        "generation": generation,
        "source": str(source.relative_to(ROOT)),
        "destination": str(target.relative_to(F)),
        "sha256": source_hash,
        "size_bytes": source.stat().st_size,
        "status": status
    })


def collect_folder(folder, category, terms=None):

    if not folder.exists():

        missing.append({
            "category": category,
            "source": str(folder)
        })

        return

    for path in folder.rglob("*"):

        if not path.is_file():
            continue

        if terms and not any(
            t.lower() in path.name.lower()
            for t in terms
        ):
            continue

        copy_file(path, category)


# ============================================================
# 2. EXISTING EXPERIMENT REGISTRY
# ============================================================

inventory = pd.read_csv(
    EVOLUTION / "experiment_artifact_registry.csv",
    low_memory=False
)

component_categories = {
    "CLASSIFICATION": "01_Klasifikatoriai",
    "DETECTION": "02_Detektoriai",
    "ANATOMY": "03_Anatomijos_modeliai"
}

training_terms = [
    "training",
    "history",
    "args.yaml",
    "config",
    "results.csv",
    "best_epoch",
    "checkpoint",
    "learning_curve",
    "train_summary",
    "model_summary",
    "hyperparameter",
    "experiment_summary",
    "run_summary"
]

for component, category in component_categories.items():

    part = inventory[
        inventory["component"] == component
    ]

    for _, row in part.iterrows():

        path = Path(row["path"])

        if any(
            term in path.name.lower()
            for term in training_terms
        ):

            copy_file(path, category)

print("[1/7] Training artifacts collected")

# ============================================================
# 3. TRAINING HYPERPARAMETERS
# ============================================================

copy_file(
    EVOLUTION / "training_hyperparameter_evidence.csv",
    "04_Hiperparametrai"
)

hyper = pd.read_csv(
    EVOLUTION / "training_hyperparameter_evidence.csv",
    low_memory=False
)

for value in hyper["file"].dropna().unique():

    copy_file(
        Path(value),
        "04_Hiperparametrai"
    )

print("[2/7] Hyperparameter evidence collected")

# ============================================================
# 4. MODEL PROVENANCE
# ============================================================

for name in [
    "model_provenance_audit",
    "final_provenance_review",
    "verified_training_provenance",
    "targeted_final_model_provenance"
]:

    collect_folder(
        AUDIT / name,
        "05_Modeliu_kilme"
    )

print("[3/7] Model provenance evidence collected")

# ============================================================
# 5. TRAINING SCRIPT DOCUMENTATION
# ============================================================

script_roots = [
    ROOT / "scripts",
    ROOT / "src",
    P / "scripts",
    P / "src"
]

script_paths = set()

for folder in script_roots:

    if folder.exists():

        script_paths.update(
            folder.rglob("*.py")
        )

script_paths.update(ROOT.glob("*.py"))
script_paths.update(P.glob("*.py"))

training_pattern = re.compile(
    r"(^|_)(train|training|finetune|fine_tune)(_|$)",
    re.I
)

training_content = [
    "optimizer.step(",
    "loss.backward(",
    ".train(",
    "trainer.fit(",
    "train_one_epoch(",
    "model.fit("
]

for path in sorted(script_paths):

    if "__pycache__" in path.parts:
        continue

    name = path.stem.lower()

    if any(x in name for x in [
        "audit",
        "collect_final",
        "evaluate_final",
        "build_final",
        "compare_original"
    ]):
        continue

    content = path.read_text(
        encoding="utf-8-sig",
        errors="replace"
    )

    has_training_code = any(
        x in content for x in training_content
    )

    if not (
        training_pattern.search(name)
        or has_training_code
    ):
        continue

    text = (name + "\n" + content).lower()

    if any(x in text for x in [
        "anatomy_segmentation",
        "anatomy_yolo",
        "yolov8s-seg",
        "anatomy_seg"
    ]):

        category = "03_Anatomijos_modeliai"

    elif any(x in text for x in [
        "faster_rcnn",
        "fasterrcnn",
        "fracture_yolo",
        "detection_v5",
        "detection_v4"
    ]):

        category = "02_Detektoriai"

    elif any(x in text for x in [
        "densenet",
        "convnext",
        "efficientnet",
        "swin",
        "classification_v4",
        "classification_v5"
    ]):

        category = "01_Klasifikatoriai"

    else:
        continue

    copy_file(path, category)

print("[4/7] Candidate training scripts collected")

# ============================================================
# 6. TRAINING FIGURES
# ============================================================

figure_terms = [
    "results.png",
    "results.pdf",
    "training_history",
    "training_curve",
    "learning_curve",
    "loss_curve",
    "loss_history",
    "accuracy_history",
    "train_val",
    "training_metrics",
    "f1_curve",
    "pr_curve",
    "p_curve",
    "r_curve",
    "lr_curve"
]

for project in [ROOT, P]:

    for name in [
        "models", "results", "logs", "runs"
    ]:

        folder = project / name

        if not folder.exists():
            continue

        for path in folder.rglob("*"):

            if not path.is_file():
                continue

            if path.suffix.lower() not in {
                ".png", ".pdf", ".svg",
                ".jpg", ".jpeg"
            }:
                continue

            rel = str(
                path.relative_to(project)
            ).lower()

            if any(x in rel for x in [
                "final_test_evaluation",
                "original_vs_fusion_v6",
                "thesis_ready",
                "visual_error_analysis",
                "magistrinio_tyrimo_rezultatai_atsiskaitymui"
            ]):
                continue

            if not any(
                x in path.name.lower()
                for x in figure_terms
            ):
                continue

            copy_file(
                path,
                "06_Mokymo_grafikai"
            )

print("[5/7] Training figures collected")

# ============================================================
# 7. DOCUMENTATION SUMMARY
# ============================================================

summary = """# Modeliu mokymo dokumentacija

## Paskirtis

Saugomi senojo ir naujojo tyrimo modeliu mokymo
parametrai, konfiguruotes, mokymo istorija,
grafikai ir programinio kodo saltiniai.

## Klasifikatoriai

DenseNet161 ir velesni V2, V3, V4 bei V5 eksperimentai.
Heterogenines architekturos: ConvNeXt-Tiny,
EfficientNetV2-S, ResNet50 ir Swin-Tiny.

## Detektoriai

YOLOv8s, YOLO11s, YOLO26s ir Faster R-CNN.

## Anatomijos segmentavimas

YOLOv8s-seg modeliu evoliucija, duomenu rinkiniu
pletra ir anotaciju tikslinimas.

## Galutinis metodas

Full Fusion V6 naudoja:

- Classifier MIX_B: 8 klasifikatoriai.
- Detector MIX_FULL_HYBRID: 4 detektoriai.
- Anatomy MIX_E: 3 segmentavimo modeliai.
- CAM_A: atskiras DenseNet pagrindu veikiantis
  Grad-CAM komponentas.
- Z08_FULL_EQUAL: anatomines zonos derinimas.

## Modeliu kilme

Senojo DenseNet161 mokymo rinkinio kilme
patvirtinta SHA256 kontrolinemis sumomis.

Galutiniu modeliu svoriu registre surastos
visos 37 nuorodos ir 27 unikalus fiziniai failai.

Ne visos nuorodos priklauso galutinei sistemai.
Ne visu modeliu susiejimas su konkreciais
mokymo rinkiniais galutinai patvirtintas.

## Atkurimo principai

Issaugomi originalus mokymo konfiguraciju failai,
hiperparametru irodymai ir kandidatiniu mokymo
skriptu kopijos.

Skripto egzistavimas savaime neirodo, kad butent
jis buvo panaudotas konkretiems svoriams ismokyti.

Modeliu svoriai siame etape nekopijuojami.
Originalus rezultatai ir modeliai nekeiciami.
"""

readme = DEST / "README.md"

if not readme.exists():

    readme.write_text(
        summary,
        encoding="utf-8"
    )

# ============================================================
# 8. GLOBAL ARTIFACT REGISTRY
# ============================================================

registry = pd.DataFrame(records)

assert not registry.empty

registry = registry.drop_duplicates(
    subset=["destination"],
    keep="last"
)

registry.to_csv(
    DEST / "training_artifact_registry.csv",
    index=False
)

global_registry = (
    F / "00_Darbo_eiga"
    / "global_artifact_registry.csv"
)

assert global_registry.is_file()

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
        ["category", "source", "reason"]
    )
]:

    pd.DataFrame(
        data, columns=columns
    ).drop_duplicates().to_csv(
        DEST / name,
        index=False
    )

print("[6/7] Global artifact registry updated")

# ============================================================
# 9. FINAL REPORT
# ============================================================

report = {
    "status": "MODEL_TRAINING_DOCUMENTATION_COLLECTED",
    "timestamp": datetime.now().isoformat(),
    "registered_files": len(registry),
    "total_size_mb": round(
        registry["size_bytes"].sum() / 1024**2, 2
    ),
    "training_script_candidates": int(
        registry["source"].str.endswith(".py").sum()
    ),
    "hyperparameter_evidence_rows": len(hyper),
    "missing_source_paths": len(missing),
    "copy_conflicts": len(conflicts),
    "skipped_large_files": len(skipped),
    "global_registry_entries": len(combined),
    "original_files_modified": False,
    "model_weights_copied": False,
    "new_training": False,
    "new_inference": False,
    "all_model_dataset_mappings_verified": False,
    "documentation_completeness_verified": False
}

(DEST / "training_documentation_report.json").write_text(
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

print("\n[7/7] Training documentation saved")
print("MODEL TRAINING DOCUMENTATION COMPLETE")

