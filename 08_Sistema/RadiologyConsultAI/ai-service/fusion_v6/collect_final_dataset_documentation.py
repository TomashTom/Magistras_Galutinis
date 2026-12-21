from pathlib import Path
import pandas as pd
import hashlib
import shutil
import json
from datetime import datetime

ROOT = Path.cwd()
P = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"
F = ROOT / "Magistras_Galutinis"

DEST = F / "01_Duomenu_rinkiniai"
BASE = P / "results/original_vs_fusion_v6"
R = P / "results/fusion_v6"

assert P.is_dir()
assert DEST.is_dir()

print("=" * 70)
print("MAGISTRAS_GALUTINIS - DATASET DOCUMENTATION")
print("=" * 70)

# ============================================================
# 1. SAFE COPY AND SOURCE REGISTRY
# ============================================================

records = []
missing = []
conflicts = []

ALLOWED = {
    ".csv", ".json", ".yaml", ".yml",
    ".txt", ".md", ".pdf", ".png",
    ".svg", ".webp", ".xlsx", ".tsv"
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

    if not source.is_file():
        return

    if source.suffix.lower() not in ALLOWED:
        return

    if source.stat().st_size > MAX_BYTES:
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
        "section": "01_Duomenu_rinkiniai",
        "category": category,
        "generation": generation,
        "source": str(source.relative_to(ROOT)),
        "destination": str(target.relative_to(F)),
        "sha256": source_hash,
        "size_bytes": source.stat().st_size,
        "status": status
    })


def collect(source, category, terms=None,
            include_figures=False):

    if not source.exists():

        missing.append({
            "category": category,
            "source": str(source)
        })

        return

    paths = (
        [source] if source.is_file()
        else source.rglob("*")
    )

    for path in paths:

        if not path.is_file():
            continue

        relative = (
            path.relative_to(source)
            if source.is_dir()
            else Path(path.name)
        )

        parts = [
            x.lower() for x in relative.parts
        ]

        if any(x in parts for x in [
            "images", "labels", "masks",
            "weights", "cache", "caches",
            "__pycache__", "checkpoints"
        ]):
            continue

        if (
            path.suffix.lower() in {
                ".png", ".webp", ".svg"
            }
            and not include_figures
        ):
            continue

        if terms and not any(
            t.lower() in path.name.lower()
            for t in terms
        ):
            continue

        copy_file(path, category)


META_TERMS = [
    "manifest", "summary", "audit",
    "report", "config", "lock",
    "registry", "split", "distribution",
    "statistics", "train.csv", "val.csv",
    "valid.csv", "test.csv", "data.yaml",
    "dataset", "inventory", "annotation"
]

# ============================================================
# 2. SOURCE DATASETS
# ============================================================

collect(
    ROOT / "data/master/metadata",
    "01_Duomenu_saltiniai"
)

for folder in [
    P / "data/candidate_manifests",
    P / "data/master/metadata",
    P / "reports"
]:

    if folder.exists():

        collect(
            folder,
            "01_Duomenu_saltiniai",
            META_TERMS
        )

print("[1/9] Source dataset documentation collected")

# ============================================================
# 3. CLASSIFICATION DATASETS
# ============================================================

for project in [ROOT, P]:

    folder = project / "data/splits"

    if not folder.exists():
        continue

    for dataset in folder.iterdir():

        if not dataset.is_dir():
            continue

        name = dataset.name.lower()

        if any(x in name for x in [
            "classification", "densenet"
        ]):

            collect(
                dataset,
                "02_Klasifikavimas",
                META_TERMS
            )

print("[2/9] Classification datasets collected")

# ============================================================
# 4. DETECTION DATASETS
# ============================================================

for project in [ROOT, P]:

    for folder in [
        project / "data",
        project / "data/derived"
    ]:

        if not folder.exists():
            continue

        for dataset in folder.iterdir():

            if not dataset.is_dir():
                continue

            name = dataset.name.lower()

            if any(x in name for x in [
                "detection",
                "fracture_yolo",
                "fracture_detection"
            ]):

                collect(
                    dataset,
                    "03_Detektavimas",
                    META_TERMS
                )

print("[3/9] Detection datasets collected")

# ============================================================
# 5. ANATOMY DATASETS
# ============================================================

for project in [ROOT, P]:

    for folder in [
        project / "data",
        project / "data/derived"
    ]:

        if not folder.exists():
            continue

        for dataset in folder.iterdir():

            if (
                dataset.is_dir()
                and "anatomy" in dataset.name.lower()
            ):

                collect(
                    dataset,
                    "04_Anatomijos_segmentavimas",
                    META_TERMS
                )

print("[4/9] Anatomy datasets collected")

# ============================================================
# 6. TEST DATASETS
# ============================================================

for name in [
    "TEST212",
    "TEST_EXTENSION",
    "TEST515",
    "TEST514",
    "TEST501",
    "TEST1016",
    "TEST1015"
]:

    folder = R / "final_test_evaluation" / name

    if folder.exists():

        collect(
            folder,
            "05_Testavimo_rinkiniai",
            [
                "manifest",
                "preparation",
                "protected_overlap",
                "dataset_summary",
                "dataset_registry",
                "independence"
            ]
        )

print("[5/9] Test dataset documentation collected")

# ============================================================
# 7. DUPLICATE AUDITS
# ============================================================

audit_registry = (
    BASE / "training_exposure_audit"
    / "remaining_patient_audit"
    / "existing_duplicate_audits.csv"
)

assert audit_registry.is_file()

audit_files = pd.read_csv(audit_registry)

for value in audit_files["path"]:

    path = Path(value)

    if not path.is_absolute():
        path = ROOT / path

    if path.exists():

        copy_file(
            path,
            "06_Dublikatu_auditai"
        )

    else:

        missing.append({
            "category": "06_Dublikatu_auditai",
            "source": str(path)
        })

print("[6/9] Duplicate audit evidence collected")

# ============================================================
# 8. PATIENT AND TRAINING EXPOSURE AUDITS
# ============================================================

collect(
    BASE / "training_exposure_audit",
    "07_Pacientu_nepriklausomumas"
)

print("[7/9] Independence audit evidence collected")

# ============================================================
# 9. ANNOTATION QUALITY
# ============================================================

for name in [
    "bbox_v3_quality_audit",
    "bonefract_manual_review",
    "BoneFract_duplicate_review_v1",
    "anatomy_v5_refinement_comparison"
]:

    folder = P / "results" / name

    if folder.exists():

        collect(
            folder,
            "08_Anotaciju_kokybe",
            include_figures=True
        )

for folder in [
    P / "results/anatomy_segmentation",
    P / "results/detector_mix_v1"
]:

    if folder.exists():

        collect(
            folder,
            "08_Anotaciju_kokybe",
            [
                "annotation",
                "quality",
                "refinement",
                "correction",
                "manual_review"
            ]
        )

print("[8/9] Annotation quality evidence collected")

# ============================================================
# 10. DATASET EVOLUTION
# ============================================================

collect(
    BASE / "research_evolution/dataset_evolution.csv",
    "09_Duomenu_evoliucija"
)

collect(
    BASE / "final_comparison/figures",
    "09_Duomenu_evoliucija",
    ["classification_dataset_evolution"],
    include_figures=True
)

# ============================================================
# 11. DATASET DOCUMENTATION SUMMARY
# ============================================================

summary = """# Duomenu rinkiniu dokumentacija

## Paskirtis

Saugoma pirminiu ir isvestiniu duomenu rinkiniu
dokumentacija, anotaciju kilme, duomenu versijos,
kokybes auditai ir testavimo imciu sudetis.

## Pagrindiniai duomenu saltiniai

- MURA
- PediaSHF
- Mendeley
- BoneFract
- FracAtlas

## Duomenu nepriklausomumas

Tikslus vaizdu sutapimai vertinti SHA256 metodu.
Papildomai naudoti ankstesni pHash ir dHash auditai,
rankine vizualine perziura ir pacientu identifikatoriai.

Patikrintu nauju TRAIN ir VALID rinkiniu tikslus
persidengimas su NEW212 nenustatytas.

SHARED117 imtyje nustatyti du nauju klasifikavimo
rinkiniu pacientu persidengimo atvejai.

Visiskas pacientu nepriklausomumas ir transformuotu
dublikatu nebuvimas nepatvirtinti.

## Testavimo imtys

- TEST212: pagrindinis fiksuotas testas.
- TEST289: papildomas tiriamasis testas.
- TEST501: TEST212 ir TEST289 junginys.
- TEST515: papildomas retrospektyvus testas.
- TEST514: TEST515 jautrumo analizes poimtis.
- TEST1016: TEST501 ir TEST515 junginys.
- TEST1015: jungtine jautrumo analizes imtis.

Jungtines imtys nelaikomos papildomais nepriklausomais
testavimo eksperimentais.

## Failu saugojimas

Originalus failai neperkeliami ir neistrinami.
Kopijos tikrinamos SHA256 kontrolinemis sumomis.
Islaikoma originali saltiniu katalogu struktura.

Rentgenogramos, modeliu svoriai ir kaukiu vaizdai
siame etape nedubliuojami.

Automatinis dokumentu surinkimas negarantuoja,
kad visi metodiniai saltiniai jau surasti.
"""

readme = DEST / "README.md"

if not readme.exists():

    readme.write_text(
        summary,
        encoding="utf-8"
    )

# ============================================================
# 12. GLOBAL ARTIFACT REGISTRY
# ============================================================

registry = pd.DataFrame(records)

assert not registry.empty

registry = registry.drop_duplicates(
    subset=["destination"]
)

local_registry = DEST / "dataset_artifact_registry.csv"

registry.to_csv(
    local_registry,
    index=False
)

global_registry = (
    F / "00_Darbo_eiga"
    / "global_artifact_registry.csv"
)

if global_registry.exists():

    previous = pd.read_csv(
        global_registry,
        low_memory=False
    )

    combined = pd.concat(
        [previous, registry],
        ignore_index=True
    )

    combined = combined.drop_duplicates(
        subset=["destination"],
        keep="last"
    )

else:

    combined = registry.copy()

combined.to_csv(
    global_registry,
    index=False
)

pd.DataFrame(
    missing,
    columns=["category", "source"]
).to_csv(
    DEST / "missing_source_paths.csv",
    index=False
)

pd.DataFrame(
    conflicts,
    columns=["source", "destination"]
).to_csv(
    DEST / "copy_conflicts.csv",
    index=False
)

# ============================================================
# 13. FINAL REPORT
# ============================================================

report = {
    "status": "DATASET_DOCUMENTATION_COLLECTED",
    "timestamp": datetime.now().isoformat(),
    "registered_files": len(registry),
    "newly_copied": int(
        (registry["status"] == "COPIED").sum()
    ),
    "already_verified": int(
        (registry["status"] == "ALREADY_VERIFIED").sum()
    ),
    "total_size_mb": round(
        registry["size_bytes"].sum() / 1024**2, 2
    ),
    "missing_source_paths": len(missing),
    "copy_conflicts": len(conflicts),
    "global_registry_entries": len(combined),
    "original_files_modified": False,
    "original_files_deleted": False,
    "model_weights_copied": False,
    "new_training": False,
    "new_inference": False,
    "documentation_completeness_verified": False
}

(DEST / "dataset_documentation_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("[9/9] Dataset evolution and registry saved")

print("\n[DOCUMENTATION BY CATEGORY]")

print(
    registry.groupby("category")
    .size()
    .to_string()
)

print("\n[FINAL STATUS]")

for key, value in report.items():

    print(f"{key}: {value}")

print("\nDATASET DOCUMENTATION COLLECTION COMPLETE")

