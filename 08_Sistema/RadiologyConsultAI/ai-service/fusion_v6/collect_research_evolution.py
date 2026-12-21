from pathlib import Path
import pandas as pd
import json
import re

ROOT = Path.cwd()
P = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

BASE = P / "results/original_vs_fusion_v6"
OUT = BASE / "research_evolution"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("RESEARCH EVOLUTION - EXPERIMENT EVIDENCE")
print("=" * 70)

# ============================================================
# 1. EXPERIMENT ARTIFACT INVENTORY
# ============================================================

records = []

def component(path):

    s = str(path).lower()

    if any(x in s for x in [
        "gradcam", "grad_cam", "layercam"
    ]):
        return "GRADCAM"

    if any(x in s for x in [
        "anatomy", "segmentation"
    ]):
        return "ANATOMY"

    if any(x in s for x in [
        "detector", "detection",
        "fasterrcnn", "faster_rcnn",
        "fracture_yolo"
    ]):
        return "DETECTION"

    if any(x in s for x in [
        "classification", "classifier",
        "densenet", "convnext",
        "efficientnet", "resnet", "swin"
    ]):
        return "CLASSIFICATION"

    if "fusion" in s:
        return "FUSION"

    return "OTHER"

terms = [
    "summary", "metrics", "comparison",
    "config", "args", "history",
    "training", "manifest", "report",
    "ablation", "registry", "lock",
    "results", "evaluation"
]

for generation, project in [
    ("OLD", ROOT),
    ("NEW", P)
]:

    for name in [
        "results", "models", "reports",
        "logs", "config", "data/splits"
    ]:

        folder = project / name

        if not folder.exists():
            continue

        for path in folder.rglob("*"):

            if not path.is_file():
                continue

            if path.suffix.lower() not in [
                ".csv", ".json", ".yaml", ".yml"
            ]:
                continue

            rel = str(
                path.relative_to(project)
            ).lower()

            if any(x in rel for x in [
                "original_vs_fusion_v6",
                "final_test_evaluation",
                "thesis_ready",
                "thesis_results_archive",
                "magistrinio_tyrimo_rezultatai_atsiskaitymui"
            ]):
                continue

            if not any(
                x in path.name.lower()
                for x in terms
            ):
                continue

            records.append({
                "generation": generation,
                "component": component(rel),
                "filename": path.name,
                "path": str(path),
                "size_bytes": path.stat().st_size
            })

registry = pd.DataFrame(records).drop_duplicates()

registry.to_csv(
    OUT / "experiment_artifact_registry.csv",
    index=False
)

print("[1/5] Experiment artifacts registered:", len(registry))

print("\n[ARTIFACT COUNTS]")

print(
    registry.groupby([
        "generation", "component"
    ]).size().to_string()
)

# ============================================================
# 2. DATASET EVOLUTION
# ============================================================

audit = pd.read_csv(
    BASE / "training_exposure_audit/"
    "supplementary_audit/combined_hash_registry.csv",
    low_memory=False
)

audit = audit[
    audit["split"].isin([
        "TRAIN", "VALID", "TEST"
    ])
]

dataset_summary = (
    audit.groupby([
        "generation", "component",
        "dataset", "split"
    ])["sha256"]
    .nunique()
    .unstack(fill_value=0)
    .reset_index()
)

for col in ["TRAIN", "VALID", "TEST"]:

    if col not in dataset_summary:
        dataset_summary[col] = 0

dataset_summary["TRAIN_VALID"] = (
    dataset_summary["TRAIN"]
    + dataset_summary["VALID"]
)

dataset_summary.to_csv(
    OUT / "dataset_evolution.csv",
    index=False
)

print("\n[2/5] Dataset evolution rows:", len(dataset_summary))

# ============================================================
# 3. TRAINING HYPERPARAMETER EVIDENCE
# ============================================================

parameter_pattern = re.compile(
    r'^\s*["\']?'
    r'(epochs|epoch|best_epoch|batch|batch_size|'
    r'imgsz|image_size|input_size|lr|lr0|'
    r'learning_rate|optimizer|weight_decay|'
    r'patience|seed|dropout|momentum|'
    r'pretrained|augment|freeze|'
    r'model|architecture|arch|data|'
    r'train_csv|val_csv|test_csv|'
    r'loss|scheduler|warmup_epochs)'
    r'["\']?\s*:',
    re.I
)

hyper = []

candidates = registry[
    registry["filename"].str.contains(
        "config|args|training|lock",
        case=False,
        regex=True
    )
]

for _, row in candidates.iterrows():

    path = Path(row["path"])

    if path.suffix.lower() not in [
        ".json", ".yaml", ".yml"
    ]:
        continue

    if path.stat().st_size > 5_000_000:
        continue

    content = path.read_text(
        encoding="utf-8-sig",
        errors="replace"
    )

    for line_no, line in enumerate(
        content.splitlines(), start=1
    ):

        if parameter_pattern.search(line):

            hyper.append({
                "generation": row["generation"],
                "component": row["component"],
                "run": path.parent.name,
                "file": str(path),
                "line": line_no,
                "parameter": line.strip()
            })

hyper = pd.DataFrame(
    hyper,
    columns=[
        "generation", "component", "run",
        "file", "line", "parameter"
    ]
)

hyper.to_csv(
    OUT / "training_hyperparameter_evidence.csv",
    index=False
)

print("[3/5] Hyperparameter evidence rows:", len(hyper))

# ============================================================
# 4. COMPARISON TABLE INVENTORY
# ============================================================

tables = registry[
    registry["filename"].str.contains(
        "summary|comparison|metrics|ablation",
        case=False,
        regex=True
    )
    & registry["filename"].str.endswith(".csv")
].copy()

table_records = []

for _, row in tables.iterrows():

    path = Path(row["path"])

    try:

        df = pd.read_csv(
            path,
            nrows=5,
            low_memory=False
        )

    except Exception:
        continue

    table_records.append({
        "generation": row["generation"],
        "component": row["component"],
        "filename": row["filename"],
        "path": row["path"],
        "columns": " | ".join(df.columns)
    })

table_registry = pd.DataFrame(table_records)

table_registry.to_csv(
    OUT / "comparison_table_registry.csv",
    index=False
)

print("[4/5] Comparison tables:", len(table_registry))

# ============================================================
# 5. PRIORITY TABLES FOR FINAL COMPARISON
# ============================================================

print("\n[PRIORITY EXPERIMENT TABLES]")

priority = table_registry[
    table_registry["filename"].str.contains(
        "comparison|ablation|model_summary|method_summary",
        case=False,
        regex=True
    )
].copy()

priority.to_csv(
    OUT / "priority_comparison_tables.csv",
    index=False
)

for keys, part in priority.groupby([
    "generation", "component"
]):

    print(
        keys[0], keys[1],
        "| tables:", len(part)
    )

    for value in part["path"].head(2):

        path = Path(value)

        print(
            " ",
            "/".join(path.parts[-3:])
        )

report = {
    "experiment_artifacts": len(registry),
    "dataset_evolution_rows": len(dataset_summary),
    "hyperparameter_evidence_rows": len(hyper),
    "comparison_tables": len(table_registry),
    "priority_tables": len(priority),
    "new_training": False,
    "new_inference": False,
    "original_results_modified": False
}

(OUT / "research_evolution_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n[5/5] Research evolution evidence saved")
print("Output:", OUT)
print("RESEARCH EVOLUTION INVENTORY COMPLETE")

