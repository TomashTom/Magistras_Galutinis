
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
from collections import Counter
import pandas as pd
import json
import hashlib
import ast
import re
import time

START = time.time()

ROOT = Path(str(_V7_ROOT))
P = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"
V7 = P / "Full_Fusion_V7_Experimental"
FINAL = Path(str(_V7_HISTORY))

SCI = FINAL / "results/final_scientific_results"
TERM = V7 / "results/scientific_terminology/universal/final"
OUT = V7 / "results/scientific_design"

OUT.mkdir(parents=True, exist_ok=True)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read_text(p):
    return p.read_text(encoding="utf-8-sig", errors="replace")

def read_json(p):
    return json.loads(read_text(p))

print("=" * 65)
print("V7.51.8.1 - SCIENTIFIC DESIGN SOURCES")
print("=" * 65)

# =====================================================
# 1. PROTECT ORIGINAL SCIENTIFIC RESULTS
# =====================================================

protected = {}

for base in [
    SCI,
    V7 / "results/final_scientific_results",
    TERM
]:
    if base.exists():
        for p in base.rglob("*"):
            if p.is_file():
                protected[p] = sha(p)

lock = V7 / "results/final_method_selection/full_fusion_v7_final_method_lock.json"

assert lock.exists(), lock

protected[lock] = sha(lock)

print("Protected original files:", len(protected))

# =====================================================
# 2. EXISTING REPRODUCTION CATALOGS
# =====================================================

catalog_names = [
    "scientific_reproduction_scripts.csv",
    "final_scientific_results_catalog.csv",
    "final_scientific_results_summary.csv",
    "final_evaluation_programs.json",
    "experiment_workflow.json",
    "full_fusion_v6_method_summary.json"
]

catalogs = {}

for base in [FINAL, P]:
    for name in catalog_names:
        for p in base.rglob(name):
            if p in catalogs:
                continue

            if p.suffix.lower() == ".csv":
                df = pd.read_csv(p, dtype=str).fillna("")

                catalogs[p] = {
                    "columns": list(df.columns),
                    "rows": df.to_dict("records")
                }

            else:
                catalogs[p] = read_json(p)

print("Reproduction catalogs:", len(catalogs))

# =====================================================
# 3. LOCATE ORIGINAL FIGURE GENERATORS
# =====================================================

generators = []
seen = set()

skip_dirs = {
    ".venv", "venv", "__pycache__", ".git",
    "node_modules", "site-packages",
    "datasets", "images", "labels", "weights",
    "runs", "checkpoints"
}

for base in [FINAL / "reproduce", P]:

    if not base.exists():
        continue

    for p in base.rglob("*.py"):

        if any(x.lower() in skip_dirs for x in p.parts):
            continue

        name = p.name.lower()

        if not any(x in name for x in [
            "scientific", "figure", "plot",
            "visual", "publication", "report"
        ]):
            continue

        if any(x in name for x in [
            "standardized", "compact",
            "historical_figures", "gallery",
            "design_sources"
        ]):
            continue

        source = read_text(p)

        if "savefig" not in source:
            continue

        digest = sha(p)

        if digest in seen:
            continue

        seen.add(digest)

        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue

        functions = []
        output_assignments = []
        layout_calls = Counter()

        for node in ast.walk(tree):

            if isinstance(node, ast.FunctionDef):
                functions.append(node.name)

            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        if any(x in target.id.upper() for x in [
                            "OUT", "FIG", "RESULT"
                        ]):
                            output_assignments.append({
                                "name": target.id,
                                "expression": ast.unparse(node.value)
                            })

            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute):
                    method = node.func.attr

                    if method in {
                        "savefig", "legend", "set_title",
                        "suptitle", "tight_layout",
                        "subplots_adjust", "subplots",
                        "set_xlabel", "set_ylabel"
                    }:
                        layout_calls[method] += 1

        generators.append({
            "path": str(p),
            "sha256": digest,
            "functions": functions,
            "output_assignments": output_assignments,
            "layout_calls": dict(layout_calls),
            "source": source
        })

print("Unique figure generators:", len(generators))

# =====================================================
# 4. FACTUAL MODEL CONFIGURATIONS
# =====================================================

config_names = {
    "args.yaml", "args.yml",
    "config.yaml", "config.yml", "config.json",
    "train_config.json", "training_config.json",
    "model_config.json", "dataset_config.json",
    "classifier_mix_config.json",
    "detector_mix_config.json",
    "anatomy_mix_config.json",
    "gradcam_mix_config.json"
}

configs = []
seen_configs = set()

for base in [P, FINAL / "reproduce"]:

    if not base.exists():
        continue

    for p in base.rglob("*"):

        if not p.is_file():
            continue

        if p.name.lower() not in config_names:
            continue

        if any(x.lower() in skip_dirs for x in p.parts):
            continue

        if p.stat().st_size > 2_000_000:
            continue

        digest = sha(p)

        if digest in seen_configs:
            continue

        seen_configs.add(digest)

        configs.append({
            "path": str(p),
            "sha256": digest,
            "content": read_text(p)
        })

print("Unique configuration files:", len(configs))

# =====================================================
# 5. MODEL TRAINING PROGRAMS
# =====================================================

training = []
seen_training = set()

for base in [P, FINAL / "reproduce"]:

    if not base.exists():
        continue

    for p in base.rglob("*.py"):

        if any(x.lower() in skip_dirs for x in p.parts):
            continue

        name = p.name.lower()

        if not any(x in name for x in [
            "train", "finetune", "fine_tune"
        ]):
            continue

        if any(x in name for x in [
            "audit", "verify", "inventory",
            "check", "gallery", "report"
        ]):
            continue

        source = read_text(p)

        if not any(x in source.lower() for x in [
            "densenet", "convnext", "efficientnet",
            "resnet", "swin", "yolo", "fasterrcnn"
        ]):
            continue

        digest = sha(p)

        if digest in seen_training:
            continue

        seen_training.add(digest)

        training.append({
            "path": str(p),
            "sha256": digest,
            "source": source
        })

print("Unique training programs:", len(training))

# =====================================================
# 6. EXISTING TERMINOLOGY
# =====================================================

registry = pd.read_csv(
    TERM / "terminology_registry.csv",
    dtype=str
).fillna("")

pending_path = TERM / "algorithm_definitions_pending.csv"

pending = (
    pd.read_csv(pending_path, dtype=str).fillna("")
    if pending_path.exists()
    else pd.DataFrame()
)

print("Terminology records:", len(registry))
print("Pending algorithm definitions:", len(pending))

# =====================================================
# 7. BUILD FACTUAL EVIDENCE FOR MODEL VARIANTS
# =====================================================

pattern = re.compile(
    r"V[2-6][A-Za-z]?_"
    r"(?:DenseNet(?:161)?|ConvNeXtTiny|"
    r"EfficientNetV2S|ResNet50|SwinTiny)"
    r"(?:_[A-Z])?"
    r"|(?:YOLOv8s|YOLO11s|YOLO26s|FasterRCNN)"
    r"_V[2-6](?:_[A-Z])?"
)

model_ids = sorted({
    x for x in registry["technical_id"]
    if pattern.fullmatch(x)
})

evidence = []

for model in model_ids:

    aliases = {
        model,
        model.replace("DenseNet161", "DenseNet")
    }

    if re.search(r"DenseNet_[A-Z]$", model):
        aliases.add(
            model.replace("DenseNet_", "DenseNet161_")
        )

    config_matches = []
    program_matches = []

    for cfg in configs:

        searchable = cfg["path"] + "\n" + cfg["content"]

        if any(a.lower() in searchable.lower() for a in aliases):
            config_matches.append(cfg["path"])

    for prog in training:

        searchable = prog["path"] + "\n" + prog["source"]

        if any(a.lower() in searchable.lower() for a in aliases):
            program_matches.append(prog["path"])

    evidence.append({
        "model_id": model,
        "configuration_matches": config_matches,
        "training_program_matches": program_matches,
        "evidence_found": bool(
            config_matches or program_matches
        ),
        "semantic_definition_verified": False
    })

print("Model identifiers:", len(model_ids))
print(
    "Models with candidate evidence:",
    sum(x["evidence_found"] for x in evidence)
)

# =====================================================
# 8. EXPORT DESIGN SOURCE PACKAGE
# =====================================================

package = {
    "catalogs": {
        str(p): value
        for p, value in catalogs.items()
    },
    "figure_generators": generators,
    "training_configurations": configs,
    "training_programs": training,
    "model_evidence": evidence,
    "pending_algorithm_definitions":
        pending.to_dict("records"),
    "terminology": registry.to_dict("records")
}

package_path = OUT / "scientific_design_sources.json"

package_path.write_text(
    json.dumps(package, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

pd.DataFrame([
    {
        "path": g["path"],
        "sha256": g["sha256"],
        "savefig_calls": g["layout_calls"].get("savefig", 0),
        "legend_calls": g["layout_calls"].get("legend", 0),
        "title_calls": g["layout_calls"].get("set_title", 0)
    }
    for g in generators
]).to_csv(
    OUT / "figure_generators.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame([
    {
        "model_id": e["model_id"],
        "configuration_matches":
            len(e["configuration_matches"]),
        "training_program_matches":
            len(e["training_program_matches"]),
        "evidence_found": e["evidence_found"],
        "semantic_definition_verified": False
    }
    for e in evidence
]).to_csv(
    OUT / "model_definition_evidence.csv",
    index=False,
    encoding="utf-8-sig"
)

# =====================================================
# 9. INTEGRITY CHECK
# =====================================================

for p, digest in protected.items():
    assert sha(p) == digest, p

print("\n[FIGURE GENERATORS]")

for g in generators[:20]:
    print(Path(g["path"]).name)

if len(generators) > 20:
    print("Additional generators:", len(generators) - 20)

print("\n[INTEGRITY]")
print("Original scientific results: PASS")
print("Terminology registry: PASS")
print("Final V7 method lock: PASS")
print("Semantic definitions: PENDING REVIEW")
print("Package SHA256:", sha(package_path))
print("Package MiB:", round(package_path.stat().st_size / 2**20, 2))
print("Elapsed seconds:", round(time.time() - START, 2))
print("Output:", package_path)
print("=" * 65)
print("SCIENTIFIC_DESIGN_SOURCES_PREPARED")
print("=" * 65)
