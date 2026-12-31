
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
import ast
import json
import hashlib
import re
import time
import os

START = time.perf_counter()

V7 = Path(__file__).resolve().parents[1]
P = V7.parent
ROOT = P.parent
N = Path(str(_V7_HISTORY))

OUT = V7 / "results/scientific_terminology/complete_methodology"
OUT.mkdir(parents=True, exist_ok=True)

DESIGN = (
    V7 / "results/scientific_design"
    / "scientific_design_sources.json"
)

PREVIOUS = (
    V7 / "results/scientific_terminology"
    / "method_definitions"
)

GROUPS = {
    "CLASSIFIER_TRAINING": (
        "densenet", "efficientnet", "convnext",
        "resnet", "swin", "classifier", "classification"
    ),
    "DETECTOR_TRAINING": (
        "yolov8", "yolo11", "yolo26",
        "fasterrcnn", "faster_rcnn", "detector",
        "detection"
    ),
    "ANATOMY": (
        "anatomy", "segment", "yolov8s_seg"
    ),
    "GRADCAM": (
        "gradcam", "grad_cam", "layercam"
    ),
    "CLASSIFIER_MIX": (
        "classifier_mix", "classification_mix",
        "densenet_contribution", "stacking"
    ),
    "DETECTOR_MIX": (
        "detector_mix", "wbf", "weighted_box",
        "hybrid", "consensus"
    ),
    "ANATOMY_MIX": (
        "anatomy_mix", "anatomy_ensemble"
    ),
    "ZONE_FUSION": (
        "zone_fusion", "zone_mix", "zone_score"
    ),
    "FULL_FUSION": (
        "full_fusion", "fusion_v6", "fusion_v7"
    ),
    "V7_LEARNED_METHODS": (
        "learned", "mathematical", "unified_features",
        "frozen_candidates", "final_method"
    )
}

EXCLUDED = {
    ".venv", "venv", ".git", "__pycache__",
    "node_modules", "images", "labels", "weights",
    "diagnostics", "predictions", "heatmaps",
    "publication_quality", "scientific_terminology",
    "standardized_scientific_results",
    "scientific_design"
}

CONFIG_TOKENS = (
    "config", "recipe", "hyperparameter",
    "training_args", "train_args", "method_lock",
    "freeze_manifest", "method_summary"
)

CODE_TOKENS = (
    "train", "mix", "ensemble", "fusion",
    "gradcam", "layercam", "calibrat",
    "ablation", "stacking", "contribution",
    "feature", "segment", "candidate",
    "densenet", "yolo", "fasterrcnn"
)

MAX_FILE_SIZE = 1024 * 1024

candidates = set()
errors = []
missing_references = []

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def add_file(path):

    try:
        path = Path(path)

        if (
            path.is_file()
            and path.suffix.lower() in {
                ".py", ".json", ".yaml", ".yml"
            }
            and path.stat().st_size <= MAX_FILE_SIZE
        ):
            candidates.add(path.resolve())

    except OSError as exc:
        errors.append({
            "path": str(path),
            "error": str(exc)
        })

def extract_references(obj):

    if isinstance(obj, dict):
        for value in obj.values():
            extract_references(value)

    elif isinstance(obj, list):
        for value in obj:
            extract_references(value)

    elif isinstance(obj, str):

        value = obj.strip()

        if len(value) > 500 or "\n" in value:
            return

        if not value.lower().endswith(
            (".py", ".json", ".yaml", ".yml")
        ):
            return

        path = Path(value)

        if path.is_absolute():
            options = [path]
        else:
            options = [
                ROOT / path,
                P / path,
                V7 / path,
                N / path
            ]

        found = False

        for option in options:
            if option.is_file():
                add_file(option)
                found = True

        if not found:
            missing_references.append(value)

print("=" * 65, flush=True)
print("V7.51.10.3 - COMPLETE METHODOLOGY EVIDENCE", flush=True)
print("=" * 65, flush=True)

# --------------------------------------------------
# 1. Reuse existing scientific source inventory
# --------------------------------------------------

if DESIGN.is_file():

    design = json.loads(
        DESIGN.read_text(encoding="utf-8-sig")
    )

    extract_references(design)

print(
    "Existing inventory references:",
    len(candidates),
    flush=True
)

# --------------------------------------------------
# 2. Targeted source directories only
# --------------------------------------------------

script_roots = [
    ROOT / "scripts",
    P / "scripts",
    V7 / "scripts",
    N / "reproduce"
]

for directory in script_roots:

    if not directory.is_dir():
        continue

    for current, dirs, files in os.walk(directory):

        dirs[:] = [
            d for d in dirs
            if d.lower() not in EXCLUDED
            and "backup" not in d.lower()
        ]

        for name in files:

            lower = name.lower()

            if lower.endswith(".py") and any(
                token in lower for token in CODE_TOKENS
            ):
                add_file(Path(current) / name)

            elif lower.endswith(
                (".json", ".yaml", ".yml")
            ) and any(
                token in lower for token in CONFIG_TOKENS
            ):
                add_file(Path(current) / name)

print(
    "After targeted code collection:",
    len(candidates),
    flush=True
)

# --------------------------------------------------
# 3. Known final component configurations
# --------------------------------------------------

components = [
    "classifier",
    "detector",
    "anatomy",
    "gradcam"
]

for component in components:

    directory = (
        P / "results"
        / f"{component}_mix_v1"
        / "final_component"
    )

    if directory.is_dir():

        for path in directory.iterdir():

            if path.suffix.lower() in {
                ".json", ".yaml", ".yml", ".py"
            }:
                add_file(path)

known_configs = [
    V7 / "results/final_method_selection"
       / "full_fusion_v7_final_method_lock.json",

    V7 / "results/frozen_candidates"
       / "freeze_manifest.json",

    N / "reproduce/experiments"
      / "full_fusion_v6_method_summary.json",

    N / "reproduce/experiments"
      / "experiment_workflow.json",

    N / "reproduce/experiments"
      / "final_evaluation_programs.json"
]

for path in known_configs:
    add_file(path)

print(
    "Total selected source files:",
    len(candidates),
    flush=True
)

# --------------------------------------------------
# 4. Read complete source files and deduplicate
# --------------------------------------------------

sources = {}
group_counts = Counter()
protected = {}

def classify(path, source):

    name = str(path).lower()
    result = []

    for group, tokens in GROUPS.items():

        if any(token in name for token in tokens):
            result.append(group)

    if not result:

        preview = source[:50000].lower()

        for group, tokens in GROUPS.items():

            if any(token in preview for token in tokens):
                result.append(group)

    return result or ["OTHER_SOURCE"]

for i, path in enumerate(
    sorted(candidates, key=str),
    start=1
):

    try:

        raw = path.read_bytes()
        digest = sha(raw)

        protected[str(path)] = digest

        if digest in sources:

            sources[digest]["paths"].append(str(path))
            continue

        source = raw.decode("utf-8-sig")

        groups = classify(path, source)

        record = {
            "sha256": digest,
            "paths": [str(path)],
            "groups": groups,
            "type": path.suffix.lower(),
            "bytes": len(raw),
            "source": source
        }

        if path.suffix.lower() == ".py":

            try:

                tree = ast.parse(source)

                record["functions"] = [
                    node.name
                    for node in ast.walk(tree)
                    if isinstance(
                        node,
                        (ast.FunctionDef, ast.AsyncFunctionDef)
                    )
                ]

                record["classes"] = [
                    node.name
                    for node in ast.walk(tree)
                    if isinstance(node, ast.ClassDef)
                ]

                record["syntax_status"] = "PASS"

            except SyntaxError as exc:

                record["syntax_status"] = str(exc)

        elif path.suffix.lower() == ".json":

            try:
                json.loads(source)
                record["syntax_status"] = "PASS"

            except Exception as exc:
                record["syntax_status"] = str(exc)

        sources[digest] = record

        group_counts.update(groups)

    except Exception as exc:

        errors.append({
            "path": str(path),
            "error": str(exc)
        })

    if i % 100 == 0:

        print(
            "Processed:", i, "/", len(candidates),
            "| Unique:", len(sources),
            "| Seconds:",
            round(time.perf_counter() - START, 1),
            flush=True
        )

# --------------------------------------------------
# 5. Reuse previous evidence without rescanning
# --------------------------------------------------

previous_evidence = {}

for filename in [
    "method_definition_evidence.json",
    "exact_method_configurations.json"
]:

    path = PREVIOUS / filename

    if not path.is_file():
        continue

    data = json.loads(
        path.read_text(encoding="utf-8-sig")
    )

    if filename == "exact_method_configurations.json":

        records = data.get("definitions", [])

        filtered = []

        for record in records:

            definition = record.get("definition", {})

            # Remove individual image diagnostics.
            if isinstance(definition, dict):

                if (
                    "image_path" in definition
                    or "zone_diagnostics" in definition
                    or "mask_area_pixels" in definition
                ):
                    continue

            filtered.append(record)

        previous_evidence[filename] = {
            "original_records": len(records),
            "retained_records": len(filtered),
            "definitions": filtered
        }

    else:

        previous_evidence[filename] = data

# --------------------------------------------------
# 6. Verify source integrity
# --------------------------------------------------

for path, digest in protected.items():

    assert sha(Path(path).read_bytes()) == digest, path

# --------------------------------------------------
# 7. Save complete evidence package
# --------------------------------------------------

package = {
    "status": "SOURCE_EVIDENCE_COLLECTED",
    "semantic_verification": "PENDING",
    "unique_source_files": len(sources),
    "source_files_verified": len(protected),
    "groups": dict(group_counts),
    "sources": list(sources.values()),
    "previous_evidence": previous_evidence,
    "missing_references": sorted(
        set(missing_references)
    ),
    "read_errors": errors
}

target = OUT / "complete_methodology_evidence.json"

target.write_text(
    json.dumps(
        package,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

# Separate packages for easier scientific review.

for group in GROUPS:

    selected = [
        record
        for record in sources.values()
        if group in record["groups"]
    ]

    path = OUT / f"{group.lower()}.json"

    path.write_text(
        json.dumps(
            {
                "group": group,
                "sources": selected,
                "semantic_verification": "PENDING"
            },
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

print("-" * 65)

for group in GROUPS:

    print(
        group,
        "| Unique sources:",
        group_counts[group]
    )

print("-" * 65)
print("Selected source files:", len(candidates))
print("Unique source files:", len(sources))
print("Verified original sources:", len(protected))
print("Missing inventory references:",
      len(set(missing_references)))
print("Read errors:", len(errors))
print("Original source integrity: PASS")
print("Semantic verification: PENDING")
print("Package MiB:",
      round(target.stat().st_size / 1048576, 3))
print("Elapsed seconds:",
      round(time.perf_counter() - START, 2))
print("Package:", target)
print("=" * 65)
