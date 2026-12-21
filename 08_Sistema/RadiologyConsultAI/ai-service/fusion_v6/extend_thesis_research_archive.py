import json
import csv
import shutil
import hashlib
from pathlib import Path
from collections import Counter

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

OUT = EXP / "results/thesis_results_archive"
SUPPLEMENT = OUT / "scientific_documentation"

SUPPLEMENT.mkdir(parents=True, exist_ok=True)

print("=" * 75)
print("MASTER THESIS - SCIENTIFIC DOCUMENTATION ARCHIVE")
print("=" * 75)

def sha256_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


SKIP_DIRS = {
    ".venv", "venv", ".git", "__pycache__",
    "node_modules", "bin", "obj",
    "weights", "checkpoints",
    "images", "labels", "raw_data",
    "datasets", "data",
    "heatmaps", "masks", "vote_maps",
    "thesis_results_archive",
    "site-packages"
}

CODE_EXTENSIONS = {
    ".py", ".ipynb", ".cs", ".cshtml",
    ".ps1", ".js", ".ts", ".html",
    ".css", ".sql", ".csproj"
}

DIAGRAM_EXTENSIONS = {
    ".puml", ".plantuml", ".mmd",
    ".mermaid", ".drawio", ".dot",
    ".vsdx"
}

DOCUMENT_EXTENSIONS = {
    ".md", ".tex", ".docx", ".doc",
    ".pptx", ".pdf", ".rst", ".txt"
}

TABLE_EXTENSIONS = {
    ".csv", ".xlsx", ".xls", ".tsv"
}

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg",
    ".svg", ".tif", ".tiff",
    ".webp", ".bmp"
}

CONFIG_EXTENSIONS = {
    ".yaml", ".yml", ".json", ".toml"
}

SENSITIVE_NAMES = {
    ".env", "secrets.json",
    "credentials.json",
    "appsettings.development.json"
}


def classify(path):

    name = path.name.lower()
    suffix = path.suffix.lower()

    if name in SENSITIVE_NAMES:
        return None

    if suffix in CODE_EXTENSIONS:
        return "source_code"

    if suffix in DIAGRAM_EXTENSIONS:
        return "diagrams"

    if suffix == ".tex":
        return "mathematical_formulas"

    if suffix in DOCUMENT_EXTENSIONS:
        return "documentation"

    if suffix in TABLE_EXTENSIONS:
        return "tables"

    if suffix in IMAGE_EXTENSIONS:
        return "figures_and_visualizations"

    if suffix in CONFIG_EXTENSIONS:

        if any(word in name for word in [
            "config", "registry", "frozen",
            "calibrator", "report", "summary",
            "audit", "metrics", "manifest",
            "plan", "method"
        ]):
            return "configurations_and_reports"

    return None


records = []
counts = Counter()
total_bytes = 0


def archive_file(path, source_root, source_name):

    global total_bytes

    relative = path.relative_to(source_root)

    if set(x.lower() for x in relative.parts[:-1]) & SKIP_DIRS:
        return

    category = classify(path)

    if category is None:
        return

    destination = (
        SUPPLEMENT / category /
        source_name / relative
    )

    destination.parent.mkdir(
        parents=True, exist_ok=True
    )

    original_hash = sha256_file(path)

    if (
        not destination.exists()
        or sha256_file(destination) != original_hash
    ):
        shutil.copy2(path, destination)

    assert sha256_file(destination) == original_hash

    size = destination.stat().st_size

    records.append({
        "source": source_name,
        "category": category,
        "original_path": str(path.resolve()),
        "archive_path": str(destination.resolve()),
        "size_bytes": size,
        "sha256": original_hash,
        "verified": True
    })

    counts[category] += 1
    total_bytes += size


import os

def scan(root, source_name, excluded_roots=None):

    excluded_roots = {
        str(p.resolve())
        for p in (excluded_roots or [])
    }

    before = len(records)

    for current, dirs, files in os.walk(root):

        current = Path(current)

        dirs[:] = [
            d for d in dirs
            if d.lower() not in SKIP_DIRS
            and str((current / d).resolve())
                not in excluded_roots
        ]

        for filename in files:

            archive_file(
                current / filename,
                root,
                source_name
            )

    print(
        source_name,
        "| archived:", len(records)-before
    )


# Independent experiment.

scan(
    EXP,
    "independent_experiment"
)

# Earlier Magistras_v2 experiments.
# Do not scan the independent experiment twice.

scan(
    MAIN,
    "previous_magistras_v2",
    excluded_roots=[EXP]
)


# Scientific documentation sections.

sections = [
    "mathematical_formulas",
    "system_architecture",
    "algorithm_diagrams",
    "research_methodology",
    "research_conclusions",
    "word_ready"
]

for name in sections:

    (SUPPLEMENT / name).mkdir(
        parents=True,
        exist_ok=True
    )


# Inventory of source files containing
# mathematical and algorithmic implementations.

formula_keywords = [
    "fusion",
    "calibrat",
    "gradcam",
    "grad_cam",
    "anatomy",
    "classifier_mix",
    "detector_mix",
    "bootstrap",
    "ablation",
    "zone",
    "metric",
    "ranking",
    "candidate_features"
]

formula_sources = [
    row for row in records
    if row["category"] == "source_code"
    and any(
        keyword in Path(row["original_path"]).name.lower()
        for keyword in formula_keywords
    )
]

formula_index = (
    SUPPLEMENT / "mathematical_formulas"
    / "formula_source_registry.csv"
)

with formula_index.open(
    "w", newline="", encoding="utf-8-sig"
) as f:

    fields = [
        "source", "category",
        "original_path", "archive_path",
        "size_bytes", "sha256", "verified"
    ]

    writer = csv.DictWriter(f, fieldnames=fields)

    writer.writeheader()
    writer.writerows(formula_sources)


# Save complete supplement manifest.

manifest = SUPPLEMENT / "documentation_manifest.csv"

with manifest.open(
    "w", newline="", encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "source", "category",
            "original_path", "archive_path",
            "size_bytes", "sha256", "verified"
        ]
    )

    writer.writeheader()
    writer.writerows(records)


report = {
    "status": "THESIS_DOCUMENTATION_SOURCES_ARCHIVED",
    "archived_files": len(records),
    "categories": dict(counts),
    "formula_source_files": len(formula_sources),
    "archive_size_mb": round(total_bytes/1024**2, 2),
    "sha256_verified_files": len(records),
    "previous_experiments_included": True,
    "original_files_modified": False,
    "original_files_deleted": False,
    "model_weights_copied": False,
    "raw_datasets_copied": False,
    "mathematical_formulas_fully_documented": False,
    "new_diagrams_generated": False,
    "word_document_generated": False,
    "protected_test_inference_performed": False
}

(SUPPLEMENT / "documentation_archive_summary.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))

print("\nRESULTS:", SUPPLEMENT)

