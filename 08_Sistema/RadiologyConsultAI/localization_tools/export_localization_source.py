from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from collections import Counter

APP = Path(__file__).resolve().parents[1]
WEB = APP / "RadiologyConsultAI.Web"

OUTPUT = (
    APP / "localization_tools"
    / "LOCALIZATION_SOURCE.zip"
)

EXCLUDED = {
    "bin", "obj", ".vs", ".git",
    "node_modules", "lib", "uploads",
    "migrations", "__pycache__"
}

OLD_FILES = {
    "index_backup.cshtml",
    "index_v1.cshtml"
}

selected = []

for path in WEB.rglob("*"):

    if not path.is_file():
        continue

    relative = path.relative_to(WEB)

    if any(
        part.lower() in EXCLUDED
        for part in relative.parts
    ):
        continue

    if path.name.lower() in OLD_FILES:
        continue

    if path.name.endswith(".min.js"):
        continue

    suffix = path.suffix.lower()

    allowed = suffix in {
        ".cshtml", ".cs", ".js", ".resx"
    }

    if suffix == ".json":

        allowed = path.name in {
            "method_catalog.json",
            "architecture_catalog.json",
            "research-manifest.json",
            "lt-LT.json",
            "en-US.json"
        }

    if allowed:
        selected.append(path)

counts = Counter()

with ZipFile(
    OUTPUT,
    "w",
    compression=ZIP_DEFLATED
) as archive:

    for path in sorted(selected):

        archive.write(
            path,
            path.relative_to(APP).as_posix()
        )

        counts[path.suffix.lower()] += 1

print("\n=== LOCALIZATION SOURCE EXPORT ===")

for suffix, count in sorted(counts.items()):
    print(f"{suffix}: {count}")

print("\nTotal files:", len(selected))
print(
    "Archive size:",
    round(OUTPUT.stat().st_size / 1024, 2),
    "KB"
)

print("Model weights: EXCLUDED")
print("Uploaded images: EXCLUDED")
print("Database files: EXCLUDED")
print("Configuration files: EXCLUDED")
print("Application source: UNCHANGED")
print("STATUS: EXPORT COMPLETE")
print("Archive:", OUTPUT)
