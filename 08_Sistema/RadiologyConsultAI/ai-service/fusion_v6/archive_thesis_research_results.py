import csv
import json
import shutil
import hashlib
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"
OUT = RESULTS / "thesis_results_archive"

print("=" * 75)
print("MASTER THESIS - RESEARCH RESULTS ARCHIVE")
print("=" * 75)

RESEARCH_ROOTS = [
    "classifier_mix_v1",
    "detector_mix_v1",
    "anatomy_mix_v1",
    "gradcam_mix_v1",
    "fusion_v6"
]

for name in [
    "tables",
    "figures",
    "reports",
    "configurations"
]:
    (OUT / name).mkdir(
        parents=True,
        exist_ok=True
    )


def sha256_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()


def classify_artifact(path):

    suffix = path.suffix.lower()
    name = path.name.lower()

    parts = {
        x.lower()
        for x in path.parts
    }

    # Do not archive model weights,
    # raw image collections or inference arrays.

    if parts.intersection({
        "weights",
        "heatmaps",
        "masks",
        "vote_maps",
        "checkpoints",
        "images",
        "ranked_points"
    }):
        return None

    if suffix in [
        ".csv", ".xlsx", ".tsv"
    ]:
        return "tables"

    if suffix in [
        ".png", ".jpg", ".jpeg",
        ".svg", ".pdf", ".tif", ".tiff"
    ]:

        if (
            "figures" in parts
            or "plots" in parts
            or "charts" in parts
            or any(
                word in name
                for word in [
                    "confusion",
                    "curve",
                    "comparison",
                    "ablation",
                    "overview",
                    "figure",
                    "roc",
                    "precision",
                    "recall",
                    "distribution",
                    "summary",
                    "calibration"
                ]
            )
        ):
            return "figures"

        return None

    if suffix == ".json":

        if (
            "config" in name
            or "registry" in name
            or "frozen" in name
            or "lock" in name
            or "calibrator" in name
        ):
            return "configurations"

        if any(
            word in name
            for word in [
                "report",
                "summary",
                "metrics",
                "audit",
                "plan",
                "acceptance"
            ]
        ):
            return "reports"

    if suffix in [".yaml", ".yml"]:
        return "configurations"

    return None


records = []
counts = Counter()
missing_roots = []
copied_bytes = 0

for root_name in RESEARCH_ROOTS:

    source_root = RESULTS / root_name

    if not source_root.is_dir():

        missing_roots.append(root_name)

        print(
            root_name,
            "| NOT FOUND"
        )

        continue

    before = len(records)

    for path in sorted(source_root.rglob("*")):

        if not path.is_file():
            continue

        category = classify_artifact(path)

        if category is None:
            continue

        relative = path.relative_to(RESULTS)

        destination = OUT / category / relative

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        original_hash = sha256_file(path)

        if (
            not destination.exists()
            or sha256_file(destination) != original_hash
        ):

            shutil.copy2(path, destination)

        copied_hash = sha256_file(destination)

        assert copied_hash == original_hash, destination

        size = destination.stat().st_size

        records.append({
            "research_component": root_name,
            "category": category,
            "filename": path.name,
            "original_path": str(path.resolve()),
            "archive_path": str(destination.resolve()),
            "relative_archive_path": str(
                destination.relative_to(OUT)
            ),
            "size_bytes": size,
            "sha256": original_hash,
            "copy_verified": True
        })

        counts[category] += 1
        copied_bytes += size

    print(
        f"{root_name:24s}"
        f" | archived={len(records)-before}"
    )


assert records

manifest_path = OUT / "artifact_manifest.csv"

with manifest_path.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(records[0])
    )

    writer.writeheader()
    writer.writerows(records)


# Verify the most important ablation artifacts.

required = [

    RESULTS / "fusion_v6/ablation/component_ablation"
    / "classifier_ablation.csv",

    RESULTS / "fusion_v6/ablation/component_ablation"
    / "detector_ablation.csv",

    RESULTS / "fusion_v6/ablation/component_ablation"
    / "detector_lesion_ablation.csv",

    RESULTS / "fusion_v6/ablation/component_ablation"
    / "gradcam_ablation.csv",

    RESULTS / "fusion_v6/ablation/component_ablation"
    / "zone_ablation.csv",

    RESULTS / "fusion_v6/ablation/component_ablation"
    / "paired_bootstrap_differences.csv",

    RESULTS / "fusion_v6/ablation/pipeline_ablation"
    / "pipeline_cohort_summary.csv",

    RESULTS / "fusion_v6/ablation/pipeline_ablation"
    / "pipeline_primary154_summary.csv",

    RESULTS / "fusion_v6/ablation/pipeline_ablation"
    / "pipeline_bootstrap_differences.csv",

    RESULTS / "fusion_v6/ablation/pipeline_ablation"
    / "pipeline_ablation.png"
]

archived_originals = {
    x["original_path"]
    for x in records
}

missing_required = [

    str(path)

    for path in required

    if str(path.resolve())
    not in archived_originals
]


report = {

    "status":

        "THESIS_RESEARCH_ARCHIVE_COMPLETE"

        if not missing_required

        else "THESIS_RESEARCH_ARCHIVE_REVIEW_REQUIRED",

    "created_utc":

        datetime.now(
            timezone.utc
        ).isoformat(),

    "research_roots": RESEARCH_ROOTS,

    "missing_research_roots": missing_roots,

    "archived_files": len(records),

    "tables": counts["tables"],

    "figures": counts["figures"],

    "reports": counts["reports"],

    "configurations": counts["configurations"],

    "archive_size_mb":

        round(copied_bytes / 1024**2, 2),

    "sha256_verified_files": len(records),

    "required_ablation_artifacts": len(required),

    "missing_required_artifacts": missing_required,

    "original_files_deleted": False,

    "original_files_modified": False,

    "new_model_training": False,

    "new_model_inference": False,

    "artifact_manifest": str(
        manifest_path.resolve()
    ),

    "archive_path": str(
        OUT.resolve()
    )
}

(OUT / "archive_summary.json").write_text(

    json.dumps(
        report,
        indent=2,
        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

if missing_required:
    raise SystemExit(1)

