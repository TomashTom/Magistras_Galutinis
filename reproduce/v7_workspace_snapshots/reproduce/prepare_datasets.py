import argparse
import csv
import hashlib
import json
import shutil
import tempfile
import zipfile

from pathlib import Path, PurePosixPath
from collections import Counter

BASE = Path(__file__).resolve().parent
REGISTRY = BASE / "datasets"

DATASETS = (
    "TEST212",
    "TEST289",
    "TEST501",
    "TEST514",
    "TEST515",
    "TEST1015",
    "TEST1016"
)

SOURCES = (
    "MURA",
    "PediaSHF",
    "Mendeley",
    "BoneFract",
    "FracAtlas"
)

EXPECTED_COUNTS = {
    "TEST212": (212, 106, 106),
    "TEST289": (289, 63, 226),
    "TEST501": (501, 169, 332),
    "TEST514": (514, 254, 260),
    "TEST515": (515, 255, 260),
    "TEST1015": (1015, 423, 592),
    "TEST1016": (1016, 424, 592)
}


def read_csv(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def safe_relative(value):
    path = PurePosixPath(value.replace("\\", "/"))

    if (
        not value
        or path.is_absolute()
        or ".." in path.parts
        or ":" in value
    ):
        raise ValueError(f"Unsafe relative path: {value}")

    return path.as_posix()


def contained_path(base, relative):
    base = base.resolve()
    path = (base / safe_relative(relative)).resolve()

    if not path.is_relative_to(base):
        raise ValueError("Path escapes source directory")

    return path


def unique_index(rows, key):
    result = {}

    for row in rows:
        value = row[key]

        if value in result:
            raise RuntimeError(f"Duplicate registry key: {value}")

        result[value] = row

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Reconstruct fixed Full Fusion V6 test datasets."
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=DATASETS
    )

    parser.add_argument(
        "--sources",
        required=True,
        type=Path
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path
    )

    args = parser.parse_args()

    config_path = args.sources.resolve()

    config = json.loads(
        config_path.read_text(encoding="utf-8-sig")
    )

    source_roots = {}

    for name in SOURCES:
        if name not in config:
            continue

        path = Path(config[name])

        if not path.is_absolute():
            path = config_path.parent / path

        source_roots[name] = path.resolve()

    registry = unique_index(
        read_csv(REGISTRY / "image_registry.csv"),
        "sha256"
    )

    locations = unique_index(
        read_csv(REGISTRY / "verified_source_locations.csv"),
        "sha256"
    )

    membership = read_csv(
        REGISTRY / f"{args.dataset}.csv"
    )

    members = [r["sha256"] for r in membership]

    if len(members) != len(set(members)):
        raise RuntimeError("Duplicate dataset membership")

    positive = sum(
        int(registry[h]["gt_fracture"])
        for h in members
    )

    actual_counts = (
        len(members),
        positive,
        len(members) - positive
    )

    if actual_counts != EXPECTED_COUNTS[args.dataset]:
        raise RuntimeError("Dataset membership count mismatch")

    annotation_rows = read_csv(
        REGISTRY / "annotation_registry.csv"
    )

    annotations = {}

    for row in annotation_rows:
        key = (row["dataset"], row["image_id"])

        if key in annotations:
            raise RuntimeError("Duplicate annotation registry key")

        annotations[key] = row

    output = args.output.resolve()

    if output.exists():
        raise RuntimeError(
            "Output directory already exists. "
            "Overwriting is disabled."
        )

    for base in source_roots.values():
        if output.is_relative_to(base):
            raise RuntimeError(
                "Output cannot be inside a source dataset."
            )

    output.parent.mkdir(parents=True, exist_ok=True)

    temporary = Path(tempfile.mkdtemp(
        prefix=f".{args.dataset}_",
        dir=output.parent
    ))

    archives = {}
    records = []
    source_counts = Counter()
    annotation_count = 0

    print(f"\nDataset: {args.dataset}")
    print(f"Expected images: {len(members)}")

    try:
        for index, expected in enumerate(members, 1):

            row = registry[expected]
            location = locations[expected]
            source = row["source"]

            if location["source"] != source:
                raise RuntimeError("Source registry mismatch")

            if source not in source_roots:
                raise RuntimeError(
                    f"Source not configured: {source}"
                )

            root = source_roots[source]

            relative = safe_relative(
                location["source_relative_path"]
            )

            storage = location["storage_type"]

            if storage == "EXTRACTED":

                original = contained_path(root, relative)

                if not original.is_file():
                    raise FileNotFoundError(original)

                data = original.read_bytes()

            elif storage == "ZIP":

                archive_path = contained_path(
                    root, location["archive_name"]
                )

                if archive_path not in archives:
                    archives[archive_path] = zipfile.ZipFile(
                        archive_path
                    )

                data = archives[archive_path].read(relative)

            else:
                raise RuntimeError(
                    f"Unknown storage type: {storage}"
                )

            if sha256(data) != expected:
                raise RuntimeError(
                    f"Original image SHA256 mismatch: {expected}"
                )

            suffix = PurePosixPath(relative).suffix.lower()

            if suffix not in (
                ".png", ".jpg", ".jpeg",
                ".bmp", ".tif", ".tiff"
            ):
                raise RuntimeError(
                    f"Unexpected image extension: {suffix}"
                )

            image_relative = f"images/{expected}{suffix}"

            image_path = temporary / image_relative
            image_path.parent.mkdir(
                parents=True, exist_ok=True
            )

            image_path.write_bytes(data)

            if sha256(image_path.read_bytes()) != expected:
                raise RuntimeError("Copied image SHA256 mismatch")

            annotation_relative = ""
            annotation_sha = ""

            key = (row["base_dataset"], expected)
            annotation = annotations.get(key)

            if annotation is not None:

                annotation_source = contained_path(
                    REGISTRY,
                    annotation["annotation_file"]
                )

                annotation_data = annotation_source.read_bytes()
                annotation_sha = annotation["annotation_sha256"]

                if sha256(annotation_data) != annotation_sha:
                    raise RuntimeError(
                        f"Annotation SHA256 mismatch: {expected}"
                    )

                annotation_relative = f"labels/{expected}.txt"

                label_path = temporary / annotation_relative
                label_path.parent.mkdir(
                    parents=True, exist_ok=True
                )

                label_path.write_bytes(annotation_data)

                if sha256(label_path.read_bytes()) != annotation_sha:
                    raise RuntimeError(
                        "Copied annotation SHA256 mismatch"
                    )

                annotation_count += 1

            elif row["base_dataset"] in ("TEST289", "TEST515"):
                raise RuntimeError(
                    f"Required annotation missing: {expected}"
                )

            records.append({
                "image_id": expected,
                "sha256": expected,
                "source": source,
                "image_path": image_relative,
                "gt_fracture": row["gt_fracture"],
                "gt_zone": row["gt_zone"],
                "zone_gt_available": row["zone_gt_available"],
                "label_path": annotation_relative,
                "label_sha256": annotation_sha,
                "annotation_status": row["annotation_status"],
                "base_dataset": row["base_dataset"]
            })

            source_counts[source] += 1

            if index % 100 == 0 or index == len(members):
                print(f"Verified images: {index}/{len(members)}")

        write_csv(
            temporary / "evaluation_manifest.csv",
            records
        )

        report = {
            "status": "PASS",
            "dataset": args.dataset,
            "images": len(records),
            "positive": positive,
            "negative": len(records) - positive,
            "image_sha256_verified": len(records),
            "annotation_files_verified": annotation_count,
            "annotation_files_not_packaged": (
                len(records) - annotation_count
            ),
            "source_counts": dict(source_counts),
            "original_sources_modified": False,
            "model_inference_performed": False,
            "scope": "DIAGNOSTIC_IMAGE_RECONSTRUCTION"
        }

        (temporary / "reconstruction_report.json").write_text(
            json.dumps(report, indent=2),
            encoding="utf-8"
        )

        temporary.rename(output)

        print(f"Annotation files: {annotation_count}")
        print(f"Output: {output}")
        print("STATUS: PASS")

    finally:
        for archive in archives.values():
            archive.close()

        if temporary.exists():
            shutil.rmtree(temporary)


if __name__ == "__main__":
    main()
