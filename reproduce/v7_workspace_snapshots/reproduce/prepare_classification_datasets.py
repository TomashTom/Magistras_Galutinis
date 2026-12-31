import argparse
import csv
import hashlib
import json
import shutil
import tempfile
import zipfile

from pathlib import Path
from collections import defaultdict, Counter
from contextlib import ExitStack

REGISTRY = Path(__file__).resolve().parent / "datasets"

EXPECTED = {
    "DENSENET_BASELINE": 1013,
    "DENSENET_MURA_BASELINE_CLEAN": 905,
    "DENSENET_NEW_BASELINE": 721,
    "DENSENET_V2": 4789,
    "DENSENET_V2_FINAL": 4788,
    "CLASSIFICATION_V4": 4673,
    "CLASSIFICATION_V5": 5766
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def safe_path(base, relative):
    base = base.resolve()
    relative = Path(relative)

    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe path: {relative}")

    path = (base / relative).resolve()

    if not path.is_relative_to(base):
        raise ValueError(f"Path outside allowed root: {path}")

    return path


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():

    parser = argparse.ArgumentParser(
        description="Reconstruct historical classification datasets."
    )

    parser.add_argument(
        "--dataset",
        choices=["ALL", *EXPECTED],
        default="ALL"
    )

    parser.add_argument(
        "--sources", type=Path, required=True
    )

    parser.add_argument(
        "--supplemental", type=Path, required=True
    )

    parser.add_argument(
        "--output", type=Path, required=True
    )

    args = parser.parse_args()

    rows = read_csv(
        REGISTRY / "classification_membership_final.csv"
    )

    selected = (
        list(EXPECTED)
        if args.dataset == "ALL"
        else [args.dataset]
    )

    rows = [
        r for r in rows
        if r["dataset_id"] in selected
    ]

    expected_count = sum(
        EXPECTED[name] for name in selected
    )

    require(
        len(rows) == expected_count,
        "Membership count mismatch."
    )

    require(
        all(
            r["reconstruction_status"] ==
            "RECONSTRUCTION_REFERENCE_AVAILABLE"
            for r in rows
        ),
        "Unresolved reconstruction references."
    )

    config_path = args.sources.resolve()

    config = json.loads(
        config_path.read_text(encoding="utf-8-sig")
    )

    sources = {}

    for name, value in config.items():

        path = Path(value)

        if not path.is_absolute():
            path = config_path.parent / path

        sources[name] = path.resolve()

    supplemental = args.supplemental.resolve()
    output = args.output.resolve()

    for base in [
        REGISTRY.resolve(),
        supplemental,
        *sources.values()
    ]:

        require(
            not output.is_relative_to(base),
            f"Output overlaps protected inputs: {base}"
        )

    require(
        not output.exists(),
        f"Output already exists: {output}"
    )

    output.parent.mkdir(parents=True, exist_ok=True)

    work = Path(tempfile.mkdtemp(
        prefix=".classification_reconstruction_",
        dir=output.parent
    ))

    images = {}
    groups = defaultdict(list)
    summaries = []

    try:

        with ExitStack() as stack:

            archives = {}

            def load_image(row):

                storage = row[
                    "reconstruction_storage_type"
                ]

                relative = row[
                    "reconstruction_relative_path"
                ]

                if storage == "SUPPLEMENTAL":

                    path = safe_path(
                        supplemental, relative
                    )

                    return path.read_bytes(), path.suffix

                base = sources[
                    row["reconstruction_source"]
                ]

                if storage == "EXTRACTED":

                    path = safe_path(base, relative)

                    return path.read_bytes(), path.suffix

                if storage == "ZIP":

                    archive_path = safe_path(
                        base,
                        row["reconstruction_archive_name"]
                    )

                    if archive_path not in archives:

                        archives[archive_path] = (
                            stack.enter_context(
                                zipfile.ZipFile(archive_path)
                            )
                        )

                    data = archives[archive_path].read(
                        relative
                    )

                    return data, Path(relative).suffix

                raise RuntimeError(
                    f"Unknown storage type: {storage}"
                )

            print("Dataset versions:", len(selected))
            print("Expected membership records:", len(rows))

            for row in rows:

                digest = row["actual_sha256"]

                require(
                    len(digest) == 64
                    and all(c in "0123456789abcdef" for c in digest),
                    "Invalid image SHA256."
                )

                if digest not in images:

                    data, suffix = load_image(row)

                    require(
                        sha256(data) == digest,
                        f"Source SHA256 mismatch: {digest}"
                    )

                    relative = (
                        Path("images")
                        / (digest + suffix.lower())
                    )

                    path = safe_path(work, relative)

                    path.parent.mkdir(
                        parents=True, exist_ok=True
                    )

                    with path.open("xb") as f:
                        f.write(data)

                    require(
                        sha256(path.read_bytes()) == digest,
                        f"Output SHA256 mismatch: {digest}"
                    )

                    images[digest] = relative.as_posix()

                record = {
                    "dataset_id": row["dataset_id"],
                    "split": row["split"],
                    "label_original": row["label_original"],
                    "sha256": digest,
                    "image_path": images[digest],
                    "original_manifest": row["manifest_path"],
                    "original_manifest_sha256":
                        row["manifest_sha256"],
                    "original_manifest_row":
                        row["manifest_row"],
                    "source_original":
                        row["source_original"]
                }

                groups[row["dataset_id"]].append(record)

        for name in selected:

            records = groups[name]

            require(
                len(records) == EXPECTED[name],
                f"Dataset count mismatch: {name}"
            )

            folder = work / "manifests" / name

            write_csv(
                folder / "membership.csv",
                records
            )

            splits = defaultdict(list)

            for row in records:
                splits[row["split"]].append(row)

            for split, split_rows in splits.items():

                require(
                    split in {
                        "train", "val", "test",
                        "calibration", "holdout"
                    },
                    f"Unknown split: {split}"
                )

                write_csv(
                    folder / f"{split}.csv",
                    split_rows
                )

            counts = Counter(
                r["split"] for r in records
            )

            summaries.append({
                "dataset_id": name,
                "membership_records": len(records),
                "splits": dict(counts)
            })

            print(
                f"{name}: {len(records)} records | "
                f"{dict(counts)} | PASS"
            )

        report = {
            "status": "PASS",
            "dataset_versions": len(selected),
            "membership_records": len(rows),
            "unique_images": len(images),
            "dataset_summaries": summaries,
            "all_unique_image_hashes_verified": True,
            "original_labels_preserved": True,
            "original_membership_preserved": True,
            "shared_image_storage": True,
            "original_sources_modified": False,
            "model_training_performed": False,
            "historical_model_dataset_binding_verified": False,
            "original_training_loader_compatibility_verified": False,
            "fresh_download_verified": False,
            "redistribution_rights_verified": False
        }

        (work / "reconstruction_report.json").write_text(
            json.dumps(report, indent=2),
            encoding="utf-8"
        )

        work.rename(output)

    except BaseException:

        if work.exists():
            shutil.rmtree(work)

        raise

    print("\nRECONSTRUCTION SUMMARY")
    print("Dataset versions:", len(selected))
    print("Membership records:", len(rows))
    print("Unique reconstructed images:", len(images))
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
