import argparse
import csv
import hashlib
import json
import shutil
import tempfile
import zipfile

from pathlib import Path
from collections import Counter, defaultdict
from contextlib import ExitStack

REGISTRY = Path(__file__).resolve().parent / "datasets"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def safe_path(base, relative):
    base = base.resolve()
    relative = Path(relative)

    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe relative path: {relative}")

    result = (base / relative).resolve()

    if not result.is_relative_to(base):
        raise ValueError(f"Path outside allowed directory: {result}")

    return result


def unique_index(rows, key):
    result = {}

    for row in rows:
        value = row[key]

        if value in result:
            raise RuntimeError(f"Duplicate registry key: {value}")

        result[value] = row

    return result


def verified_bytes(path, expected):
    data = path.read_bytes()

    if sha256(data) != expected:
        raise RuntimeError(f"SHA256 mismatch: {path}")

    return data


def write_verified(path, data, expected):
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        raise FileExistsError(path)

    with path.open("xb") as f:
        f.write(data)

    if sha256(path.read_bytes()) != expected:
        raise RuntimeError(f"Output SHA256 mismatch: {path}")


def main():

    parser = argparse.ArgumentParser(
        description="Reconstruct historical training datasets."
    )

    parser.add_argument("--dataset")
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--supplemental", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--list", action="store_true")

    args = parser.parse_args()

    membership = read_csv(
        REGISTRY / "training_image_membership.csv"
    )

    dataset_ids = sorted({
        row["dataset_id"] for row in membership
    })

    if args.list:
        for dataset_id in dataset_ids:
            print(dataset_id)
        return

    if not all((
        args.dataset,
        args.sources,
        args.supplemental,
        args.output
    )):
        parser.error(
            "--dataset, --sources, --supplemental "
            "and --output are required."
        )

    if args.dataset.upper() == "ALL":
        selected = dataset_ids
    else:
        selected = [
            dataset_id for dataset_id in dataset_ids
            if dataset_id == args.dataset
            or Path(dataset_id).name == args.dataset
        ]

        if len(selected) != 1:
            raise RuntimeError(
                "Dataset missing or ambiguous. Use --list."
            )

    selected_set = set(selected)

    rows = [
        row for row in membership
        if row["dataset_id"] in selected_set
    ]

    locations = unique_index(
        read_csv(
            REGISTRY / "training_reconstruction_registry.csv"
        ),
        "sha256"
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

    protected = [
        REGISTRY.resolve(),
        supplemental,
        *sources.values()
    ]

    for base in protected:
        if output.is_relative_to(base):
            raise RuntimeError(
                f"Output overlaps protected inputs: {base}"
            )

    if output.exists():
        raise FileExistsError(output)

    output.parent.mkdir(parents=True, exist_ok=True)

    work = Path(tempfile.mkdtemp(
        prefix=".training_reconstruction_",
        dir=output.parent
    ))

    groups = defaultdict(list)

    for row in rows:
        groups[row["dataset_id"]].append(row)

    image_count = 0
    annotation_count = 0
    methods = Counter()
    summaries = []

    print(f"Dataset versions: {len(selected)}")
    print(f"Expected images: {len(rows)}")

    try:

        with ExitStack() as stack:

            archives = {}

            def load_image(digest):

                location = locations[digest]
                method = location["reconstruction_method"]

                if method == "SUPPLEMENTAL_PACKAGE":

                    path = safe_path(
                        supplemental,
                        location["supplemental_relative_path"]
                    )

                    data = verified_bytes(path, digest)

                elif method == "EXACT_SOURCE":

                    base = sources[location["source"]]
                    storage = location["storage_type"]

                    if storage == "EXTRACTED":

                        path = safe_path(
                            base,
                            location["source_relative_path"]
                        )

                        data = verified_bytes(path, digest)

                    elif storage == "ZIP":

                        archive_path = safe_path(
                            base,
                            location["archive_name"]
                        )

                        if archive_path not in archives:
                            archives[archive_path] = (
                                stack.enter_context(
                                    zipfile.ZipFile(archive_path)
                                )
                            )

                        archive = archives[archive_path]

                        data = archive.read(
                            location["source_relative_path"]
                        )

                        if sha256(data) != digest:
                            raise RuntimeError(
                                f"ZIP image SHA256 mismatch: {digest}"
                            )

                    else:
                        raise RuntimeError(
                            f"Unknown storage type: {storage}"
                        )

                else:
                    raise RuntimeError(
                        f"Unknown reconstruction method: {method}"
                    )

                methods[method] += 1
                return data

            for dataset_id in selected:

                destination = safe_path(work, dataset_id)

                local_images = 0
                local_annotations = 0
                splits = Counter()

                for row in groups[dataset_id]:

                    digest = row["image_sha256"]

                    data = load_image(digest)

                    if len(data) != int(row["image_bytes"]):
                        raise RuntimeError(
                            f"Image size mismatch: {digest}"
                        )

                    image_path = safe_path(
                        destination,
                        row["image_relative_path"]
                    )

                    write_verified(image_path, data, digest)

                    local_images += 1
                    image_count += 1
                    splits[row["split"]] += 1

                    if row["annotation_exists"].lower() == "true":

                        annotation_hash = row["annotation_sha256"]

                        annotation_source = safe_path(
                            REGISTRY / "training_annotations",
                            annotation_hash + ".txt"
                        )

                        annotation_data = verified_bytes(
                            annotation_source,
                            annotation_hash
                        )

                        annotation_path = safe_path(
                            destination,
                            row["annotation_relative_path"]
                        )

                        write_verified(
                            annotation_path,
                            annotation_data,
                            annotation_hash
                        )

                        local_annotations += 1
                        annotation_count += 1

                summaries.append({
                    "dataset_id": dataset_id,
                    "images": local_images,
                    "annotations": local_annotations,
                    "splits": dict(splits)
                })

                print(
                    f"{Path(dataset_id).name}: "
                    f"{local_images} images, "
                    f"{local_annotations} annotations | PASS"
                )

        expected_annotations = sum(
            row["annotation_exists"].lower() == "true"
            for row in rows
        )

        if image_count != len(rows):
            raise RuntimeError("Image membership count mismatch.")

        if annotation_count != expected_annotations:
            raise RuntimeError("Annotation count mismatch.")

        report = {
            "status": "PASS",
            "dataset_versions": len(selected),
            "image_membership_records": image_count,
            "annotation_membership_records": annotation_count,
            "unique_image_hashes": len({
                row["image_sha256"] for row in rows
            }),
            "reconstruction_methods": dict(methods),
            "dataset_summaries": summaries,
            "all_output_image_hashes_verified": True,
            "all_output_annotation_hashes_verified": True,
            "original_sources_modified": False,
            "model_training_performed": False,
            "training_configurations_reconstructed": False,
            "fresh_download_verified": False,
            "redistribution_rights_verified": False,
            "scope": "FROZEN_IMAGE_AND_ANNOTATION_MEMBERSHIP"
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
    print("Verified images:", image_count)
    print("Verified annotations:", annotation_count)
    print("Output:", output)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
