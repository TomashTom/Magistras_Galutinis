from pathlib import Path
from collections import Counter
from contextlib import ExitStack
import argparse
import csv
import hashlib
import io
import json
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]

def sha256(data):
    return hashlib.sha256(data).hexdigest()

def read_csv(archive, name):
    text = archive.read(name).decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))

def read_json(archive, name):
    return json.loads(archive.read(name))

def safe_target(base, relative):

    base = base.resolve()

    relative = str(relative).replace("\\", "/")

    if (
        relative.startswith("/")
        or re.match(r"^[A-Za-z]:", relative)
        or ".." in relative.split("/")
    ):
        raise ValueError(f"Unsafe relative path: {relative}")

    target = (base / relative).resolve()

    if not target.is_relative_to(base):
        raise ValueError("Target outside output directory")

    return target

def build_index(records):

    index = {}

    for row in records:

        h = row["sha256"]

        if h in index:
            raise ValueError(f"Duplicate manifest hash: {h}")

        index[h] = row

    return index

def verified_data(archive, index, h):

    record = index[h]

    data = archive.read(record["archive_member"])

    if len(data) != int(record["bytes"]):
        raise ValueError(f"Size mismatch: {h}")

    if sha256(data) != h:
        raise ValueError(f"SHA256 mismatch: {h}")

    return data

def write_verified(target, data):

    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists():

        if target.read_bytes() != data:
            raise ValueError(f"Conflicting target: {target}")

        return False

    target.write_bytes(data)

    return True

def normalized_path(value):
    return str(value).replace("\\", "/").strip("/")

def safe_component(value):

    value = str(value)

    if (
        not value
        or value in {".", ".."}
        or re.search(r'[<>:"/\\|?*]', value)
    ):
        raise ValueError(f"Unsafe component: {value}")

    return value

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--packages",
        type=Path,
        default=ROOT / "results/zenodo_packages"
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--group",
        choices=[
            "ALL",
            "CLASSIFICATION",
            "TRAINING",
            "TEST"
        ],
        default="ALL"
    )

    parser.add_argument(
        "--verify-only",
        action="store_true"
    )

    args = parser.parse_args()

    output = args.output.resolve()

    if output.exists():
        raise FileExistsError(
            "Output directory already exists"
        )

    if not args.verify_only:
        output.mkdir(parents=True)

    counts = Counter()
    dataset_counts = Counter()
    planned = {}

    def restore(
        relative,
        archive,
        index,
        h,
        category
    ):

        target = safe_target(output, relative)

        key = str(target).casefold()

        if key in planned and planned[key] != h:
            raise ValueError(
                f"Conflicting dataset path: {relative}"
            )

        planned[key] = h

        data = verified_data(
            archive, index, h
        )

        counts[category + "_references"] += 1

        if not args.verify_only:

            if write_verified(target, data):
                counts["physical_files_written"] += 1

    with ExitStack() as stack:

        training = stack.enter_context(
            zipfile.ZipFile(
                args.packages / "DATASETS_TRAINING.zip"
            )
        )

        testing = stack.enter_context(
            zipfile.ZipFile(
                args.packages / "DATASETS_TEST.zip"
            )
        )

        annotations = stack.enter_context(
            zipfile.ZipFile(
                args.packages / "ANNOTATIONS.zip"
            )
        )

        train_index = build_index(
            read_json(
                training,
                "manifests/unique_image_manifest.json"
            )
        )

        annotation_index = build_index(
            read_json(
                annotations,
                "manifests/unique_annotation_manifest.json"
            )
        )

        test_manifest = read_json(
            testing,
            "manifests/test_image_package_manifest.json"
        )

        test_index = build_index([
            r for r in test_manifest
            if r["category"] == "images"
        ])

        prepared_index = build_index([
            r for r in test_manifest
            if r["category"] == "test50_prepared"
        ])

        assert len(train_index) == 10577
        assert len(annotation_index) == 4303
        assert len(test_index) == 1016
        assert len(prepared_index) == 50

        print("Package manifests: PASS")

        if args.group in {"ALL", "CLASSIFICATION"}:

            print("\nRESTORING CLASSIFICATION")

            rows = read_csv(
                training,
                "manifests/classification_membership_final.csv"
            )

            assert len(rows) == 22655

            classification_paths = {}
            classification_mapping = []
            path_resolution_counts = Counter()

            for row in rows:

                dataset = normalized_path(row["dataset_id"])
                split = safe_component(row["split"])
                label = safe_component(row["label_original"])
                h = row["actual_sha256"]

                original = normalized_path(
                    row["image_relative_path"]
                )

                suffix = Path(
                    train_index[h]["archive_member"]
                ).suffix

                base = (
                    f"Classification/{dataset}/"
                    f"{split}/{label}"
                )

                filename = original

                reason = "ORIGINAL_PATH"

                if not filename:
                    filename = h + suffix
                    reason = "EMPTY_ORIGINAL_PATH"

                try:
                    candidate = safe_target(
                        output, f"{base}/{filename}"
                    )
                except ValueError:
                    filename = h + suffix
                    reason = "UNSAFE_ORIGINAL_PATH"

                relative = f"{base}/{filename}"

                key = str(
                    safe_target(output, relative)
                ).casefold()

                if (
                    key in classification_paths
                    and classification_paths[key] != h
                ):
                    relative = (
                        f"{base}/_resolved/{h}{suffix}"
                    )
                    reason = "PATH_COLLISION"

                    key = str(
                        safe_target(output, relative)
                    ).casefold()

                if (
                    key in classification_paths
                    and classification_paths[key] != h
                ):
                    raise ValueError(
                        f"Unresolved classification path: {relative}"
                    )

                classification_paths[key] = h

                classification_mapping.append({
                    "dataset_id": row["dataset_id"],
                    "split": row["split"],
                    "label": row["label_original"],
                    "sha256": h,
                    "original_relative_path": original,
                    "restored_relative_path": relative,
                    "manifest_path": row["manifest_path"],
                    "manifest_row": row["manifest_row"],
                    "resolution": reason
                })

                path_resolution_counts[reason] += 1

            assert len(classification_mapping) == 22655

            print("Classification path planning: PASS")

            for reason, count in sorted(
                path_resolution_counts.items()
            ):
                print(f"{reason}: {count}")

            for item in classification_mapping:

                restore(
                    item["restored_relative_path"],
                    training,
                    train_index,
                    item["sha256"],
                    "classification_images"
                )

                dataset_counts[
                    "CLASSIFICATION/" + item["dataset_id"]
                ] += 1

            if not args.verify_only:

                mapping_path = (
                    output / "Classification" /
                    "restored_image_mapping.csv"
                )

                mapping_path.parent.mkdir(
                    parents=True, exist_ok=True
                )

                with mapping_path.open(
                    "w",
                    encoding="utf-8-sig",
                    newline=""
                ) as stream:

                    writer = csv.DictWriter(
                        stream,
                        fieldnames=list(
                            classification_mapping[0]
                        )
                    )

                    writer.writeheader()
                    writer.writerows(classification_mapping)

            print(
                "Classification image references:",
                counts["classification_images_references"]
            )

        if args.group in {"ALL", "TRAINING"}:

            print("\nRESTORING DETECTION AND ANATOMY")

            rows = read_csv(
                training,
                "manifests/training_image_membership.csv"
            )

            assert len(rows) == 27400

            for row in rows:

                dataset = normalized_path(
                    row["dataset_id"]
                )

                split = safe_component(row["split"])

                image_relative = normalized_path(
                    row["image_relative_path"]
                )

                base = f"Detection_Anatomy/{dataset}"

                restore(
                    f"{base}/{image_relative}",
                    training,
                    train_index,
                    row["image_sha256"],
                    "training_images"
                )

                dataset_counts[
                    "TRAINING/" + dataset
                ] += 1

                exists = str(
                    row["annotation_exists"]
                ).lower() in {"true", "1", "yes"}

                if exists:

                    annotation_relative = normalized_path(
                        row["annotation_relative_path"]
                    )

                    restore(
                        f"{base}/{annotation_relative}",
                        annotations,
                        annotation_index,
                        row["annotation_sha256"],
                        "training_annotations"
                    )

            print(
                "Training image references:",
                counts["training_images_references"]
            )

            print(
                "Training annotation references:",
                counts["training_annotations_references"]
            )

        if args.group in {"ALL", "TEST"}:

            print("\nRESTORING TEST DATASETS")

            datasets = [
                "TEST212",
                "TEST289",
                "TEST501",
                "TEST514",
                "TEST515",
                "TEST1015",
                "TEST1016"
            ]

            image_rows = read_csv(
                testing,
                "manifests/image_registry.csv"
            )

            images = {
                r["sha256"]: r
                for r in image_rows
            }

            annotation_rows = read_csv(
                annotations,
                "manifests/annotation_registry.csv"
            )

            annotation_by_image = {}

            for row in annotation_rows:

                if row["dataset"] == "TEST50":
                    continue

                image_id = row["image_id"]
                h = row["annotation_sha256"]

                if (
                    image_id in annotation_by_image
                    and annotation_by_image[image_id] != h
                ):
                    raise ValueError(
                        f"Conflicting annotations: {image_id}"
                    )

                annotation_by_image[image_id] = h

            for dataset in datasets:

                rows = read_csv(
                    testing,
                    f"manifests/{dataset}.csv"
                )

                for row in rows:

                    h = row["sha256"]

                    image = images[h]

                    image_id = safe_component(
                        row["image_id"]
                    )

                    suffix = Path(
                        test_index[h]["archive_member"]
                    ).suffix

                    restore(
                        f"TEST/{dataset}/images/"
                        f"{image_id}{suffix}",
                        testing,
                        test_index,
                        h,
                        "test_images"
                    )

                    if image_id in annotation_by_image:

                        restore(
                            f"TEST/{dataset}/labels/"
                            f"{image_id}.txt",
                            annotations,
                            annotation_index,
                            annotation_by_image[image_id],
                            "test_annotations"
                        )

                    dataset_counts[
                        "TEST/" + dataset
                    ] += 1

                if not args.verify_only:

                    write_verified(
                        output / "TEST" / dataset /
                        "membership.csv",
                        testing.read(
                            f"manifests/{dataset}.csv"
                        )
                    )

                print(f"{dataset}: {len(rows)} images")

            rows = read_csv(
                testing,
                "manifests/TEST50.csv"
            )

            for row in rows:

                h = row["prepared_image_sha256"]

                image_id = safe_component(
                    row["image_id"]
                )

                suffix = Path(
                    prepared_index[h]["archive_member"]
                ).suffix

                restore(
                    f"TEST/TEST50/images/{image_id}{suffix}",
                    testing,
                    prepared_index,
                    h,
                    "test50_images"
                )

                restore(
                    f"TEST/TEST50/labels/{image_id}.txt",
                    annotations,
                    annotation_index,
                    row["annotation_sha256"],
                    "test50_annotations"
                )

                dataset_counts["TEST/TEST50"] += 1

            print("TEST50:", len(rows), "images")

    report = {
        "status": (
            "ARCHIVE_RECONSTRUCTION_PLAN_VERIFIED"
            if args.verify_only
            else "DATASET_FILES_RESTORED"
        ),
        "group": args.group,
        "verify_only": args.verify_only,
        "counts": dict(counts),
        "dataset_counts": dict(dataset_counts),
        "unique_target_paths": len(planned),
        "archive_member_sha256_verified": True,
        "original_sources_required": False,
        "historical_loader_compatibility_verified": False,
        "training_execution_verified": False,
        "redistribution_rights_verified": False
    }

    if not args.verify_only:

        (output / "restoration_report.json").write_text(
            json.dumps(report, indent=2),
            encoding="utf-8"
        )

    print("\nFINAL SUMMARY")

    for name, count in sorted(counts.items()):
        print(f"{name}: {count}")

    print("Dataset versions:", len(dataset_counts))
    print("Unique target paths:", len(planned))
    print("Original source directories required: NO")
    print("Verify only:", args.verify_only)
    print("STATUS:", report["status"])

if __name__ == "__main__":
    main()