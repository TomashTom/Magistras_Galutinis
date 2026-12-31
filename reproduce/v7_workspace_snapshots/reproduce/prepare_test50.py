import argparse
import csv
import json
import hashlib
import shutil
import tempfile

from pathlib import Path
from collections import Counter

DATA = Path(__file__).resolve().parent / "datasets"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def safe_path(base, relative):
    base = base.resolve()
    relative = Path(relative)

    require(
        not relative.is_absolute()
        and ".." not in relative.parts,
        f"Unsafe path: {relative}"
    )

    path = (base / relative).resolve()

    require(
        path.is_relative_to(base),
        f"Path outside root: {path}"
    )

    return path


def main():

    parser = argparse.ArgumentParser(
        description="Reconstruct historical TEST50 anatomy evaluation data."
    )

    parser.add_argument(
        "--prepared-images",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    package = args.prepared_images.resolve()
    output = args.output.resolve()

    require(package.is_dir(), "Prepared image package missing.")
    require(not output.exists(), "Output already exists.")

    for protected in (package, DATA.resolve()):
        require(
            not output.is_relative_to(protected),
            "Output overlaps protected inputs."
        )

    membership = read_csv(DATA / "TEST50.csv")

    prepared = read_csv(
        DATA / "test50_prepared_image_registry.csv"
    )

    annotations = [
        r for r in read_csv(DATA / "annotation_registry.csv")
        if r["dataset"] == "TEST50"
    ]

    image_index = {
        r["original_sha256"]: r
        for r in prepared
    }

    annotation_index = {
        r["image_id"]: r
        for r in annotations
    }

    expected = {
        r["original_sha256"]
        for r in membership
    }

    require(
        len(membership) == len(expected) == 50,
        "Invalid TEST50 membership."
    )

    require(
        len(prepared) == len(image_index) == 50,
        "Invalid prepared image registry."
    )

    require(
        len(annotations) == len(annotation_index) == 50,
        "Invalid annotation registry."
    )

    require(
        expected == set(image_index) == set(annotation_index),
        "Registry membership mismatch."
    )

    output.parent.mkdir(parents=True, exist_ok=True)

    work = Path(tempfile.mkdtemp(
        prefix=".test50_restore_",
        dir=output.parent
    ))

    records = []
    regions = Counter()

    try:

        (work / "images").mkdir()
        (work / "labels").mkdir()

        for row in membership:

            original = row["original_sha256"]
            image = image_index[original]
            annotation = annotation_index[original]

            require(
                image["prepared_image_sha256"]
                == row["prepared_image_sha256"],
                "Prepared image registry mismatch."
            )

            require(
                annotation["annotation_sha256"]
                == row["annotation_sha256"],
                "Annotation registry mismatch."
            )

            image_source = safe_path(
                package,
                image["package_relative_path"]
            )

            label_source = safe_path(
                DATA,
                annotation["annotation_file"]
            )

            require(
                image_source.is_file(),
                f"Missing image: {image_source}"
            )

            require(
                label_source.is_file(),
                f"Missing annotation: {label_source}"
            )

            require(
                sha256(image_source)
                == row["prepared_image_sha256"],
                "Source image SHA256 mismatch."
            )

            require(
                sha256(label_source)
                == row["annotation_sha256"],
                "Source annotation SHA256 mismatch."
            )

            image_relative = (
                Path("images")
                / (original + image_source.suffix.lower())
            )

            label_relative = (
                Path("labels")
                / (original + ".txt")
            )

            image_target = safe_path(work, image_relative)
            label_target = safe_path(work, label_relative)

            shutil.copyfile(image_source, image_target)
            shutil.copyfile(label_source, label_target)

            require(
                sha256(image_target)
                == row["prepared_image_sha256"],
                "Restored image SHA256 mismatch."
            )

            require(
                sha256(label_target)
                == row["annotation_sha256"],
                "Restored annotation SHA256 mismatch."
            )

            records.append({
                "image_id": original,
                "original_sha256": original,
                "image_sha256": row["prepared_image_sha256"],
                "label_sha256": row["annotation_sha256"],
                "region": row["region"],
                "image_path": image_relative.as_posix(),
                "label_path": label_relative.as_posix()
            })

            regions[row["region"]] += 1

        require(
            len(list((work / "images").iterdir())) == 50,
            "Unexpected image count."
        )

        require(
            len(list((work / "labels").iterdir())) == 50,
            "Unexpected annotation count."
        )

        with (work / "evaluation_manifest.csv").open(
            "x", encoding="utf-8", newline=""
        ) as f:

            writer = csv.DictWriter(
                f, fieldnames=list(records[0])
            )

            writer.writeheader()
            writer.writerows(records)

        report = {
            "status": "PASS",
            "dataset": "TEST50",
            "images": len(records),
            "annotations": len(records),
            "regions": dict(regions),
            "prepared_image_sha256_verified": 50,
            "annotation_sha256_verified": 50,
            "membership_verified": True,
            "original_preprocessing_reproduced": False,
            "historical_loader_compatibility_verified": False,
            "redistribution_rights_verified": False,
            "model_inference_performed": False,
            "original_sources_modified": False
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

    print("TEST50 images:", len(records))
    print("TEST50 annotations:", len(records))
    print("Regions:", dict(regions))
    print("Prepared image SHA256: PASS")
    print("Annotation SHA256: PASS")
    print("Membership: PASS")
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
