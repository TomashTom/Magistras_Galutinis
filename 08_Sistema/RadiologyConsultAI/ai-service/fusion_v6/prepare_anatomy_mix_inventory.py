from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import yaml


EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

OUT = EXP / "results/anatomy_mix_v1/inventory"

EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}

MODELS = {
    "A1_V1": (
        MAIN
        / "models/anatomy_yolo"
        / "anatomy_yolov8s_seg_v1"
    ),

    "A2_V2": (
        MAIN
        / "models/anatomy_yolo"
        / "anatomy_yolov8s_seg_v2"
    ),

    "A3_V3": (
        EXP
        / "models/anatomy_yolo"
        / "anatomy_yolov8s_seg_v3_independent"
    ),

    "A4_V4": (
        EXP
        / "models/anatomy_yolo"
        / "anatomy_yolov8s_seg_v4_expanded"
    ),

    "A5_V5_Original": (
        EXP
        / "models/anatomy_yolo"
        / "anatomy_yolov8s_seg_v5_original"
    ),

    "A6_V5_Refined": (
        EXP
        / "models/anatomy_yolo"
        / "anatomy_yolov8s_seg_v5_refined"
    ),

    "A7_V5_Refined_V2": (
        EXP
        / "models/anatomy_yolo"
        / "anatomy_yolov8s_seg_v5_refined_v2"
    ),
}

HASH_CACHE = {}


def sha256(path):

    path = path.resolve()

    if path not in HASH_CACHE:

        digest = hashlib.sha256()

        with path.open("rb") as stream:

            for block in iter(
                lambda: stream.read(1024 * 1024),
                b""
            ):

                digest.update(block)

        HASH_CACHE[path] = digest.hexdigest()

    return HASH_CACHE[path]


def is_locked(path):

    for part in Path(path).parts:

        name = part.lower()

        if (
            "test50" in name
            or "test212" in name
            or "test515" in name
            or "locked" in name
            or "anatomy_segmentation_test" in name
            or name in {"test", "testing"}
            or name.startswith("test_")
            or name.endswith("_test")
        ):

            return True

    return False


def safe_path(path):

    path = Path(path).resolve()

    if is_locked(path):

        raise RuntimeError(
            f"Locked/test path blocked: {path}"
        )

    return path


def read_yaml(path):

    return yaml.safe_load(
        path.read_text(encoding="utf-8-sig")
    )


def resolve_data_yaml(value, args_path):

    value = Path(str(value))

    candidates = []

    if value.is_absolute():

        candidates.append(value)

    else:

        candidates.extend([
            MAIN / value,
            EXP / value,
            args_path.parent / value,
        ])

    for candidate in candidates:

        if candidate.is_file():

            return safe_path(candidate)

    return None


def resolve_split(data_yaml, config, split):

    value = config.get(split)

    if value is None:

        return []

    entries = (
        value
        if isinstance(value, list)
        else [value]
    )

    root = Path(
        config.get("path") or data_yaml.parent
    )

    if not root.is_absolute():

        root = data_yaml.parent / root

    root = safe_path(root)

    result = []

    for entry in entries:

        path = Path(str(entry))

        if not path.is_absolute():

            path = root / path

        result.append(safe_path(path))

    return result


def collect_images(paths):

    images = set()

    for path in paths:

        if path.is_dir():

            for image in path.rglob("*"):

                if (
                    image.is_file()
                    and image.suffix.lower() in EXTENSIONS
                ):

                    images.add(safe_path(image))

        elif path.is_file() and path.suffix == ".txt":

            for line in path.read_text(
                encoding="utf-8-sig"
            ).splitlines():

                line = line.strip()

                if not line:

                    continue

                image = Path(line)

                if not image.is_absolute():

                    image = path.parent / image

                image = safe_path(image)

                if not image.is_file():

                    raise FileNotFoundError(image)

                images.add(image)

        elif (
            path.is_file()
            and path.suffix.lower() in EXTENSIONS
        ):

            images.add(safe_path(path))

        else:

            raise FileNotFoundError(path)

    return sorted(images)


def find_label(image):

    parts = list(image.parts)

    positions = [
        i for i, part in enumerate(parts)
        if part.lower() == "images"
    ]

    if not positions:

        return None

    parts[positions[-1]] = "labels"

    label = Path(*parts).with_suffix(".txt")

    label = safe_path(label)

    return label if label.is_file() else None


def inventory_split(model, split, images):

    rows = []

    for image in images:

        label = find_label(image)

        rows.append({
            "model": model,
            "split": split,
            "filename": image.name,
            "image_path": str(image),
            "image_sha256": sha256(image),
            "annotation_path": (
                str(label) if label else ""
            ),
            "annotation_sha256": (
                sha256(label) if label else ""
            ),
            "annotation_exists": label is not None,
        })

    return rows


def main():

    print("=" * 100)
    print("ANATOMY MIX - MODEL AND DATASET INVENTORY")
    print("=" * 100)

    model_rows = []
    image_rows = []

    for name, folder in MODELS.items():

        print("\n" + "-" * 100)
        print(name)
        print("-" * 100)

        weights = folder / "weights/best.pt"
        args_path = folder / "args.yaml"

        entry = {
            "model": name,
            "weights": str(weights),
            "weights_exists": weights.is_file(),
            "weights_sha256": "",
            "args_path": str(args_path),
            "data_yaml": "",
            "train_images": 0,
            "valid_images": 0,
            "train_unique_sha256": 0,
            "valid_unique_sha256": 0,
            "status": "UNKNOWN",
        }

        try:

            if not weights.is_file():

                raise FileNotFoundError(weights)

            entry["weights_sha256"] = sha256(weights)

            if not args_path.is_file():

                raise FileNotFoundError(args_path)

            args = read_yaml(args_path)

            data_yaml = resolve_data_yaml(
                args["data"],
                args_path
            )

            if data_yaml is None:

                raise RuntimeError(
                    f"Dataset YAML not found: {args['data']}"
                )

            entry["data_yaml"] = str(data_yaml)

            print("Weights:", weights)
            print("Dataset:", data_yaml)

            config = read_yaml(data_yaml)

            train = collect_images(
                resolve_split(
                    data_yaml,
                    config,
                    "train"
                )
            )

            valid = collect_images(
                resolve_split(
                    data_yaml,
                    config,
                    "val"
                )
            )

            train_rows = inventory_split(
                name,
                "train",
                train
            )

            valid_rows = inventory_split(
                name,
                "val",
                valid
            )

            train_hashes = {
                row["image_sha256"]
                for row in train_rows
            }

            val_hashes = {
                row["image_sha256"]
                for row in valid_rows
            }

            entry["train_images"] = len(train)
            entry["valid_images"] = len(valid)

            entry["train_unique_sha256"] = len(
                train_hashes
            )

            entry["valid_unique_sha256"] = len(
                val_hashes
            )

            entry["train_val_exact_overlap"] = len(
                train_hashes & val_hashes
            )

            entry["train_missing_labels"] = sum(
                not row["annotation_exists"]
                for row in train_rows
            )

            entry["valid_missing_labels"] = sum(
                not row["annotation_exists"]
                for row in valid_rows
            )

            if not train_rows or not valid_rows:

                entry["status"] = "INCOMPLETE_SPLIT"

            else:

                entry["status"] = "OK"

            image_rows.extend(train_rows)
            image_rows.extend(valid_rows)

            print("TRAIN:", len(train))
            print("VALID:", len(valid))

            print(
                "TRAIN/VALID exact overlap:",
                entry["train_val_exact_overlap"]
            )

            print(
                "VALID missing labels:",
                entry["valid_missing_labels"]
            )

        except Exception as exc:

            entry["status"] = "ERROR"
            entry["error"] = str(exc)

            print("ERROR:", exc)

        model_rows.append(entry)

    models = pd.DataFrame(model_rows)

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    models.to_csv(
        OUT / "model_inventory.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 100)
    print("MODEL SUMMARY")
    print("=" * 100)

    print(
        models[[
            "model",
            "train_images",
            "valid_images",
            "status"
        ]].to_string(index=False)
    )

    if not image_rows:

        print("No dataset inventory available.")
        return

    inventory = pd.DataFrame(image_rows)

    inventory.to_csv(
        OUT / "dataset_inventory.csv",
        index=False,
        encoding="utf-8-sig"
    )

    train = inventory[
        inventory.split == "train"
    ].copy()

    valid = inventory[
        inventory.split == "val"
    ].copy()

    all_train = set(train.image_sha256)

    train_models = (
        train.groupby("image_sha256")["model"]
        .agg(
            lambda values:
                ";".join(sorted(set(values)))
        )
        .to_dict()
    )

    valid["seen_in_any_train"] = (
        valid.image_sha256.isin(all_train)
    )

    valid["seen_in_train_models"] = (
        valid.image_sha256
        .map(train_models)
        .fillna("")
    )

    print("\n" + "=" * 100)
    print("COMMON VALID EXACT-HASH AUDIT")
    print("=" * 100)

    for name in MODELS:

        subset = valid[
            valid.model == name
        ]

        total = len(subset)

        excluded = int(
            subset.seen_in_any_train.sum()
        )

        print(
            name,
            "| VALID:", total,
            "| Seen in TRAIN:", excluded,
            "| Remaining:", total - excluded
        )

    eligible = valid[
        (~valid.seen_in_any_train)
        & valid.annotation_exists
    ].copy()

    # Retain all annotation versions for now.
    # Do not silently choose conflicting annotations.

    unique = eligible.drop_duplicates(
        "image_sha256"
    )

    conflicts = (
        eligible.groupby("image_sha256")
        ["annotation_sha256"]
        .nunique()
    )

    conflict_hashes = set(
        conflicts[conflicts > 1].index
    )

    eligible["annotation_conflict"] = (
        eligible.image_sha256.isin(conflict_hashes)
    )

    eligible.to_csv(
        OUT / "common_valid_candidates.csv",
        index=False,
        encoding="utf-8-sig"
    )

    valid.to_csv(
        OUT / "valid_overlap_audit.csv",
        index=False,
        encoding="utf-8-sig"
    )

    eligible[
        eligible.annotation_conflict
    ].to_csv(
        OUT / "annotation_conflicts.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nUnique TRAIN hashes:", len(all_train))

    print(
        "Unique VALID hashes:",
        valid.image_sha256.nunique()
    )

    print(
        "Common VALID candidates:",
        len(unique)
    )

    print(
        "Candidates with annotation conflicts:",
        len(conflict_hashes)
    )

    print("\n" + "=" * 100)
    print("MODEL TRAIN OVERLAP MATRIX")
    print("=" * 100)

    sets = {
        name: set(
            train[
                train.model == name
            ].image_sha256
        )
        for name in MODELS
    }

    matrix = pd.DataFrame(
        {
            a: {
                b: len(sets[a] & sets[b])
                for b in MODELS
            }
            for a in MODELS
        }
    )

    print(matrix.to_string())

    matrix.to_csv(
        OUT / "train_overlap_matrix.csv",
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 100)
    print("FINAL STATUS")
    print("=" * 100)

    if (models.status == "OK").all():

        print("ALL SEVEN MODEL INVENTORIES AVAILABLE")
        print("EXACT-HASH AUDIT COMPLETED")

    else:

        print("INCOMPLETE MODEL PROVENANCE")
        print("DO NOT FREEZE COMMON VALID YET")

    print(
        "Patient-level and near-duplicate independence "
        "not established by this script."
    )

    print("No dataset images or labels modified.")
    print("TEST datasets not intentionally accessed.")
    print("RESULTS:", OUT)


if __name__ == "__main__":
    main()

