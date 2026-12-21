from __future__ import annotations

import hashlib
import itertools
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from PIL import Image, ImageOps

import prepare_anatomy_mix_inventory as inv


EXP = Path(__file__).resolve().parent

INVENTORY = (
    EXP / "results/anatomy_mix_v1/inventory"
)

OUT = (
    EXP / "results/anatomy_mix_v1/candidate_audit"
)

NAMES = {
    0: "Distal",
    1: "Proximal",
    2: "Shaft",
}

SIZE = 640

PHASH_THRESHOLD = 8
DHASH_THRESHOLD = 8

HASH_CACHE = {}


def read_class_names(path):

    config = yaml.safe_load(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )

    names = config["names"]

    if isinstance(names, list):
        names = dict(enumerate(names))

    return {
        int(k): str(v)
        for k, v in names.items()
    }


def class_mapping(names):

    canonical = {
        name.lower(): cls
        for cls, name in NAMES.items()
    }

    result = {}

    for cls, name in names.items():

        key = name.strip().lower()

        if key not in canonical:

            raise RuntimeError(
                f"Unknown anatomy class: {name}"
            )

        result[cls] = canonical[key]

    if set(result.values()) != set(NAMES):

        raise RuntimeError(
            "Incomplete anatomy class mapping"
        )

    if len(result) != len(NAMES):

        raise RuntimeError(
            "Unexpected number of classes"
        )

    return result


def read_masks(path, mapping):

    path = inv.safe_path(Path(path))

    masks = {
        cls: np.zeros(
            (SIZE, SIZE),
            dtype=np.uint8
        )
        for cls in NAMES
    }

    counts = Counter()

    for line in path.read_text(
        encoding="utf-8-sig"
    ).splitlines():

        if not line.strip():
            continue

        values = line.split()

        original_cls = int(values[0])

        if original_cls not in mapping:
            raise RuntimeError("Unknown class ID")

        cls = mapping[original_cls]

        points = np.asarray(
            values[1:],
            dtype=float
        ).reshape(-1, 2)

        if (
            len(points) < 3
            or not np.isfinite(points).all()
            or (points < 0).any()
            or (points > 1).any()
        ):

            raise RuntimeError(
                f"Invalid polygon: {path}"
            )

        points = np.round(
            points * (SIZE - 1)
        ).astype(np.int32)

        polygon_mask = np.zeros(
            (SIZE, SIZE),
            dtype=np.uint8
        )

        cv2.fillPoly(
            polygon_mask,
            [points],
            1
        )

        masks[cls] |= polygon_mask

        counts[cls] += 1

    if not any(counts.values()):
        raise RuntimeError(f"Empty annotation: {path}")

    return {
        cls: mask.astype(bool)
        for cls, mask in masks.items()
    }, counts


def iou(a, b):

    union = np.logical_or(a, b).sum()

    if union == 0:
        return 1.0

    return float(
        np.logical_and(a, b).sum() / union
    )


def bits_to_int(bits):

    result = 0

    for value in bits.flatten():

        result = (
            (result << 1)
            | int(bool(value))
        )

    return result


def image_hashes(path):

    path = inv.safe_path(Path(path))

    if path in HASH_CACHE:

        return HASH_CACHE[path]

    with Image.open(path) as source:

        image = ImageOps.exif_transpose(
            source
        ).convert("RGB")

    pixels = np.asarray(image)

    digest = hashlib.sha256()

    digest.update(
        str(pixels.shape).encode()
    )

    digest.update(pixels.tobytes())

    pixel_sha = digest.hexdigest()

    gray = image.convert("L")

    small = np.asarray(
        gray.resize(
            (32, 32),
            Image.Resampling.LANCZOS
        ),
        dtype=np.float32
    )

    dct = cv2.dct(small)

    low = dct[:8, :8]

    median = np.median(
        low.flatten()[1:]
    )

    phash = bits_to_int(
        low > median
    )

    dh = np.asarray(
        gray.resize(
            (9, 8),
            Image.Resampling.LANCZOS
        ),
        dtype=np.int16
    )

    dhash = bits_to_int(
        dh[:, 1:] > dh[:, :-1]
    )

    result = {
        "pixel_sha256": pixel_sha,
        "phash": phash,
        "dhash": dhash,
        "width": image.width,
        "height": image.height,
    }

    HASH_CACHE[path] = result

    return result


def distance(a, b):

    return (a ^ b).bit_count()


def compare_annotations(candidates, mappings):

    rows = []

    for image_sha, group in candidates.groupby(
        "image_sha256"
    ):

        versions = group.drop_duplicates(
            ["annotation_sha256", "model"]
        )

        prepared = []

        for row in versions.itertuples(
            index=False
        ):

            masks, counts = read_masks(
                row.annotation_path,
                mappings[row.model]
            )

            prepared.append({
                "model": row.model,
                "annotation_path": row.annotation_path,
                "masks": masks,
                "counts": counts,
            })

        for a, b in itertools.combinations(
            prepared,
            2
        ):

            scores = {}

            presence_conflicts = 0

            for cls, name in NAMES.items():

                m1 = a["masks"][cls]
                m2 = b["masks"][cls]

                if bool(m1.any()) != bool(m2.any()):
                    presence_conflicts += 1

                if m1.any() or m2.any():

                    scores[name] = iou(m1, m2)

                else:

                    scores[name] = np.nan

            valid_scores = [
                value for value in scores.values()
                if not np.isnan(value)
            ]

            mean_iou = float(
                np.mean(valid_scores)
            )

            minimum_iou = min(valid_scores)

            if (
                minimum_iou == 1
                and presence_conflicts == 0
            ):

                status = "IDENTICAL_MASKS"

            elif (
                minimum_iou >= 0.98
                and presence_conflicts == 0
            ):

                status = "MINOR_DIFFERENCE"

            else:

                status = "REVIEW_REQUIRED"

            rows.append({
                "image_sha256": image_sha,
                "model_a": a["model"],
                "model_b": b["model"],
                "annotation_a": a["annotation_path"],
                "annotation_b": b["annotation_path"],
                "distal_iou": scores["Distal"],
                "proximal_iou": scores["Proximal"],
                "shaft_iou": scores["Shaft"],
                "mean_iou": mean_iou,
                "minimum_iou": minimum_iou,
                "presence_conflicts": presence_conflicts,
                "status": status,
            })

    return pd.DataFrame(rows)


def discover_manifests(models):

    rows = []

    for row in models.itertuples(index=False):

        directory = Path(
            row.data_yaml
        ).parent

        for path in sorted(
            directory.glob("*.csv")
        ):

            path = inv.safe_path(path)

            try:

                columns = list(
                    pd.read_csv(
                        path,
                        nrows=0
                    ).columns
                )

            except Exception:
                continue

            patient_columns = [
                column for column in columns
                if "patient" in column.lower()
                or "subject" in column.lower()
            ]

            identity_columns = [
                column for column in columns
                if any(
                    term in column.lower()
                    for term in [
                        "sha256",
                        "source",
                        "filename",
                        "image_path",
                        "original_path",
                    ]
                )
            ]

            if patient_columns or identity_columns:

                rows.append({
                    "model": row.model,
                    "manifest": str(path),
                    "patient_columns": ";".join(
                        patient_columns
                    ),
                    "identity_columns": ";".join(
                        identity_columns
                    ),
                    "all_columns": ";".join(
                        columns
                    ),
                })

    return pd.DataFrame(rows)


def main():

    print("=" * 100)
    print("ANATOMY MIX - COMMON VALID CANDIDATE AUDIT")
    print("=" * 100)

    models = pd.read_csv(
        INVENTORY / "model_inventory.csv"
    )

    images = pd.read_csv(
        INVENTORY / "dataset_inventory.csv"
    )

    candidates = pd.read_csv(
        INVENTORY / "common_valid_candidates.csv"
    )

    if (
        len(models) != 7
        or not (models.status == "OK").all()
    ):

        raise RuntimeError(
            "Incomplete model provenance"
        )

    mappings = {}

    print("\nCLASS MAPPINGS")

    for row in models.itertuples(index=False):

        names = read_class_names(
            inv.safe_path(Path(row.data_yaml))
        )

        mappings[row.model] = class_mapping(
            names
        )

        print(
            row.model,
            "|",
            names,
            "| Mapping:",
            mappings[row.model]
        )

    train = images[
        images.split == "train"
    ].copy()

    train_unique = train.drop_duplicates(
        "image_sha256"
    )

    valid_unique = candidates.drop_duplicates(
        "image_sha256"
    )

    train_sha = set(train.image_sha256)

    if train_sha & set(valid_unique.image_sha256):

        raise RuntimeError(
            "Exact TRAIN overlap detected"
        )

    print("\nUnique TRAIN:", len(train_unique))
    print("Unique candidates:", len(valid_unique))

    # -------------------------------------------------
    # Annotation comparison
    # -------------------------------------------------

    comparison = compare_annotations(
        candidates,
        mappings
    )

    print("\n" + "=" * 100)
    print("ANNOTATION VERSION COMPARISON")
    print("=" * 100)

    if not comparison.empty:

        print(
            comparison.status
            .value_counts()
            .to_string()
        )

        problematic = comparison[
            comparison.status == "REVIEW_REQUIRED"
        ]

        print(
            "\nImages requiring annotation review:",
            problematic.image_sha256.nunique()
        )

        if not problematic.empty:

            cols = [
                "model_a",
                "model_b",
                "distal_iou",
                "proximal_iou",
                "shaft_iou",
                "mean_iou",
                "presence_conflicts",
            ]

            print(
                problematic
                .sort_values("mean_iou")
                [cols]
                .head(25)
                .round(4)
                .to_string(index=False)
            )

    else:

        problematic = pd.DataFrame(
            columns=["image_sha256"]
        )

    # -------------------------------------------------
    # Pixel and perceptual hash comparison
    # -------------------------------------------------

    print("\n" + "=" * 100)
    print("PIXEL AND VISUAL DUPLICATE AUDIT")
    print("=" * 100)

    train_records = []

    for index, row in enumerate(
        train_unique.itertuples(index=False),
        1
    ):

        hashes = image_hashes(
            row.image_path
        )

        train_records.append({
            "sha256": row.image_sha256,
            "path": row.image_path,
            **hashes,
        })

        if index % 100 == 0:

            print(
                "TRAIN hashes:",
                index,
                "/",
                len(train_unique)
            )

    duplicate_rows = []
    candidate_pairs = []
    candidate_records = []

    for row in valid_unique.itertuples(
        index=False
    ):

        hashes = image_hashes(
            row.image_path
        )

        record = {
            "sha256": row.image_sha256,
            "path": row.image_path,
            **hashes,
        }

        candidate_records.append(record)

        for other in train_records:

            pdist = distance(
                record["phash"],
                other["phash"]
            )

            ddist = distance(
                record["dhash"],
                other["dhash"]
            )

            same_pixels = (
                record["pixel_sha256"]
                == other["pixel_sha256"]
            )

            if same_pixels or (
                pdist <= PHASH_THRESHOLD
                and ddist <= DHASH_THRESHOLD
            ):

                duplicate_rows.append({
                    "candidate_sha256": record["sha256"],
                    "candidate_path": record["path"],
                    "train_sha256": other["sha256"],
                    "train_path": other["path"],
                    "same_pixels": same_pixels,
                    "phash_distance": pdist,
                    "dhash_distance": ddist,
                })

    # Also inspect duplicates within the candidate pool.

    for a, b in itertools.combinations(
        candidate_records,
        2
    ):

        pdist = distance(
            a["phash"],
            b["phash"]
        )

        ddist = distance(
            a["dhash"],
            b["dhash"]
        )

        same_pixels = (
            a["pixel_sha256"]
            == b["pixel_sha256"]
        )

        if same_pixels or (
            pdist <= PHASH_THRESHOLD
            and ddist <= DHASH_THRESHOLD
        ):

            candidate_pairs.append({
                "sha256_a": a["sha256"],
                "sha256_b": b["sha256"],
                "path_a": a["path"],
                "path_b": b["path"],
                "same_pixels": same_pixels,
                "phash_distance": pdist,
                "dhash_distance": ddist,
            })

    duplicates = pd.DataFrame(
        duplicate_rows,
        columns=[
            "candidate_sha256",
            "candidate_path",
            "train_sha256",
            "train_path",
            "same_pixels",
            "phash_distance",
            "dhash_distance",
        ]
    )

    internal = pd.DataFrame(
        candidate_pairs,
        columns=[
            "sha256_a",
            "sha256_b",
            "path_a",
            "path_b",
            "same_pixels",
            "phash_distance",
            "dhash_distance",
        ]
    )

    exact_pixel = duplicates[
        duplicates.same_pixels == True
    ]

    visual = duplicates[
        duplicates.same_pixels == False
    ]

    print("TRAIN / candidate pairs:", len(duplicates))

    print(
        "Exact pixel duplicate candidates:",
        exact_pixel.candidate_sha256.nunique()
    )

    print(
        "Possible visual duplicate candidates:",
        visual.candidate_sha256.nunique()
    )

    print(
        "Internal candidate duplicate pairs:",
        len(internal)
    )

    if not duplicates.empty:

        print(
            duplicates[[
                "same_pixels",
                "phash_distance",
                "dhash_distance",
            ]]
            .value_counts()
            .to_string()
        )

    # -------------------------------------------------
    # Patient provenance discovery
    # -------------------------------------------------

    print("\n" + "=" * 100)
    print("AVAILABLE PATIENT AND SOURCE MANIFESTS")
    print("=" * 100)

    manifests = discover_manifests(models)

    if manifests.empty:

        print("No manifests discovered.")

    else:

        print(
            manifests[[
                "model",
                "manifest",
                "patient_columns",
                "identity_columns",
            ]].to_string(index=False)
        )

    # -------------------------------------------------
    # Candidate eligibility flags
    # -------------------------------------------------

    annotation_review = set(
        problematic.image_sha256
    )

    pixel_exclusions = set(
        exact_pixel.candidate_sha256
    )

    visual_review = set(
        visual.candidate_sha256
    )

    internal_review = (
        set(internal.sha256_a)
        | set(internal.sha256_b)
    )

    cases = valid_unique.copy()

    cases["annotation_review_required"] = (
        cases.image_sha256.isin(
            annotation_review
        )
    )

    cases["exact_pixel_overlap"] = (
        cases.image_sha256.isin(
            pixel_exclusions
        )
    )

    cases["visual_review_required"] = (
        cases.image_sha256.isin(
            visual_review
        )
    )

    cases["internal_duplicate_review"] = (
        cases.image_sha256.isin(
            internal_review
        )
    )

    cases["patient_independence"] = (
        "NOT_ESTABLISHED"
    )

    cases["status"] = "PROVISIONAL_CANDIDATE"

    review_required = (
        cases.annotation_review_required
        | cases.visual_review_required
        | cases.internal_duplicate_review
    )

    cases.loc[
        review_required,
        "status"
    ] = "REVIEW_REQUIRED"

    cases.loc[
        cases.exact_pixel_overlap,
        "status"
    ] = "EXCLUDE_PIXEL_DUPLICATE"

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    for df, filename in [
        (
            comparison,
            "annotation_comparison.csv"
        ),
        (
            duplicates,
            "train_candidate_duplicate_pairs.csv"
        ),
        (
            internal,
            "internal_candidate_duplicate_pairs.csv"
        ),
        (
            manifests,
            "available_manifests.csv"
        ),
        (
            cases,
            "candidate_status.csv"
        ),
        (
            problematic,
            "annotation_review_required.csv"
        ),
    ]:

        df.to_csv(
            OUT / filename,
            index=False,
            encoding="utf-8-sig"
        )

    print("\n" + "=" * 100)
    print("FINAL CANDIDATE STATUS")
    print("=" * 100)

    print(
        cases.status
        .value_counts()
        .to_string()
    )

    print("\nTotal candidates:", len(cases))

    print(
        "Annotation review required:",
        len(annotation_review)
    )

    print(
        "Exact pixel exclusions:",
        len(pixel_exclusions)
    )

    print(
        "Possible visual duplicates:",
        len(visual_review)
    )

    print(
        "Internal duplicate review:",
        len(internal_review)
    )

    print("\nPatient-level independence not established.")
    print("No final VALID dataset created.")
    print("No images or annotations modified.")
    print("TEST datasets not accessed.")
    print("RESULTS:", OUT)


if __name__ == "__main__":
    main()

