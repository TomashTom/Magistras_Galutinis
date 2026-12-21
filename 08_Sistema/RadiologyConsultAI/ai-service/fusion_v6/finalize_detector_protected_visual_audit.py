import json
import hashlib

from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

from PIL import Image, ImageOps

from skimage.metrics import structural_similarity

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/detector_mix_v1"
CLS = EXP / "results/classifier_mix_v1"

OUT = ROOT / "protected_visual_audit_final"
OUT.mkdir(parents=True, exist_ok=True)

membership = pd.read_csv(
    ROOT / "annotation_registry/detector_membership_with_reviewed_annotations.csv",
    dtype=str
).fillna("")

identities = pd.read_csv(
    ROOT / "image_identities/detector_image_identity_registry.csv",
    dtype=str
).fillna("")

detector_fp = pd.read_csv(
    ROOT / "image_identities/detector_image_fingerprints.csv",
    dtype=str
).fillna("")

classifier_fp = pd.read_csv(
    CLS / "image_fingerprints/image_fingerprints.csv",
    dtype=str
).fillna("")

protected_fp = pd.read_csv(
    ROOT / "protected_fingerprints/protected_image_fingerprints.csv",
    dtype=str
).fillna("")

protected = pd.read_csv(
    CLS / "optimization_validation/protected_test_identities.csv",
    dtype=str
).fillna("")

old_pairs = pd.read_csv(
    ROOT / "visual_duplicate_audit/all_visual_duplicate_candidates.csv",
    dtype=str
).fillna("")

manual_queue = pd.read_csv(
    CLS / "visual_duplicate_audit/visual_duplicate_review_queue.csv",
    dtype=str
).fillna("")

manual_cls = pd.read_csv(
    CLS / "duplicate_review/duplicate_decisions.csv",
    dtype=str
).fillna("")

manual_det = pd.read_csv(
    ROOT / "visual_duplicate_audit/manual_duplicate_decisions.csv",
    dtype=str
).fillna("")

assert len(protected_fp) == 1083
assert protected_fp.sha256.is_unique

PHASH_THRESHOLD = 8
DHASH_THRESHOLD = 8

print("=" * 80)
print("DETECTOR MIX - FINAL PROTECTED VISUAL AUDIT")
print("=" * 80)


def pair_key(a, b):
    return tuple(sorted([a, b]))


def hamming(a, b):
    return (a ^ b).bit_count()


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


# ==================================================
# Previous manual decisions.
# ==================================================

manual = {}

if not {
    "sha256_a", "sha256_b", "decision"
}.issubset(manual_cls.columns):

    manual_cls = manual_queue[[
        "pair_id", "sha256_a", "sha256_b"
    ]].merge(
        manual_cls[[
            "pair_id", "decision"
        ]],
        on="pair_id",
        validate="one_to_one"
    )

for frame in [manual_cls, manual_det]:

    for row in frame.itertuples(index=False):

        manual[
            pair_key(row.sha256_a, row.sha256_b)
        ] = row.decision.upper()

print("Previous manual decisions:", len(manual))


# ==================================================
# Merge existing fingerprints.
# ==================================================

fp = {}

for row in classifier_fp.itertuples(index=False):

    if (
        row.status == "VERIFIED"
        and row.expected_sha256 == row.actual_sha256
        and row.phash
        and row.dhash
    ):

        fp[row.expected_sha256] = {
            "phash": int(row.phash, 16),
            "dhash": int(row.dhash, 16),
            "path": row.image_path
        }

for frame in [detector_fp, protected_fp]:

    for row in frame.itertuples(index=False):

        if (
            row.status == "VERIFIED"
            and row.phash
            and row.dhash
        ):

            fp[row.sha256] = {
                "phash": int(row.phash, 16),
                "dhash": int(row.dhash, 16),
                "path": row.image_path
            }

test_sets = defaultdict(set)

for row in protected.itertuples(index=False):

    test_sets[row.sha256].add(
        row.test_set
    )

protected_hashes = set(test_sets)

assert protected_hashes <= set(fp)

train_sets = defaultdict(set)
valid_sets = defaultdict(set)

for row in membership.itertuples(index=False):

    if row.split == "TRAIN":

        train_sets[row.sha256].add(
            row.dataset_name
        )

    elif row.split == "VALID":

        valid_sets[row.sha256].add(
            row.dataset_name
        )

detector_hashes = set(membership.sha256)

missing_detector = detector_hashes - set(fp)

print("Detector identities:", len(detector_hashes))
print("Protected identities:", len(protected_hashes))
print("Missing detector fingerprints:", len(missing_detector))

assert not missing_detector, missing_detector

id_map = identities.set_index(
    "sha256"
).to_dict("index")

protected_identity_map = protected.groupby(
    "sha256"
).image_identity.first().to_dict()

old_ids = {
    pair_key(row.sha256_a, row.sha256_b): row.pair_id
    for row in old_pairs.itertuples(index=False)
}

# Explicit V3 conservative alias.
alias = pd.read_csv(
    ROOT / "image_identities/v3_protected_identity_alias.csv",
    dtype=str
)

alias_pairs = {
    pair_key(row.sha256_a, row.sha256_b)
    for row in alias.itertuples(index=False)
}


# ==================================================
# Automated pixel comparison.
# No image display, labels or model predictions.
# ==================================================

image_paths = defaultdict(set)

for row in membership.itertuples(index=False):

    image_paths[row.sha256].add(row.image_path)

for digest, item in fp.items():

    image_paths[digest].add(item["path"])

verified_paths = {}


def resolve_verified(digest):

    if digest in verified_paths:
        return verified_paths[digest]

    for reference in sorted(image_paths[digest]):

        path = Path(reference)

        candidates = (
            [path] if path.is_absolute()
            else [MAIN / path, EXP / path]
        )

        for candidate in candidates:

            candidate = candidate.resolve()

            if not candidate.is_relative_to(
                MAIN.resolve()
            ):
                continue

            if (
                candidate.is_file()
                and sha256_file(candidate) == digest
            ):

                verified_paths[digest] = candidate

                return candidate

    raise RuntimeError(
        f"No verified path for {digest}"
    )


def compare_pixels(a, b):

    with Image.open(resolve_verified(a)) as im:

        im = ImageOps.exif_transpose(im).convert("L")
        size_a = im.size

        x = np.asarray(
            im.resize(
                (512, 512),
                Image.Resampling.LANCZOS
            ),
            dtype=np.float64
        )

    with Image.open(resolve_verified(b)) as im:

        im = ImageOps.exif_transpose(im).convert("L")
        size_b = im.size

        y = np.asarray(
            im.resize(
                (512, 512),
                Image.Resampling.LANCZOS
            ),
            dtype=np.float64
        )

    mae = float(np.abs(x - y).mean())

    ssim = float(
        structural_similarity(
            x, y, data_range=255
        )
    )

    x_flat = x.ravel()
    y_flat = y.ravel()

    x_centered = x_flat - x_flat.mean()
    y_centered = y_flat - y_flat.mean()

    denominator = (
        np.linalg.norm(x_centered)
        * np.linalg.norm(y_centered)
    )

    ncc = (
        float(
            np.dot(x_centered, y_centered)
            / denominator
        )
        if denominator > 0 else None
    )

    ratio_a = size_a[0] / size_a[1]
    ratio_b = size_b[0] / size_b[1]

    aspect_diff = abs(
        ratio_a - ratio_b
    ) / max(ratio_a, ratio_b)

    return {
        "width_a": size_a[0],
        "height_a": size_a[1],
        "width_b": size_b[0],
        "height_b": size_b[1],

        "same_dimensions": size_a == size_b,

        "aspect_ratio_difference": aspect_diff,

        "ssim_512": ssim,
        "mae_512": mae,
        "normalized_mae": mae / 255.0,
        "ncc_512": ncc
    }


# ==================================================
# Compare all detector images against all TEST images.
# ==================================================

records = []
seen = set()

detector_list = sorted(detector_hashes)

for i, a in enumerate(detector_list, 1):

    for b in sorted(protected_hashes):

        if a == b:
            continue

        key = pair_key(a, b)

        if key in seen:
            continue

        pdist = hamming(
            fp[a]["phash"],
            fp[b]["phash"]
        )

        if pdist > PHASH_THRESHOLD:
            continue

        ddist = hamming(
            fp[a]["dhash"],
            fp[b]["dhash"]
        )

        if ddist > DHASH_THRESHOLD:
            continue

        seen.add(key)

        previous = manual.get(key, "")

        identity_a = id_map.get(
            a, {}
        ).get("image_identity", a)

        identity_b = id_map.get(
            b, {}
        ).get(
            "image_identity",
            protected_identity_map.get(b, b)
        )

        known_same = (
            identity_a == identity_b
            or key in alias_pairs
        )

        metrics = {}

        if known_same:

            status = "KNOWN_SAME_IDENTITY"

        elif previous == "DUPLICATE":

            status = "PREVIOUS_CONFIRMED_DUPLICATE"

        elif previous == "DIFFERENT":

            status = "PREVIOUS_CONFIRMED_DIFFERENT"

        else:

            metrics = compare_pixels(a, b)

            # Diagnostic categories only.
            # Do not automatically declare uncertain
            # pairs independent from perceptual similarity.

            if (
                metrics["ssim_512"] >= 0.995
                and metrics["normalized_mae"] <= 0.01
                and metrics["ncc_512"] is not None
                and metrics["ncc_512"] >= 0.995
                and metrics["aspect_ratio_difference"] <= 0.01
            ):

                status = "VERY_HIGH_SIMILARITY"

            elif pdist == 0 and ddist == 0:

                status = "IDENTICAL_PERCEPTUAL_HASHES"

            else:

                status = "UNRESOLVED_SIMILARITY"

        records.append({
            "sha256_a": a,
            "sha256_b": b,

            "previous_pair_id": old_ids.get(key, ""),

            "phash_distance": pdist,
            "dhash_distance": ddist,

            "previous_decision": previous,
            "status": status,

            "train_datasets_a": ";".join(
                sorted(train_sets[a])
            ),

            "valid_datasets_a": ";".join(
                sorted(valid_sets[a])
            ),

            "train_datasets_b": ";".join(
                sorted(train_sets[b])
            ),

            "valid_datasets_b": ";".join(
                sorted(valid_sets[b])
            ),

            "protected_test_sets_a": ";".join(
                sorted(test_sets[a])
            ),

            "protected_test_sets_b": ";".join(
                sorted(test_sets[b])
            ),

            **metrics
        })

    if i % 1000 == 0:

        print(
            f"Compared: {i}/{len(detector_list)}",
            flush=True
        )

pairs = pd.DataFrame(records)

pairs.insert(
    0,
    "final_pair_id",
    [
        f"FINAL_DUP_{i:04d}"
        for i in range(1, len(pairs) + 1)
    ]
)

pairs.to_csv(
    OUT / "final_protected_visual_pairs.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nFINAL VISUAL PAIR SUMMARY")

print(
    pairs.groupby("status")
    .size().rename("pairs")
    .to_string()
)


# ==================================================
# Dataset-level exposure.
# Both pair orientations are retained.
# ==================================================

exposure_records = []

for row in pairs.itertuples(index=False):

    for data_side, test_side in [
        ("a", "b"),
        ("b", "a")
    ]:

        for split in ["train", "valid"]:

            datasets = getattr(
                row,
                f"{split}_datasets_{data_side}"
            )

            tests = getattr(
                row,
                f"protected_test_sets_{test_side}"
            )

            for dataset in datasets.split(";"):

                for test in tests.split(";"):

                    if not dataset or not test:
                        continue

                    exposure_records.append({
                        "final_pair_id": row.final_pair_id,

                        "previous_pair_id":
                            row.previous_pair_id,

                        "dataset_name": dataset,
                        "split": split.upper(),
                        "test_set": test,

                        "detector_sha256": getattr(
                            row, f"sha256_{data_side}"
                        ),

                        "test_sha256": getattr(
                            row, f"sha256_{test_side}"
                        ),

                        "status": row.status
                    })

exposure = pd.DataFrame(
    exposure_records
).drop_duplicates()

exposure.to_csv(
    OUT / "final_visual_dataset_exposure.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nV4/V5 - TEST212 AND TEST515 VISUAL EXPOSURE")

modern = exposure[
    exposure.dataset_name.isin([
        "detection_v4_mixed_v1",
        "detection_v5_mixed_v1"
    ])
    & exposure.test_set.isin([
        "TEST212", "TEST515"
    ])
].copy()

if len(modern):

    print(
        modern.groupby([
            "dataset_name",
            "split",
            "test_set",
            "status"
        ]).agg(
            pairs=("final_pair_id", "nunique"),

            detector_images=(
                "detector_sha256", "nunique"
            ),

            test_images=(
                "test_sha256", "nunique"
            )
        ).reset_index().to_string(index=False)
    )

else:

    print("None")


# ==================================================
# Investigate the important earlier pair.
# ==================================================

print("\nDET_DUP_0054 - DETAILED CHECK")

important = pairs[
    pairs.previous_pair_id == "DET_DUP_0054"
]

detail_columns = [
    "previous_pair_id",
    "phash_distance",
    "dhash_distance",
    "same_dimensions",
    "ssim_512",
    "mae_512",
    "normalized_mae",
    "ncc_512",
    "status"
]

print(
    important.reindex(
        columns=detail_columns
    ).to_string(index=False)
)


# ==================================================
# Unresolved protected pairs remain blocked
# from optimization until eligibility is finalized.
# ==================================================

unresolved_status = {
    "VERY_HIGH_SIMILARITY",
    "IDENTICAL_PERCEPTUAL_HASHES",
    "UNRESOLVED_SIMILARITY"
}

unresolved = pairs[
    pairs.status.isin(unresolved_status)
].copy()

unresolved.to_csv(
    OUT / "unresolved_protected_pairs.csv",
    index=False,
    encoding="utf-8-sig"
)

report = {
    "status": "FINAL_PROTECTED_VISUAL_SEARCH_COMPLETED",

    "detector_unique_images":
        len(detector_hashes),

    "protected_unique_images":
        len(protected_hashes),

    "full_fingerprint_coverage": True,

    "candidate_pairs": len(pairs),

    "previous_manual_decisions":
        len(manual),

    "known_same_identity_pairs": int(
        (pairs.status == "KNOWN_SAME_IDENTITY").sum()
    ),

    "previous_confirmed_duplicates": int(
        (
            pairs.status
            == "PREVIOUS_CONFIRMED_DUPLICATE"
        ).sum()
    ),

    "previous_confirmed_different": int(
        (
            pairs.status
            == "PREVIOUS_CONFIRMED_DIFFERENT"
        ).sum()
    ),

    "very_high_similarity_pairs": int(
        (
            pairs.status
            == "VERY_HIGH_SIMILARITY"
        ).sum()
    ),

    "unresolved_protected_pairs":
        len(unresolved),

    "automatically_compared_image_files":
        len(verified_paths),

    "protected_images_displayed": False,

    "protected_annotations_used": False,

    "model_predictions_used": False,

    "test_metrics_computed": False,

    "test_datasets_modified": False,

    "original_files_modified": False,

    "new_training_performed": False,

    "new_inference_performed": False,

    "patient_independence_fully_verified": False
}

(OUT / "final_protected_visual_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

