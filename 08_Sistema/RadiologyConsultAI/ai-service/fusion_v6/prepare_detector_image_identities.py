import json
import hashlib
import re
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

from PIL import Image, ImageOps
from scipy.fft import dctn

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/detector_mix_v1"
CLS = EXP / "results/classifier_mix_v1"

ANN = ROOT / "annotation_registry"
OUT = ROOT / "image_identities"

OUT.mkdir(parents=True, exist_ok=True)

membership = pd.read_csv(
    ANN / "detector_membership_with_reviewed_annotations.csv"
).fillna("")

classifier_fingerprints = pd.read_csv(
    CLS / "image_fingerprints/image_fingerprints.csv"
).fillna("")

classifier_identities = pd.read_csv(
    CLS / "validation_final/final_image_identity_map.csv"
).fillna("")

protected = pd.read_csv(
    CLS / "optimization_validation/protected_test_identities.csv"
).fillna("")

assert len(membership) == 18113
assert membership.sha256.nunique() == 6379

OLD_SHA = (
    "f87c58c3a508048da4dc3b75fa56fa91731752d26c426bd312347b1f60cfdcf2"
)

NEW_SHA = (
    "e057aed72cdec6da159361728a2529c9f4ea577b489410a7c34108e675845e32"
)

def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def allowed(path):

    path = Path(path).resolve()

    if not path.is_relative_to(MAIN.resolve()):
        return False

    for part in path.relative_to(MAIN).parts:

        s = part.lower()

        if (
            "locked" in s
            or "holdout" in s
            or re.search(
                r"(^|[_-])test([_.-]|$|\d)",
                s
            )
        ):

            return False

    return True


def bits_to_hex(bits):

    result = 0

    for bit in np.asarray(bits).ravel():

        result = (
            (result << 1) | int(bool(bit))
        )

    return f"{result:016x}"


def fingerprint(path):

    with Image.open(path) as im:

        im = ImageOps.exif_transpose(im).convert("RGB")

        width, height = im.size

        arr = np.asarray(im)

        pixel_hash = hashlib.sha256(
            arr.tobytes()
        ).hexdigest()

        gray = im.convert("L")

        small = np.asarray(
            gray.resize(
                (32, 32),
                Image.Resampling.LANCZOS
            ),
            dtype=np.float64
        )

        coefficients = dctn(
            small,
            type=2,
            norm="ortho"
        )[:8, :8]

        phash = bits_to_hex(
            coefficients > np.median(coefficients)
        )

        small = np.asarray(
            gray.resize(
                (9, 8),
                Image.Resampling.LANCZOS
            )
        )

        dhash = bits_to_hex(
            small[:, 1:] > small[:, :-1]
        )

    return {
        "pixel_sha256": pixel_hash,
        "phash": phash,
        "dhash": dhash,
        "width": width,
        "height": height
    }


def hamming(a, b):

    return (
        int(str(a), 16)
        ^ int(str(b), 16)
    ).bit_count()


print("=" * 75)
print("DETECTOR MIX - IMAGE IDENTITY PREPARATION")
print("=" * 75)

# ==================================================
# Verify the fingerprint implementation before
# reusing previously computed fingerprints.
# ==================================================

cache = classifier_fingerprints[
    classifier_fingerprints.status == "VERIFIED"
].copy()

cache = cache.set_index(
    "expected_sha256",
    drop=False
)

assert cache.index.is_unique

unique = membership.drop_duplicates(
    "sha256"
).copy()

protected_hashes = set(protected.sha256)

shared = unique[
    unique.sha256.isin(cache.index)
    & ~unique.sha256.isin(protected_hashes)
].head(20)

compatibility = []

for row in shared.itertuples(index=False):

    path = Path(row.image_path)

    assert allowed(path)
    assert sha256_file(path) == row.sha256

    new = fingerprint(path)
    old = cache.loc[row.sha256]

    compatibility.append({
        "sha256": row.sha256,
        "pixel_hash_match": (
            new["pixel_sha256"]
            == str(old.pixel_sha256)
        ),
        "phash_match": (
            int(new["phash"], 16)
            == int(str(old.phash), 16)
        ),
        "dhash_match": (
            int(new["dhash"], 16)
            == int(str(old.dhash), 16)
        )
    })

compatibility = pd.DataFrame(compatibility)

compatibility.to_csv(
    OUT / "fingerprint_compatibility.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nFINGERPRINT COMPATIBILITY")

print(
    compatibility.drop(columns=["sha256"])
    .sum().to_string()
)

cache_compatible = (
    len(compatibility) > 0
    and compatibility.drop(
        columns=["sha256"]
    ).all().all()
)

print(
    "Classifier fingerprint cache compatible:",
    bool(cache_compatible)
)

# ==================================================
# Build a fingerprint registry.
# Protected TEST identities are not opened.
# ==================================================

records = []

for i, row in enumerate(
    unique.itertuples(index=False), 1
):

    digest = row.sha256

    if digest in protected_hashes:

        records.append({
            "sha256": digest,
            "image_path": row.image_path,
            "status": "PROTECTED_EXACT_IDENTITY",
            "fingerprint_source": "NOT_OPENED"
        })

        continue

    path = Path(row.image_path)

    assert allowed(path)
    assert path.is_file()

    if cache_compatible and digest in cache.index:

        item = cache.loc[digest]

        values = {
            "pixel_sha256": str(item.pixel_sha256),
            "phash": str(item.phash),
            "dhash": str(item.dhash),
            "width": int(item.width),
            "height": int(item.height)
        }

        source = "CLASSIFIER_CACHE"

    else:

        assert sha256_file(path) == digest

        values = fingerprint(path)

        source = "NEW_FINGERPRINT"

    records.append({
        "sha256": digest,
        "image_path": str(path),
        **values,
        "fingerprint_source": source,
        "status": "VERIFIED"
    })

    if i % 1000 == 0:

        print(
            f"Processed: {i}/{len(unique)}",
            flush=True
        )

fingerprints = pd.DataFrame(
    records
).fillna("")

fingerprints.to_csv(
    OUT / "detector_image_fingerprints.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nFINGERPRINT SOURCES")

print(
    fingerprints.groupby([
        "fingerprint_source", "status"
    ]).size().rename("images")
    .reset_index()
    .to_string(index=False)
)

# ==================================================
# Verify the Independent V3 near-identical image.
# ==================================================

original = (
    MAIN / "data/raw/PediaSHF-DX"
    / "01.train/train_2015.jpg"
)

actual = (
    EXP / "data/detection_dataset_v1"
    / "images/train"
    / f"{OLD_SHA}.jpg"
)

assert sha256_file(original) == OLD_SHA
assert sha256_file(actual) == NEW_SHA

assert OLD_SHA not in protected_hashes
assert NEW_SHA not in protected_hashes

a = fingerprint(original)
b = fingerprint(actual)

phash_distance = hamming(
    a["phash"], b["phash"]
)

dhash_distance = hamming(
    a["dhash"], b["dhash"]
)

v3_report = {
    "original_sha256": OLD_SHA,
    "actual_sha256": NEW_SHA,
    "phash_distance": phash_distance,
    "dhash_distance": dhash_distance,
    "same_dimensions": (
        a["width"] == b["width"]
        and a["height"] == b["height"]
    ),
    "proposed_same_identity": (
        phash_distance <= 8
        and dhash_distance <= 8
        and a["width"] == b["width"]
        and a["height"] == b["height"]
    )
}

print("\nV3 IMAGE IDENTITY CHECK")
print(json.dumps(v3_report, indent=2))

(OUT / "v3_identity_check.json").write_text(
    json.dumps(v3_report, indent=2),
    encoding="utf-8"
)

# ==================================================
# Recover known patient IDs from previous audits.
# ==================================================

def patient_tokens(value):

    result = set()

    for item in str(value).split(";"):

        item = item.strip().lower()

        if not item:

            continue

        if item.startswith(
            ("unknown", "nan", "none", "null")
        ):

            continue

        match = re.search(
            r"patient\d+", item
        )

        if match:

            item = "mura:" + match.group(0)

        result.add(item)

    return result


known_patients = defaultdict(set)
known_identities = defaultdict(set)

for row in classifier_identities.itertuples(
    index=False
):

    known_patients[row.sha256].update(
        patient_tokens(row.patients)
    )

    identity = str(row.image_identity).strip()

    if identity:

        known_identities[row.sha256].add(
            identity
        )


identity_records = []

for digest, frame in membership.groupby(
    "sha256"
):

    patients = set(
        known_patients[digest]
    )

    for patient in frame.patient_id:

        patients.update(
            patient_tokens(patient)
        )

    for value in frame.original_image_reference:

        match = re.search(
            r"(?i)patient\d+",
            str(value)
        )

        if match:

            patients.add(
                "mura:" + match.group(0).lower()
            )

    identities = set(
        known_identities[digest]
    )

    identities.add(digest)

    identity_records.append({
        "sha256": digest,

        "known_identity_aliases":
            ";".join(sorted(identities)),

        "patients":
            ";".join(sorted(patients)),

        "patient_known": bool(patients),

        "multiple_patient_tokens":
            len(patients) > 1,

        "dataset_memberships": len(frame),

        "dataset_count":
            frame.dataset_name.nunique(),

        "appears_in_train":
            bool((frame.split == "TRAIN").any()),

        "appears_in_valid":
            bool((frame.split == "VALID").any()),

        "exact_protected_test":
            digest in protected_hashes
    })


identities = pd.DataFrame(
    identity_records
)

identities.to_csv(
    OUT / "preliminary_detector_identities.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nPATIENT IDENTITY COVERAGE")

print(
    identities.groupby([
        "patient_known",
        "multiple_patient_tokens"
    ]).size().rename("images")
    .reset_index()
    .to_string(index=False)
)

report = {
    "status": "IMAGE_IDENTITIES_PREPARED",

    "detector_unique_images":
        len(unique),

    "classifier_cache_compatible":
        bool(cache_compatible),

    "fingerprints_reused": int(
        (
            fingerprints.fingerprint_source
            == "CLASSIFIER_CACHE"
        ).sum()
    ),

    "new_fingerprints": int(
        (
            fingerprints.fingerprint_source
            == "NEW_FINGERPRINT"
        ).sum()
    ),

    "protected_exact_images_not_opened": int(
        (
            fingerprints.status
            == "PROTECTED_EXACT_IDENTITY"
        ).sum()
    ),

    "known_patient_images": int(
        identities.patient_known.sum()
    ),

    "unknown_patient_images": int(
        (~identities.patient_known).sum()
    ),

    "multiple_patient_token_images": int(
        identities.multiple_patient_tokens.sum()
    ),

    "v3_same_identity_proposed":
        v3_report["proposed_same_identity"],

    "v3_phash_distance": phash_distance,

    "v3_dhash_distance": dhash_distance,

    "patient_independence_verified": False,

    "visual_duplicate_search_completed": False,

    "original_files_modified": False,

    "new_training_performed": False,

    "new_inference_performed": False
}

(OUT / "image_identity_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

