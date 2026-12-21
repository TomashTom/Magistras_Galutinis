import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image, ImageOps
from scipy.fft import dctn

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"
FUSION = RESULTS / "fusion_v6"

OUT = FUSION / "extended_anatomy_identity"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

print("=" * 90)
print("FUSION V6 - EXTENDED ANATOMY IDENTITY AUDIT")
print("=" * 90)


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def sha256_file(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def entry(path):
    return {
        "path": str(Path(path).resolve()),
        "sha256": sha256_file(path)
    }


def verify(item):

    path = Path(item["path"])

    assert sha256_file(path) == item["sha256"], path

    return path


def read_csv(path):

    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig"
    )


# ==================================================
# Verify previous audit.
# ==================================================

exposure_path = (
    FUSION / "extended_zone_exposure"
    / "extended_zone_exposure_report.json"
)

exposure = read_json(exposure_path)

assert exposure["status"] == (
    "FUSION_V6_EXTENDED_ZONE_EXACT_EXPOSURE_AUDIT_COMPLETE"
)

assert exposure["test_images_used"] is False
assert exposure["selected_anatomy_models_resolved"] is True

prep_path = (
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

prep = read_json(prep_path)

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")


additional = read_csv(
    verify(exposure["candidate_manifest"])
)

additional = additional[
    additional.exact_hash_audit_pass.str.lower().eq("true")
].copy()

assert len(additional) == 186
assert additional.sha256.is_unique

print("Additional exact-hash candidates: PASS")


# ==================================================
# Load anatomy TRAIN membership.
# ==================================================

sources = exposure["source_registries"]

membership = read_csv(
    verify(sources["anatomy_membership"])
)

master = read_csv(
    verify(sources["master_identity_registry"])
)

MODELS = [
    "A5_V5_Original",
    "A6_V5_Refined",
    "A7_V5_Refined_V2"
]

train = membership[

    membership.model.isin(MODELS)

    & membership.split.str.lower().eq("train")

].copy()

assert set(train.model) == set(MODELS)

train["image_sha256"] = (
    train.image_sha256.str.lower().str.strip()
)

assert train.image_sha256.str.len().eq(64).all()

print("\nANATOMY TRAIN MEMBERSHIP")

print(train.groupby("model").size().to_string())

train_unique = train.drop_duplicates(
    "image_sha256"
).copy()

print(
    "Unique TRAIN images:",
    len(train_unique)
)

assert not (
    set(additional.sha256)
    & set(train_unique.image_sha256)
)

print("Exact SHA256 separation: PASS")


# ==================================================
# Known patient identity audit.
#
# Patient identifiers are namespaced by source.
# Unknown identifiers remain unknown.
# ==================================================

master["sha256"] = (
    master.sha256.str.strip().str.lower()
)

master_lookup = {
    digest: frame

    for digest, frame

    in master.groupby("sha256")
}

UNKNOWN = {
    "",
    "unknown",
    "none",
    "nan",
    "null",
    "n/a",
    "na"
}


def patient_tokens(digest):

    frame = master_lookup.get(digest)

    tokens = set()

    if frame is None:
        return tokens

    for row in frame.itertuples(index=False):

        patient = str(
            row.patient_id
        ).strip().lower()

        source = str(
            row.canonical_source
        ).strip().upper()

        if patient in UNKNOWN:
            continue

        if patient.startswith("unknown"):
            continue

        # Known MURA aliases must use the
        # same patient namespace.

        if "MURA" in source:
            source = "MURA"

        elif "MENDELEY" in source:
            source = "MENDELEY"

        elif "PEDIA" in source:
            source = "PEDIASHF"

        elif "BONEFRACT" in source:
            source = "BONEFRACT"

        if source:

            tokens.add(
                source + ":" + patient
            )

    return tokens


train_patient_index = {}

train_known_patient_images = 0

for row in train_unique.itertuples(index=False):

    tokens = patient_tokens(
        row.image_sha256
    )

    if tokens:
        train_known_patient_images += 1

    for token in tokens:

        train_patient_index.setdefault(
            token, set()
        ).add(row.image_sha256)


patient_records = []

for row in additional.itertuples(index=False):

    tokens = patient_tokens(row.sha256)

    matches = (
        tokens & set(train_patient_index)
    )

    matched_train = set()

    for token in matches:

        matched_train.update(
            train_patient_index[token]
        )

    patient_records.append({

        "sha256": row.sha256,

        "patient_metadata_available":
            bool(tokens),

        "known_patient_train_overlap":
            bool(matches),

        "matched_patient_count":
            len(matches),

        "matched_train_images":
            len(matched_train)
    })


patient_audit = pd.DataFrame(
    patient_records
)

print("\nKNOWN PATIENT AUDIT")

print(
    "Anatomy TRAIN images with known patient:",
    train_known_patient_images
)

print(
    "Additional images with known patient:",
    int(
        patient_audit
        .patient_metadata_available.sum()
    )
)

print(
    "Known patient TRAIN overlaps:",
    int(
        patient_audit
        .known_patient_train_overlap.sum()
    )
)

print(
    "Additional images without resolved patient:",
    int(
        (~patient_audit.patient_metadata_available)
        .sum()
    )
)


# ==================================================
# Perceptual image fingerprints.
#
# Compute fingerprints directly from the
# actual image files.
#
# pHash and dHash are screening tools,
# not definitive duplicate identification.
# ==================================================

def bits_to_int(bits):

    packed = np.packbits(
        np.asarray(bits, dtype=np.uint8)
        .reshape(-1)
    )

    return int.from_bytes(
        packed.tobytes(),
        byteorder="big"
    )


def fingerprints(image):

    gray = image.convert("L")

    p = np.asarray(

        gray.resize(
            (32, 32),
            Image.Resampling.LANCZOS
        ),

        dtype=np.float64
    )

    coeff = dctn(
        p,
        type=2,
        norm="ortho"
    )[:8, :8]

    median = np.median(
        coeff.reshape(-1)[1:]
    )

    p_bits = coeff > median

    # Ignore the DC term.

    p_bits[0, 0] = False

    phash = bits_to_int(p_bits)

    d = np.asarray(

        gray.resize(
            (9, 8),
            Image.Resampling.LANCZOS
        ),

        dtype=np.int16
    )

    dhash = bits_to_int(
        d[:, 1:] > d[:, :-1]
    )

    return phash, dhash


def open_verified(path, expected_hash):

    path = Path(path)

    if not path.is_absolute():
        path = EXP / path

    assert path.exists(), path

    assert sha256_file(path) == (
        expected_hash
    ), path

    with Image.open(path) as image:

        return image.convert("L").copy()


# ==================================================
# Fingerprint anatomy TRAIN images.
# ==================================================

train_hashes = []
read_errors = []

for i, row in enumerate(

    train_unique.itertuples(index=False),

    1
):

    try:

        image = open_verified(

            row.image_path,

            row.image_sha256
        )

        phash, dhash = fingerprints(image)

        train_hashes.append({

            "sha256": row.image_sha256,

            "image_path": row.image_path,

            "phash": phash,

            "dhash": dhash
        })

    except Exception as exc:

        read_errors.append({

            "sha256": row.image_sha256,

            "image_path": row.image_path,

            "role": "ANATOMY_TRAIN",

            "error": str(exc)
        })

    if i % 100 == 0:

        print(

            f"TRAIN fingerprinted: "
            f"{i}/{len(train_unique)}",

            flush=True
        )


print("\nANATOMY TRAIN FINGERPRINT COVERAGE")

print(
    "Fingerprint records:",
    len(train_hashes)
)

print(
    "Read errors:",
    len(read_errors)
)


# ==================================================
# Compare each additional image with TRAIN.
#
# Include rotations and mirrored variants
# in the perceptual screening.
# ==================================================

def variants(image):

    for angle in [0, 90, 180, 270]:

        if angle:

            rotated = image.rotate(
                angle,
                expand=True
            )

        else:

            rotated = image

        yield (
            f"ROT_{angle}",
            rotated
        )

        yield (
            f"ROT_{angle}_MIRROR",
            ImageOps.mirror(rotated)
        )


PHASH_LIMIT = 8
DHASH_LIMIT = 8

duplicate_records = []
screening_records = []

for i, row in enumerate(

    additional.itertuples(index=False),

    1
):

    try:

        image = open_verified(

            row.image_path,

            row.sha256
        )

        candidate_hashes = [

            (name, *fingerprints(variant))

            for name, variant in variants(image)
        ]

        best_by_train = {}

        for tr in train_hashes:

            for transform, phash, dhash in candidate_hashes:

                p_distance = (

                    int(phash)
                    ^ int(tr["phash"])

                ).bit_count()

                d_distance = (

                    int(dhash)
                    ^ int(tr["dhash"])

                ).bit_count()

                if (

                    p_distance <= PHASH_LIMIT

                    and d_distance <= DHASH_LIMIT
                ):

                    rank = (

                        p_distance + d_distance,

                        p_distance,

                        d_distance
                    )

                    previous = best_by_train.get(
                        tr["sha256"]
                    )

                    if (

                        previous is None

                        or rank < previous["rank"]
                    ):

                        best_by_train[
                            tr["sha256"]
                        ] = {

                            "rank": rank,

                            "additional_sha256":
                                row.sha256,

                            "train_sha256":
                                tr["sha256"],

                            "additional_image_path":
                                row.image_path,

                            "train_image_path":
                                tr["image_path"],

                            "transform":
                                transform,

                            "phash_distance":
                                p_distance,

                            "dhash_distance":
                                d_distance,

                            "review_status":
                                "VISUAL_REVIEW_REQUIRED"
                        }

        for record in best_by_train.values():

            duplicate_records.append({

                key: value

                for key, value in record.items()

                if key != "rank"
            })

        screening_records.append({

            "sha256": row.sha256,

            "perceptual_screen_completed":
                True,

            "suspicious_train_pairs":
                len(best_by_train)
        })

    except Exception as exc:

        read_errors.append({

            "sha256": row.sha256,

            "image_path": row.image_path,

            "role": "ADDITIONAL_VALID",

            "error": str(exc)
        })

        screening_records.append({

            "sha256": row.sha256,

            "perceptual_screen_completed":
                False,

            "suspicious_train_pairs":
                0
        })

    if i % 25 == 0 or i == len(additional):

        print(

            f"VALID screened: "
            f"{i}/{len(additional)}"

            f" | suspicious pairs: "
            f"{len(duplicate_records)}",

            flush=True
        )


# ==================================================
# Consolidate eligibility.
# ==================================================

screening = pd.DataFrame(
    screening_records
)

pairs = pd.DataFrame(

    duplicate_records,

    columns=[

        "additional_sha256",

        "train_sha256",

        "additional_image_path",

        "train_image_path",

        "transform",

        "phash_distance",

        "dhash_distance",

        "review_status"
    ]
)

result = additional.merge(

    patient_audit.rename(columns={

        "patient_metadata_available":
            "anatomy_patient_metadata_resolved"
    }),

    on="sha256",

    validate="one_to_one"
).merge(

    screening,

    on="sha256",

    validate="one_to_one"
)

assert len(result) == 186

complete_train_screen = (

    len(train_hashes) == len(train_unique)
)

result["anatomy_train_screen_complete"] = (
    complete_train_screen
)

result["requires_duplicate_review"] = (

    result.suspicious_train_pairs.gt(0)
)

result["eligible_for_manual_annotation"] = (

    result.exact_hash_audit_pass
    .str.lower().eq("true")

    & ~result.known_patient_train_overlap

    & result.perceptual_screen_completed

    & result.anatomy_train_screen_complete

    & ~result.requires_duplicate_review
)

result["independent_patient_verified"] = False
result["independent_zone_verified"] = False

# Unknown patient identity is explicitly retained.
# Passing this screening is not proof of complete
# patient-level or visual independence.


# ==================================================
# Output.
# ==================================================

manifest_path = OUT / "extended_zone_identity_manifest.csv"

result.to_csv(

    manifest_path,

    index=False,

    encoding="utf-8-sig"
)

pairs_path = OUT / "suspicious_visual_pairs.csv"

pairs.to_csv(

    pairs_path,

    index=False,

    encoding="utf-8-sig"
)

patient_path = OUT / "known_patient_audit.csv"

patient_audit.to_csv(

    patient_path,

    index=False,

    encoding="utf-8-sig"
)

errors_path = OUT / "image_read_errors.csv"

pd.DataFrame(

    read_errors,

    columns=[
        "sha256",
        "image_path",
        "role",
        "error"
    ]

).to_csv(

    errors_path,

    index=False,

    encoding="utf-8-sig"
)


eligible = result[
    result.eligible_for_manual_annotation
].copy()

eligible_path = OUT / "manual_annotation_candidates.csv"

eligible.to_csv(

    eligible_path,

    index=False,

    encoding="utf-8-sig"
)

print("\nPERCEPTUAL DUPLICATE AUDIT")

print("pHash threshold:", PHASH_LIMIT)
print("dHash threshold:", DHASH_LIMIT)

print(
    "Suspicious image pairs:",
    len(pairs)
)

print(
    "Images requiring visual review:",
    int(result.requires_duplicate_review.sum())
)

print(
    "Total image read errors:",
    len(read_errors)
)

if len(pairs):

    print("\nCLOSEST SUSPICIOUS PAIRS")

    preview = pairs.sort_values([

        "phash_distance",

        "dhash_distance"

    ]).head(10).copy()

    preview["valid_id"] = (
        preview.additional_sha256.str[:12]
    )

    preview["train_id"] = (
        preview.train_sha256.str[:12]
    )

    print(

        preview[[

            "valid_id",

            "train_id",

            "transform",

            "phash_distance",

            "dhash_distance"

        ]].to_string(index=False)
    )


print("\nELIGIBLE MANUAL ANNOTATION CANDIDATES")

print("Images:", len(eligible))

print("\nPRELIMINARY ZONE DISTRIBUTION")

print(

    eligible.existing_zone.replace(
        "", "MISSING"
    ).value_counts().to_string()
)

print("\nSOURCE DISTRIBUTION")

print(

    eligible.source
    .value_counts().to_string()
)


# ==================================================
# Final report.
# ==================================================

report = {

    "status":

        "FUSION_V6_EXTENDED_ANATOMY_IDENTITY_AUDIT_COMPLETE",

    "additional_positive_images":
        len(result),

    "unique_anatomy_train_images":
        len(train_unique),

    "anatomy_train_images_screened":
        len(train_hashes),

    "complete_train_screen":
        complete_train_screen,

    "anatomy_exact_train_overlap":
        0,

    "known_patient_train_overlap":

        int(
            result.known_patient_train_overlap.sum()
        ),

    "additional_known_patient_images":

        int(
            result.anatomy_patient_metadata_resolved.sum()
        ),

    "additional_unknown_patient_images":

        int(
            (~result.anatomy_patient_metadata_resolved).sum()
        ),

    "perceptual_screen_completed":

        int(
            result.perceptual_screen_completed.sum()
        ),

    "suspicious_visual_pairs":
        len(pairs),

    "images_requiring_visual_review":

        int(
            result.requires_duplicate_review.sum()
        ),

    "image_read_errors":
        len(read_errors),

    "eligible_manual_annotation_images":
        len(eligible),

    "potential_combined_zone_images":
        46 + len(eligible),

    "phash_threshold":
        PHASH_LIMIT,

    "dhash_threshold":
        DHASH_LIMIT,

    "rotation_and_mirror_screening":
        True,

    "complete_patient_independence_confirmed":
        False,

    "complete_visual_independence_confirmed":
        False,

    "independent_zone_annotations_verified":
        False,

    "new_gpu_inference":
        False,

    "model_weights_modified":
        False,

    "test_images_used":
        False,

    "zone_algorithm_optimized":
        False,

    "previous_exposure_report":
        entry(exposure_path),

    "identity_manifest":
        entry(manifest_path),

    "suspicious_visual_pairs_file":
        entry(pairs_path),

    "patient_audit":
        entry(patient_path),

    "read_errors":
        entry(errors_path),

    "manual_annotation_candidates":
        entry(eligible_path),

    "runtime_seconds":
        time.perf_counter()-START
}

(OUT / "extended_anatomy_identity_report.json").write_text(

    json.dumps(

        report,

        indent=2,

        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in report.items()

    if not isinstance(value, dict)

}, indent=2))

print("\nRESULTS:", OUT)

