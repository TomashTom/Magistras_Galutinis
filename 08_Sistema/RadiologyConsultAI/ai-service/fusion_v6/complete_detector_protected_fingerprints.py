import json
import hashlib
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

OUT = ROOT / "protected_fingerprints"
OUT.mkdir(parents=True, exist_ok=True)

protected = pd.read_csv(
    CLS / "optimization_validation/protected_test_identities.csv",
    dtype=str
).fillna("")

classifier = pd.read_csv(
    CLS / "image_fingerprints/image_fingerprints.csv",
    dtype=str
).fillna("")

detector = pd.read_csv(
    ROOT / "image_identities/detector_image_fingerprints.csv",
    dtype=str
).fillna("")

assert protected.sha256.nunique() == 1083

MANIFESTS = {
    "TEST212":
        EXP / "data/splits/locked_test_212/locked_test_212.csv",

    "TEST400":
        EXP / "results/classification_test400_LOCKED_v1/TEST400_LOCKED.csv",

    "TEST50":
        EXP / "results/anatomy_test50_final_selection/test50_selected_candidates.csv",

    "TEST515":
        EXP / "data/splits/classification_v4_mixed_80_10_10/test.csv"
}

def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()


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


print("=" * 80)
print("DETECTOR MIX - PROTECTED FINGERPRINT COMPLETION")
print("=" * 80)

hashes = set(protected.sha256)

cache = {}

for row in classifier.itertuples(index=False):

    if (
        row.status == "VERIFIED"
        and row.expected_sha256 == row.actual_sha256
        and row.expected_sha256 in hashes
        and row.phash
        and row.dhash
    ):

        cache[row.expected_sha256] = {
            "sha256": row.expected_sha256,
            "phash": row.phash,
            "dhash": row.dhash,
            "width": row.width,
            "height": row.height,

            # Pixel hash convention differs between
            # the previous classifier and detector audits.
            "pixel_sha256": "",

            "image_path": row.image_path,
            "fingerprint_source": "CLASSIFIER_CACHE",
            "status": "VERIFIED"
        }

for row in detector.itertuples(index=False):

    if (
        row.status == "VERIFIED"
        and row.sha256 in hashes
        and row.phash
        and row.dhash
    ):

        cache[row.sha256] = {
            "sha256": row.sha256,
            "phash": row.phash,
            "dhash": row.dhash,
            "width": row.width,
            "height": row.height,
            "pixel_sha256": row.pixel_sha256,
            "image_path": row.image_path,
            "fingerprint_source": "DETECTOR_CACHE",
            "status": "VERIFIED"
        }

missing = hashes - set(cache)

print("\nExisting fingerprints:", len(cache))
print("Missing fingerprints:", len(missing))

# ==================================================
# Read only identity and path columns.
# No labels, annotations or predictions.
# ==================================================

references = defaultdict(set)

for test_set, manifest in MANIFESTS.items():

    assert manifest.is_file(), manifest

    header = pd.read_csv(
        manifest,
        nrows=0
    ).columns

    assert "sha256" in header
    assert "image_path" in header

    frame = pd.read_csv(
        manifest,
        usecols=["sha256", "image_path"],
        dtype=str
    ).fillna("")

    expected = set(
        protected.loc[
            protected.test_set == test_set,
            "sha256"
        ]
    )

    assert set(frame.sha256) == expected

    for row in frame.itertuples(index=False):

        references[row.sha256].add(
            row.image_path
        )

    print(
        f"{test_set}: "
        f"{len(expected)} identities verified"
    )


def resolve_path(reference):

    path = Path(reference)

    candidates = (
        [path]
        if path.is_absolute()
        else [
            MAIN / path,
            EXP / path
        ]
    )

    result = []

    for candidate in candidates:

        candidate = candidate.resolve()

        if not candidate.is_relative_to(
            MAIN.resolve()
        ):

            continue

        if candidate.is_file():

            result.append(candidate)

    return result


# ==================================================
# Fingerprint missing protected images automatically.
# No image display or model inference.
# ==================================================

errors = []
new_count = 0

for i, digest in enumerate(
    sorted(missing), 1
):

    verified_path = None

    for reference in sorted(
        references[digest]
    ):

        for path in resolve_path(reference):

            if sha256_file(path) == digest:

                verified_path = path
                break

        if verified_path is not None:

            break

    if verified_path is None:

        errors.append({
            "sha256": digest,
            "reason": "NO_SHA256_VERIFIED_PATH",
            "references": ";".join(
                sorted(references[digest])
            )
        })

        continue

    try:

        values = fingerprint(
            verified_path
        )

    except Exception as exc:

        errors.append({
            "sha256": digest,
            "reason": str(exc),
            "references": str(verified_path)
        })

        continue

    cache[digest] = {
        "sha256": digest,
        **values,
        "image_path": str(verified_path),
        "fingerprint_source":
            "NEW_PROTECTED_FINGERPRINT",
        "status": "VERIFIED"
    }

    new_count += 1

    if i % 25 == 0:

        print(
            f"Processed: {i}/{len(missing)}",
            flush=True
        )


result = pd.DataFrame(
    list(cache.values())
)

result.to_csv(
    OUT / "protected_image_fingerprints.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    errors,
    columns=[
        "sha256",
        "reason",
        "references"
    ]
).to_csv(
    OUT / "fingerprint_errors.csv",
    index=False,
    encoding="utf-8-sig"
)

available = set(result.sha256)

coverage = []

for test_set, frame in protected.groupby(
    "test_set"
):

    expected = set(frame.sha256)

    coverage.append({
        "test_set": test_set,
        "images": len(expected),
        "verified_fingerprints":
            len(expected & available),
        "missing_fingerprints":
            len(expected - available)
    })

coverage = pd.DataFrame(coverage)

coverage.to_csv(
    OUT / "final_protected_fingerprint_coverage.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nFINGERPRINT SOURCES")

print(
    result.groupby("fingerprint_source")
    .size().rename("images").to_string()
)

print("\nFINAL PROTECTED COVERAGE")

print(coverage.to_string(index=False))

report = {
    "status": (
        "PROTECTED_FINGERPRINTS_COMPLETE"
        if available == hashes
        else "PROTECTED_FINGERPRINTS_INCOMPLETE"
    ),

    "protected_unique_images": len(hashes),

    "previous_fingerprints_reused":
        len(hashes) - len(missing),

    "new_protected_fingerprints": new_count,

    "total_verified_fingerprints":
        len(available),

    "missing_fingerprints":
        len(hashes - available),

    "errors": len(errors),

    "full_fingerprint_coverage":
        available == hashes,

    "protected_images_automatically_read":
        new_count,

    "protected_images_displayed": False,

    "protected_labels_read": False,

    "protected_bbox_annotations_read": False,

    "model_predictions_used": False,

    "test_metrics_computed": False,

    "test_datasets_modified": False,

    "original_files_modified": False,

    "new_training_performed": False,

    "new_inference_performed": False
}

(OUT / "protected_fingerprint_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

