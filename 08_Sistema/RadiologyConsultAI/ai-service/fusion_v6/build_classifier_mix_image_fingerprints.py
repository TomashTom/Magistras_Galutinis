import hashlib
import json
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import pandas as pd

from PIL import Image, ImageOps

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/classifier_mix_v1"
OUT = ROOT / "image_fingerprints"

OUT.mkdir(parents=True, exist_ok=True)

source = (
    ROOT / "image_resolution/unique_image_paths.csv"
)

df = pd.read_csv(source)

assert len(df) == 6490
assert df.sha256.nunique() == len(df)
assert (df.status == "FOUND").all()


def sha256_file(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024**2), b""
        ):
            h.update(block)

    return h.hexdigest()


def safe_path(value):

    p = Path(value).resolve()

    if not p.is_relative_to(MAIN.resolve()):
        raise RuntimeError(f"Outside project: {p}")

    for part in p.parts:

        s = part.lower()

        if (
            "locked" in s
            or "holdout" in s
            or "test50" in s
            or "test212" in s
            or "test515" in s
            or "test400" in s
            or s.startswith("test_")
            or s == "secondary_evaluation"
        ):
            raise RuntimeError(f"Protected path: {p}")

    if not p.is_file():
        raise FileNotFoundError(p)

    return p


def bits_to_hex(bits):

    value = 0

    for bit in bits.flatten():

        value = (value << 1) | int(bit)

    return f"{value:016x}"


def fingerprints(path):

    with Image.open(path) as source:

        image = ImageOps.exif_transpose(
            source
        ).convert("RGB")

    rgb = np.asarray(image)

    height, width = rgb.shape[:2]

    h = hashlib.sha256()

    h.update(
        np.asarray(
            rgb.shape,
            dtype="<i8"
        ).tobytes()
    )

    h.update(rgb.tobytes())

    pixel_sha = h.hexdigest()

    gray = image.convert("L")

    # Perceptual hash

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

    phash = bits_to_hex(low > median)

    # Difference hash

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
        "pixel_sha256": pixel_sha,
        "phash": phash,
        "dhash": dhash,
        "width": width,
        "height": height
    }


print("=" * 80)
print("CLASSIFIER MIX - IMAGE FINGERPRINTS")
print("=" * 80)

records = []

for index, row in enumerate(
    df.itertuples(index=False), 1
):

    record = {
        "expected_sha256": row.sha256,
        "image_path": row.paths,
        "in_train": row.in_train,
        "in_valid": row.in_valid,
        "actual_sha256": "",
        "pixel_sha256": "",
        "phash": "",
        "dhash": "",
        "width": 0,
        "height": 0,
        "status": "PENDING",
        "error": ""
    }

    try:

        path = safe_path(row.paths)

        actual = sha256_file(path)

        record["actual_sha256"] = actual

        record.update(
            fingerprints(path)
        )

        record["status"] = (
            "VERIFIED"
            if actual == row.sha256
            else "SHA256_MISMATCH"
        )

    except Exception as error:

        record["status"] = "ERROR"

        record["error"] = str(error)

    records.append(record)

    if index % 500 == 0 or index == len(df):

        print(
            f"Processed: {index}/{len(df)}",
            flush=True
        )


result = pd.DataFrame(records)

result.to_csv(
    OUT / "image_fingerprints.csv",
    index=False,
    encoding="utf-8-sig"
)

verified = result[
    result.status == "VERIFIED"
].copy()

issues = result[
    result.status != "VERIFIED"
].copy()

issues.to_csv(
    OUT / "fingerprint_issues.csv",
    index=False,
    encoding="utf-8-sig"
)

decoded = result[
    result.pixel_sha256 != ""
].copy()

duplicates = decoded[
    decoded.duplicated(
        "pixel_sha256",
        keep=False
    )
].sort_values("pixel_sha256")

duplicates.to_csv(
    OUT / "exact_pixel_duplicate_groups.csv",
    index=False,
    encoding="utf-8-sig"
)

summary = {
    "unique_images": len(result),
    "verified_sha256": len(verified),
    "sha256_mismatch": int(
        (result.status == "SHA256_MISMATCH").sum()
    ),
    "errors": int(
        (result.status == "ERROR").sum()
    ),
    "decoded_images": len(decoded),
    "unique_pixel_hashes": int(
        decoded.pixel_sha256.nunique()
    ),
    "pixel_duplicate_images": len(duplicates),
    "pixel_duplicate_groups": int(
        duplicates.pixel_sha256.nunique()
    ),
    "phash_generated": int(
        (result.phash != "").sum()
    ),
    "dhash_generated": int(
        (result.dhash != "").sum()
    ),
    "inference_performed": False
}

summary["status"] = (
    "COMPLETED"
    if issues.empty
    else "REVIEW_REQUIRED"
)

(OUT / "fingerprint_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 80)
print("FINGERPRINT SUMMARY")
print("=" * 80)

print(json.dumps(summary, indent=2))

if not issues.empty:

    print("\nFIRST ISSUES")

    for row in issues.head(5).itertuples():

        print(
            row.expected_sha256[:16],
            row.status,
            row.error
        )

print("\nRESULTS:", OUT)
print("Original datasets unchanged.")
print("No neural network inference.")
print("No model retraining.")

