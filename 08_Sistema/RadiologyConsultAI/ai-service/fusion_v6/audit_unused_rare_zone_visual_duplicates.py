import json
import hashlib
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

from PIL import Image, ImageOps
from scipy.fft import dctn

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

FUSION = EXP / "results/fusion_v6"

OUT = FUSION / "unused_rare_zone_visual_audit"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

print("=" * 90)
print("FUSION V6 - UNUSED RARE ZONE VISUAL DUPLICATE AUDIT")
print("=" * 90)


def read_csv(path):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        low_memory=False,
        encoding="utf-8-sig"
    )


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1048576), b""
        ):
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


def resolve_path(value):

    if not value:
        return None

    path = Path(value)

    if path.is_absolute():

        return path if path.is_file() else None

    for base in [MAIN, EXP]:

        candidate = base / path

        if candidate.is_file():
            return candidate

    return None


# ==================================================
# Verify frozen components.
# ==================================================

prep = read_json(
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")


# ==================================================
# Load targeted candidates.
# ==================================================

target_report_path = (
    FUSION / "unused_targeted_fracture_candidates"
    / "targeted_discovery_report.json"
)

target_report = read_json(target_report_path)

assert target_report["status"] == (
    "TARGETED_UNUSED_FRACTURE_DISCOVERY_COMPLETE"
)

files = target_report["files"]

frac = read_csv(
    verify(files["fracatlas_unused_shoulder_fractures"])
)

mura = read_csv(
    verify(files["mura_unused_humerus_positive"])
)

assert len(frac) == 20
assert len(mura) == 221

frac["candidate_source"] = "FracAtlas"

mura["candidate_source"] = "MURA_HUMERUS"

mura["image_path"] = mura.canonical_raw_ref

candidates = pd.concat(
    [frac, mura],
    ignore_index=True,
    sort=False
).fillna("")

assert len(candidates) == 241
assert candidates.sha256.is_unique

print("\nTARGETED CANDIDATES")
print(candidates.candidate_source.value_counts().to_string())


# ==================================================
# Load exclusion registry.
# ==================================================

previous = read_json(
    FUSION / "unused_rare_zone_candidates"
    / "unused_rare_zone_discovery_report.json"
)

used = read_csv(
    verify(previous["used_registry"])
)

excluded = set(used.sha256)

assert len(excluded) == 7445

assert not set(candidates.sha256) & excluded

print("Exact candidate separation: PASS")


# ==================================================
# Protected test metadata.
#
# Protected images are not opened.
# Any comparison against them is limited to
# existing registered metadata.
# ==================================================

protected = read_csv(
    verify(prep["protected_test_registry"])
)

protected_hashes = set(protected.sha256)

print("Protected exact hashes:", len(protected_hashes))


# ==================================================
# Resolve historical image paths from registries.
# ==================================================

path_index = defaultdict(set)


def register(frame, hash_col, path_col):

    if not {hash_col, path_col} <= set(frame.columns):

        return

    for digest, path in zip(
        frame[hash_col],
        frame[path_col]
    ):

        if digest in excluded and path:

            path_index[digest].add(path)


master = read_csv(
    EXP / "data/registry_v3/unified_master_registry_v3.csv"
)

register(
    master,
    "sha256",
    "canonical_raw_ref"
)

bbox = read_csv(
    EXP / "data/registry_v3/fracture_bbox_registry_v3_extended.csv"
)

register(
    bbox,
    "sha256",
    "image_path"
)

det = read_csv(
    EXP / "results/detector_mix_v1/dataset_membership"
    / "all_detector_dataset_membership.csv"
)

register(
    det,
    "sha256",
    "image_path"
)

anat = read_csv(
    EXP / "results/anatomy_mix_v1/inventory/dataset_inventory.csv"
)

register(
    anat,
    "image_sha256",
    "image_path"
)

links = read_csv(
    EXP / "results/classifier_mix_v1/dataset_links_final"
    / "final_model_dataset_links.csv"
)

for row in links.drop_duplicates(
    "csv_path"
).itertuples(index=False):

    path = resolve_path(row.csv_path)

    if path is None:
        continue

    assert sha256_file(path) == row.csv_sha256

    frame = read_csv(path)

    hash_col = next(
        (
            col for col in ["sha256", "image_sha256"]
            if col in frame.columns
        ),
        None
    )

    path_col = next(
        (
            col for col in [
                "image_path", "path", "filepath", "file_path"
            ]
            if col in frame.columns
        ),
        None
    )

    if hash_col and path_col:

        register(frame, hash_col, path_col)

print("\nHISTORICAL PATH COVERAGE")

print("Excluded images:", len(excluded))
print("Images with registered paths:", len(path_index))


# ==================================================
# Perceptual fingerprints.
# ==================================================

def bits_to_int(bits):

    packed = np.packbits(
        np.asarray(bits, dtype=np.uint8).reshape(-1)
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


def variants(image):

    for angle in [0, 90, 180, 270]:

        rotated = image.rotate(
            angle,
            expand=True
        ) if angle else image

        yield f"ROT_{angle}", rotated

        yield (
            f"ROT_{angle}_MIRROR",
            ImageOps.mirror(rotated)
        )


# ==================================================
# Build historical fingerprints.
#
# Skip protected TEST image content.
# Verify every resolved file against its SHA256.
# ==================================================

reference_hashes = []

coverage = []

for i, digest in enumerate(
    sorted(excluded), 1
):

    if digest in protected_hashes:

        coverage.append({

            "sha256": digest,

            "status": "PROTECTED_METADATA_ONLY"
        })

        continue

    resolved = None

    for value in sorted(path_index.get(digest, set())):

        path = resolve_path(value)

        if path is None:
            continue

        try:

            if sha256_file(path) == digest:

                resolved = path
                break

        except Exception:
            continue

    if resolved is None:

        coverage.append({

            "sha256": digest,

            "status": "UNRESOLVED_REFERENCE"
        })

        continue

    try:

        with Image.open(resolved) as image:

            phash, dhash = fingerprints(image)

        reference_hashes.append({

            "sha256": digest,

            "image_path": str(resolved),

            "phash": phash,

            "dhash": dhash
        })

        coverage.append({

            "sha256": digest,

            "status": "FINGERPRINTED"
        })

    except Exception as exc:

        coverage.append({

            "sha256": digest,

            "status": "READ_ERROR",

            "error": str(exc)
        })

    if i % 1000 == 0:

        print(

            f"Historical images checked: {i}/{len(excluded)}"
            f" | fingerprints={len(reference_hashes)}",

            flush=True
        )

coverage = pd.DataFrame(coverage)

print("\nREFERENCE SCREENING COVERAGE")

print(coverage.status.value_counts().to_string())


# ==================================================
# Candidate duplicate screening.
# ==================================================

PHASH_LIMIT = 8
DHASH_LIMIT = 8

pairs = []
records = []

for i, row in enumerate(
    candidates.itertuples(index=False),
    1
):

    path = resolve_path(row.image_path)

    record = {

        "sha256": row.sha256,

        "screen_complete": False,

        "suspicious_pairs": 0,

        "screen_error": ""
    }

    try:

        assert path is not None, "Missing image"

        assert sha256_file(path) == row.sha256

        with Image.open(path) as original:

            image = original.convert("L").copy()

        candidate_hashes = [

            (name, *fingerprints(variant))

            for name, variant in variants(image)
        ]

        best_matches = {}

        for ref in reference_hashes:

            for transform, phash, dhash in candidate_hashes:

                p_distance = (
                    phash ^ ref["phash"]
                ).bit_count()

                d_distance = (
                    dhash ^ ref["dhash"]
                ).bit_count()

                if (
                    p_distance <= PHASH_LIMIT
                    and d_distance <= DHASH_LIMIT
                ):

                    rank = p_distance + d_distance

                    previous = best_matches.get(
                        ref["sha256"]
                    )

                    if previous is None or rank < previous["rank"]:

                        best_matches[ref["sha256"]] = {

                            "rank": rank,

                            "candidate_sha256": row.sha256,

                            "reference_sha256": ref["sha256"],

                            "candidate_path": str(path),

                            "reference_path": ref["image_path"],

                            "transform": transform,

                            "phash_distance": p_distance,

                            "dhash_distance": d_distance,

                            "review_status": "REVIEW_REQUIRED"
                        }

        pairs.extend(best_matches.values())

        record["screen_complete"] = True

        record["suspicious_pairs"] = len(best_matches)

    except Exception as exc:

        record["screen_error"] = str(exc)

    records.append(record)

    if i % 25 == 0 or i == len(candidates):

        print(

            f"Candidates screened: {i}/{len(candidates)}"
            f" | suspicious pairs={len(pairs)}",

            flush=True
        )


screen = pd.DataFrame(records)

result = candidates.merge(

    screen,

    on="sha256",

    validate="one_to_one"
)

result["eligible_for_preliminary_manual_review"] = (

    result.screen_complete

    & result.suspicious_pairs.eq(0)
)

result["manual_fracture_verified"] = False
result["approved_for_evaluation"] = False

eligible = result[
    result.eligible_for_preliminary_manual_review
].copy()


# ==================================================
# Save artifacts.
# ==================================================

manifest_path = OUT / "candidate_visual_audit.csv"

result.to_csv(
    manifest_path,
    index=False,
    encoding="utf-8-sig"
)

eligible_path = OUT / "preliminary_manual_review_candidates.csv"

eligible.to_csv(
    eligible_path,
    index=False,
    encoding="utf-8-sig"
)

coverage_path = OUT / "historical_reference_coverage.csv"

coverage.to_csv(
    coverage_path,
    index=False,
    encoding="utf-8-sig"
)

pairs_path = OUT / "suspicious_visual_pairs.csv"

pd.DataFrame(

    pairs,

    columns=[

        "rank",
        "candidate_sha256",
        "reference_sha256",
        "candidate_path",
        "reference_path",
        "transform",
        "phash_distance",
        "dhash_distance",
        "review_status"
    ]

).to_csv(

    pairs_path,

    index=False,

    encoding="utf-8-sig"
)

print("\nMANUAL REVIEW CANDIDATES BY SOURCE")

print(
    eligible.candidate_source
    .value_counts().to_string()
)


# ==================================================
# Final summary.
# ==================================================

report = {

    "status":

        "UNUSED_RARE_ZONE_VISUAL_SCREEN_COMPLETE",

    "targeted_candidates": len(candidates),

    "historical_excluded_images": len(excluded),

    "historical_images_fingerprinted":
        len(reference_hashes),

    "protected_images_metadata_only":
        int(
            coverage.status.eq(
                "PROTECTED_METADATA_ONLY"
            ).sum()
        ),

    "unresolved_historical_references":
        int(
            coverage.status.eq(
                "UNRESOLVED_REFERENCE"
            ).sum()
        ),

    "historical_image_read_errors":
        int(
            coverage.status.eq(
                "READ_ERROR"
            ).sum()
        ),

    "candidate_screen_completed":
        int(result.screen_complete.sum()),

    "suspicious_visual_pairs":
        len(pairs),

    "candidate_images_requiring_duplicate_review":
        int(result.suspicious_pairs.gt(0).sum()),

    "preliminary_manual_review_candidates":
        len(eligible),

    "complete_visual_independence_confirmed": False,

    "manual_fracture_verification_complete": False,

    "new_candidates_approved": 0,

    "model_inference_performed": False,

    "model_weights_modified": False,

    "protected_test_image_content_opened": False,

    "phash_threshold": PHASH_LIMIT,

    "dhash_threshold": DHASH_LIMIT,

    "candidate_manifest": entry(manifest_path),

    "manual_review_candidates": entry(eligible_path),

    "reference_coverage": entry(coverage_path),

    "suspicious_pairs_file": entry(pairs_path),

    "runtime_seconds": time.perf_counter()-START
}

(OUT / "visual_screen_report.json").write_text(

    json.dumps(report, indent=2, allow_nan=False),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in report.items()

    if not isinstance(value, dict)

}, indent=2))

print("\nRESULTS:", OUT)

