import json
import hashlib
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from PIL import Image, ImageOps, ImageDraw
from scipy.fft import dctn

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"

REVIEW = FUSION / "unused_rare_zone_manual_review"

OUT = FUSION / "unused_zone_annotation_quality"
OUT.mkdir(parents=True, exist_ok=True)

ZONES = ["Proximal", "Shaft", "Distal"]

print("=" * 90)
print("FUSION V6 - FINAL NEW ZONE ANNOTATION QUALITY AUDIT")
print("=" * 90)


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


def read_csv(path):

    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )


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
# Verify manual annotation files.
# ==================================================

manual_path = REVIEW / "manual_review_report.json"

manual = read_json(manual_path)

assert manual["status"] == "MANUAL_REVIEW_COMPLETE"

assert manual["reviewed_candidates"] == 225

assert manual["new_positive_images"] == 117

assert manual["test_images_used"] is False

images = read_csv(
    verify(manual["image_results"])
)

boxes = read_csv(
    verify(manual["bbox_results"])
)

tasks = read_csv(
    verify(manual["task_registry"])
)

assert len(images) == 225
assert len(tasks) == 225
assert len(boxes) == 117

assert images.sha256.is_unique
assert boxes.task_id.is_unique
assert tasks.sha256.is_unique

assert set(images.sha256) == set(tasks.sha256)

positive = images[
    images.review_status.eq("FRACTURE")
].copy()

assert len(positive) == 117

assert set(positive.sha256) == set(boxes.sha256)

assert boxes.manual_zone.isin(ZONES).all()

assert boxes.groupby(
    "sha256"
).manual_zone.nunique().eq(1).all()

print("Manual annotation integrity: PASS")


# ==================================================
# Verify exclusion registry.
# ==================================================

used_report = read_json(
    FUSION / "unused_rare_zone_candidates"
    / "unused_rare_zone_discovery_report.json"
)

used = read_csv(
    verify(used_report["used_registry"])
)

assert not (
    set(boxes.sha256)
    & set(used.sha256)
)

protected = read_csv(
    verify(prep["protected_test_registry"])
)

assert not (
    set(boxes.sha256)
    & set(protected.sha256)
)

print("Historical exact separation: PASS")
print("Protected TEST exact separation: PASS")


# ==================================================
# Load previous manual annotations.
# ==================================================

previous = []

for folder in [

    "manual_zone_annotations",

    "extended_manual_zone_annotations"
]:

    report = read_json(
        FUSION / folder
        / "manual_zone_annotation_report.json"
    )

    frame = read_csv(
        verify(report["annotation_file"])
    )

    previous.append(frame)

previous = pd.concat(
    previous,
    ignore_index=True
)

assert len(previous) == 235
assert previous.sha256.nunique() == 232

assert not (
    set(previous.sha256)
    & set(boxes.sha256)
)

print("Previous annotations preserved: PASS")


# ==================================================
# Validate BBox coordinates.
# ==================================================

coordinates = [
    "x1", "y1", "x2", "y2"
]

boxes[coordinates] = boxes[
    coordinates
].astype(float)

assert np.isfinite(
    boxes[coordinates].to_numpy()
).all()

assert boxes[coordinates].ge(0).all().all()
assert boxes[coordinates].le(1).all().all()

assert boxes.x2.gt(boxes.x1).all()
assert boxes.y2.gt(boxes.y1).all()

boxes["bbox_area"] = (

    (boxes.x2-boxes.x1)

    * (boxes.y2-boxes.y1)
)

boxes["bbox_width"] = boxes.x2-boxes.x1

boxes["bbox_height"] = boxes.y2-boxes.y1

boxes["touches_image_boundary"] = (

    boxes.x1.le(0.001)

    | boxes.y1.le(0.001)

    | boxes.x2.ge(0.999)

    | boxes.y2.ge(0.999)
)

# These flags are diagnostic only.
# Small or large boxes are not automatically rejected.

boxes["very_small_bbox"] = (
    boxes.bbox_area.lt(0.001)
)

boxes["very_large_bbox"] = (
    boxes.bbox_area.gt(0.50)
)

print("\nBBOX COORDINATE AUDIT")

print("Valid normalized coordinates: PASS")

print(
    boxes.groupby("manual_zone").bbox_area
    .agg(["count", "min", "median", "max"])
    .round(6)
    .to_string()
)

print(
    "Very small boxes:",
    int(boxes.very_small_bbox.sum())
)

print(
    "Very large boxes:",
    int(boxes.very_large_bbox.sum())
)

print(
    "Boxes touching image boundary:",
    int(boxes.touches_image_boundary.sum())
)


# ==================================================
# Patient group distribution.
# ==================================================

boxes["patient_normalized"] = (

    boxes.patient_id.str.lower().str.strip()
)

assert boxes.patient_normalized.ne("").all()

print("\nPATIENT GROUP DISTRIBUTION")

print("New positive images:", len(boxes))

print(
    "Unique known patients:",
    boxes.patient_normalized.nunique()
)

print(
    boxes.groupby("manual_zone")
    .patient_normalized.nunique()
    .to_string()
)

patient_counts = boxes.groupby(
    "patient_normalized"
).size()

print(
    "Patients with multiple images:",
    int(patient_counts.gt(1).sum())
)

print(
    "Maximum images per patient:",
    int(patient_counts.max())
)

patient_zone_counts = boxes.groupby(
    "patient_normalized"
).manual_zone.nunique()

print(
    "Patients represented in multiple zones:",
    int(patient_zone_counts.gt(1).sum())
)


# ==================================================
# Verify image files and calculate fingerprints.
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
            (32,32),
            Image.Resampling.LANCZOS
        ),

        dtype=np.float64
    )

    coeff = dctn(
        p,
        type=2,
        norm="ortho"
    )[:8,:8]

    median = np.median(
        coeff.reshape(-1)[1:]
    )

    p_bits = coeff > median

    p_bits[0,0] = False

    phash = bits_to_int(p_bits)

    d = np.asarray(

        gray.resize(
            (9,8),
            Image.Resampling.LANCZOS
        ),

        dtype=np.int16
    )

    dhash = bits_to_int(
        d[:,1:] > d[:,:-1]
    )

    return phash,dhash


def transformed_fingerprints(image):

    output = []

    for angle in [0,90,180,270]:

        rotated = image.rotate(
            angle,
            expand=True
        ) if angle else image

        output.append((
            f"ROT_{angle}",
            *fingerprints(rotated)
        ))

        output.append((
            f"ROT_{angle}_MIRROR",
            *fingerprints(
                ImageOps.mirror(rotated)
            )
        ))

    return output


fingerprint_records = []

for row in boxes.itertuples(index=False):

    path = Path(row.image_path)

    assert path.is_file(), path

    assert sha256_file(path) == row.sha256, path

    with Image.open(path) as original:

        image = original.convert("L").copy()

    width,height = image.size

    fingerprint_records.append({

        "sha256": row.sha256,

        "patient": row.patient_normalized,

        "zone": row.manual_zone,

        "path": str(path),

        "width": width,

        "height": height,

        "base": fingerprints(image),

        "variants":
            transformed_fingerprints(image)
    })

assert len(fingerprint_records) == 117

print("\nNEW IMAGE INTEGRITY: PASS")
print("Fingerprinted images:", len(fingerprint_records))


# ==================================================
# Internal candidate duplicate screening.
# ==================================================

pairs = []

for a,b in combinations(
    fingerprint_records,2
):

    best = None

    for transform,phash,dhash in a["variants"]:

        pdistance = (
            phash ^ b["base"][0]
        ).bit_count()

        ddistance = (
            dhash ^ b["base"][1]
        ).bit_count()

        if pdistance <= 8 and ddistance <= 8:

            rank = pdistance + ddistance

            if best is None or rank < best[0]:

                best = (
                    rank,
                    transform,
                    pdistance,
                    ddistance
                )

    if best is not None:

        pairs.append({

            "sha256_a": a["sha256"],

            "sha256_b": b["sha256"],

            "path_a": a["path"],

            "path_b": b["path"],

            "zone_a": a["zone"],

            "zone_b": b["zone"],

            "same_patient":
                a["patient"] == b["patient"],

            "transform": best[1],

            "phash_distance": best[2],

            "dhash_distance": best[3],

            "review_status":
                "VISUAL_REVIEW_REQUIRED"
        })

pair_columns = [

    "sha256_a",
    "sha256_b",
    "path_a",
    "path_b",
    "zone_a",
    "zone_b",
    "same_patient",
    "transform",
    "phash_distance",
    "dhash_distance",
    "review_status"
]

pair_frame = pd.DataFrame(
    pairs,
    columns=pair_columns
)

suspects = set(pair_frame.sha256_a)

suspects.update(pair_frame.sha256_b)

boxes["internal_duplicate_review_required"] = (

    boxes.sha256.isin(suspects)
)

print("\nINTERNAL VISUAL DUPLICATE AUDIT")

print(
    "Compared image pairs:",
    len(boxes)*(len(boxes)-1)//2
)

print("Suspicious pairs:", len(pair_frame))

print(
    "Images requiring review:",
    len(suspects)
)

if len(pair_frame):

    print(
        pair_frame[[

            "zone_a",
            "zone_b",
            "same_patient",
            "phash_distance",
            "dhash_distance"

        ]].head(20).to_string(index=False)
    )


# ==================================================
# Generate visual annotation quality sheets.
# ==================================================

COLORS = {

    "Proximal": (0,180,255),

    "Shaft": (50,220,80),

    "Distal": (255,170,0)
}

TILE_W = 450
TILE_H = 520

COLS = 4
ROWS = 3

PAGE_SIZE = COLS*ROWS

sheet_paths = []

for zone in ZONES:

    subset = boxes[
        boxes.manual_zone.eq(zone)
    ].sort_values("sha256")

    subset = subset.reset_index(drop=True)

    for offset in range(
        0,len(subset),PAGE_SIZE
    ):

        sheet = Image.new(

            "RGB",

            (COLS*TILE_W, ROWS*TILE_H),

            "white"
        )

        draw = ImageDraw.Draw(sheet)

        page = subset.iloc[
            offset:offset+PAGE_SIZE
        ]

        for i,row in enumerate(
            page.itertuples(index=False)
        ):

            with Image.open(row.image_path) as source:

                image = ImageOps.autocontrast(
                    source.convert("L")
                ).convert("RGB")

            image.thumbnail(

                (TILE_W-30,TILE_H-65),

                Image.Resampling.LANCZOS
            )

            width,height = image.size

            annotation_draw = ImageDraw.Draw(image)

            annotation_draw.rectangle(

                [

                    row.x1*width,

                    row.y1*height,

                    row.x2*width,

                    row.y2*height
                ],

                outline=COLORS[zone],

                width=4
            )

            col = i % COLS
            line = i // COLS

            tx = col*TILE_W
            ty = line*TILE_H

            px = tx+(TILE_W-width)//2
            py = ty+40

            sheet.paste(
                image,
                (px,py)
            )

            label = (

                f"{zone} | {offset+i+1}"

                f" | {row.sha256[:10]}"
            )

            draw.text(

                (tx+10,ty+10),

                label,

                fill="black"
            )

            if row.internal_duplicate_review_required:

                draw.text(

                    (tx+10,ty+25),

                    "DUPLICATE REVIEW REQUIRED",

                    fill="red"
                )

        page_number = offset//PAGE_SIZE+1

        path = OUT / (
            f"quality_{zone.lower()}_"
            f"{page_number:02d}.jpg"
        )

        sheet.save(
            path,
            quality=95
        )

        sheet_paths.append(str(path))

print("\nVISUAL QUALITY SHEETS")
print("Generated sheets:", len(sheet_paths))


# ==================================================
# Preliminary accepted candidates.
#
# Suspicious pairs are held for manual review.
# Quality flags are reported, not automatically
# interpreted as incorrect fracture annotations.
# ==================================================

boxes["preliminary_quality_pass"] = (

    ~boxes.internal_duplicate_review_required
)

boxes["medical_expert_verified"] = False

boxes["approved_for_final_evaluation"] = False

eligible = boxes[
    boxes.preliminary_quality_pass
].copy()

base = {

    "Proximal":20,

    "Shaft":20,

    "Distal":192
}

combined = {

    zone:

        base[zone]

        + int(
            eligible.manual_zone.eq(zone).sum()
        )

    for zone in ZONES
}

print("\nPRELIMINARY QUALITY-PASS DISTRIBUTION")

print(
    eligible.manual_zone.value_counts()
    .to_string()
)

print("\nPOTENTIAL COMBINED DATASET")

for zone,count in combined.items():

    print(zone,":",count)

print(
    "Potential balanced images per zone:",
    min(combined.values())
)

print(
    "Potential balanced total:",
    3*min(combined.values())
)


# ==================================================
# Save audit artifacts.
# ==================================================

all_path = OUT / "new_annotation_quality_audit.csv"

eligible_path = OUT / "preliminary_quality_pass.csv"

pairs_path = OUT / "internal_suspicious_pairs.csv"

boxes.to_csv(

    all_path,

    index=False,

    encoding="utf-8-sig"
)

eligible.to_csv(

    eligible_path,

    index=False,

    encoding="utf-8-sig"
)

pair_frame.to_csv(

    pairs_path,

    index=False,

    encoding="utf-8-sig"
)


report = {

    "status":

        "NEW_ZONE_ANNOTATION_QUALITY_AUDIT_COMPLETE",

    "new_manual_positive_images":len(boxes),

    "new_manual_fracture_boxes":len(boxes),

    "valid_bbox_coordinates":True,

    "verified_image_hashes":len(boxes),

    "unique_known_patients":

        int(boxes.patient_normalized.nunique()),

    "patients_with_multiple_images":

        int(patient_counts.gt(1).sum()),

    "patients_with_multiple_zones":

        int(patient_zone_counts.gt(1).sum()),

    "internal_suspicious_pairs":

        len(pair_frame),

    "internal_duplicate_review_images":

        len(suspects),

    "preliminary_quality_pass_images":

        len(eligible),

    "very_small_boxes":

        int(boxes.very_small_bbox.sum()),

    "very_large_boxes":

        int(boxes.very_large_bbox.sum()),

    "boundary_touching_boxes":

        int(boxes.touches_image_boundary.sum()),

    "visual_quality_sheets":

        len(sheet_paths),

    "potential_combined_zone_counts":

        combined,

    "potential_balanced_images":

        3*min(combined.values()),

    "medical_expert_verification_confirmed":

        False,

    "visual_quality_review_complete":

        False,

    "complete_visual_independence_confirmed":

        False,

    "final_evaluation_approved":

        False,

    "protected_test_content_used":

        False,

    "new_model_inference":

        False,

    "model_weights_modified":

        False,

    "manual_review_report":

        entry(manual_path),

    "quality_audit":

        entry(all_path),

    "preliminary_eligible":

        entry(eligible_path),

    "suspicious_pairs":

        entry(pairs_path),

    "quality_sheet_paths":

        sheet_paths
}

(OUT / "annotation_quality_report.json").write_text(

    json.dumps(
        report,
        indent=2,
        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key:value

    for key,value in report.items()

    if key not in [

        "manual_review_report",

        "quality_audit",

        "preliminary_eligible",

        "suspicious_pairs",

        "quality_sheet_paths"
    ]

},indent=2))

print("\nRESULTS:",OUT)

