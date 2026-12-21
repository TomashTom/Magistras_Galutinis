import json
import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd

from PIL import (
    Image,
    ImageDraw,
    ImageFont,
    ImageOps
)

EXP = Path(__file__).resolve().parent
R = EXP / "results"

TEST = (
    R / "fusion_v6/final_test_evaluation"
    / "TEST_EXTENSION"
)

OUT = TEST / "visual_review"

OUT.mkdir(parents=True, exist_ok=True)

ATLAS = (
    EXP / "data/external/FracAtlas"
    / "extracted/FracAtlas"
)

COLS = 4
ROWS = 3

CELL_W = 420
CELL_H = 450

PER_PAGE = COLS * ROWS

print("=" * 70)
print("TEST EXTENSION - BLINDED VISUAL REVIEW")
print("=" * 70)


def read(path):

    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        low_memory=False
    )


def truth(value):

    return str(value).strip().lower() in {
        "true", "1", "yes", "1.0"
    }


def sha(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def font(size):

    for path in [

        Path("C:/Windows/Fonts/arial.ttf"),

        Path("C:/Windows/Fonts/calibri.ttf")

    ]:

        if path.exists():

            return ImageFont.truetype(
                str(path), size
            )

    return ImageFont.load_default()


TITLE_FONT = font(24)
TEXT_FONT = font(18)
SMALL_FONT = font(15)


# ==================================================
# 1. Frozen integrity.
# ==================================================

FINAL = R / "fusion_v6/final_component"

lock_path = FINAL / "fusion_v6_FROZEN.json"

lock = json.loads(
    lock_path.read_text(encoding="utf-8-sig")
)


def verify(item):

    path = Path(item["path"])

    assert path.is_file(), path

    assert sha(path) == item["sha256"], path


def verify_frozen():

    assert lock["status"] == (
        "FULL_FUSION_V6_FROZEN"
    )

    assert sha(lock_path) == (

        FINAL / "fusion_v6_FROZEN.sha256"

    ).read_text(
        encoding="utf-8-sig"
    ).split()[0]

    verify(lock["configuration"])
    verify(lock["source_code"])
    verify(lock["protected_test_registry"])

    for component in lock["frozen_components"].values():

        for item in component.values():

            verify(item)

    for item in lock["algorithm_dependencies"].values():

        verify(item)

    for item in lock["model_artifacts"].values():

        verify(item)


verify_frozen()

print("FROZEN integrity: PASS")


# ==================================================
# 2. Read previously selected candidates.
# ==================================================

bone = read(

    TEST / "bonefract_detailed_audit"
    / "label_disagreement_requires_review.csv"
)

atlas_negative = read(

    TEST / "anatomical_selection"
    / "fracatlas_negative_targeted_candidates.csv"
)

atlas_positive = read(

    TEST / "exclusion_diagnostics"
    / "fracatlas_remaining_unreviewed_positives.csv"
)

bone_positive = bone[

    bone.manual_decision.eq("fracture")

].copy()

bone_negative = bone[

    bone.manual_decision.eq("no_fracture")

].copy()

atlas_hand = atlas_positive[

    atlas_positive.hand.map(truth)

].copy()

assert len(bone_positive) == 32
assert len(bone_negative) == 15
assert len(atlas_negative) == 286
assert len(atlas_hand) == 375


# ==================================================
# 3. Check all candidate identities.
# ==================================================

protected = read(

    Path(lock["protected_test_registry"]["path"])
)

protected_ids = set(protected.sha256)

groups = {

    "01_BONEFRACT_POSITIVE": bone_positive,

    "02_BONEFRACT_NEGATIVE": bone_negative,

    "03_FRACATLAS_NEGATIVE": atlas_negative,

    "04_FRACATLAS_POSITIVE_HAND": atlas_hand
}

for name, frame in groups.items():

    assert not (

        set(frame.sha256) & protected_ids

    ), name

    assert frame.sha256.is_unique


# ==================================================
# 4. Original FracAtlas BBox annotations.
# ==================================================

xml_index = {}

for path in ATLAS.rglob("*.xml"):

    key = path.stem.upper()

    xml_index.setdefault(
        key, []
    ).append(path)


def get_bbox(path, width, height):

    matches = xml_index.get(
        path.stem.upper(), []
    )

    if len(matches) != 1:

        return [], "", "XML_NOT_UNIQUE_OR_MISSING"

    xml = matches[0]

    try:

        root = ET.parse(xml).getroot()

        boxes = []

        xml_width = root.findtext("size/width")
        xml_height = root.findtext("size/height")

        if xml_width is None or xml_height is None:

            return [], str(xml), "XML_SIZE_MISSING"

        if (
            int(xml_width) != width
            or int(xml_height) != height
        ):

            return [], str(xml), "XML_SIZE_MISMATCH"

        for obj in root.findall("object"):

            bbox = obj.find("bndbox")

            if bbox is None:

                return [], str(xml), "BBOX_MISSING"

            x1 = float(bbox.findtext("xmin"))
            y1 = float(bbox.findtext("ymin"))
            x2 = float(bbox.findtext("xmax"))
            y2 = float(bbox.findtext("ymax"))

            if not (

                0 <= x1 < x2 <= width

                and 0 <= y1 < y2 <= height

            ):

                return [], str(xml), "INVALID_BBOX"

            boxes.append([x1,y1,x2,y2])

        return boxes, str(xml), "OK"

    except Exception:

        return [], str(xml), "XML_READ_ERROR"


# ==================================================
# 5. Generate review sheets.
# ==================================================

summary = []

errors = []

for group_name, frame in groups.items():

    folder = OUT / group_name

    sheets = folder / "sheets"

    sheets.mkdir(parents=True, exist_ok=True)

    frame = frame.sort_values(
        "sha256"
    ).reset_index(drop=True)

    records = []

    pages = math.ceil(
        len(frame)/PER_PAGE
    )

    for page in range(pages):

        canvas = Image.new(

            "RGB",

            (
                CELL_W * COLS,

                CELL_H * ROWS + 60
            ),

            "white"
        )

        draw = ImageDraw.Draw(canvas)

        draw.text(

            (20, 15),

            f"{group_name} | Page {page+1}/{pages}",

            fill="black",

            font=TITLE_FONT
        )

        subset = frame.iloc[

            page * PER_PAGE:

            (page+1)*PER_PAGE
        ]

        for cell, (_,row) in enumerate(
            subset.iterrows()
        ):

            number = page * PER_PAGE + cell + 1

            review_id = (
                group_name[:2] + f"_{number:04d}"
            )

            x = (cell % COLS) * CELL_W
            y = (cell // COLS) * CELL_H + 60

            path = Path(row.image_path)

            assert sha(path) == row.sha256, path

            record = {

                "review_id": review_id,

                "sha256": row.sha256,

                "source": row.source,

                "image_path": str(path),

                "page": page+1,

                "original_bbox_count": "",

                "original_bbox_json": "",

                "original_annotation_path": "",

                "original_annotation_status": "",

                "humerus_visible": "",

                "verified_fracture_label": "",

                "fracture_in_humerus": "",

                "confirmed_zone": "",

                "bbox_quality": "",

                "final_decision": "PENDING",

                "review_notes": "",

                "expert_verified": False,

                "approved_for_test_extension": False
            }

            try:

                with Image.open(path) as original:

                    image = original.convert("RGB")

                width, height = image.size

                boxes = []

                if row.source == "FracAtlas":

                    boxes, xml, status = get_bbox(

                        path,

                        width,

                        height
                    )

                    record.update({

                        "original_bbox_count":
                            len(boxes),

                        "original_bbox_json":
                            json.dumps(boxes),

                        "original_annotation_path":
                            xml,

                        "original_annotation_status":
                            status
                    })

                available_w = CELL_W - 24

                available_h = CELL_H - 80

                scale = min(

                    available_w / width,

                    available_h / height
                )

                new_w = max(1, round(width*scale))
                new_h = max(1, round(height*scale))

                resized = image.resize(

                    (new_w,new_h),

                    Image.Resampling.LANCZOS
                )

                overlay = ImageDraw.Draw(resized)

                for box in boxes:

                    x1,y1,x2,y2 = box

                    overlay.rectangle(

                        [

                            x1*new_w/width,

                            y1*new_h/height,

                            x2*new_w/width,

                            y2*new_h/height
                        ],

                        outline="red",

                        width=3
                    )

                ix = x + (CELL_W-new_w)//2

                iy = y + 42

                canvas.paste(
                    resized, (ix,iy)
                )

                draw.text(

                    (x+12,y+8),

                    review_id,

                    fill="black",

                    font=TEXT_FONT
                )

                draw.text(

                    (x+12,y+CELL_H-26),

                    path.name[:40],

                    fill="black",

                    font=SMALL_FONT
                )

            except Exception as exc:

                record["final_decision"] = (
                    "IMAGE_ERROR"
                )

                errors.append({

                    "review_id": review_id,

                    "sha256": row.sha256,

                    "image_path": str(path),

                    "error": repr(exc)
                })

                draw.text(

                    (x+12,y+50),

                    "IMAGE ERROR",

                    fill="red",

                    font=TEXT_FONT
                )

            draw.rectangle(

                [

                    x,

                    y,

                    x+CELL_W-1,

                    y+CELL_H-1
                ],

                outline="#c0c0c0",

                width=1
            )

            records.append(record)

        page_path = (

            sheets /

            f"review_{page+1:03d}.jpg"
        )

        canvas.save(

            page_path,

            quality=95,

            subsampling=0
        )

    review_path = folder / "review_decisions.csv"

    # Preserve decisions if already entered.

    if review_path.exists():

        print(
            "Existing review CSV preserved:",
            group_name
        )

    else:

        pd.DataFrame(records).to_csv(

            review_path,

            index=False,

            encoding="utf-8-sig"
        )

    summary.append({

        "group": group_name,

        "images": len(frame),

        "review_sheets": pages,

        "review_csv": str(review_path)
    })

    print(

        group_name,

        "| images:",len(frame),

        "| sheets:",pages
    )


# ==================================================
# 6. Save summary and integrity.
# ==================================================

summary_df = pd.DataFrame(summary)

summary_df.to_csv(

    OUT / "visual_review_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

pd.DataFrame(

    errors,

    columns=[

        "review_id",

        "sha256",

        "image_path",

        "error"
    ]

).to_csv(

    OUT / "review_errors.csv",

    index=False,

    encoding="utf-8-sig"
)

verify_frozen()

report = {

    "status":

        "TEST_EXTENSION_VISUAL_REVIEW_READY",

    "candidate_images":

        sum(item["images"] for item in summary),

    "review_sheets":

        sum(item["review_sheets"] for item in summary),

    "image_errors":len(errors),

    "bonefract_positive_candidates":32,

    "bonefract_negative_candidates":15,

    "fracatlas_negative_candidates":286,

    "fracatlas_positive_hand_candidates":375,

    "model_predictions_shown":False,

    "approved_final_test_images":0,

    "new_model_inference":False,

    "test212_modified":False,

    "frozen_integrity_verified":True
}

(OUT / "visual_review_report.json").write_text(

    json.dumps(report,indent=2),

    encoding="utf-8"
)

print("\nPOST-AUDIT FROZEN INTEGRITY: PASS")

print("\nFINAL SUMMARY")

print(json.dumps(report,indent=2))

print("\nRESULTS:",OUT)

