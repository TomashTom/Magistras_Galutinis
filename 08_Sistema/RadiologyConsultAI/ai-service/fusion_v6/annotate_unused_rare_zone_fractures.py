import json
import hashlib
from pathlib import Path
from datetime import datetime
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from PIL import Image, ImageOps

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.widgets import RectangleSelector

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

FUSION = EXP / "results/fusion_v6"

OUT = FUSION / "unused_rare_zone_manual_review"
OUT.mkdir(parents=True, exist_ok=True)

REPORT_PATH = OUT / "manual_review_report.json"
STATE_PATH = OUT / "review_state.json"

TASK_PATH = OUT / "review_tasks.csv"
IMAGE_RESULTS = OUT / "image_review_results.csv"
BBOX_RESULTS = OUT / "fracture_bbox_annotations.csv"

ZONES = {
    "1": "Proximal",
    "2": "Shaft",
    "3": "Distal"
}

COLORS = {
    "Proximal": "cyan",
    "Shaft": "lime",
    "Distal": "orange"
}

BASE_COUNTS = {
    "Proximal": 20,
    "Shaft": 20,
    "Distal": 192
}

TARGET_PER_ZONE = 50
SEED = 20261216

print("=" * 90)
print("FUSION V6 - UNUSED FRACTURE MANUAL REVIEW")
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


def resolve_path(value):

    path = Path(value)

    if path.is_absolute():
        assert path.is_file(), path
        return path

    for base in [MAIN, EXP]:

        candidate = base / path

        if candidate.is_file():
            return candidate

    raise FileNotFoundError(value)


def atomic_json(path, data):

    temp = path.with_suffix(".tmp")

    temp.write_text(

        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ),

        encoding="utf-8"
    )

    temp.replace(path)


# ==================================================
# Verify frozen components and previous audit.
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


visual_path = (
    FUSION / "unused_rare_zone_visual_audit"
    / "visual_screen_report.json"
)

visual = read_json(visual_path)

assert visual["status"] == (
    "UNUSED_RARE_ZONE_VISUAL_SCREEN_COMPLETE"
)

assert visual["protected_test_image_content_opened"] is False

candidates = pd.read_csv(

    verify(visual["manual_review_candidates"]),

    dtype=str,

    keep_default_na=False
)

assert len(candidates) == 225
assert candidates.sha256.is_unique

protected = pd.read_csv(
    verify(prep["protected_test_registry"]),
    dtype=str
)

assert not (
    set(candidates.sha256)
    & set(protected.sha256)
)

previous = read_json(
    FUSION / "unused_rare_zone_candidates"
    / "unused_rare_zone_discovery_report.json"
)

used = pd.read_csv(
    verify(previous["used_registry"]),
    dtype=str
)

assert not (
    set(candidates.sha256)
    & set(used.sha256)
)

print("Protected image separation: PASS")
print("Historical exact hash separation: PASS")


# ==================================================
# Prepare blinded task registry.
#
# Original annotation coordinates may be displayed.
# No model predictions are loaded.
# ==================================================

tasks = []

for row in candidates.to_dict("records"):

    path = resolve_path(row["image_path"])

    assert sha256_file(path) == row["sha256"], path

    tasks.append({

        "sha256": row["sha256"],

        "image_path": str(path.resolve()),

        "source": row["candidate_source"],

        "patient_id": row.get(
            "patient_id", ""
        ),

        "original_xml": row.get(
            "xml_annotation_paths", ""
        )
    })

tasks = pd.DataFrame(tasks)

# FracAtlas first, then randomly ordered MURA.

frac = tasks[
    tasks.source.eq("FracAtlas")
].sort_values(
    "sha256"
).sample(
    frac=1,
    random_state=SEED
)

mura = tasks[
    tasks.source.eq("MURA_HUMERUS")
].sort_values(
    "sha256"
).sample(
    frac=1,
    random_state=SEED
)

tasks = pd.concat(
    [frac, mura],
    ignore_index=True
)

tasks.insert(
    0,
    "task_number",
    np.arange(1, len(tasks)+1)
)

assert len(tasks) == 225

if TASK_PATH.exists():

    old = pd.read_csv(
        TASK_PATH,
        dtype=str,
        keep_default_na=False
    )

    assert old.sha256.tolist() == (
        tasks.sha256.tolist()
    )

else:

    tasks.to_csv(

        TASK_PATH,

        index=False,

        encoding="utf-8-sig"
    )

print("Review tasks:", len(tasks))
print("Image hashes verified: PASS")


# ==================================================
# Resume annotation session.
# ==================================================

state = {}

if STATE_PATH.exists():

    state = read_json(STATE_PATH)

    assert set(state) <= set(tasks.sha256)

print("Previously reviewed:", len(state))


def counts():

    result = {
        zone: 0
        for zone in ZONES.values()
    }

    for record in state.values():

        if record["status"] != "FRACTURE":
            continue

        unique_zones = set(

            box["zone"]

            for box in record["boxes"]
        )

        for zone in unique_zones:

            result[zone] += 1

    return result


# ==================================================
# Save image-level and lesion-level annotations.
# ==================================================

def save():

    atomic_json(STATE_PATH, state)

    image_records = []
    box_records = []

    for row in tasks.to_dict("records"):

        record = state.get(
            row["sha256"]
        )

        if record is None:
            continue

        boxes = record.get(
            "boxes", []
        )

        zones = sorted(set(

            box["zone"]

            for box in boxes
        ))

        image_records.append({

            **row,

            "review_status":
                record["status"],

            "zones":
                ";".join(zones),

            "bbox_count":
                len(boxes),

            "reviewed_at":
                record["reviewed_at"],

            "medical_expert_verified":
                False
        })

        for i, box in enumerate(boxes, 1):

            x1 = float(box["x1"])
            y1 = float(box["y1"])
            x2 = float(box["x2"])
            y2 = float(box["y2"])

            box_records.append({

                "task_id":
                    f'{row["sha256"]}__GT_{i:02d}',

                "sha256":
                    row["sha256"],

                "source":
                    row["source"],

                "patient_id":
                    row["patient_id"],

                "image_path":
                    row["image_path"],

                "box_index": i,

                "manual_zone":
                    box["zone"],

                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,

                "center_x":
                    (x1+x2)/2,

                "center_y":
                    (y1+y2)/2,

                "width": x2-x1,

                "height": y2-y1,

                "annotation_method":
                    "MANUAL_BLINDED_BBOX"
            })

    image_columns = list(tasks.columns) + [

        "review_status",
        "zones",
        "bbox_count",
        "reviewed_at",
        "medical_expert_verified"
    ]

    box_columns = [

        "task_id",
        "sha256",
        "source",
        "patient_id",
        "image_path",
        "box_index",
        "manual_zone",
        "x1", "y1", "x2", "y2",
        "center_x", "center_y",
        "width", "height",
        "annotation_method"
    ]

    pd.DataFrame(

        image_records,

        columns=image_columns

    ).to_csv(

        IMAGE_RESULTS,

        index=False,

        encoding="utf-8-sig"
    )

    pd.DataFrame(

        box_records,

        columns=box_columns

    ).to_csv(

        BBOX_RESULTS,

        index=False,

        encoding="utf-8-sig"
    )

    new_counts = counts()

    combined = {

        zone: BASE_COUNTS[zone] + new_counts[zone]

        for zone in BASE_COUNTS
    }

    statuses = {}

    for record in state.values():

        status = record["status"]

        statuses[status] = (
            statuses.get(status, 0) + 1
        )

    report = {

        "status": (

            "MANUAL_REVIEW_COMPLETE"

            if len(state) == len(tasks)

            else "MANUAL_REVIEW_IN_PROGRESS"
        ),

        "total_candidates": len(tasks),

        "reviewed_candidates": len(state),

        "remaining_candidates":
            len(tasks)-len(state),

        "review_status_counts": statuses,

        "new_positive_images":

            statuses.get("FRACTURE", 0),

        "new_fracture_boxes":
            len(box_records),

        "new_zone_image_counts":
            new_counts,

        "potential_combined_zone_counts":
            combined,

        "target_per_zone":
            TARGET_PER_ZONE,

        "target_reached": all(

            combined[z] >= TARGET_PER_ZONE

            for z in BASE_COUNTS
        ),

        "model_predictions_shown": False,

        "medical_expert_verification_confirmed":
            False,

        "candidate_internal_duplicates_audited":
            False,

        "complete_visual_independence_confirmed":
            False,

        "new_candidates_approved_for_evaluation":
            0,

        "test_images_used": False,

        "image_results":
            entry(IMAGE_RESULTS),

        "bbox_results":
            entry(BBOX_RESULTS),

        "task_registry":
            entry(TASK_PATH)
    }

    atomic_json(REPORT_PATH, report)

    return report


# ==================================================
# FracAtlas original XML annotations.
#
# Display only if dimensions agree with image.
# ==================================================

def load_original_boxes(row, width, height):

    if not row.original_xml:
        return []

    paths = [
        value
        for value in row.original_xml.split(";")
        if value
    ]

    if len(paths) != 1:
        return []

    try:

        root = ET.parse(
            resolve_path(paths[0])
        ).getroot()

        size = root.find("size")

        if size is None:
            return []

        xml_width = int(size.findtext("width"))
        xml_height = int(size.findtext("height"))

        if (xml_width, xml_height) != (width, height):
            return []

        boxes = []

        for obj in root.findall("object"):

            box = obj.find("bndbox")

            if box is None:
                continue

            coords = [

                float(box.findtext("xmin")),
                float(box.findtext("ymin")),
                float(box.findtext("xmax")),
                float(box.findtext("ymax"))
            ]

            if coords[2] <= coords[0]:
                continue

            if coords[3] <= coords[1]:
                continue

            boxes.append(coords)

        return boxes

    except Exception:

        return []


# ==================================================
# Annotation application.
# ==================================================

class ReviewApp:

    def __init__(self):

        self.index = next(

            (

                i for i, row in tasks.iterrows()

                if row.sha256 not in state
            ),

            0
        )

        self.pending = None
        self.boxes = []
        self.show_original = True
        self.selector = None

        # Avoid conflicts with Matplotlib shortcuts.

        for key in list(plt.rcParams):

            if key.startswith("keymap."):

                plt.rcParams[key] = []

        self.fig, self.ax = plt.subplots(
            figsize=(12, 9)
        )

        self.fig.subplots_adjust(

            left=0.03,
            right=0.97,
            top=0.87,
            bottom=0.16
        )

        self.fig.canvas.manager.set_window_title(

            "Fusion V6 - Manual Fracture Review"
        )

        self.fig.text(

            0.5,
            0.035,

            "Draw BBox: mouse drag | "
            "1 Proximal | 2 Shaft | 3 Distal\n"

            "4 No humerus fracture | 5 Uncertain | "
            "6 Invalid | Enter Save positive\n"

            "Backspace Remove box | O Original boxes | "
            "R Reset | Left/Right Navigate | Q Exit",

            ha="center",
            fontsize=10
        )

        self.fig.canvas.mpl_connect(
            "key_press_event",
            self.on_key
        )

        self.load_task()


    def load_task(self):

        row = tasks.iloc[self.index]

        self.pending = None

        old = state.get(
            row.sha256, {}
        )

        self.boxes = [

            dict(box)

            for box in old.get("boxes", [])
        ]

        with Image.open(row.image_path) as image:

            self.pixels = np.asarray(

                ImageOps.autocontrast(
                    image.convert("L")
                )
            ).copy()

        self.height, self.width = (
            self.pixels.shape
        )

        self.original_boxes = load_original_boxes(

            row,

            self.width,

            self.height
        )

        self.render()


    def render(self):

        if self.selector is not None:

            self.selector.set_active(False)
            self.selector.disconnect_events()

        self.ax.clear()

        self.ax.imshow(

            self.pixels,

            cmap="gray",

            extent=(
                0,
                self.width,
                self.height,
                0
            )
        )

        if self.show_original:

            for x1,y1,x2,y2 in self.original_boxes:

                self.ax.add_patch(

                    Rectangle(

                        (x1, y1),

                        x2-x1,
                        y2-y1,

                        edgecolor="yellow",

                        linestyle="--",

                        linewidth=2,

                        facecolor="none"
                    )
                )

        for box in self.boxes:

            x1 = box["x1"] * self.width
            y1 = box["y1"] * self.height

            x2 = box["x2"] * self.width
            y2 = box["y2"] * self.height

            color = COLORS[box["zone"]]

            self.ax.add_patch(

                Rectangle(

                    (x1,y1),

                    x2-x1,
                    y2-y1,

                    edgecolor=color,

                    facecolor="none",

                    linewidth=2
                )
            )

            self.ax.text(

                x1,
                y1,

                box["zone"],

                color=color,

                fontsize=11,

                bbox=dict(

                    facecolor="black",

                    alpha=0.6
                )
            )

        self.ax.set_axis_off()

        row = tasks.iloc[self.index]

        c = counts()

        previous_status = state.get(

            row.sha256, {}

        ).get("status", "NOT REVIEWED")

        self.fig.suptitle(

            f"Task {self.index+1}/{len(tasks)}"
            f" | Reviewed {len(state)}/{len(tasks)}"
            f" | Source: {row.source}\n"

            f"Combined Proximal: "
            f"{20+c['Proximal']}/50"

            f" | Shaft: "
            f"{20+c['Shaft']}/50"

            f" | Distal: "
            f"{192+c['Distal']}\n"

            f"Status: {previous_status}"
            f" | Current boxes: {len(self.boxes)}",

            fontsize=13
        )

        self.selector = RectangleSelector(

            self.ax,

            self.on_rectangle,

            useblit=True,

            button=[1],

            minspanx=3,

            minspany=3,

            spancoords="pixels",

            interactive=True,

            props=dict(

                facecolor="red",

                edgecolor="red",

                alpha=0.25
            )
        )

        self.fig.canvas.draw_idle()


    def on_rectangle(self, press, release):

        if (
            press.xdata is None
            or press.ydata is None
            or release.xdata is None
            or release.ydata is None
        ):
            return

        x1,x2 = sorted([
            press.xdata,
            release.xdata
        ])

        y1,y2 = sorted([
            press.ydata,
            release.ydata
        ])

        box = {

            "x1": float(np.clip(
                x1/self.width, 0, 1
            )),

            "y1": float(np.clip(
                y1/self.height, 0, 1
            )),

            "x2": float(np.clip(
                x2/self.width, 0, 1
            )),

            "y2": float(np.clip(
                y2/self.height, 0, 1
            ))
        }

        if (

            box["x2"] > box["x1"]

            and box["y2"] > box["y1"]
        ):

            self.pending = box


    def commit(self, status):

        row = tasks.iloc[self.index]

        if status == "FRACTURE":

            if not self.boxes:

                print("Draw and confirm a BBox first.")
                return

            boxes = [
                dict(box)
                for box in self.boxes
            ]

        else:

            boxes = []

        state[row.sha256] = {

            "status": status,

            "boxes": boxes,

            "reviewed_at":
                datetime.now().astimezone().isoformat()
        }

        report = save()

        print(

            f"Reviewed {len(state)}/{len(tasks)}"
            f" | {status}"
            f" | {report['potential_combined_zone_counts']}",

            flush=True
        )

        remaining = [

            i for i in range(len(tasks))

            if tasks.iloc[i].sha256 not in state
        ]

        if not remaining:

            print("\nALL CANDIDATES REVIEWED")

            self.load_task()

            return

        following = [

            i for i in remaining
            if i > self.index
        ]

        self.index = (

            following[0]

            if following

            else remaining[0]
        )

        self.load_task()


    def on_key(self, event):

        key = event.key

        if key in ZONES:

            if self.pending is None:

                print("Draw a BBox before selecting a zone.")
                return

            self.boxes.append({

                **self.pending,

                "zone": ZONES[key]
            })

            self.pending = None

            self.render()

        elif key == "enter":

            self.commit("FRACTURE")

        elif key == "4":

            self.commit("NO_HUMERUS_FRACTURE")

        elif key == "5":

            self.commit("UNCERTAIN")

        elif key == "6":

            self.commit("INVALID")

        elif key == "backspace":

            if self.boxes:

                self.boxes.pop()

            self.pending = None
            self.render()

        elif key == "o":

            self.show_original = (
                not self.show_original
            )

            self.render()

        elif key == "r":

            self.boxes = []
            self.pending = None

            self.render()

        elif key == "left":

            self.index = (
                self.index-1
            ) % len(tasks)

            self.load_task()

        elif key == "right":

            self.index = (
                self.index+1
            ) % len(tasks)

            self.load_task()

        elif key in ["q", "escape"]:

            save()

            plt.close(self.fig)


save()

app = ReviewApp()

plt.show()

report = save()

print("\nFINAL SUMMARY")

print(json.dumps(

    {
        key: value
        for key, value in report.items()
        if key not in [
            "image_results",
            "bbox_results",
            "task_registry"
        ]
    },

    indent=2
))

print("\nRESULTS:", OUT)

