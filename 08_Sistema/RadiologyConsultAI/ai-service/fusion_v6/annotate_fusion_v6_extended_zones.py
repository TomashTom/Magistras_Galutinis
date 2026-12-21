import json
import hashlib
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from PIL import Image, ImageOps

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"

PROV = FUSION / "zone_provenance_audit"

OUT = FUSION / "extended_manual_zone_annotations"
OUT.mkdir(parents=True, exist_ok=True)

ANNOTATION_PATH = OUT / "manual_fracture_zone_annotations.csv"
TASK_PATH = OUT / "annotation_tasks.csv"
REPORT_PATH = OUT / "manual_zone_annotation_report.json"

ZONES = {
    "1": "Proximal",
    "2": "Shaft",
    "3": "Distal",
    "4": "Uncertain"
}

print("=" * 90)
print("FUSION V6 - EXTENDED BLINDED ZONE ANNOTATION")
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


# ==================================================
# Verify annotation provenance and frozen components.
# ==================================================

prov_path = PROV / "zone_provenance_audit_report.json"

prov = read_json(prov_path)

assert prov["status"] == (
    "FUSION_V6_ZONE_PROVENANCE_AUDIT_COMPLETE"
)

assert prov["test_images_used"] is False

audit = read_json(
    verify(prov["previous_audit"])
)

prep = read_json(
    verify(audit["preparation_report"])
)

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")


# ==================================================
# Load original VALID image manifest.
#
# Do not load model-predicted zones.
# ==================================================

identity_report = read_json(
    FUSION / "extended_anatomy_identity"
    / "extended_anatomy_identity_report.json"
)

assert identity_report["status"] == (
    "FUSION_V6_EXTENDED_ANATOMY_IDENTITY_AUDIT_COMPLETE"
)

assert identity_report["test_images_used"] is False

verify(identity_report["manual_annotation_candidates"])

valid_path = OUT / "blinded_annotation_manifest.csv"

assert sha256_file(valid_path) == "6f4dd819896ecbb2c2b43a2b76fe1ef9d3ede1af2bdddc4a0bdbea8b3e21566c"

valid = pd.read_csv(
    valid_path,
    dtype={"sha256": str}
)

assert len(valid) == 186
assert valid.sha256.is_unique

positive = valid[
    valid.label.eq(1)
].copy()

assert len(positive) == 186

positive = positive.sort_values(
    "sha256"
).reset_index(drop=True)


# ==================================================
# Create one annotation task per GT fracture box.
#
# GT format:
# normalized YOLO center_x, center_y, width, height.
# ==================================================

tasks = []

for image in positive.itertuples(index=False):

    boxes = json.loads(
        image.evaluation_boxes_json
    )

    assert isinstance(boxes, list)
    assert len(boxes) > 0

    path = Path(image.image_path)

    assert path.exists(), path
    assert sha256_file(path) == image.sha256, path

    for box_index, box in enumerate(boxes, 1):

        assert len(box) == 4, box

        cx, cy, bw, bh = map(float, box)

        assert 0 <= cx <= 1
        assert 0 <= cy <= 1

        assert 0 < bw <= 1
        assert 0 < bh <= 1

        x1 = max(0.0, cx - bw/2)
        y1 = max(0.0, cy - bh/2)

        x2 = min(1.0, cx + bw/2)
        y2 = min(1.0, cy + bh/2)

        assert x2 > x1
        assert y2 > y1

        tasks.append({

            "task_id":
                f"{image.sha256}__GT_{box_index:02d}",

            "sha256":
                image.sha256,

            "image_path":
                str(path.resolve()),

            "source":
                image.source,

            "patient_group":
                image.global_patient_group,

            "fold":
                image.cam_fold,

            "box_index":
                box_index,

            "image_box_count":
                len(boxes),

            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2
        })


tasks = pd.DataFrame(tasks)

assert len(tasks) == 186
assert tasks.task_id.is_unique
assert tasks.sha256.nunique() == 186

# Keep presentation order deterministic,
# but independent from source and predicted zones.

tasks = tasks.sample(
    frac=1,
    random_state=20261216
).reset_index(drop=True)

tasks.insert(
    0,
    "task_number",
    np.arange(1, len(tasks)+1)
)

if TASK_PATH.exists():

    previous_tasks = pd.read_csv(TASK_PATH)

    assert previous_tasks.task_id.tolist() == (
        tasks.task_id.tolist()
    )

else:

    tasks.to_csv(
        TASK_PATH,
        index=False,
        encoding="utf-8-sig"
    )

print("Positive images:", tasks.sha256.nunique())
print("Fracture annotation tasks:", len(tasks))
print("Original image hashes: PASS")
print("Predicted zones loaded: NO")


# ==================================================
# Resume existing manual annotation session.
# ==================================================

annotations = {}

if ANNOTATION_PATH.exists():

    previous = pd.read_csv(
        ANNOTATION_PATH,
        dtype=str,
        keep_default_na=False
    )

    assert previous.task_id.is_unique

    assert set(previous.task_id) <= set(
        tasks.task_id
    )

    for row in previous.to_dict("records"):

        if row["manual_zone"]:

            assert row["manual_zone"] in ZONES.values()

            annotations[row["task_id"]] = row

print("Previously annotated tasks:", len(annotations))


def save_annotations():

    records = []

    for row in tasks.to_dict("records"):

        task_id = row["task_id"]

        annotation = annotations.get(
            task_id,
            {}
        )

        records.append({

            **row,

            "manual_zone":
                annotation.get("manual_zone", ""),

            "annotation_method":
                annotation.get("annotation_method", ""),

            "annotated_at":
                annotation.get("annotated_at", ""),

            "review_status":
                annotation.get("review_status", "")
        })

    result = pd.DataFrame(records)

    temp_path = ANNOTATION_PATH.with_suffix(".tmp")

    result.to_csv(
        temp_path,
        index=False,
        encoding="utf-8-sig"
    )

    temp_path.replace(ANNOTATION_PATH)

    completed = result[
        result.manual_zone.ne("")
    ]

    zone_counts = {
        str(zone): int(count)

        for zone, count in
        completed.manual_zone.value_counts().items()
    }

    report = {

        "status": (

            "MANUAL_ANNOTATION_COMPLETE"

            if len(completed) == len(tasks)

            else "MANUAL_ANNOTATION_IN_PROGRESS"
        ),

        "positive_images":
            int(tasks.sha256.nunique()),

        "fracture_tasks":
            len(tasks),

        "completed_tasks":
            len(completed),

        "remaining_tasks":
            len(tasks)-len(completed),

        "zone_distribution":
            zone_counts,

        "model_predictions_shown": False,

        "previous_zone_labels_shown": False,

        "gt_fracture_boxes_shown": True,

        "individual_fracture_annotation": True,

        "medical_expert_verification_confirmed": False,

        "test_images_used": False,

        "annotation_file":
            entry(ANNOTATION_PATH),

        "task_registry":
            entry(TASK_PATH)
    }

    REPORT_PATH.write_text(

        json.dumps(
            report,
            indent=2,
            allow_nan=False
        ),

        encoding="utf-8"
    )

    return report


# ==================================================
# Interactive annotation application.
# ==================================================

class ZoneAnnotationApp:

    def __init__(self):

        self.index = next(

            (
                i for i, row in tasks.iterrows()

                if row.task_id not in annotations
            ),

            0
        )

        plt.rcParams["keymap.quit"] = []

        self.fig, self.ax = plt.subplots(
            figsize=(10, 9)
        )

        self.fig.subplots_adjust(
            left=0.03,
            right=0.97,
            top=0.89,
            bottom=0.13
        )

        self.fig.canvas.manager.set_window_title(
            "Fusion V6 - Extended Manual Zone Annotation"
        )

        self.fig.canvas.mpl_connect(
            "key_press_event",
            self.on_key
        )

        self.fig.canvas.mpl_connect(
            "close_event",
            self.on_close
        )

        self.instructions = self.fig.text(

            0.5,
            0.035,

            "1 - Proximal   |   2 - Shaft   |   "
            "3 - Distal   |   4 - Uncertain\n"
            "Left / Right - Navigate   |   "
            "R - Clear   |   Q / Esc - Save and exit",

            ha="center",
            fontsize=11
        )

        self.render()


    def render(self):

        self.ax.clear()

        row = tasks.iloc[self.index]

        with Image.open(row.image_path) as original:

            image = ImageOps.autocontrast(
                original.convert("L")
            )

            pixels = np.asarray(image)

        height, width = pixels.shape

        self.ax.imshow(
            pixels,
            cmap="gray"
        )

        x1 = row.x1 * width
        y1 = row.y1 * height

        x2 = row.x2 * width
        y2 = row.y2 * height

        rectangle = Rectangle(

            (x1, y1),

            x2-x1,

            y2-y1,

            linewidth=2.5,

            edgecolor="yellow",

            facecolor="none"
        )

        self.ax.add_patch(rectangle)

        self.ax.set_axis_off()

        current = annotations.get(
            row.task_id,
            {}
        ).get("manual_zone", "Not annotated")

        self.fig.suptitle(

            f"Task {self.index+1}/{len(tasks)}"
            f"  |  Completed: {len(annotations)}/{len(tasks)}\n"
            f"Fracture {row.box_index}/{row.image_box_count}"
            f"  |  Current: {current}",

            fontsize=14
        )

        self.fig.canvas.draw_idle()


    def on_key(self, event):

        key = event.key

        row = tasks.iloc[self.index]

        if key in ZONES:

            zone = ZONES[key]

            annotations[row.task_id] = {

                "manual_zone": zone,

                "annotation_method":
                    "MANUAL_BLINDED_GT_BBOX",

                "annotated_at":
                    datetime.now().isoformat(),

                "review_status":
                    "ANNOTATOR_REVIEWED"
            }

            report = save_annotations()

            print(

                f"ANNOTATED {self.index+1:02d}"
                f"/{len(tasks)}"

                f" | zone={zone}"

                f" | completed={report['completed_tasks']}",

                flush=True
            )

            remaining = [

                i for i in range(len(tasks))

                if tasks.iloc[i].task_id
                not in annotations
            ]

            if not remaining:

                self.render()

                print("\nALL FRACTURES ANNOTATED")

                print(
                    json.dumps(report, indent=2)
                )

                print(
                    "\nPress Q to close, or use arrows "
                    "to review annotations."
                )

                return

            next_tasks = [

                i for i in remaining
                if i > self.index
            ]

            self.index = (

                next_tasks[0]

                if next_tasks

                else remaining[0]
            )

            self.render()

        elif key == "left":

            self.index = (
                self.index-1
            ) % len(tasks)

            self.render()

        elif key == "right":

            self.index = (
                self.index+1
            ) % len(tasks)

            self.render()

        elif key == "r":

            annotations.pop(
                row.task_id,
                None
            )

            save_annotations()
            self.render()

        elif key in ["q", "escape"]:

            save_annotations()

            plt.close(self.fig)


    def on_close(self, event):

        save_annotations()


save_annotations()

app = ZoneAnnotationApp()

plt.show()

report = save_annotations()

print("\nFINAL SUMMARY")

print(
    json.dumps(report, indent=2)
)

print("\nRESULTS:", OUT)

