import json
import hashlib
import tkinter as tk

from tkinter import ttk, messagebox
from pathlib import Path
from datetime import datetime

import pandas as pd

from PIL import Image, ImageTk, ImageOps

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/detector_mix_v1"
OUT = ROOT / "bbox_manual_review"
LABELS = OUT / "reviewed_labels"

LABELS.mkdir(parents=True, exist_ok=True)

QUEUE_PATH = OUT / "bbox_review_queue.csv"
VARIANTS_PATH = OUT / "bbox_review_variants.csv"
DECISIONS_PATH = OUT / "bbox_review_decisions.json"

queue = pd.read_csv(QUEUE_PATH).fillna("")
variants = pd.read_csv(VARIANTS_PATH).fillna("")

assert len(queue) > 0
assert queue.sha256.is_unique

assert (
    queue.status == "PROVISIONALLY_ELIGIBLE"
).all()

COLORS = [
    "#ff4545",
    "#359cff",
    "#ffbb33",
    "#cc66ff"
]

GREEN = "#39ff71"


def sha256_file(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def validate_path(path):

    path = Path(path).resolve()

    assert path.is_relative_to(MAIN.resolve())

    for part in path.relative_to(MAIN).parts:

        s = part.lower()

        assert not (
            "locked" in s
            or "holdout" in s
            or s == "test"
            or s.startswith("test_")
            or "test50" in s
            or "test212" in s
            or "test400" in s
            or "test515" in s
        )

    assert path.is_file()

    return path


def xywh_to_xyxy(box):

    x, y, w, h = map(float, box)

    return [
        x - w / 2,
        y - h / 2,
        x + w / 2,
        y + h / 2
    ]


def xyxy_to_xywh(box):

    x1, y1, x2, y2 = box

    return [
        (x1 + x2) / 2,
        (y1 + y2) / 2,
        x2 - x1,
        y2 - y1
    ]


def valid_box(box):

    x1, y1, x2, y2 = box

    return (
        0 <= x1 < x2 <= 1
        and 0 <= y1 < y2 <= 1
    )


def load_decisions():

    if DECISIONS_PATH.exists():

        return json.loads(
            DECISIONS_PATH.read_text(
                encoding="utf-8"
            )
        )

    return {}


decisions = load_decisions()


def save_decisions():

    temp = DECISIONS_PATH.with_suffix(".tmp")

    temp.write_text(
        json.dumps(
            decisions,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    temp.replace(DECISIONS_PATH)

    records = []

    for row in queue.itertuples(index=False):

        item = decisions.get(row.sha256, {})

        records.append({
            "review_id": row.review_id,
            "sha256": row.sha256,
            "severity": row.severity,
            "appears_in_valid": row.appears_in_valid,

            "decision": item.get(
                "decision", "PENDING"
            ),

            "selected_variant": item.get(
                "selected_variant", ""
            ),

            "bbox_count": len(
                item.get("boxes_xyxy", [])
            ),

            "reviewed_label_path": item.get(
                "reviewed_label_path", ""
            ),

            "reviewed_at": item.get(
                "reviewed_at", ""
            )
        })

    df = pd.DataFrame(records)

    df.to_csv(
        OUT / "bbox_review_decisions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    reviewed = int(
        (df.decision != "PENDING").sum()
    )

    summary = {
        "total_images": len(queue),
        "reviewed_images": reviewed,
        "pending_images": len(queue) - reviewed,

        "selected_variant": int(
            (
                df.decision
                == "SELECT_VARIANT"
            ).sum()
        ),

        "manual_bbox": int(
            (
                df.decision
                == "MANUAL_BBOX"
            ).sum()
        ),

        "uncertain": int(
            (
                df.decision
                == "UNCERTAIN"
            ).sum()
        ),

        "all_reviews_completed":
            reviewed == len(queue),

        "original_annotations_modified": False,
        "model_predictions_used": False
    }

    (OUT / "review_progress.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )


class BBoxEditor:

    def __init__(self, root):

        self.root = root

        root.title(
            "Detector MIX - BBox Annotation Review"
        )

        root.geometry("1500x900")
        root.minsize(1000, 650)

        self.index = 0

        for i, row in queue.iterrows():

            if row.sha256 not in decisions:

                self.index = i
                break

        self.image = None
        self.photo = None

        self.boxes = []
        self.originals = []

        self.selected_variant = None

        self.show_originals = True

        self.zoom = 1.0
        self.scale = 1.0

        self.offset_x = 0.0
        self.offset_y = 0.0

        self.drag_start = None
        self.pan_start = None

        self.preview = None

        self.dirty = False

        self.build_ui()
        self.bind_keys()

        self.load_case()

        root.protocol(
            "WM_DELETE_WINDOW",
            self.close
        )

    def build_ui(self):

        self.header = ttk.Label(
            self.root,
            font=("Segoe UI", 13, "bold")
        )

        self.header.pack(
            fill="x", padx=12, pady=8
        )

        self.info = ttk.Label(
            self.root,
            font=("Segoe UI", 10)
        )

        self.info.pack(
            fill="x", padx=12, pady=3
        )

        body = ttk.Frame(self.root)
        body.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(
            body,
            background="#151515",
            highlightthickness=0
        )

        self.canvas.pack(
            side="left",
            fill="both",
            expand=True
        )

        self.side = ttk.Frame(
            body,
            width=300,
            padding=10
        )

        self.side.pack(
            side="right",
            fill="y"
        )

        self.side.pack_propagate(False)

        self.details = tk.Text(
            self.side,
            width=32,
            height=15,
            wrap="word",
            font=("Segoe UI", 10)
        )

        self.details.pack(
            fill="x",
            pady=5
        )

        buttons = [
            ("1 - Select red BBox",
             lambda: self.select_variant(1)),

            ("2 - Select blue BBox",
             lambda: self.select_variant(2)),

            ("H - Show / hide originals",
             self.toggle_originals),

            ("R - Clear selection",
             self.reset_boxes),

            ("Undo last BBox",
             self.undo_box),

            ("F - Fit image",
             self.fit_image),

            ("S - Save and next",
             self.save_next),

            ("U - Uncertain",
             self.mark_uncertain),

            ("Previous image",
             lambda: self.navigate(-1)),

            ("Next image",
             lambda: self.navigate(1))
        ]

        for text, command in buttons:

            ttk.Button(
                self.side,
                text=text,
                command=command
            ).pack(
                fill="x",
                pady=3
            )

        self.status = ttk.Label(
            self.root,
            font=("Segoe UI", 10),
            padding=7
        )

        self.status.pack(fill="x")

        self.canvas.bind(
            "<Configure>",
            lambda e: self.render()
        )

        self.canvas.bind(
            "<ButtonPress-1>",
            self.start_box
        )

        self.canvas.bind(
            "<B1-Motion>",
            self.update_box
        )

        self.canvas.bind(
            "<ButtonRelease-1>",
            self.finish_box
        )

        self.canvas.bind(
            "<MouseWheel>",
            self.wheel
        )

        self.canvas.bind(
            "<ButtonPress-3>",
            self.start_pan
        )

        self.canvas.bind(
            "<B3-Motion>",
            self.move_pan
        )

    def bind_keys(self):

        bindings = {
            "1": lambda: self.select_variant(1),
            "2": lambda: self.select_variant(2),

            "h": self.toggle_originals,
            "r": self.reset_boxes,
            "f": self.fit_image,

            "s": self.save_next,
            "u": self.mark_uncertain,

            "BackSpace": self.undo_box,

            "Left": lambda: self.navigate(-1),
            "Right": lambda: self.navigate(1)
        }

        for key, command in bindings.items():

            self.root.bind(
                f"<{key}>",
                lambda e, fn=command: fn()
            )

    def load_case(self):

        self.row = queue.iloc[self.index]

        digest = self.row.sha256

        items = variants[
            variants.sha256 == digest
        ].sort_values("variant")

        assert len(items) >= 2

        path = validate_path(
            items.iloc[0].image_path
        )

        assert sha256_file(path) == digest

        with Image.open(path) as im:

            self.exif_orientation = (
                im.getexif().get(274, 1)
            )

            # Preserve the raw pixel coordinate frame
            # used by the source annotations.

            self.image = im.convert("RGB")

        self.width, self.height = self.image.size

        self.originals = []

        for item in items.itertuples(index=False):

            self.originals.append({
                "variant": int(item.variant),

                "boxes": [
                    xywh_to_xyxy(x)
                    for x in json.loads(
                        item.boxes_json
                    )
                ],

                "datasets": item.datasets,
                "splits": item.splits
            })

        previous = decisions.get(digest, {})

        self.boxes = [
            list(x)
            for x in previous.get(
                "boxes_xyxy", []
            )
        ]

        self.selected_variant = previous.get(
            "selected_variant"
        )

        self.drag_start = None
        self.preview = None

        self.dirty = False

        self.show_originals = True

        self.zoom = 1.0
        self.offset_x = 0.0
        self.offset_y = 0.0

        self.update_info()
        self.render()

    def update_info(self):

        completed = len([
            x for x in queue.sha256
            if x in decisions
        ])

        self.header.configure(
            text=(
                f"{self.row.review_id} | "
                f"Image {self.index + 1}/{len(queue)} | "
                f"Reviewed: {completed}/{len(queue)}"
            )
        )

        self.info.configure(
            text=(
                f"Severity: {self.row.severity} | "
                f"IoU: "
                f"{self.row.minimum_pairwise_iou:.4f} | "
                f"VALID: {self.row.appears_in_valid} | "
                f"Resolution: "
                f"{self.width} x {self.height}"
            )
        )

        text = []

        for item in self.originals:

            color = (
                "RED"
                if item["variant"] == 1
                else "BLUE"
            )

            text.extend([
                f"Variant {item['variant']} - {color}",
                item["datasets"],
                f"Split: {item['splits']}",
                f"Boxes: {len(item['boxes'])}",
                ""
            ])

        if self.exif_orientation != 1:

            text.extend([
                "WARNING: Nonstandard EXIF orientation.",
                "Raw image orientation is displayed.",
                ""
            ])

        text.extend([
            "GREEN = selected/new annotation",
            "",
            f"Current boxes: {len(self.boxes)}",
            "",
            "Mouse drag: draw",
            "Mouse wheel: zoom",
            "Right drag: pan"
        ])

        self.details.configure(state="normal")

        self.details.delete("1.0", "end")

        self.details.insert(
            "1.0",
            "\n".join(text)
        )

        self.details.configure(state="disabled")

        current = decisions.get(
            self.row.sha256, {}
        ).get("decision", "PENDING")

        if self.dirty:
            current += " | UNSAVED CHANGES"

        self.status.configure(
            text=(
                f"Status: {current} | "
                f"Green boxes: {len(self.boxes)} | "
                f"Selected variant: "
                f"{self.selected_variant}"
            )
        )

    def fit_image(self):

        self.zoom = 1.0

        self.offset_x = 0.0
        self.offset_y = 0.0

        self.render()

    def render(self):

        if self.image is None:
            return

        cw = max(
            1, self.canvas.winfo_width()
        )

        ch = max(
            1, self.canvas.winfo_height()
        )

        base = min(
            cw / self.width,
            ch / self.height
        )

        self.scale = base * self.zoom

        dw = max(
            1, round(self.width * self.scale)
        )

        dh = max(
            1, round(self.height * self.scale)
        )

        self.display_w = dw
        self.display_h = dh

        self.image_x = (
            (cw - dw) / 2 + self.offset_x
        )

        self.image_y = (
            (ch - dh) / 2 + self.offset_y
        )

        display = self.image.resize(
            (dw, dh),
            Image.Resampling.BILINEAR
        )

        self.photo = ImageTk.PhotoImage(
            display
        )

        self.canvas.delete("all")

        self.canvas.create_image(
            self.image_x,
            self.image_y,
            anchor="nw",
            image=self.photo
        )

        if self.show_originals:

            for i, item in enumerate(
                self.originals
            ):

                color = COLORS[
                    i % len(COLORS)
                ]

                for box in item["boxes"]:

                    self.draw_box(
                        box,
                        color,
                        f"V{item['variant']}"
                    )

        for i, box in enumerate(self.boxes):

            self.draw_box(
                box,
                GREEN,
                f"NEW {i + 1}"
            )

        if self.preview is not None:

            self.draw_box(
                self.preview,
                GREEN,
                "DRAW"
            )

    def draw_box(self, box, color, label):

        x1, y1, x2, y2 = box

        x1 = self.image_x + x1 * self.display_w
        x2 = self.image_x + x2 * self.display_w

        y1 = self.image_y + y1 * self.display_h
        y2 = self.image_y + y2 * self.display_h

        self.canvas.create_rectangle(
            x1, y1, x2, y2,
            outline=color,
            width=3
        )

        self.canvas.create_text(
            x1 + 4,
            max(12, y1 - 4),
            text=label,
            fill=color,
            anchor="sw",
            font=("Segoe UI", 11, "bold")
        )

    def point(self, x, y):

        return (
            min(
                1.0, max(
                    0.0,
                    (x - self.image_x)
                    / self.display_w
                )
            ),

            min(
                1.0, max(
                    0.0,
                    (y - self.image_y)
                    / self.display_h
                )
            )
        )

    def start_box(self, event):

        if not (
            self.image_x <= event.x
            <= self.image_x + self.display_w

            and

            self.image_y <= event.y
            <= self.image_y + self.display_h
        ):

            return

        self.drag_start = self.point(
            event.x, event.y
        )

        self.preview = None

    def update_box(self, event):

        if self.drag_start is None:
            return

        x1, y1 = self.drag_start

        x2, y2 = self.point(
            event.x, event.y
        )

        self.preview = [
            min(x1, x2),
            min(y1, y2),
            max(x1, x2),
            max(y1, y2)
        ]

        self.render()

    def finish_box(self, event):

        if self.drag_start is None:
            return

        x1, y1 = self.drag_start

        x2, y2 = self.point(
            event.x, event.y
        )

        box = [
            min(x1, x2),
            min(y1, y2),
            max(x1, x2),
            max(y1, y2)
        ]

        self.drag_start = None
        self.preview = None

        if (
            valid_box(box)
            and (box[2] - box[0])
            * self.width >= 3

            and (box[3] - box[1])
            * self.height >= 3
        ):

            if self.selected_variant is not None:

                self.boxes = []

            self.selected_variant = None

            self.boxes.append(box)

            self.dirty = True

        self.update_info()
        self.render()

    def select_variant(self, number):

        for item in self.originals:

            if item["variant"] == number:

                self.boxes = [
                    [
                        min(1.0, max(0.0, v))
                        for v in box
                    ]
                    for box in item["boxes"]
                ]

                self.selected_variant = number

                self.dirty = True

                self.update_info()
                self.render()

                return

    def reset_boxes(self):

        self.boxes = []
        self.selected_variant = None

        self.dirty = True

        self.update_info()
        self.render()

    def undo_box(self):

        if self.boxes:

            self.boxes.pop()

            self.selected_variant = None

            self.dirty = True

        self.update_info()
        self.render()

    def toggle_originals(self):

        self.show_originals = (
            not self.show_originals
        )

        self.render()

    def wheel(self, event):

        old_x, old_y = self.point(
            event.x, event.y
        )

        factor = (
            1.15 if event.delta > 0
            else 1 / 1.15
        )

        self.zoom = min(
            4.0,
            max(0.5, self.zoom * factor)
        )

        self.render()

        self.offset_x += (
            event.x - (
                self.image_x
                + old_x * self.display_w
            )
        )

        self.offset_y += (
            event.y - (
                self.image_y
                + old_y * self.display_h
            )
        )

        self.render()

    def start_pan(self, event):

        self.pan_start = (
            event.x,
            event.y,
            self.offset_x,
            self.offset_y
        )

    def move_pan(self, event):

        if self.pan_start is None:
            return

        x, y, ox, oy = self.pan_start

        self.offset_x = ox + event.x - x

        self.offset_y = oy + event.y - y

        self.render()

    def save_case(self, uncertain=False):

        digest = self.row.sha256

        label_path = LABELS / f"{digest}.txt"

        if uncertain:

            decision = "UNCERTAIN"

            boxes = []

            if label_path.exists():
                label_path.unlink()

            saved_path = ""

        else:

            if not self.boxes:

                messagebox.showwarning(
                    "Missing BBox",
                    "Select or draw a BBox first. "
                    "Use U if fracture location is uncertain."
                )

                return False

            if not all(
                valid_box(x)
                for x in self.boxes
            ):

                messagebox.showerror(
                    "Invalid BBox",
                    "All boxes must be inside the image."
                )

                return False

            boxes = [
                list(x) for x in self.boxes
            ]

            decision = (
                "SELECT_VARIANT"
                if self.selected_variant is not None
                else "MANUAL_BBOX"
            )

            lines = []

            for box in boxes:

                x, y, w, h = xyxy_to_xywh(
                    box
                )

                lines.append(
                    f"0 {x:.10f} {y:.10f} "
                    f"{w:.10f} {h:.10f}"
                )

            label_path.write_text(
                "\n".join(lines) + "\n",
                encoding="utf-8"
            )

            saved_path = str(label_path)

        decisions[digest] = {
            "review_id": self.row.review_id,

            "sha256": digest,

            "decision": decision,

            "selected_variant": (
                None if uncertain
                else self.selected_variant
            ),

            "boxes_xyxy": boxes,

            "reviewed_label_path": saved_path,

            "reviewed_at":
                datetime.now().isoformat(),

            "coordinate_frame": "RAW_IMAGE",

            "exif_orientation":
                self.exif_orientation
        }

        save_decisions()

        self.dirty = False

        self.update_info()

        return True

    def save_next(self):

        if self.save_case():

            self.next_pending()

    def mark_uncertain(self):

        if self.save_case(uncertain=True):

            self.next_pending()

    def next_pending(self):

        for i in range(
            self.index + 1, len(queue)
        ):

            if queue.iloc[i].sha256 not in decisions:

                self.index = i

                self.load_case()
                return

        for i in range(len(queue)):

            if queue.iloc[i].sha256 not in decisions:

                self.index = i

                self.load_case()
                return

        messagebox.showinfo(
            "Review completed",
            "All cases reviewed. "
            "Results have been saved."
        )

    def navigate(self, direction):

        if self.dirty:

            if not messagebox.askyesno(
                "Unsaved changes",
                "Discard unsaved changes?"
            ):

                return

        target = self.index + direction

        if 0 <= target < len(queue):

            self.index = target
            self.load_case()

    def close(self):

        if self.dirty:

            if not messagebox.askyesno(
                "Unsaved changes",
                "Close without saving the current case?"
            ):

                return

        save_decisions()

        self.root.destroy()


print("=" * 70)
print("DETECTOR MIX - INTERACTIVE BBOX REVIEW")
print("=" * 70)

print("Total images:", len(queue))
print("Previously reviewed:", len(decisions))
print("Results:", OUT)

root = tk.Tk()

app = BBoxEditor(root)

root.mainloop()

save_decisions()

print("\nFINAL SUMMARY")

print(
    (OUT / "review_progress.json")
    .read_text(encoding="utf-8")
)

