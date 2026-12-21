from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import pandas as pd
import json
import os

ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")
EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

SOURCE = (
    EXP
    / "results/ensemble_v1/mura_fracture_error_audit_v1"
    / "mura_all_58_fractures.csv"
)

OUT = EXP / "results/manual_fracture_review_v1"
RESULTS = OUT / "manual_annotations.csv"

CANVAS_W = 1000
CANVAS_H = 660

FIELDS = [
    "sha256",
    "image_path",
    "original_gt_fracture",
    "manual_assessment",
    "boxes_json",
    "notes",
    "review_status",
]

if not SOURCE.is_file():
    raise FileNotFoundError(SOURCE)

df = pd.read_csv(SOURCE, dtype=str)

if len(df) != 58:
    raise RuntimeError("Tikimasi 58 MURA atveju.")

if df["sha256"].duplicated().any():
    raise RuntimeError("SHA256 dublikatai.")

for col in ("sha256", "canonical_source_ref"):
    if col not in df.columns:
        raise RuntimeError(f"Truksta stulpelio: {col}")

OUT.mkdir(parents=True, exist_ok=True)

if RESULTS.exists():
    saved = pd.read_csv(
        RESULTS,
        dtype=str,
        keep_default_na=False,
    )
    if not set(FIELDS).issubset(saved.columns):
        raise RuntimeError(
            "Esamo anotaciju CSV struktura neatitinka."
        )
    if saved["sha256"].duplicated().any():
        raise RuntimeError(
            "Esamame anotaciju CSV yra dublikatu."
        )
else:
    saved = pd.DataFrame(columns=FIELDS)


class AnnotationApp:

    def __init__(self, root):
        self.root = root
        self.root.title(
            "Humerus fracture annotation - Independent study"
        )
        self.root.geometry("1260x920")

        self.index = 0

        self.image = None
        self.photo = None
        self.image_path = None

        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0

        self.start = None
        self.preview = None

        self.boxes = []

        self.assessment = tk.StringVar(value="Uncertain")
        self.zone = tk.StringVar(value="Uncertain")
        self.status = tk.StringVar(value="Needs expert review")

        self.build_ui()
        self.load_case()

    def build_ui(self):

        header = ttk.Frame(self.root)
        header.pack(fill="x", padx=12, pady=8)

        self.counter = ttk.Label(
            header,
            text="",
            font=("Arial", 15, "bold")
        )
        self.counter.pack(side="left")

        self.info = ttk.Label(
            self.root,
            text="",
            justify="left"
        )
        self.info.pack(
            fill="x",
            padx=12,
            pady=(0, 8)
        )

        self.canvas = tk.Canvas(
            self.root,
            width=CANVAS_W,
            height=CANVAS_H,
            bg="#202020",
            cursor="crosshair"
        )
        self.canvas.pack(padx=10, pady=5)

        self.canvas.bind(
            "<ButtonPress-1>",
            self.mouse_down
        )

        self.canvas.bind(
            "<B1-Motion>",
            self.mouse_move
        )

        self.canvas.bind(
            "<ButtonRelease-1>",
            self.mouse_up
        )

        controls = ttk.Frame(self.root)
        controls.pack(
            fill="x",
            padx=12,
            pady=8
        )

        ttk.Label(
            controls,
            text="Assessment:"
        ).grid(row=0, column=0, padx=5)

        ttk.Combobox(
            controls,
            textvariable=self.assessment,
            values=[
                "Fracture suspected",
                "No visible fracture",
                "Uncertain",
            ],
            state="readonly",
            width=22
        ).grid(row=0, column=1, padx=5)

        ttk.Label(
            controls,
            text="Zone for next box:"
        ).grid(row=0, column=2, padx=5)

        ttk.Combobox(
            controls,
            textvariable=self.zone,
            values=[
                "Proximal",
                "Shaft",
                "Distal",
                "Uncertain",
            ],
            state="readonly",
            width=15
        ).grid(row=0, column=3, padx=5)

        ttk.Label(
            controls,
            text="Review status:"
        ).grid(row=0, column=4, padx=5)

        ttk.Combobox(
            controls,
            textvariable=self.status,
            values=[
                "Needs expert review",
                "Expert confirmed",
            ],
            state="readonly",
            width=21
        ).grid(row=0, column=5, padx=5)

        ttk.Label(
            controls,
            text="Notes:"
        ).grid(row=1, column=0, padx=5, pady=8)

        self.notes = ttk.Entry(
            controls,
            width=90
        )
        self.notes.grid(
            row=1,
            column=1,
            columnspan=5,
            sticky="ew",
            padx=5,
            pady=8
        )

        buttons = ttk.Frame(self.root)
        buttons.pack(pady=5)

        ttk.Button(
            buttons,
            text="Previous",
            command=self.previous
        ).pack(side="left", padx=5)

        ttk.Button(
            buttons,
            text="Save",
            command=self.save
        ).pack(side="left", padx=5)

        ttk.Button(
            buttons,
            text="Save & Next",
            command=self.next
        ).pack(side="left", padx=5)

        ttk.Button(
            buttons,
            text="Undo last box",
            command=self.undo_box
        ).pack(side="left", padx=5)

        ttk.Button(
            buttons,
            text="Clear boxes",
            command=self.clear_boxes
        ).pack(side="left", padx=5)

        ttk.Button(
            buttons,
            text="Open original",
            command=self.open_original
        ).pack(side="left", padx=5)

        self.box_label = ttk.Label(
            self.root,
            text="Draw a rectangle with the mouse.",
            justify="left"
        )
        self.box_label.pack(pady=4)

    def image_file(self, row):

        raw = str(row["canonical_source_ref"])

        path = Path(raw)

        candidates = [
            path,
            ROOT / path,
            EXP / path,
        ]

        for candidate in candidates:
            if candidate.is_file():
                return candidate

        raise FileNotFoundError(raw)

    def current_row(self):
        return df.iloc[self.index]

    def load_case(self):

        row = self.current_row()
        sha = str(row["sha256"])

        self.image_path = self.image_file(row)

        with Image.open(self.image_path) as im:
            self.image = im.convert("RGB").copy()

        self.assessment.set("Uncertain")
        self.zone.set("Uncertain")
        self.status.set("Needs expert review")
        self.notes.delete(0, tk.END)
        self.boxes = []

        existing = saved.loc[
            saved["sha256"] == sha
        ]

        if not existing.empty:

            record = existing.iloc[0]

            self.assessment.set(
                record["manual_assessment"]
                or "Uncertain"
            )

            self.status.set(
                record["review_status"]
                or "Needs expert review"
            )

            self.notes.insert(
                0,
                record["notes"]
            )

            raw_boxes = record["boxes_json"]

            if raw_boxes:
                self.boxes = json.loads(raw_boxes)

        self.counter.config(
            text=f"Case {self.index + 1} / {len(df)}"
        )

        def prob(name):
            try:
                return (
                    f"{float(row.get(name, 'nan')):.3f}"
                )
            except (TypeError, ValueError):
                return "N/A"

        self.info.config(
            text=(
                f"SHA256: {sha}\n"
                f"Original dataset label: "
                f"{row.get('gt_fracture', '1')}\n"
                f"DenseNet V3-E: "
                f"{prob('DenseNet_V3E_prob')}   "
                f"ConvNeXt: "
                f"{prob('ConvNeXt_prob')}   "
                f"Swin: "
                f"{prob('SwinTiny_prob')}   "
                f"W3: {prob('W3_prob')}"
            )
        )

        self.draw_image()

    def draw_image(self):

        self.canvas.delete("all")

        width, height = self.image.size

        self.scale = min(
            CANVAS_W / width,
            CANVAS_H / height
        )

        new_w = max(1, round(width * self.scale))
        new_h = max(1, round(height * self.scale))

        resized = self.image.resize(
            (new_w, new_h),
            Image.Resampling.LANCZOS
        )

        self.photo = ImageTk.PhotoImage(resized)

        self.offset_x = (CANVAS_W - new_w) / 2
        self.offset_y = (CANVAS_H - new_h) / 2

        self.canvas.create_image(
            self.offset_x,
            self.offset_y,
            image=self.photo,
            anchor="nw"
        )

        for box in self.boxes:

            x1, y1, x2, y2 = (
                box["bbox"]
            )

            zone = box["zone"]

            xx1 = self.offset_x + x1 * self.scale
            yy1 = self.offset_y + y1 * self.scale
            xx2 = self.offset_x + x2 * self.scale
            yy2 = self.offset_y + y2 * self.scale

            self.canvas.create_rectangle(
                xx1, yy1, xx2, yy2,
                outline="#00ff80",
                width=3
            )

            self.canvas.create_text(
                xx1 + 4,
                max(10, yy1 - 12),
                text=zone,
                fill="#00ff80",
                anchor="w",
                font=("Arial", 11, "bold")
            )

        self.box_label.config(
            text=(
                f"Boxes: {len(self.boxes)} | "
                f"Original image: {width} x {height} | "
                "Draw with mouse. Zone is assigned "
                "when the rectangle is finished."
            )
        )

    def to_original(self, x, y):

        width, height = self.image.size

        ox = round(
            (x - self.offset_x) / self.scale
        )

        oy = round(
            (y - self.offset_y) / self.scale
        )

        ox = max(0, min(width, ox))
        oy = max(0, min(height, oy))

        return ox, oy

    def inside_image(self, x, y):

        width, height = self.image.size

        return (
            self.offset_x <= x
            <= self.offset_x + width * self.scale
            and
            self.offset_y <= y
            <= self.offset_y + height * self.scale
        )

    def mouse_down(self, event):

        if not self.inside_image(event.x, event.y):
            self.start = None
            return

        self.start = (event.x, event.y)

        self.preview = self.canvas.create_rectangle(
            event.x, event.y,
            event.x, event.y,
            outline="yellow",
            width=2
        )

    def mouse_move(self, event):

        if self.start is None or self.preview is None:
            return

        self.canvas.coords(
            self.preview,
            self.start[0],
            self.start[1],
            event.x,
            event.y
        )

    def mouse_up(self, event):

        if self.start is None:
            return

        x1, y1 = self.to_original(*self.start)
        x2, y2 = self.to_original(
            event.x,
            event.y
        )

        self.start = None
        self.preview = None

        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))

        if x2 - x1 < 3 or y2 - y1 < 3:
            self.draw_image()
            return

        self.boxes.append({
            "bbox": [x1, y1, x2, y2],
            "zone": self.zone.get(),
        })

        self.draw_image()

    def undo_box(self):

        if self.boxes:
            self.boxes.pop()
            self.draw_image()

    def clear_boxes(self):

        self.boxes = []
        self.draw_image()

    def open_original(self):

        if self.image_path is not None:
            os.startfile(str(self.image_path))

    def save(self):

        global saved

        row = self.current_row()
        sha = str(row["sha256"])

        assessment = self.assessment.get()

        if (
            assessment == "No visible fracture"
            and self.boxes
        ):
            messagebox.showwarning(
                "Check annotation",
                "No visible fracture is selected, "
                "but bounding boxes are present."
            )
            return False

        record = {
            "sha256": sha,
            "image_path": str(self.image_path),
            "original_gt_fracture": str(
                row.get("gt_fracture", "1")
            ),
            "manual_assessment": assessment,
            "boxes_json": json.dumps(
                self.boxes,
                ensure_ascii=False
            ),
            "notes": self.notes.get().strip(),
            "review_status": self.status.get(),
        }

        saved = saved.loc[
            saved["sha256"] != sha
        ].copy()

        saved = pd.concat(
            [saved, pd.DataFrame([record])],
            ignore_index=True
        )

        temporary = RESULTS.with_name(
            RESULTS.name + ".tmp"
        )

        saved[FIELDS].to_csv(
            temporary,
            index=False
        )

        os.replace(
            temporary,
            RESULTS
        )

        print(
            f"SAVED {self.index + 1}/{len(df)}: "
            f"{sha[:12]} | "
            f"{assessment} | "
            f"boxes={len(self.boxes)}"
        )

        return True

    def next(self):

        if not self.save():
            return

        if self.index < len(df) - 1:
            self.index += 1
            self.load_case()
        else:
            messagebox.showinfo(
                "Completed",
                "Last case saved."
            )

    def previous(self):

        if not self.save():
            return

        if self.index > 0:
            self.index -= 1
            self.load_case()


root = tk.Tk()
app = AnnotationApp(root)
root.mainloop()

