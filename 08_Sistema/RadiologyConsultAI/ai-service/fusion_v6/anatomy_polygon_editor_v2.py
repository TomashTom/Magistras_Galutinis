from pathlib import Path
from copy import deepcopy
from datetime import datetime

import hashlib
import json
import shutil
import tkinter as tk

from tkinter import ttk, messagebox

import cv2
import numpy as np
import pandas as pd
import torch

from PIL import Image, ImageTk, ImageEnhance
from ultralytics import YOLO

import analyze_v5_anatomy_quality as quality


EXP = Path(__file__).resolve().parent

SOURCE = EXP / "data/anatomy_segmentation_v5_final"
TARGET = EXP / "data/anatomy_segmentation_v5_refined"

REVIEW = EXP / "results/anatomy_v5_annotation_review"

QUEUE_PATH = REVIEW / "editor_review_queue.csv"
PROGRESS_PATH = REVIEW / "editor_progress.json"
CHANGES_PATH = REVIEW / "annotation_changes.csv"

NAMES = {
    0: "Distal",
    1: "Proximal",
    2: "Shaft",
}

COLORS = {
    0: "#369aff",
    1: "#ff4545",
    2: "#45e875",
}

SEED = 42


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_polygons(path):

    result = []

    for line in path.read_text(
        encoding="utf-8-sig"
    ).splitlines():

        if not line.strip():
            continue

        values = line.split()

        cls = int(values[0])

        points = np.array(
            list(map(float, values[1:])),
            dtype=float
        ).reshape(-1, 2)

        if (
            len(points) > 3
            and np.allclose(points[0], points[-1])
        ):
            points = points[:-1]

        result.append({
            "cls": cls,
            "points": points.tolist(),
        })

    return result


def write_polygons(path, polygons):

    lines = []

    for polygon in polygons:

        cls = polygon["cls"]
        points = polygon["points"]

        values = [
            str(cls)
        ]

        for x, y in points:

            values.extend([
                f"{x:.8f}",
                f"{y:.8f}",
            ])

        lines.append(" ".join(values))

    temp = path.with_suffix(".tmp")

    temp.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    temp.replace(path)


def prepare_dataset():

    if TARGET.exists():

        if not (
            TARGET / "data.yaml"
        ).is_file():

            raise RuntimeError(
                "Incomplete refined dataset"
            )

        return

    print("Creating refined dataset copy...")

    shutil.copytree(
        SOURCE,
        TARGET,
        ignore=shutil.ignore_patterns(
            "*.cache"
        ),
    )

    yaml = (
        "path: '"
        + TARGET.as_posix()
        + "'\n"
        + "train: images/train\n"
        + "val: images/val\n\n"
        + "names:\n"
        + "  0: Distal\n"
        + "  1: Proximal\n"
        + "  2: Shaft\n"
    )

    (TARGET / "data.yaml").write_text(
        yaml,
        encoding="utf-8",
    )

    manifest_path = TARGET / "source_manifest.csv"

    manifest = pd.read_csv(manifest_path)

    for column in [
        "image_path",
        "annotation_path",
    ]:

        manifest[column] = (
            manifest[column]
            .astype(str)
            .map(
                lambda value: str(
                    TARGET
                    / Path(value).relative_to(SOURCE)
                )
            )
        )

    manifest.to_csv(
        manifest_path,
        index=False,
        encoding="utf-8-sig",
    )

    print("Refined dataset created:", TARGET)


def prepare_queue():

    if QUEUE_PATH.exists():

        return pd.read_csv(
            QUEUE_PATH
        )

    df = pd.read_csv(
        REVIEW / "review_queue.csv"
    )

    main = df[
        df["priority"].isin(
            ["P1", "P2", "P3"]
        )
        | (df["self_intersections"] > 0)
    ].copy()

    main["selection_reason"] = (
        "Priority or geometry"
    )

    remaining = df[
        ~df["sha256"].isin(
            main["sha256"]
        )
    ]

    control = remaining.sample(
        n=min(20, len(remaining)),
        random_state=SEED,
    ).copy()

    control["selection_reason"] = (
        "Random control"
    )

    queue = pd.concat(
        [main, control],
        ignore_index=True,
    )

    queue = queue.drop_duplicates(
        "sha256"
    )

    queue.insert(
        0,
        "editor_rank",
        range(1, len(queue) + 1)
    )

    queue.to_csv(
        QUEUE_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print("Selected review images:", len(queue))

    return queue


class Editor:

    def __init__(self, root, queue):

        self.root = root
        self.queue = queue

        self.index = 0

        self.polygons = []
        self.original = []
        self.initial = []

        self.undo_stack = []
        self.redo_stack = []

        self.selected = None
        self.drag_point = None

        self.drawing = False
        self.new_points = []

        self.predictions = []
        self.model = None

        self.zoom = 1.0

        self.pan_x = 0
        self.pan_y = 0
        self.pan_start = None

        self.dirty = False

        self.progress = {}

        if PROGRESS_PATH.exists():

            self.progress = json.loads(
                PROGRESS_PATH.read_text(
                    encoding="utf-8"
                )
            )

        self.root.title(
            "Anatomy Polygon Editor V2"
        )

        self.root.geometry("1280x800")

        try:
            self.root.state("zoomed")
        except tk.TclError:
            pass
        self.root.minsize(850, 600)

        self.root.configure(
            bg="#151922"
        )

        self.class_var = tk.IntVar(value=2)

        self.show_original = tk.BooleanVar(
            value=False
        )

        self.show_prediction = tk.BooleanVar(
            value=False
        )

        self.show_vertices = tk.BooleanVar(
            value=True
        )

        self.brightness = tk.DoubleVar(
            value=1.0
        )

        self.contrast = tk.DoubleVar(
            value=1.0
        )

        self.info = tk.StringVar()
        self.status = tk.StringVar()

        self.create_ui()
        self.bind_events()

        pending = [
            i for i, row in queue.iterrows()
            if row["sha256"] not in self.progress
        ]

        self.index = pending[0] if pending else 0

        self.load_case()

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close
        )

    def create_ui(self):

        style = ttk.Style()

        style.theme_use("clam")

        style.configure(
            "TButton",
            padding=4
        )

        header = tk.Label(
            self.root,
            textvariable=self.status,
            background="#151922",
            foreground="white",
            font=("Segoe UI", 13, "bold"),
            pady=6,
        )

        header.pack(fill="x")

        bottom = ttk.Frame(
            self.root,
            padding=6
        )

        bottom.pack(side="bottom", fill="x")

        body = tk.Frame(
            self.root,
            bg="#151922"
        )

        body.pack(
            fill="both",
            expand=True
        )

        self.canvas = tk.Canvas(
            body,
            background="#080a0e",
            highlightthickness=0,
        )

        self.canvas.pack(
            side="left",
            fill="both",
            expand=True,
            padx=8,
            pady=8,
        )

        panel = ttk.Frame(
            body,
            padding=12
        )

        panel.pack(
            side="right",
            fill="y"
        )

        ttk.Label(
            panel,
            text="CASE INFORMATION",
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w")

        ttk.Label(
            panel,
            textvariable=self.info,
            wraplength=250,
            justify="left",
        ).pack(
            anchor="w",
            pady=10,
        )

        ttk.Separator(panel).pack(
            fill="x",
            pady=8
        )

        ttk.Label(
            panel,
            text="ANATOMY CLASS",
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w")

        for cls, name in NAMES.items():

            tk.Radiobutton(
                panel,
                text=name,
                variable=self.class_var,
                value=cls,
                foreground=COLORS[cls],
                font=("Segoe UI", 12, "bold"),
                selectcolor="#292929",
                bg="#eeeeee",
                anchor="w",
            ).pack(
                fill="x",
                pady=3
            )

        self.button(
            panel,
            "Change selected class",
            self.change_class
        )

        self.button(
            panel,
            "New polygon [N]",
            self.start_polygon
        )

        self.button(
            panel,
            "Finish polygon [Enter]",
            self.finish_polygon
        )

        self.button(
            panel,
            "Delete polygon [Delete]",
            self.delete_polygon
        )

        ttk.Separator(panel).pack(
            fill="x",
            pady=8
        )

        ttk.Checkbutton(
            panel,
            text="Show original annotation",
            variable=self.show_original,
            command=self.redraw,
        ).pack(anchor="w")

        ttk.Checkbutton(
            panel,
            text="Show V4 prediction",
            variable=self.show_prediction,
            command=self.toggle_prediction,
        ).pack(anchor="w")

        ttk.Checkbutton(
            panel,
            text="Show vertices",
            variable=self.show_vertices,
            command=self.redraw,
        ).pack(anchor="w")

        ttk.Label(
            panel,
            text="Brightness"
        ).pack(
            anchor="w",
            pady=(12, 0)
        )

        ttk.Scale(
            panel,
            from_=0.4,
            to=2.2,
            variable=self.brightness,
            command=lambda _: self.redraw(),
        ).pack(fill="x")

        ttk.Label(
            panel,
            text="Contrast"
        ).pack(anchor="w")

        ttk.Scale(
            panel,
            from_=0.5,
            to=3.0,
            variable=self.contrast,
            command=lambda _: self.redraw(),
        ).pack(fill="x")

        self.button(
            panel,
            "Reset view",
            self.reset_view
        )

        self.button(
            panel,
            "Restore original annotation",
            self.restore_original
        )

        ttk.Label(
            panel,
            text=(
                "Left drag: move vertex\n"
                "Shift + click: add vertex\n"
                "Right click: delete vertex\n"
                "Mouse wheel: zoom\n"
                "Middle drag: pan"
            ),
            justify="left",
        ).pack(
            anchor="w",
            pady=12
        )

        actions = [
            ("Previous", lambda: self.navigate(-1)),
            ("Undo", self.undo),
            ("Redo", self.redo),
            ("Save & Next", lambda: self.save("CORRECTED")),
            ("Approve unchanged", lambda: self.save("APPROVED")),
            ("Fix geometry", self.fix_geometry),
            ("Save with warning", self.save_with_warning),
            ("Skip", self.skip),
            ("Next", lambda: self.navigate(1)),
        ]

        for text, command in actions:

            ttk.Button(
                bottom,
                text=text,
                command=command,
            ).pack(
                side="left",
                padx=4
            )

    def button(self, parent, text, command):

        ttk.Button(
            parent,
            text=text,
            command=command,
        ).pack(
            fill="x",
            pady=3
        )

    def bind_events(self):

        self.canvas.bind(
            "<Configure>",
            lambda _: self.redraw()
        )

        self.canvas.bind(
            "<Button-1>",
            self.left_click
        )

        self.canvas.bind(
            "<B1-Motion>",
            self.drag
        )

        self.canvas.bind(
            "<ButtonRelease-1>",
            self.release
        )

        self.canvas.bind(
            "<Shift-Button-1>",
            self.insert_vertex
        )

        self.canvas.bind(
            "<Button-3>",
            self.remove_vertex
        )

        self.canvas.bind(
            "<MouseWheel>",
            self.wheel
        )

        self.canvas.bind(
            "<Button-2>",
            self.start_pan
        )

        self.canvas.bind(
            "<B2-Motion>",
            self.move_pan
        )

        self.root.bind(
            "<Control-z>",
            lambda _: self.undo()
        )

        self.root.bind(
            "<Control-y>",
            lambda _: self.redo()
        )

        self.root.bind(
            "<Control-s>",
            lambda _: self.save("CORRECTED")
        )

        self.root.bind(
            "<Key-n>",
            lambda _: self.start_polygon()
        )

        self.root.bind(
            "<Return>",
            lambda _: self.finish_polygon()
        )

        self.root.bind(
            "<Escape>",
            lambda _: self.cancel_polygon()
        )

        self.root.bind(
            "<Delete>",
            lambda _: self.delete_polygon()
        )

        self.root.bind(
            "<Control-Shift-S>",
            lambda _: self.save_with_warning()
        )

        self.root.bind(
            "<F2>",
            lambda _: self.fix_geometry()
        )

        self.root.bind(
            "<F11>",
            lambda _: self.toggle_fullscreen()
        )

        self.root.bind(
            "<Control-Right>",
            lambda _: self.navigate(1)
        )

        self.root.bind(
            "<Control-Left>",
            lambda _: self.navigate(-1)
        )

    def load_case(self):

        self.row = self.queue.iloc[self.index]

        self.original_path = Path(
            self.row["label_path"]
        )

        image_path = Path(
            self.row["image_path"]
        )

        self.label_path = (
            TARGET
            / self.original_path.relative_to(SOURCE)
        )

        self.image_path = (
            TARGET
            / image_path.relative_to(SOURCE)
        )

        train_labels = (
            TARGET / "labels/train"
        ).resolve()

        if not self.label_path.resolve().is_relative_to(
            train_labels
        ):

            raise RuntimeError(
                "Editing non-TRAIN annotation blocked"
            )

        with Image.open(self.image_path) as source:

            self.image = source.convert("RGB")

        self.original = read_polygons(
            self.original_path
        )

        self.polygons = read_polygons(
            self.label_path
        )

        self.initial = deepcopy(
            self.polygons
        )

        self.selected = None

        self.undo_stack.clear()
        self.redo_stack.clear()

        self.drawing = False
        self.new_points = []

        self.predictions = []

        self.prediction_loaded = False
        self.show_prediction.set(False)

        self.dirty = False

        self.zoom = 1.0
        self.pan_x = 0
        self.pan_y = 0

        self.brightness.set(1.0)
        self.contrast.set(1.0)

        self.update_status()
        self.redraw()

    def update_status(self):

        sha = self.row["sha256"]

        state = self.progress.get(
            sha,
            {}
        ).get("status", "PENDING")

        corrected = sum(
            p.get("status") == "CORRECTED"
            for p in self.progress.values()
        )

        approved = sum(
            p.get("status") == "APPROVED"
            for p in self.progress.values()
        )

        warnings = sum(
            p.get("status") == "WARNING"
            for p in self.progress.values()
        )

        self.status.set(
            f"Case {self.index + 1}/{len(self.queue)}"
            f" | Reviewed: {len(self.progress)}"
            f" | Corrected: {corrected}"
            f" | Approved: {approved}"
            f" | Warnings: {warnings}"
            f" | {state}"
            f" | Unsaved: {'YES' if self.dirty else 'NO'}"
        )

        self.info.set(
            f"Priority: {self.row['priority']}\n"
            f"Score: {self.row['review_score']:.2f}\n"
            f"Mask IoU: {self.row['mean_mask_iou']:.3f}\n"
            f"Source: {self.row['source']}\n"
            f"Polygons: {len(self.polygons)}\n\n"
            f"Reasons:\n{self.row['reasons']}\n\n"
            f"Image ID:\n{sha[:20]}"
        )

    def snapshot(self):

        self.undo_stack.append(
            deepcopy(self.polygons)
        )

        self.redo_stack.clear()

    def changed(self):

        self.dirty = (
            self.polygons != self.initial
        )

        self.update_status()
        self.redraw()

    def redraw(self):

        if not hasattr(self, "image"):
            return

        self.canvas.delete("all")

        cw = max(
            self.canvas.winfo_width(),
            10
        )

        ch = max(
            self.canvas.winfo_height(),
            10
        )

        iw, ih = self.image.size

        scale = min(
            cw / iw,
            ch / ih
        ) * self.zoom

        self.w = max(
            1,
            round(iw * scale)
        )

        self.h = max(
            1,
            round(ih * scale)
        )

        self.ox = (
            (cw - self.w) / 2
            + self.pan_x
        )

        self.oy = (
            (ch - self.h) / 2
            + self.pan_y
        )

        img = ImageEnhance.Brightness(
            self.image
        ).enhance(
            self.brightness.get()
        )

        img = ImageEnhance.Contrast(
            img
        ).enhance(
            self.contrast.get()
        )

        img = img.resize(
            (self.w, self.h),
            Image.Resampling.BILINEAR,
        )

        self.tk_image = ImageTk.PhotoImage(
            img
        )

        self.canvas.create_image(
            self.ox,
            self.oy,
            image=self.tk_image,
            anchor="nw",
        )

        if self.show_prediction.get():

            for polygon in self.predictions:

                points = self.to_canvas(
                    polygon["points"]
                )

                self.canvas.create_polygon(
                    *points,
                    fill="",
                    outline=COLORS[polygon["cls"]],
                    width=2,
                    dash=(8, 4),
                )

        if self.show_original.get():

            for polygon in self.original:

                self.canvas.create_polygon(
                    *self.to_canvas(
                        polygon["points"]
                    ),
                    fill="",
                    outline="#dddddd",
                    width=1,
                    dash=(3, 3),
                )

        for index, polygon in enumerate(
            self.polygons
        ):

            color = COLORS[polygon["cls"]]

            coords = self.to_canvas(
                polygon["points"]
            )

            self.canvas.create_polygon(
                *coords,
                fill="",
                outline=color,
                width=4 if index == self.selected else 2,
            )

            if self.show_vertices.get():

                for x, y in zip(
                    coords[::2],
                    coords[1::2]
                ):

                    radius = (
                        5 if index == self.selected
                        else 3
                    )

                    self.canvas.create_oval(
                        x-radius,
                        y-radius,
                        x+radius,
                        y+radius,
                        fill="white",
                        outline=color,
                        width=2,
                    )

        self.highlight_intersections()

        if self.new_points:

            coords = self.to_canvas(
                self.new_points
            )

            if len(coords) >= 4:

                self.canvas.create_line(
                    *coords,
                    fill=COLORS[
                        self.class_var.get()
                    ],
                    width=3,
                )

            for x, y in zip(
                coords[::2],
                coords[1::2]
            ):

                self.canvas.create_oval(
                    x-4,
                    y-4,
                    x+4,
                    y+4,
                    fill="yellow",
                    outline="white",
                )

    def to_canvas(self, points):

        return [
            value
            for x, y in points
            for value in [
                self.ox + x * self.w,
                self.oy + y * self.h,
            ]
        ]

    def normalize_point(self, x, y):

        return [
            float(np.clip(
                (x - self.ox) / self.w,
                0, 1
            )),
            float(np.clip(
                (y - self.oy) / self.h,
                0, 1
            )),
        ]

    def inside_image(self, event):

        return (
            self.ox <= event.x <= self.ox + self.w
            and
            self.oy <= event.y <= self.oy + self.h
        )

    def nearest_vertex(self, x, y):

        best = None
        best_distance = 13

        for pi, polygon in enumerate(
            self.polygons
        ):

            for vi, point in enumerate(
                polygon["points"]
            ):

                px, py = self.to_canvas(
                    [point]
                )

                distance = np.hypot(
                    px-x,
                    py-y
                )

                if distance < best_distance:

                    best_distance = distance
                    best = (pi, vi)

        return best

    def left_click(self, event):

        if self.drawing:

            if self.inside_image(event):

                self.new_points.append(
                    self.normalize_point(
                        event.x,
                        event.y
                    )
                )

                self.redraw()

            return

        vertex = self.nearest_vertex(
            event.x,
            event.y
        )

        if vertex is not None:

            self.snapshot()

            self.drag_point = vertex
            self.selected = vertex[0]

            self.class_var.set(
                self.polygons[
                    self.selected
                ]["cls"]
            )

            self.redraw()
            return

        if not self.inside_image(event):

            self.selected = None
            self.redraw()
            return

        point = self.normalize_point(
            event.x,
            event.y
        )

        self.selected = None

        for index in reversed(
            range(len(self.polygons))
        ):

            contour = np.array(
                self.polygons[index]["points"],
                dtype=np.float32,
            )

            inside = cv2.pointPolygonTest(
                contour,
                tuple(point),
                False,
            )

            if inside >= 0:

                self.selected = index

                self.class_var.set(
                    self.polygons[index]["cls"]
                )

                break

        self.redraw()

    def drag(self, event):

        if self.drag_point is None:
            return

        pi, vi = self.drag_point

        self.polygons[pi]["points"][vi] = (
            self.normalize_point(
                event.x,
                event.y
            )
        )

        self.changed()

    def release(self, event):

        self.drag_point = None

    def insert_vertex(self, event):

        if self.drawing:
            return "break"

        click = np.array([
            event.x,
            event.y
        ])

        best = None
        best_distance = 20

        for pi, polygon in enumerate(
            self.polygons
        ):

            points = np.array(
                self.to_canvas(
                    polygon["points"]
                )
            ).reshape(-1, 2)

            for i in range(len(points)):

                a = points[i]

                b = points[
                    (i + 1) % len(points)
                ]

                vector = b - a

                length = np.dot(
                    vector,
                    vector
                )

                if length <= 1e-12:
                    continue

                t = np.clip(
                    np.dot(click-a, vector)
                    / length,
                    0, 1
                )

                projection = a + t * vector

                distance = np.linalg.norm(
                    click - projection
                )

                if distance < best_distance:

                    best_distance = distance

                    best = (
                        pi,
                        i,
                        projection
                    )

        if best is not None:

            self.snapshot()

            pi, index, point = best

            self.polygons[pi]["points"].insert(
                index + 1,
                self.normalize_point(
                    point[0],
                    point[1]
                )
            )

            self.selected = pi

            self.changed()

        return "break"

    def remove_vertex(self, event):

        vertex = self.nearest_vertex(
            event.x,
            event.y
        )

        if vertex is None:
            return

        pi, vi = vertex

        if len(
            self.polygons[pi]["points"]
        ) <= 3:

            messagebox.showwarning(
                "Minimum vertices",
                "A polygon needs at least 3 vertices."
            )

            return

        self.snapshot()

        del self.polygons[pi]["points"][vi]

        self.selected = pi

        self.changed()

    def start_polygon(self):

        self.drawing = True
        self.new_points = []

        self.drag_point = None

        self.canvas.config(
            cursor="crosshair"
        )

    def finish_polygon(self):

        if not self.drawing:
            return

        if len(self.new_points) < 3:

            messagebox.showwarning(
                "Polygon",
                "Add at least 3 vertices."
            )

            return

        self.snapshot()

        self.polygons.append({
            "cls": self.class_var.get(),
            "points": deepcopy(
                self.new_points
            ),
        })

        self.selected = (
            len(self.polygons)-1
        )

        self.cancel_polygon()
        self.changed()

    def cancel_polygon(self):

        self.drawing = False
        self.new_points = []

        self.canvas.config(
            cursor=""
        )

        self.redraw()

    def change_class(self):

        if self.selected is None:
            return

        self.snapshot()

        self.polygons[
            self.selected
        ]["cls"] = self.class_var.get()

        self.changed()

    def delete_polygon(self):

        if self.selected is None:
            return

        if not messagebox.askyesno(
            "Delete",
            "Delete selected polygon?"
        ):
            return

        self.snapshot()

        del self.polygons[self.selected]

        self.selected = None

        self.changed()

    def undo(self):

        if not self.undo_stack:
            return

        self.redo_stack.append(
            deepcopy(self.polygons)
        )

        self.polygons = (
            self.undo_stack.pop()
        )

        self.selected = None
        self.changed()

    def redo(self):

        if not self.redo_stack:
            return

        self.undo_stack.append(
            deepcopy(self.polygons)
        )

        self.polygons = (
            self.redo_stack.pop()
        )

        self.selected = None
        self.changed()

    def restore_original(self):

        if not messagebox.askyesno(
            "Restore",
            "Restore original annotation?"
        ):
            return

        self.snapshot()

        self.polygons = deepcopy(
            self.original
        )

        self.selected = None
        self.changed()

    def wheel(self, event):

        old_zoom = self.zoom

        new_zoom = np.clip(
            self.zoom * (
                1.15 if event.delta > 0
                else 1 / 1.15
            ),
            0.5, 6.0
        )

        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()

        ratio = new_zoom / old_zoom

        self.pan_x = (
            event.x - cw/2
            - ratio * (
                event.x - cw/2 - self.pan_x
            )
        )

        self.pan_y = (
            event.y - ch/2
            - ratio * (
                event.y - ch/2 - self.pan_y
            )
        )

        self.zoom = float(new_zoom)

        self.redraw()

    def start_pan(self, event):

        self.pan_start = (
            event.x,
            event.y
        )

    def move_pan(self, event):

        if self.pan_start is None:
            return

        x, y = self.pan_start

        self.pan_x += event.x-x
        self.pan_y += event.y-y

        self.pan_start = (
            event.x,
            event.y
        )

        self.redraw()

    def reset_view(self):

        self.zoom = 1.0
        self.pan_x = 0
        self.pan_y = 0

        self.brightness.set(1.0)
        self.contrast.set(1.0)

        self.redraw()

    def toggle_prediction(self):

        if (
            self.show_prediction.get()
            and not self.prediction_loaded
        ):

            try:

                if self.model is None:

                    self.model = YOLO(
                        str(quality.WEIGHTS)
                    )

                result = self.model.predict(
                    source=self.image,
                    imgsz=640,
                    conf=0.25,
                    iou=0.7,
                    retina_masks=True,
                    device=(
                        0 if torch.cuda.is_available()
                        else "cpu"
                    ),
                    verbose=False,
                )[0]

                self.predictions = []

                if result.masks is not None:

                    classes = (
                        result.boxes.cls
                        .cpu().numpy()
                        .astype(int)
                    )

                    for cls, points in zip(
                        classes,
                        result.masks.xyn
                    ):

                        if (
                            cls in NAMES
                            and len(points) >= 3
                        ):

                            self.predictions.append({
                                "cls": int(cls),
                                "points": points.tolist(),
                            })

                self.prediction_loaded = True

            except Exception as exc:

                messagebox.showerror(
                    "Prediction error",
                    str(exc)
                )

                self.show_prediction.set(False)

        self.redraw()


    def toggle_fullscreen(self):

        current = bool(
            self.root.attributes("-fullscreen")
        )

        self.root.attributes(
            "-fullscreen",
            not current
        )


    def intersection_edges(self, points):

        points = np.asarray(
            points,
            dtype=float
        )

        n = len(points)

        problems = set()

        for i in range(n):

            a = points[i]
            b = points[(i + 1) % n]

            for j in range(i + 1, n):

                if (
                    j == i
                    or j == (i + 1) % n
                    or (j + 1) % n == i
                ):
                    continue

                c = points[j]
                d = points[(j + 1) % n]

                if quality.segments_intersect(
                    a, b, c, d
                ):

                    problems.add(i)
                    problems.add(j)

        return sorted(problems)


    def highlight_intersections(self):

        for polygon in self.polygons:

            points = polygon["points"]

            invalid_edges = (
                self.intersection_edges(points)
            )

            for index in invalid_edges:

                a = points[index]

                b = points[
                    (index + 1) % len(points)
                ]

                coords = self.to_canvas(
                    [a, b]
                )

                self.canvas.create_line(
                    *coords,
                    fill="#ffff00",
                    width=5,
                    dash=(6, 3),
                )

                for x, y in zip(
                    coords[::2],
                    coords[1::2]
                ):

                    self.canvas.create_oval(
                        x-6,
                        y-6,
                        x+6,
                        y+6,
                        outline="#ffff00",
                        width=3,
                    )


    def fix_geometry(self):

        if self.drawing:

            messagebox.showwarning(
                "Geometry",
                "Finish or cancel the new polygon first."
            )

            return

        updated = deepcopy(
            self.polygons
        )

        removed = 0

        iw, ih = self.image.size

        scale = np.array(
            [iw, ih],
            dtype=float
        )

        # Only remove consecutive duplicate or
        # almost identical vertices.
        # No convex hull or automatic shape reconstruction.

        tolerance_px = 0.25

        for polygon in updated:

            points = np.asarray(
                polygon["points"],
                dtype=float
            )

            if len(points) < 3:
                continue

            cleaned = [points[0]]

            for point in points[1:]:

                distance = np.linalg.norm(
                    (point - cleaned[-1]) * scale
                )

                if distance <= tolerance_px:

                    removed += 1

                else:

                    cleaned.append(point)

            if len(cleaned) > 3:

                closing_distance = np.linalg.norm(
                    (cleaned[0] - cleaned[-1]) * scale
                )

                if closing_distance <= tolerance_px:

                    cleaned.pop()
                    removed += 1

            if len(cleaned) >= 3:

                polygon["points"] = [
                    p.tolist()
                    for p in cleaned
                ]

        if updated != self.polygons:

            self.snapshot()

            self.polygons = updated

            self.changed()

        remaining = []

        for i, polygon in enumerate(
            self.polygons
        ):

            if self.intersection_edges(
                polygon["points"]
            ):

                remaining.append(i + 1)

        self.redraw()

        if remaining:

            messagebox.showwarning(
                "Geometry review",
                f"Duplicate vertices removed: {removed}\\n"
                f"Polygons requiring manual review: {remaining}\\n\\n"
                "Intersecting edges are highlighted in yellow."
            )

        else:

            messagebox.showinfo(
                "Geometry",
                f"Duplicate vertices removed: {removed}\\n"
                "No intersecting edges detected."
            )


    def save_with_warning(self):

        if self.drawing:

            messagebox.showwarning(
                "Unfinished polygon",
                "Finish or cancel the new polygon."
            )

            return

        issue = self.validate()

        if issue is None:

            self.save("CORRECTED")
            return

        # Do not bypass basic structural checks.

        if "self-intersection" not in issue:

            messagebox.showerror(
                "Invalid annotation",
                issue
            )

            return

        for polygon in self.polygons:

            points = np.asarray(
                polygon["points"],
                dtype=float
            )

            if (
                polygon["cls"] not in NAMES
                or len(points) < 3
                or not np.isfinite(points).all()
                or (points < 0).any()
                or (points > 1).any()
                or abs(
                    cv2.contourArea(
                        points.astype(np.float32)
                    )
                ) < 1e-6
            ):

                messagebox.showerror(
                    "Invalid annotation",
                    "Basic geometry validation failed."
                )

                return

        confirmed = messagebox.askyesno(
            "Save with warning",
            f"{issue}\\n\\n"
            "Save this annotation for later review?\\n"
            "It will be flagged and must be checked "
            "before V5 training."
        )

        if confirmed:

            self.save(
                "WARNING",
                allow_intersection=True
            )


    def validate(self):

        if not self.polygons:

            return "No anatomy polygons"

        for i, polygon in enumerate(
            self.polygons, 1
        ):

            points = np.asarray(
                polygon["points"],
                dtype=float
            )

            if polygon["cls"] not in NAMES:

                return f"Polygon {i}: invalid class"

            if len(points) < 3:

                return f"Polygon {i}: too few vertices"

            if not np.isfinite(points).all():

                return f"Polygon {i}: invalid coordinates"

            if (
                (points < 0).any()
                or (points > 1).any()
            ):

                return f"Polygon {i}: outside image"

            if quality.self_intersection(points):

                return f"Polygon {i}: self-intersection"

            area = abs(
                cv2.contourArea(
                    points.astype(np.float32)
                )
            )

            if area < 1e-6:

                return f"Polygon {i}: area too small"

        return None

    def save(
        self,
        requested_status,
        allow_intersection=False
    ):

        if self.drawing:

            messagebox.showwarning(
                "Unfinished polygon",
                "Finish or cancel the new polygon."
            )

            return

        issue = self.validate()

        if issue and not (
            allow_intersection
            and "self-intersection" in issue
        ):

            self.redraw()

            messagebox.showerror(
                "Invalid annotation",
                issue + "\\n\\n"
                "Problematic edges are highlighted in yellow."
            )

            return

        if (
            requested_status == "APPROVED"
            and self.dirty
        ):

            messagebox.showwarning(
                "Unsaved changes",
                "Use Save & Next to save corrections."
            )

            return

        before = file_hash(
            self.label_path
        )

        if self.dirty:

            write_polygons(
                self.label_path,
                self.polygons
            )

        after = file_hash(
            self.label_path
        )

        original_hash = file_hash(
            self.original_path
        )

        status = (
            "WARNING"
            if requested_status == "WARNING"
            else (
                "CORRECTED"
                if self.polygons != self.original
                else "APPROVED"
            )
        )

        entry = {
            "sha256": self.row["sha256"],
            "priority": self.row["priority"],
            "status": status,
            "geometry_warning": issue or "",
            "timestamp": datetime.now().isoformat(),
            "original_label_sha256": original_hash,
            "before_label_sha256": before,
            "after_label_sha256": after,
            "original_polygons": len(self.original),
            "final_polygons": len(self.polygons),
            "original_vertices": sum(
                len(p["points"])
                for p in self.original
            ),
            "final_vertices": sum(
                len(p["points"])
                for p in self.polygons
            ),
        }

        self.progress[
            self.row["sha256"]
        ] = entry

        temp = PROGRESS_PATH.with_suffix(".tmp")

        temp.write_text(
            json.dumps(
                self.progress,
                indent=2
            ),
            encoding="utf-8",
        )

        temp.replace(PROGRESS_PATH)

        pd.DataFrame(
            self.progress.values()
        ).to_csv(
            CHANGES_PATH,
            index=False,
            encoding="utf-8-sig",
        )

        self.initial = deepcopy(
            self.polygons
        )

        self.dirty = False

        print(
            status,
            "|",
            self.row["sha256"][:16],
            "| Reviewed:",
            len(self.progress),
            "/",
            len(self.queue),
            flush=True,
        )

        self.update_status()

        if self.index < len(self.queue)-1:

            self.index += 1
            self.load_case()

        else:

            messagebox.showinfo(
                "Review complete",
                "End of review queue."
            )

    def can_leave(self):

        if self.dirty or self.drawing:

            return messagebox.askyesno(
                "Unsaved changes",
                "Discard unsaved changes?"
            )

        return True

    def navigate(self, step):

        target = self.index + step

        if not 0 <= target < len(self.queue):
            return

        if not self.can_leave():
            return

        self.index = target
        self.load_case()

    def skip(self):

        self.navigate(1)

    def close(self):

        if self.can_leave():

            self.root.destroy()


def main():

    print("=" * 90)
    print("ANATOMY POLYGON EDITOR V1")
    print("=" * 90)

    prepare_dataset()

    queue = prepare_queue()

    print("Review images:", len(queue))

    print(
        queue["priority"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("Original dataset:", SOURCE)
    print("Refined dataset:", TARGET)

    print("Only TRAIN annotations can be edited.")

    root = tk.Tk()

    Editor(root, queue)

    root.mainloop()


if __name__ == "__main__":
    main()
