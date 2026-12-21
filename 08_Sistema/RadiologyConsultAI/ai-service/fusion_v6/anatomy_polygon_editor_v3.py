from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

import tkinter as tk

from tkinter import ttk, messagebox
from PIL import Image, ImageTk, ImageEnhance
from ultralytics import YOLO

import anatomy_polygon_editor_v2 as base
import analyze_v5_anatomy_refinement_v2 as analysis


# =====================================================
# CONFIGURATION
# =====================================================

EXP = Path(__file__).resolve().parent

SOURCE = EXP / "data/anatomy_segmentation_v5_refined"

TARGET = EXP / "data/anatomy_segmentation_v5_refined_v2"

REVIEW = EXP / "results/anatomy_v5_annotation_review_v2"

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

MODEL_PATHS = {
    "V4": analysis.MODELS["V4"],
    "V5 Original": analysis.MODELS["V5_Original"],
    "V5 Refined": analysis.MODELS["V5_Refined"],
}

MODES = [
    "V4",
    "V5 Original",
    "V5 Refined",
    "All models",
    "Majority",
    "Disagreement",
]

MODEL_DASHES = {
    "V4": (3, 5),
    "V5 Original": (9, 4),
    "V5 Refined": (14, 4, 3, 4),
}

EXPECTED_QUEUE = 60


# =====================================================
# REDIRECT V2 EDITOR TO NEW DATASET
# =====================================================

def configure_base():

    base.SOURCE = SOURCE
    base.TARGET = TARGET
    base.REVIEW = REVIEW

    base.QUEUE_PATH = QUEUE_PATH
    base.PROGRESS_PATH = PROGRESS_PATH
    base.CHANGES_PATH = CHANGES_PATH


def file_hash(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


# =====================================================
# DATASET SAFETY
# =====================================================

def prepare_dataset():

    if not SOURCE.is_dir():
        raise FileNotFoundError(SOURCE)

    if SOURCE.resolve() == TARGET.resolve():
        raise RuntimeError(
            "Source and target must be different"
        )

    configure_base()

    base.prepare_dataset()

    for folder in [
        "images/train",
        "images/val",
        "labels/train",
        "labels/val",
    ]:

        if not (TARGET / folder).is_dir():
            raise FileNotFoundError(
                TARGET / folder
            )

    train_count = len(
        list(
            (TARGET / "labels/train").glob("*.txt")
        )
    )

    val_count = len(
        list(
            (TARGET / "labels/val").glob("*.txt")
        )
    )

    if train_count != 484:

        raise RuntimeError(
            f"Unexpected TRAIN size: {train_count}"
        )

    if val_count != 66:

        raise RuntimeError(
            f"Unexpected VALID size: {val_count}"
        )

    # VALID annotations must remain identical.

    source_val = {
        p.name: file_hash(p)
        for p in (SOURCE / "labels/val").glob("*.txt")
    }

    target_val = {
        p.name: file_hash(p)
        for p in (TARGET / "labels/val").glob("*.txt")
    }

    if source_val != target_val:

        raise RuntimeError(
            "VALID annotations differ"
        )

    print("Dataset:", TARGET)
    print("TRAIN labels:", train_count)
    print("VALID labels:", val_count)
    print("VALID annotation integrity: PASSED")


# =====================================================
# REVIEW QUEUE
# =====================================================

def prepare_queue():

    if not QUEUE_PATH.is_file():
        raise FileNotFoundError(QUEUE_PATH)

    queue = pd.read_csv(QUEUE_PATH)

    required = {
        "sha256",
        "image_path",
        "annotation_path",
        "editor_rank",
        "priority",
        "score",
        "source",
        "mean_mask_iou",
        "polygon_count",
        "reasons",
        "distal_score",
        "proximal_score",
        "shaft_score",
        "selection_reason",
    }

    missing = required - set(queue.columns)

    if missing:

        raise RuntimeError(
            f"Missing queue columns: {missing}"
        )

    if len(queue) != EXPECTED_QUEUE:

        raise RuntimeError(
            f"Expected 60 cases, found {len(queue)}"
        )

    if queue.sha256.duplicated().any():

        raise RuntimeError(
            "Duplicate review cases"
        )

    # V2 expects label_path, while the V2 analysis
    # generated annotation_path.

    queue["label_path"] = queue["annotation_path"]

    queue["reasons"] = (
        queue["reasons"]
        .fillna("")
    )

    for row in queue.itertuples(index=False):

        image_path = Path(
            row.image_path
        ).resolve()

        label_path = Path(
            row.label_path
        ).resolve()

        if not image_path.is_relative_to(
            (SOURCE / "images/train").resolve()
        ):

            raise RuntimeError(
                "Non-TRAIN image blocked"
            )

        if not label_path.is_relative_to(
            (SOURCE / "labels/train").resolve()
        ):

            raise RuntimeError(
                "Non-TRAIN label blocked"
            )

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        if not label_path.is_file():
            raise FileNotFoundError(label_path)

    queue = (
        queue.sort_values("editor_rank")
        .reset_index(drop=True)
    )

    print("Review queue:", len(queue))

    print(
        queue.selection_reason
        .value_counts()
        .to_string()
    )

    return queue


# =====================================================
# FIND EXISTING V2 EDITOR CLASS
# =====================================================

def find_base_editor():

    candidates = []

    for name, obj in vars(base).items():

        if not isinstance(obj, type):
            continue

        if obj.__module__ != base.__name__:
            continue

        if all(
            hasattr(obj, method)
            for method in [
                "load_case",
                "redraw",
                "save",
                "create_ui",
                "toggle_prediction",
                "validate",
            ]
        ):

            candidates.append(obj)

    if len(candidates) != 1:

        raise RuntimeError(
            "Could not identify V2 editor class"
        )

    return candidates[0]


BaseEditor = find_base_editor()


# =====================================================
# ANATOMY POLYGON EDITOR V3
# =====================================================

class AnatomyEditorV3(BaseEditor):

    def __init__(self, root, queue):

        self.models = {}
        self.prediction_cache = {}
        self.overlay_cache = {}

        self.prediction_mode = tk.StringVar(
            master=root,
            value="V5 Refined"
        )

        self.show_anatomy = tk.BooleanVar(
            master=root,
            value=True
        )

        self.overlay_opacity = tk.DoubleVar(
            master=root,
            value=0.25
        )

        super().__init__(root, queue)

        self.root.title(
            "Anatomy Polygon Editor V3 - V5 Refined V2"
        )

        self.root.minsize(1000, 650)

        try:

            self.root.state("zoomed")

        except tk.TclError:

            pass


    # =================================================
    # INTERFACE
    # =================================================

    def create_ui(self):

        style = ttk.Style()

        style.theme_use("clam")

        style.configure(
            "TButton",
            padding=4
        )

        # Header

        header = tk.Label(
            self.root,
            textvariable=self.status,
            background="#151922",
            foreground="white",
            font=("Segoe UI", 12, "bold"),
            pady=6,
        )

        header.pack(fill="x")

        # Bottom toolbar is reserved before main body.

        bottom = ttk.Frame(
            self.root,
            padding=5
        )

        bottom.pack(
            side="bottom",
            fill="x"
        )

        toolbar1 = ttk.Frame(bottom)
        toolbar1.pack(fill="x")

        toolbar2 = ttk.Frame(bottom)
        toolbar2.pack(fill="x", pady=(4, 0))

        actions1 = [
            ("Previous", lambda: self.navigate(-1)),
            ("Undo", self.undo),
            ("Redo", self.redo),
            ("SAVE & NEXT [Ctrl+S]", lambda: self.save("CORRECTED")),
            ("Approve unchanged", lambda: self.save("APPROVED")),
            ("Next", lambda: self.navigate(1)),
        ]

        actions2 = [
            ("Fix geometry [F2]", self.fix_geometry),
            ("Save with warning", self.save_with_warning),
            ("Skip", self.skip),
            ("Reset view", self.reset_view),
            ("Fullscreen [F11]", self.toggle_fullscreen),
        ]

        for text, command in actions1:

            ttk.Button(
                toolbar1,
                text=text,
                command=command,
            ).pack(
                side="left",
                padx=3,
                expand=True,
                fill="x",
            )

        for text, command in actions2:

            ttk.Button(
                toolbar2,
                text=text,
                command=command,
            ).pack(
                side="left",
                padx=3,
                expand=True,
                fill="x",
            )

        # Main body

        body = tk.Frame(
            self.root,
            bg="#151922"
        )

        body.pack(
            fill="both",
            expand=True
        )

        # Scrollable right-side controls.

        holder = ttk.Frame(body)

        holder.pack(
            side="right",
            fill="y"
        )

        panel_canvas = tk.Canvas(
            holder,
            width=310,
            highlightthickness=0,
        )

        scrollbar = ttk.Scrollbar(
            holder,
            orient="vertical",
            command=panel_canvas.yview
        )

        panel_canvas.configure(
            yscrollcommand=scrollbar.set
        )

        scrollbar.pack(
            side="right",
            fill="y"
        )

        panel_canvas.pack(
            side="left",
            fill="both",
            expand=True
        )

        panel = ttk.Frame(
            panel_canvas,
            padding=9
        )

        window_id = panel_canvas.create_window(
            (0, 0),
            window=panel,
            anchor="nw"
        )

        def refresh_scroll(_=None):

            panel_canvas.configure(
                scrollregion=panel_canvas.bbox("all")
            )

        def resize_panel(event):

            panel_canvas.itemconfigure(
                window_id,
                width=event.width
            )

        panel.bind(
            "<Configure>",
            refresh_scroll
        )

        panel_canvas.bind(
            "<Configure>",
            resize_panel
        )

        # Main image canvas.

        self.canvas = tk.Canvas(
            body,
            background="#080a0e",
            highlightthickness=0,
        )

        self.canvas.pack(
            side="left",
            fill="both",
            expand=True,
            padx=7,
            pady=7,
        )

        # Case information

        ttk.Label(
            panel,
            text="CASE INFORMATION",
            font=("Segoe UI", 11, "bold")
        ).pack(anchor="w")

        ttk.Label(
            panel,
            textvariable=self.info,
            wraplength=275,
            justify="left"
        ).pack(
            anchor="w",
            pady=5
        )

        ttk.Separator(panel).pack(
            fill="x",
            pady=7
        )

        # Anatomy classes

        ttk.Label(
            panel,
            text="ANATOMY CLASS",
            font=("Segoe UI", 11, "bold")
        ).pack(anchor="w")

        for cls, name in NAMES.items():

            tk.Radiobutton(
                panel,
                text=name,
                variable=self.class_var,
                value=cls,
                foreground=COLORS[cls],
                font=("Segoe UI", 12, "bold"),
                bg="#eeeeee",
                selectcolor="#292929",
                anchor="w",
            ).pack(
                fill="x",
                pady=2,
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
            pady=7
        )

        # Annotation controls

        ttk.Label(
            panel,
            text="ANNOTATION DISPLAY",
            font=("Segoe UI", 11, "bold")
        ).pack(anchor="w")

        ttk.Checkbutton(
            panel,
            text="Show editable annotations",
            variable=self.show_anatomy,
            command=self.redraw,
        ).pack(anchor="w")

        ttk.Checkbutton(
            panel,
            text="Show previous annotation",
            variable=self.show_original,
            command=self.redraw,
        ).pack(anchor="w")

        ttk.Checkbutton(
            panel,
            text="Show vertices",
            variable=self.show_vertices,
            command=self.redraw,
        ).pack(anchor="w")

        self.button(
            panel,
            "Restore previous annotation",
            self.restore_original
        )

        ttk.Separator(panel).pack(
            fill="x",
            pady=7
        )

        # Model predictions

        ttk.Label(
            panel,
            text="MODEL PREDICTIONS",
            font=("Segoe UI", 11, "bold")
        ).pack(anchor="w")

        ttk.Checkbutton(
            panel,
            text="Show model prediction",
            variable=self.show_prediction,
            command=self.toggle_prediction,
        ).pack(anchor="w")

        combo = ttk.Combobox(
            panel,
            textvariable=self.prediction_mode,
            values=MODES,
            state="readonly",
        )

        combo.pack(
            fill="x",
            pady=5
        )

        combo.bind(
            "<<ComboboxSelected>>",
            lambda _: self.change_prediction_mode()
        )

        ttk.Label(
            panel,
            text=(
                "V4: short dashed contour\n"
                "V5 Original: medium dashed contour\n"
                "V5 Refined: long dashed contour\n"
                "Majority: at least 2 of 3 models\n"
                "Disagreement: yellow regions"
            ),
            justify="left",
            wraplength=275
        ).pack(anchor="w")

        ttk.Label(
            panel,
            text="Overlay opacity"
        ).pack(
            anchor="w",
            pady=(7, 0)
        )

        ttk.Scale(
            panel,
            from_=0.10,
            to=0.70,
            variable=self.overlay_opacity,
            command=lambda _: self.redraw(),
        ).pack(fill="x")

        ttk.Separator(panel).pack(
            fill="x",
            pady=7
        )

        # Brightness and contrast

        ttk.Label(
            panel,
            text="IMAGE SETTINGS",
            font=("Segoe UI", 11, "bold")
        ).pack(anchor="w")

        ttk.Label(
            panel,
            text="Brightness"
        ).pack(anchor="w")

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

        ttk.Separator(panel).pack(
            fill="x",
            pady=7
        )

        ttk.Label(
            panel,
            text=(
                "Ctrl+S: save and next\n"
                "Left drag: move vertex\n"
                "Shift+click: add vertex\n"
                "Right click: remove vertex\n"
                "Mouse wheel: zoom\n"
                "Middle drag: pan\n"
                "Ctrl+Z: undo\n"
                "Ctrl+Y: redo\n"
                "F2: fix geometry\n"
                "F11: fullscreen"
            ),
            justify="left"
        ).pack(anchor="w")


    # =================================================
    # CASE LOADING
    # =================================================

    def load_case(self):

        self.prediction_cache.clear()
        self.overlay_cache.clear()

        self.show_anatomy.set(True)

        super().load_case()


    def update_status(self):

        super().update_status()

        if not hasattr(self, "row"):
            return

        additional = (
            "\n\nZONE REVIEW SCORES"
            f"\nDistal: {float(self.row['distal_score']):.1f}"
            f"\nProximal: {float(self.row['proximal_score']):.1f}"
            f"\nShaft: {float(self.row['shaft_score']):.1f}"
            f"\nSelection: {self.row['selection_reason']}"
        )

        self.info.set(
            self.info.get() + additional
        )


    # =================================================
    # MODEL PREDICTIONS
    # =================================================

    def get_model_prediction(self, name):

        if name in self.prediction_cache:

            return self.prediction_cache[name]

        if name not in MODEL_PATHS:

            raise RuntimeError(
                f"Unknown model: {name}"
            )

        if name not in self.models:

            path = MODEL_PATHS[name]

            if not path.is_file():
                raise FileNotFoundError(path)

            print("Loading model:", name)

            model = YOLO(str(path))

            names = {
                int(k): str(v)
                for k, v in model.names.items()
            }

            if names != NAMES:

                raise RuntimeError(
                    f"Model classes differ: {name}"
                )

            self.models[name] = model

        model = self.models[name]

        result = model.predict(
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

        iw, ih = self.image.size

        masks = {
            cls: np.zeros(
                (ih, iw),
                dtype=bool
            )
            for cls in NAMES
        }

        polygons = []

        if result.masks is not None:

            classes = (
                result.boxes.cls
                .cpu()
                .numpy()
                .astype(int)
            )

            raw_masks = (
                result.masks.data
                .cpu()
                .numpy()
            )

            for cls, points, mask in zip(
                classes,
                result.masks.xyn,
                raw_masks
            ):

                cls = int(cls)

                if cls not in NAMES:
                    continue

                if len(points) >= 3:

                    polygons.append({
                        "cls": cls,
                        "points": points.tolist(),
                    })

                if mask.shape != (ih, iw):

                    mask = cv2.resize(
                        mask.astype(np.float32),
                        (iw, ih),
                        interpolation=cv2.INTER_NEAREST
                    )

                masks[cls] |= mask > 0.5

        payload = {
            "polygons": polygons,
            "masks": masks,
        }

        self.prediction_cache[name] = payload

        return payload


    def toggle_prediction(self):

        if not self.show_prediction.get():

            self.redraw()
            return

        try:

            mode = self.prediction_mode.get()

            required = (
                list(MODEL_PATHS)
                if mode in [
                    "All models",
                    "Majority",
                    "Disagreement"
                ]
                else [mode]
            )

            self.root.configure(
                cursor="watch"
            )

            self.root.update_idletasks()

            for name in required:

                self.get_model_prediction(name)

            self.prediction_loaded = True

        except Exception as exc:

            messagebox.showerror(
                "Prediction error",
                str(exc)
            )

            self.show_prediction.set(False)

        finally:

            self.root.configure(
                cursor=""
            )

        self.redraw()


    def change_prediction_mode(self):

        if self.show_prediction.get():

            self.toggle_prediction()

        else:

            self.redraw()


    # =================================================
    # MASK OVERLAYS
    # =================================================

    def make_overlay(self, mode):

        if mode in self.overlay_cache:

            return self.overlay_cache[mode]

        if not all(
            name in self.prediction_cache
            for name in MODEL_PATHS
        ):

            return None

        iw, ih = self.image.size

        overlay = np.zeros(
            (ih, iw, 4),
            dtype=np.uint8
        )

        colors = {
            0: (54, 154, 255),
            1: (255, 69, 69),
            2: (69, 232, 117),
        }

        if mode == "Disagreement":

            disagreement = np.zeros(
                (ih, iw),
                dtype=bool
            )

        for cls in NAMES:

            votes = np.sum(
                np.stack([
                    self.prediction_cache[name]["masks"][cls]
                    for name in MODEL_PATHS
                ]),
                axis=0,
            )

            if mode == "Majority":

                selected = votes >= 2

                overlay[selected, :3] = colors[cls]
                overlay[selected, 3] = 255

            elif mode == "Disagreement":

                disagreement |= (
                    (votes > 0)
                    & (votes < 3)
                )

        if mode == "Disagreement":

            overlay[disagreement, :3] = (
                255, 220, 0
            )

            overlay[disagreement, 3] = 255

        result = Image.fromarray(
            overlay
        )

        self.overlay_cache[mode] = result

        return result


    def draw_prediction_contours(self):

        if not self.show_prediction.get():
            return

        mode = self.prediction_mode.get()

        if mode in [
            "Majority",
            "Disagreement"
        ]:

            return

        names = (
            list(MODEL_PATHS)
            if mode == "All models"
            else [mode]
        )

        for name in names:

            if name not in self.prediction_cache:

                continue

            for polygon in (
                self.prediction_cache[name]["polygons"]
            ):

                coords = self.to_canvas(
                    polygon["points"]
                )

                self.canvas.create_polygon(
                    *coords,
                    fill="",
                    outline=COLORS[polygon["cls"]],
                    width=2,
                    dash=MODEL_DASHES[name],
                )


    # =================================================
    # DRAW IMAGE AND ANNOTATIONS
    # =================================================

    def redraw(self):

        if not hasattr(self, "image"):
            return

        if not hasattr(self, "canvas"):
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

        # Majority and disagreement overlay.

        if self.show_prediction.get():

            mode = self.prediction_mode.get()

            if mode in [
                "Majority",
                "Disagreement"
            ]:

                overlay = self.make_overlay(
                    mode
                )

                if overlay is not None:

                    overlay = overlay.copy()

                    alpha = overlay.getchannel("A")

                    opacity = (
                        self.overlay_opacity.get()
                    )

                    alpha = alpha.point(
                        lambda value:
                            int(value * opacity)
                    )

                    overlay.putalpha(alpha)

                    img = Image.alpha_composite(
                        img.convert("RGBA"),
                        overlay,
                    ).convert("RGB")

        # Crop to visible canvas before rendering.
        # Avoid creating extremely large images when zoomed.

        left = max(
            0,
            int(np.floor(-self.ox))
        )

        top = max(
            0,
            int(np.floor(-self.oy))
        )

        right = min(
            self.w,
            int(np.ceil(cw - self.ox))
        )

        bottom = min(
            self.h,
            int(np.ceil(ch - self.oy))
        )

        if right > left and bottom > top:

            source_box = (
                left * iw / self.w,
                top * ih / self.h,
                right * iw / self.w,
                bottom * ih / self.h,
            )

            img = img.resize(
                (
                    right - left,
                    bottom - top
                ),
                resample=Image.Resampling.BILINEAR,
                box=source_box,
            )

            self.tk_image = ImageTk.PhotoImage(
                img
            )

            self.canvas.create_image(
                self.ox + left,
                self.oy + top,
                image=self.tk_image,
                anchor="nw",
            )

        # Model contours.

        self.draw_prediction_contours()

        # Previous V5 Refined annotations.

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

        # Editable annotation polygons.

        if self.show_anatomy.get():

            for index, polygon in enumerate(
                self.polygons
            ):

                color = COLORS[
                    polygon["cls"]
                ]

                coords = self.to_canvas(
                    polygon["points"]
                )

                self.canvas.create_polygon(
                    *coords,
                    fill="",
                    outline=color,
                    width=(
                        4 if index == self.selected
                        else 2
                    ),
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

            # Inherited V2 geometry highlighting.

            self.highlight_intersections()

        # Unfinished new polygon.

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


    # =================================================
    # PREVENT EDITING HIDDEN POLYGONS
    # =================================================

    def left_click(self, event):

        if not self.show_anatomy.get():
            return

        return super().left_click(event)


    def insert_vertex(self, event):

        if not self.show_anatomy.get():
            return

        return super().insert_vertex(event)


    def remove_vertex(self, event):

        if not self.show_anatomy.get():
            return

        return super().remove_vertex(event)


    def drag(self, event):

        if not self.show_anatomy.get():
            return

        return super().drag(event)


# =====================================================
# MAIN
# =====================================================

def main():

    print("=" * 90)
    print("ANATOMY POLYGON EDITOR V3")
    print("=" * 90)

    configure_base()

    queue = prepare_queue()

    for name, path in MODEL_PATHS.items():

        if not path.is_file():
            raise FileNotFoundError(path)

        print(
            name,
            "| checkpoint verified"
        )

    # Verify checkpoint hashes from previous analysis.

    summary_path = REVIEW / "quality_summary.json"

    summary = json.loads(
        summary_path.read_text(
            encoding="utf-8"
        )
    )

    expected_hashes = summary[
        "model_checkpoint_sha256"
    ]

    for name, path in MODEL_PATHS.items():

        key = name.replace(" ", "_")

        actual = file_hash(path)

        if actual != expected_hashes[key]:

            raise RuntimeError(
                f"Checkpoint changed: {name}"
            )

    print("Model checkpoint integrity: PASSED")

    prepare_dataset()

    print()
    print("SOURCE:", SOURCE)
    print("TARGET:", TARGET)
    print("REVIEW:", REVIEW)

    print()
    print("Original V5 preserved.")
    print("First refined V5 preserved.")
    print("Existing trained models preserved.")
    print("60 new TRAIN review cases.")
    print("VALID and TEST will not be edited.")
    print("=" * 90)

    root = tk.Tk()

    editor = AnatomyEditorV3(
        root,
        queue
    )

    root.mainloop()


if __name__ == "__main__":
    main()

