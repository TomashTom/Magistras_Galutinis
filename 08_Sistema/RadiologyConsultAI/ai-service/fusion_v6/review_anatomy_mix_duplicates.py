from __future__ import annotations

import hashlib
import json
from pathlib import Path
from collections import Counter
from datetime import datetime

import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import numpy as np
import pandas as pd

from PIL import Image, ImageTk, ImageOps

import prepare_anatomy_mix_inventory as inv


EXP = Path(__file__).resolve().parent

AUDIT = (
    EXP
    / "results/anatomy_mix_v1/candidate_audit"
)

OUT = (
    EXP
    / "results/anatomy_mix_v1/duplicate_review"
)

PAIR_PATH = (
    AUDIT / "train_candidate_duplicate_pairs.csv"
)

PROGRESS_PATH = OUT / "review_progress.json"
DECISIONS_PATH = OUT / "duplicate_decisions.csv"

STATUSES = [
    "DUPLICATE",
    "DIFFERENT",
    "UNCERTAIN",
]


def pair_id(row):

    value = (
        str(row["candidate_sha256"])
        + "|"
        + str(row["train_sha256"])
    )

    return hashlib.sha256(
        value.encode()
    ).hexdigest()


def open_image(path, expected_hash):

    path = inv.safe_path(Path(path))

    if not path.is_file():
        raise FileNotFoundError(path)

    if inv.sha256(path) != expected_hash:
        raise RuntimeError(
            f"Image hash changed: {path}"
        )

    with Image.open(path) as source:

        return ImageOps.exif_transpose(
            source
        ).convert("RGB")


def grayscale(image):

    return np.asarray(
        image.convert("L"),
        dtype=np.float32
    )


def normalize(array):

    low, high = np.percentile(
        array,
        [1, 99]
    )

    if high <= low:
        return np.zeros_like(
            array,
            dtype=np.uint8
        )

    array = (
        (array - low)
        / (high - low)
    )

    return np.clip(
        array * 255,
        0,
        255
    ).astype(np.uint8)


def compare_images(a, b):

    size = (512, 512)

    a = normalize(
        cv2.resize(
            grayscale(a),
            size
        )
    )

    b = normalize(
        cv2.resize(
            grayscale(b),
            size
        )
    )

    diff = cv2.absdiff(a, b)

    mae = float(diff.mean()) / 255

    x = a.astype(float).ravel()
    y = b.astype(float).ravel()

    if x.std() > 0 and y.std() > 0:

        correlation = float(
            np.corrcoef(x, y)[0, 1]
        )

    else:

        correlation = float("nan")

    overlay = np.zeros(
        (512, 512, 3),
        dtype=np.uint8
    )

    overlay[:, :, 0] = a
    overlay[:, :, 1] = b
    overlay[:, :, 2] = b

    return (
        Image.fromarray(diff),
        Image.fromarray(overlay),
        mae,
        correlation,
    )


class DuplicateReviewer:

    def __init__(self, root, pairs):

        self.root = root
        self.pairs = pairs

        self.index = 0

        self.progress = {}

        if PROGRESS_PATH.exists():

            self.progress = json.loads(
                PROGRESS_PATH.read_text(
                    encoding="utf-8"
                )
            )

        self.root.title(
            "Anatomy MIX - Duplicate Review"
        )

        self.root.geometry("1450x850")
        self.root.minsize(1000, 650)

        try:
            self.root.state("zoomed")
        except tk.TclError:
            pass

        self.status = tk.StringVar()
        self.info = tk.StringVar()
        self.note = tk.StringVar()

        self.mode = tk.StringVar(
            value="Difference"
        )

        self.images = []

        self.create_ui()
        self.bind_events()

        pending = [
            i
            for i, row in pairs.iterrows()
            if row["pair_id"] not in self.progress
        ]

        if pending:
            self.index = pending[0]

        self.load_case()


    def create_ui(self):

        ttk.Label(
            self.root,
            textvariable=self.status,
            font=("Segoe UI", 15, "bold"),
            padding=10,
        ).pack(fill="x")

        bottom = ttk.Frame(
            self.root,
            padding=10
        )

        bottom.pack(
            side="bottom",
            fill="x"
        )

        ttk.Label(
            bottom,
            textvariable=self.info,
            justify="left"
        ).pack(fill="x", pady=5)

        note_frame = ttk.Frame(bottom)
        note_frame.pack(fill="x", pady=5)

        ttk.Label(
            note_frame,
            text="Review note:"
        ).pack(side="left")

        ttk.Entry(
            note_frame,
            textvariable=self.note
        ).pack(
            side="left",
            fill="x",
            expand=True,
            padx=8
        )

        buttons = ttk.Frame(bottom)
        buttons.pack(fill="x")

        actions = [
            (
                "Previous [Left]",
                lambda: self.navigate(-1)
            ),
            (
                "SAME IMAGE [1]",
                lambda: self.save("DUPLICATE")
            ),
            (
                "DIFFERENT IMAGE [2]",
                lambda: self.save("DIFFERENT")
            ),
            (
                "UNCERTAIN [3]",
                lambda: self.save("UNCERTAIN")
            ),
            (
                "Next [Right]",
                lambda: self.navigate(1)
            ),
        ]

        for text, command in actions:

            ttk.Button(
                buttons,
                text=text,
                command=command,
            ).pack(
                side="left",
                fill="x",
                expand=True,
                padx=4
            )

        modes = ttk.Frame(bottom)
        modes.pack(fill="x", pady=8)

        for name in [
            "Difference",
            "Color overlay",
        ]:

            ttk.Radiobutton(
                modes,
                text=name,
                value=name,
                variable=self.mode,
                command=self.redraw,
            ).pack(side="left", padx=8)

        body = ttk.Frame(self.root)
        body.pack(fill="both", expand=True)

        self.canvases = []

        for title in [
            "VALID CANDIDATE",
            "TRAIN IMAGE",
            "COMPARISON",
        ]:

            frame = ttk.Frame(body)

            frame.pack(
                side="left",
                fill="both",
                expand=True,
                padx=4
            )

            ttk.Label(
                frame,
                text=title,
                font=("Segoe UI", 12, "bold")
            ).pack(pady=5)

            canvas = tk.Canvas(
                frame,
                background="#101010",
                highlightthickness=0
            )

            canvas.pack(
                fill="both",
                expand=True
            )

            canvas.bind(
                "<Configure>",
                lambda _: self.redraw()
            )

            self.canvases.append(canvas)


    def bind_events(self):

        def shortcut(event, callback):

            if isinstance(
                event.widget,
                (tk.Entry, ttk.Entry)
            ):
                return

            callback()

        self.root.bind(
            "1",
            lambda e: shortcut(
                e,
                lambda: self.save("DUPLICATE")
            )
        )

        self.root.bind(
            "2",
            lambda e: shortcut(
                e,
                lambda: self.save("DIFFERENT")
            )
        )

        self.root.bind(
            "3",
            lambda e: shortcut(
                e,
                lambda: self.save("UNCERTAIN")
            )
        )

        self.root.bind(
            "<Left>",
            lambda e: shortcut(
                e,
                lambda: self.navigate(-1)
            )
        )

        self.root.bind(
            "<Right>",
            lambda e: shortcut(
                e,
                lambda: self.navigate(1)
            )
        )


    def load_case(self):

        self.row = self.pairs.iloc[self.index]

        self.candidate = open_image(
            self.row["candidate_path"],
            self.row["candidate_sha256"]
        )

        self.train = open_image(
            self.row["train_path"],
            self.row["train_sha256"]
        )

        (
            self.diff,
            self.overlay,
            self.mae,
            self.correlation,
        ) = compare_images(
            self.candidate,
            self.train
        )

        entry = self.progress.get(
            self.row["pair_id"],
            {}
        )

        self.note.set(
            entry.get("note", "")
        )

        self.update_status()
        self.redraw()


    def update_status(self):

        counts = Counter(
            item["decision"]
            for item in self.progress.values()
        )

        decision = self.progress.get(
            self.row["pair_id"],
            {}
        ).get("decision", "PENDING")

        self.status.set(
            f"Pair {self.index+1}/{len(self.pairs)}"
            f" | Reviewed: {len(self.progress)}"
            f" | Duplicate: {counts['DUPLICATE']}"
            f" | Different: {counts['DIFFERENT']}"
            f" | Uncertain: {counts['UNCERTAIN']}"
            f" | Current: {decision}"
        )

        self.info.set(
            f"pHash distance: {self.row['phash_distance']}"
            f" | dHash distance: {self.row['dhash_distance']}"
            f" | Pixel correlation: {self.correlation:.5f}"
            f" | Normalized MAE: {self.mae:.5f}"
            f"\nVALID resolution: {self.candidate.size}"
            f" | TRAIN resolution: {self.train.size}"
            f"\nVALID: {Path(self.row['candidate_path']).name}"
            f"\nTRAIN: {Path(self.row['train_path']).name}"
        )


    def redraw(self):

        if not hasattr(self, "candidate"):
            return

        comparison = (
            self.diff
            if self.mode.get() == "Difference"
            else self.overlay
        )

        sources = [
            self.candidate,
            self.train,
            comparison,
        ]

        self.images = []

        for canvas, image in zip(
            self.canvases,
            sources
        ):

            canvas.delete("all")

            width = max(
                canvas.winfo_width()-10,
                20
            )

            height = max(
                canvas.winfo_height()-10,
                20
            )

            resized = ImageOps.contain(
                image,
                (width, height),
                Image.Resampling.LANCZOS
            )

            photo = ImageTk.PhotoImage(
                resized
            )

            self.images.append(photo)

            canvas.create_image(
                canvas.winfo_width()/2,
                canvas.winfo_height()/2,
                image=photo,
                anchor="center"
            )


    def save(self, decision):

        if decision not in STATUSES:
            raise RuntimeError(decision)

        entry = {
            "pair_id": self.row["pair_id"],
            "candidate_sha256": self.row["candidate_sha256"],
            "train_sha256": self.row["train_sha256"],
            "candidate_path": self.row["candidate_path"],
            "train_path": self.row["train_path"],
            "phash_distance": int(self.row["phash_distance"]),
            "dhash_distance": int(self.row["dhash_distance"]),
            "pixel_correlation": (
                self.correlation
                if np.isfinite(self.correlation)
                else None
            ),
            "normalized_mae": self.mae,
            "decision": decision,
            "note": self.note.get(),
            "timestamp": datetime.now().isoformat(),
        }

        self.progress[
            self.row["pair_id"]
        ] = entry

        temp = PROGRESS_PATH.with_suffix(".tmp")

        temp.write_text(
            json.dumps(
                self.progress,
                indent=2,
                allow_nan=False
            ),
            encoding="utf-8"
        )

        temp.replace(PROGRESS_PATH)

        pd.DataFrame(
            self.progress.values()
        ).to_csv(
            DECISIONS_PATH,
            index=False,
            encoding="utf-8-sig"
        )

        print(
            decision,
            "|",
            len(self.progress),
            "/",
            len(self.pairs),
            "| pHash:",
            entry["phash_distance"],
            "| dHash:",
            entry["dhash_distance"],
            flush=True
        )

        if self.index < len(self.pairs)-1:

            self.index += 1
            self.load_case()

        else:

            self.update_status()

            messagebox.showinfo(
                "Review complete",
                "End of review queue. "
                "Check whether all pairs are reviewed."
            )


    def navigate(self, step):

        new_index = self.index + step

        if 0 <= new_index < len(self.pairs):

            self.index = new_index
            self.load_case()


def main():

    if not PAIR_PATH.is_file():
        raise FileNotFoundError(PAIR_PATH)

    pairs = pd.read_csv(PAIR_PATH)

    pairs = pairs[
        pairs.same_pixels == False
    ].copy()

    pairs["pair_id"] = pairs.apply(
        pair_id,
        axis=1
    )

    if pairs.pair_id.duplicated().any():

        raise RuntimeError(
            "Duplicate pair identifiers"
        )

    pairs = pairs.sort_values(
        [
            "phash_distance",
            "dhash_distance",
            "candidate_sha256",
        ]
    ).reset_index(drop=True)

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 90)
    print("ANATOMY MIX DUPLICATE REVIEW")
    print("=" * 90)
    print("Pairs:", len(pairs))
    print("No images or annotations will be modified.")
    print("TEST datasets are not used.")

    root = tk.Tk()

    app = DuplicateReviewer(
        root,
        pairs
    )

    root.mainloop()

    if PROGRESS_PATH.exists():

        progress = json.loads(
            PROGRESS_PATH.read_text(
                encoding="utf-8"
            )
        )

        counts = Counter(
            item["decision"]
            for item in progress.values()
        )

        print("\nREVIEW SUMMARY")
        print("Total:", len(pairs))
        print("Reviewed:", len(progress))
        print("Pending:", len(pairs)-len(progress))

        for status in STATUSES:

            print(
                status + ":",
                counts[status]
            )

        print("RESULTS:", OUT)


if __name__ == "__main__":
    main()

