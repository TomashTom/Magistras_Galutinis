import json
import hashlib
import tkinter as tk

from pathlib import Path
from tkinter import ttk, messagebox
from collections import defaultdict
from datetime import datetime

import pandas as pd

from PIL import Image, ImageOps, ImageTk, ImageEnhance

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/detector_mix_v1"
OUT = ROOT / "protected_visual_audit_final"
CLS = EXP / "results/classifier_mix_v1"

DECISIONS = OUT / "protected_manual_duplicate_decisions.json"

queue = pd.read_csv(
    OUT / "unresolved_protected_pairs.csv",
    dtype=str
).fillna("")

queue["ssim_numeric"] = pd.to_numeric(
    queue.ssim_512,
    errors="coerce"
)

queue = queue.sort_values(
    "ssim_numeric",
    ascending=False
).reset_index(drop=True)

assert len(queue) == 28
assert queue.final_pair_id.is_unique

membership = pd.read_csv(
    ROOT / "annotation_registry/detector_membership_with_reviewed_annotations.csv",
    usecols=["sha256", "image_path"],
    dtype=str
).fillna("")

detector_fp = pd.read_csv(
    ROOT / "image_identities/detector_image_fingerprints.csv",
    dtype=str
).fillna("")

protected_fp = pd.read_csv(
    ROOT / "protected_fingerprints/protected_image_fingerprints.csv",
    dtype=str
).fillna("")

classifier_fp = pd.read_csv(
    CLS / "image_fingerprints/image_fingerprints.csv",
    dtype=str
).fillna("")

paths = defaultdict(set)

for frame in [
    membership,
    detector_fp,
    protected_fp
]:

    for row in frame.itertuples(index=False):

        if row.image_path:
            paths[row.sha256].add(
                row.image_path
            )

for row in classifier_fp.itertuples(index=False):

    if (
        row.status == "VERIFIED"
        and row.expected_sha256 == row.actual_sha256
    ):

        paths[row.expected_sha256].add(
            row.image_path
        )

decisions = (
    json.loads(
        DECISIONS.read_text(
            encoding="utf-8"
        )
    )
    if DECISIONS.exists()
    else {}
)

verified_paths = {}


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()


def resolve_verified(digest):

    if digest in verified_paths:
        return verified_paths[digest]

    for reference in sorted(paths[digest]):

        path = Path(reference)

        candidates = (
            [path] if path.is_absolute()
            else [MAIN / path, EXP / path]
        )

        for candidate in candidates:

            candidate = candidate.resolve()

            if not candidate.is_relative_to(
                MAIN.resolve()
            ):
                continue

            if (
                candidate.is_file()
                and sha256_file(candidate) == digest
            ):

                verified_paths[digest] = candidate

                return candidate

    raise RuntimeError(
        f"No verified image for {digest}"
    )


def load_image(digest):

    path = resolve_verified(digest)

    with Image.open(path) as im:

        return ImageOps.exif_transpose(
            im
        ).convert("RGB")


def save():

    temp = DECISIONS.with_suffix(".tmp")

    temp.write_text(
        json.dumps(decisions, indent=2),
        encoding="utf-8"
    )

    temp.replace(DECISIONS)

    rows = []

    for row in queue.itertuples(index=False):

        item = decisions.get(
            row.final_pair_id, {}
        )

        rows.append({
            "final_pair_id": row.final_pair_id,
            "previous_pair_id": row.previous_pair_id,

            "sha256_a": row.sha256_a,
            "sha256_b": row.sha256_b,

            "phash_distance": row.phash_distance,
            "dhash_distance": row.dhash_distance,

            "ssim_512": row.ssim_512,
            "mae_512": row.mae_512,
            "ncc_512": row.ncc_512,

            "decision": item.get(
                "decision", "PENDING"
            ),

            "reviewed_at": item.get(
                "reviewed_at", ""
            )
        })

    df = pd.DataFrame(rows)

    df.to_csv(
        OUT / "protected_manual_duplicate_decisions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary = {
        "total_pairs": len(queue),

        "reviewed_pairs": int(
            (df.decision != "PENDING").sum()
        ),

        "duplicate": int(
            (df.decision == "DUPLICATE").sum()
        ),

        "different": int(
            (df.decision == "DIFFERENT").sum()
        ),

        "uncertain": int(
            (df.decision == "UNCERTAIN").sum()
        ),

        "pending": int(
            (df.decision == "PENDING").sum()
        ),

        "protected_images_displayed_for_identity_audit":
            True,

        "test_labels_displayed": False,

        "bbox_annotations_displayed": False,

        "model_predictions_displayed": False,

        "test_metrics_computed": False,

        "test_datasets_modified": False,

        "original_files_modified": False
    }

    (OUT / "protected_manual_review_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )


class Reviewer:

    def __init__(self, root):

        self.root = root

        root.title(
            "Detector MIX - Protected Image Identity Audit"
        )

        root.geometry("1550x950")
        root.minsize(1000, 650)

        try:
            root.state("zoomed")
        except Exception:
            pass

        self.index = 0

        for i, row in queue.iterrows():

            if row.final_pair_id not in decisions:

                self.index = i
                break

        self.images = []
        self.photos = []

        self.zoom = 1.0

        self.offset_x = 0.0
        self.offset_y = 0.0

        self.pan_start = None

        self.overlay = False
        self.alpha = tk.DoubleVar(value=0.5)

        self.brightness = tk.DoubleVar(value=1.0)
        self.contrast = tk.DoubleVar(value=1.0)

        self.header = ttk.Label(
            root,
            font=("Segoe UI", 14, "bold")
        )

        self.header.pack(pady=8)

        self.info = ttk.Label(
            root,
            font=("Segoe UI", 11)
        )

        self.info.pack(pady=4)

        self.body = ttk.Frame(root)

        self.body.pack(
            fill="both",
            expand=True,
            padx=10
        )

        self.frames = []
        self.panels = []

        for side in ["A", "B"]:

            frame = ttk.LabelFrame(
                self.body,
                text=f"Image {side}"
            )

            frame.pack(
                side="left",
                fill="both",
                expand=True,
                padx=4
            )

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
                lambda e: self.render()
            )

            canvas.bind(
                "<MouseWheel>",
                self.wheel
            )

            canvas.bind(
                "<ButtonPress-3>",
                self.start_pan
            )

            canvas.bind(
                "<B3-Motion>",
                self.move_pan
            )

            self.frames.append(frame)
            self.panels.append(canvas)

        sliders = ttk.Frame(root)

        sliders.pack(
            fill="x",
            padx=20,
            pady=6
        )

        for label, variable, minimum, maximum in [
            ("Overlay", self.alpha, 0.0, 1.0),
            ("Brightness", self.brightness, 0.5, 2.0),
            ("Contrast", self.contrast, 0.5, 2.0)
        ]:

            ttk.Label(
                sliders,
                text=label
            ).pack(
                side="left",
                padx=5
            )

            ttk.Scale(
                sliders,
                from_=minimum,
                to=maximum,
                variable=variable,
                command=lambda e: self.render(),
                length=150
            ).pack(
                side="left",
                padx=5
            )

        controls = ttk.Frame(root)

        controls.pack(pady=10)

        buttons = [
            (
                "D - SAME IMAGE",
                lambda: self.decide("DUPLICATE")
            ),

            (
                "N - DIFFERENT",
                lambda: self.decide("DIFFERENT")
            ),

            (
                "U - UNCERTAIN",
                lambda: self.decide("UNCERTAIN")
            ),

            (
                "O - Overlay",
                self.toggle_overlay
            ),

            (
                "F - Reset view",
                self.reset_view
            ),

            (
                "Previous",
                lambda: self.navigate(-1)
            ),

            (
                "Next",
                lambda: self.navigate(1)
            )
        ]

        for text, command in buttons:

            ttk.Button(
                controls,
                text=text,
                command=command
            ).pack(
                side="left",
                padx=5
            )

        self.status = ttk.Label(
            root,
            padding=8
        )

        self.status.pack(fill="x")

        bindings = {
            "d": lambda: self.decide("DUPLICATE"),
            "n": lambda: self.decide("DIFFERENT"),
            "u": lambda: self.decide("UNCERTAIN"),
            "o": self.toggle_overlay,
            "f": self.reset_view,
            "space": self.switch_overlay,
            "Left": lambda: self.navigate(-1),
            "Right": lambda: self.navigate(1)
        }

        for key, command in bindings.items():

            root.bind(
                f"<{key}>",
                lambda e, fn=command: fn()
            )

        self.load()

    def load(self):

        self.row = queue.iloc[self.index]

        self.images = [
            load_image(self.row.sha256_a),
            load_image(self.row.sha256_b)
        ]

        self.zoom = 1.0
        self.offset_x = 0.0
        self.offset_y = 0.0

        self.alpha.set(0.5)
        self.brightness.set(1.0)
        self.contrast.set(1.0)

        current = decisions.get(
            self.row.final_pair_id,
            {}
        ).get("decision", "PENDING")

        self.header.configure(
            text=(
                f"{self.row.final_pair_id} | "
                f"Pair {self.index + 1}/{len(queue)} | "
                f"Reviewed {len(decisions)}/{len(queue)}"
            )
        )

        self.info.configure(
            text=(
                f"A: {self.images[0].size} | "
                f"B: {self.images[1].size} | "
                f"Decision: {current}"
            )
        )

        self.status.configure(
            text=(
                "Identity review only | "
                "Mouse wheel: zoom | Right drag: pan"
            )
        )

        self.render()

    def enhanced(self, image):

        image = ImageEnhance.Brightness(
            image
        ).enhance(
            self.brightness.get()
        )

        image = ImageEnhance.Contrast(
            image
        ).enhance(
            self.contrast.get()
        )

        return image

    def render(self):

        if not self.images:
            return

        self.photos = []

        if self.overlay:

            a = self.images[0]
            b = self.images[1]

            # Display transformation only.
            # Original image files remain unchanged.

            target = (
                max(a.width, b.width),
                max(a.height, b.height)
            )

            a = a.resize(
                target,
                Image.Resampling.LANCZOS
            )

            b = b.resize(
                target,
                Image.Resampling.LANCZOS
            )

            blended = Image.blend(
                a, b,
                self.alpha.get()
            )

            images = [blended]

            panels = [self.panels[0]]

        else:

            images = self.images
            panels = self.panels

        for canvas, image in zip(
            panels, images
        ):

            cw = max(
                1, canvas.winfo_width()
            )

            ch = max(
                1, canvas.winfo_height()
            )

            scale = min(
                cw / image.width,
                ch / image.height
            ) * self.zoom

            dw = max(
                1, round(image.width * scale)
            )

            dh = max(
                1, round(image.height * scale)
            )

            display = image.resize(
                (dw, dh),
                Image.Resampling.BILINEAR
            )

            display = self.enhanced(display)

            photo = ImageTk.PhotoImage(
                display
            )

            self.photos.append(photo)

            canvas.delete("all")

            canvas.create_image(
                cw / 2 + self.offset_x,
                ch / 2 + self.offset_y,
                image=photo,
                anchor="center"
            )

    def toggle_overlay(self):

        self.overlay = not self.overlay

        if self.overlay:

            self.frames[1].pack_forget()

            self.frames[0].configure(
                text="Overlay A / B"
            )

        else:

            self.frames[0].configure(
                text="Image A"
            )

            self.frames[1].pack(
                side="left",
                fill="both",
                expand=True,
                padx=4
            )

        self.root.update_idletasks()
        self.render()

    def switch_overlay(self):

        if not self.overlay:
            self.toggle_overlay()

        self.alpha.set(
            0.0 if self.alpha.get() >= 0.5
            else 1.0
        )

        self.render()

    def wheel(self, event):

        factor = (
            1.15 if event.delta > 0
            else 1 / 1.15
        )

        self.zoom = min(
            3.0,
            max(
                0.5,
                self.zoom * factor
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

    def reset_view(self):

        self.zoom = 1.0
        self.offset_x = 0.0
        self.offset_y = 0.0

        self.alpha.set(0.5)
        self.brightness.set(1.0)
        self.contrast.set(1.0)

        self.render()

    def decide(self, decision):

        decisions[self.row.final_pair_id] = {
            "decision": decision,
            "reviewed_at":
                datetime.now().isoformat()
        }

        save()

        for i in range(len(queue)):

            if (
                queue.iloc[i].final_pair_id
                not in decisions
            ):

                self.index = i
                self.load()

                return

        self.load()

        messagebox.showinfo(
            "Completed",
            "All pairs reviewed. Results saved."
        )

    def navigate(self, direction):

        target = self.index + direction

        if 0 <= target < len(queue):

            self.index = target
            self.load()


print("=" * 75)
print("DETECTOR MIX - PROTECTED MANUAL IDENTITY AUDIT")
print("=" * 75)

print("Total pairs:", len(queue))
print("Previously reviewed:", len(decisions))

root = tk.Tk()

app = Reviewer(root)

root.mainloop()

save()

print("\nFINAL SUMMARY")

print(
    (
        OUT / "protected_manual_review_summary.json"
    ).read_text(
        encoding="utf-8"
    )
)

print("\nRESULTS:", OUT)

