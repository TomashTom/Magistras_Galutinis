import json
import hashlib
import tkinter as tk

from pathlib import Path
from tkinter import ttk, messagebox
from datetime import datetime

import pandas as pd

from PIL import Image, ImageOps, ImageTk

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/detector_mix_v1"
OUT = ROOT / "visual_duplicate_audit"

queue = pd.read_csv(
    OUT / "manual_review_queue.csv",
    dtype=str
).fillna("")

identities = pd.read_csv(
    ROOT / "image_identities/detector_image_identity_registry.csv",
    dtype=str
).fillna("")

protected = pd.read_csv(
    EXP / "results/classifier_mix_v1/optimization_validation/protected_test_identities.csv",
    dtype=str
).fillna("")

assert len(queue) == 3

blocked = set(
    identities.loc[
        identities.blocked_from_optimization.str.lower()
        == "true", "sha256"
    ]
) | set(protected.sha256)

DECISIONS = OUT / "manual_duplicate_decisions.json"

decisions = (
    json.loads(DECISIONS.read_text(encoding="utf-8"))
    if DECISIONS.exists()
    else {}
)

def sha256_file(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

def verified_image(path, digest):

    assert digest not in blocked

    path = Path(path).resolve()

    assert path.is_relative_to(MAIN.resolve())

    assert not any(
        "locked" in part.lower()
        or "holdout" in part.lower()
        or part.lower() == "test"
        or part.lower().startswith("test_")
        for part in path.relative_to(MAIN).parts
    )

    assert path.is_file()
    assert sha256_file(path) == digest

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

        item = decisions.get(row.pair_id, {})

        rows.append({
            "pair_id": row.pair_id,
            "sha256_a": row.sha256_a,
            "sha256_b": row.sha256_b,
            "phash_distance": row.phash_distance,
            "dhash_distance": row.dhash_distance,
            "decision": item.get("decision", "PENDING"),
            "reviewed_at": item.get("reviewed_at", "")
        })

    df = pd.DataFrame(rows)

    df.to_csv(
        OUT / "manual_duplicate_decisions.csv",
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

        "protected_test_images_opened": False,
        "original_files_modified": False
    }

    (OUT / "manual_duplicate_review_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

class Reviewer:

    def __init__(self, root):

        self.root = root

        root.title("Detector MIX - Visual Duplicate Review")
        root.geometry("1500x900")

        self.index = 0

        for i, row in queue.iterrows():
            if row.pair_id not in decisions:
                self.index = i
                break

        self.header = ttk.Label(
            root,
            font=("Segoe UI", 13, "bold")
        )

        self.header.pack(pady=8)

        self.info = ttk.Label(
            root,
            font=("Segoe UI", 11)
        )

        self.info.pack(pady=5)

        body = ttk.Frame(root)

        body.pack(
            fill="both",
            expand=True,
            padx=10
        )

        self.panels = []
        self.photos = []

        for side in ["A", "B"]:

            frame = ttk.LabelFrame(
                body,
                text=f"Image {side}"
            )

            frame.pack(
                side="left",
                fill="both",
                expand=True,
                padx=5
            )

            canvas = tk.Canvas(
                frame,
                background="#151515",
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

            self.panels.append(canvas)

        controls = ttk.Frame(root)

        controls.pack(pady=12)

        for text, value in [
            ("D - DUPLICATE", "DUPLICATE"),
            ("N - DIFFERENT", "DIFFERENT"),
            ("U - UNCERTAIN", "UNCERTAIN")
        ]:

            ttk.Button(
                controls,
                text=text,
                command=lambda v=value: self.decide(v)
            ).pack(
                side="left",
                padx=8
            )

        ttk.Button(
            controls,
            text="Previous",
            command=lambda: self.navigate(-1)
        ).pack(side="left", padx=8)

        ttk.Button(
            controls,
            text="Next",
            command=lambda: self.navigate(1)
        ).pack(side="left", padx=8)

        root.bind(
            "<d>",
            lambda e: self.decide("DUPLICATE")
        )

        root.bind(
            "<n>",
            lambda e: self.decide("DIFFERENT")
        )

        root.bind(
            "<u>",
            lambda e: self.decide("UNCERTAIN")
        )

        root.bind(
            "<Left>",
            lambda e: self.navigate(-1)
        )

        root.bind(
            "<Right>",
            lambda e: self.navigate(1)
        )

        self.images = []

        self.load()

    def load(self):

        row = queue.iloc[self.index]

        self.images = [
            verified_image(
                row.image_a,
                row.sha256_a
            ),

            verified_image(
                row.image_b,
                row.sha256_b
            )
        ]

        current = decisions.get(
            row.pair_id, {}
        ).get("decision", "PENDING")

        self.header.configure(
            text=(
                f"{row.pair_id} | "
                f"Pair {self.index + 1}/{len(queue)} | "
                f"Reviewed {len(decisions)}/{len(queue)}"
            )
        )

        self.info.configure(
            text=(
                f"pHash: {row.phash_distance} | "
                f"dHash: {row.dhash_distance} | "
                f"Status: {current}"
            )
        )

        self.render()

    def render(self):

        if not getattr(self, "images", None):
            return

        self.photos = []

        for canvas, image in zip(
            self.panels, self.images
        ):

            w = max(1, canvas.winfo_width())
            h = max(1, canvas.winfo_height())

            display = ImageOps.contain(
                image,
                (w, h),
                Image.Resampling.LANCZOS
            )

            photo = ImageTk.PhotoImage(
                display
            )

            self.photos.append(photo)

            canvas.delete("all")

            canvas.create_image(
                w / 2,
                h / 2,
                anchor="center",
                image=photo
            )

    def decide(self, decision):

        row = queue.iloc[self.index]

        decisions[row.pair_id] = {
            "decision": decision,
            "reviewed_at": datetime.now().isoformat()
        }

        save()

        for i in range(len(queue)):

            if queue.iloc[i].pair_id not in decisions:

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
print("DETECTOR MIX - MANUAL DUPLICATE REVIEW")
print("=" * 75)

print("Pairs:", len(queue))

root = tk.Tk()

app = Reviewer(root)

root.mainloop()

save()

print("\nFINAL SUMMARY")

print(
    (OUT / "manual_duplicate_review_summary.json")
    .read_text(encoding="utf-8")
)

