import json
import hashlib
import tkinter as tk

from tkinter import ttk, messagebox
from pathlib import Path
from datetime import datetime

import pandas as pd

from PIL import Image, ImageOps, ImageTk

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/classifier_mix_v1"

QUEUE = (
    ROOT / "visual_duplicate_audit/"
    "visual_duplicate_review_queue.csv"
)

OUT = ROOT / "duplicate_review"
OUT.mkdir(parents=True, exist_ok=True)

PROGRESS = OUT / "review_progress.json"
DECISIONS = OUT / "duplicate_decisions.csv"

df = pd.read_csv(QUEUE).fillna("")

assert df.pair_id.is_unique

queue_hash = hashlib.sha256(
    QUEUE.read_bytes()
).hexdigest()

if PROGRESS.exists():

    saved = json.loads(
        PROGRESS.read_text(encoding="utf-8-sig")
    )

    assert saved["queue_sha256"] == queue_hash, (
        "Review queue has changed."
    )

    decisions = saved["decisions"]

else:

    decisions = {}


def safe_image(path):

    p = Path(path).resolve()

    if not p.is_relative_to(MAIN.resolve()):
        raise RuntimeError(f"Outside project: {p}")

    for part in p.parts:

        s = part.lower()

        if (
            "locked" in s
            or "holdout" in s
            or "test50" in s
            or "test212" in s
            or "test515" in s
            or "test400" in s
            or s.startswith("test_")
            or s == "secondary_evaluation"
        ):
            raise RuntimeError(f"Protected path: {p}")

    return p


def label_name(value):

    value = str(value).strip()

    if value == "1":
        return "FRACTURE"

    if value == "0":
        return "NO FRACTURE"

    return value


def save():

    payload = {
        "queue_sha256": queue_hash,
        "decisions": decisions
    }

    tmp = PROGRESS.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    tmp.replace(PROGRESS)

    records = []

    for row in df.to_dict("records"):

        info = decisions.get(
            row["pair_id"], {}
        )

        row["decision"] = info.get(
            "decision", "PENDING"
        )

        row["note"] = info.get("note", "")

        row["timestamp"] = info.get(
            "timestamp", ""
        )

        records.append(row)

    pd.DataFrame(records).to_csv(
        DECISIONS,
        index=False,
        encoding="utf-8-sig"
    )


class Reviewer:

    def __init__(self, root):

        self.root = root
        self.index = 0

        root.title(
            "Classifier MIX - Duplicate Review"
        )

        root.configure(bg="#151515")

        try:
            root.state("zoomed")
        except tk.TclError:
            root.geometry("1400x850")

        pending = [
            i for i, row in df.iterrows()
            if decisions.get(
                row.pair_id, {}
            ).get("decision") not in {
                "DUPLICATE",
                "DIFFERENT",
                "UNCERTAIN"
            }
        ]

        if pending:
            self.index = pending[0]

        self.header = tk.Label(
            root,
            bg="#151515",
            fg="white",
            font=("Segoe UI", 19, "bold")
        )

        self.header.pack(pady=(10, 4))

        self.progress = ttk.Progressbar(
            root,
            maximum=len(df),
            mode="determinate"
        )

        self.progress.pack(
            fill="x",
            padx=30,
            pady=5
        )

        self.info = tk.Label(
            root,
            bg="#151515",
            fg="#dddddd",
            font=("Segoe UI", 11),
            justify="center",
            wraplength=1250
        )

        self.info.pack(pady=5)

        self.images_frame = tk.Frame(
            root,
            bg="#151515"
        )

        self.images_frame.pack(
            fill="both",
            expand=True,
            padx=15
        )

        self.images_frame.columnconfigure(
            0, weight=1
        )

        self.images_frame.columnconfigure(
            1, weight=1
        )

        self.images_frame.rowconfigure(
            1, weight=1
        )

        self.title_a = tk.Label(
            self.images_frame,
            bg="#151515",
            fg="white",
            font=("Segoe UI", 13, "bold")
        )

        self.title_b = tk.Label(
            self.images_frame,
            bg="#151515",
            fg="white",
            font=("Segoe UI", 13, "bold")
        )

        self.title_a.grid(
            row=0, column=0, pady=4
        )

        self.title_b.grid(
            row=0, column=1, pady=4
        )

        self.panel_a = tk.Label(
            self.images_frame,
            bg="black"
        )

        self.panel_b = tk.Label(
            self.images_frame,
            bg="black"
        )

        self.panel_a.grid(
            row=1, column=0,
            sticky="nsew", padx=5
        )

        self.panel_b.grid(
            row=1, column=1,
            sticky="nsew", padx=5
        )

        self.status = tk.Label(
            root,
            bg="#151515",
            fg="#ffd166",
            font=("Segoe UI", 12, "bold")
        )

        self.status.pack(pady=4)

        note_frame = tk.Frame(
            root, bg="#151515"
        )

        note_frame.pack(
            fill="x",
            padx=30,
            pady=3
        )

        tk.Label(
            note_frame,
            text="Optional note:",
            bg="#151515",
            fg="white"
        ).pack(side="left")

        self.note = tk.Entry(
            note_frame,
            font=("Segoe UI", 11)
        )

        self.note.pack(
            side="left",
            fill="x",
            expand=True,
            padx=8
        )

        buttons = tk.Frame(
            root, bg="#151515"
        )

        buttons.pack(pady=10)

        for text, color, callback in [

            (
                "< Previous",
                "#555555",
                lambda: self.move(-1)
            ),

            (
                "D - DUPLICATE",
                "#b33939",
                lambda: self.decide("DUPLICATE")
            ),

            (
                "S - DIFFERENT",
                "#287846",
                lambda: self.decide("DIFFERENT")
            ),

            (
                "U - UNCERTAIN",
                "#a87920",
                lambda: self.decide("UNCERTAIN")
            ),

            (
                "Next >",
                "#555555",
                lambda: self.move(1)
            )
        ]:

            tk.Button(
                buttons,
                text=text,
                bg=color,
                fg="white",
                font=("Segoe UI", 11, "bold"),
                padx=13,
                pady=9,
                command=callback
            ).pack(side="left", padx=5)

        root.bind(
            "<KeyPress>",
            self.keyboard
        )

        root.protocol(
            "WM_DELETE_WINDOW",
            self.close
        )

        root.update_idletasks()

        self.show()


    def keyboard(self, event):

        if event.keysym == "Escape":
            self.close()
            return

        if isinstance(event.widget, tk.Entry):
            return

        key = event.keysym.lower()

        if key == "d":
            self.decide("DUPLICATE")

        elif key == "s":
            self.decide("DIFFERENT")

        elif key == "u":
            self.decide("UNCERTAIN")

        elif key == "left":
            self.move(-1)

        elif key == "right":
            self.move(1)


    def load_image(self, path):

        path = safe_image(path)

        with Image.open(path) as source:

            image = ImageOps.exif_transpose(
                source
            ).convert("RGB")

        width = max(
            250,
            self.root.winfo_width() // 2 - 60
        )

        height = max(
            220,
            self.root.winfo_height() - 300
        )

        image.thumbnail(
            (width, height),
            Image.Resampling.LANCZOS
        )

        return ImageTk.PhotoImage(image)


    def show(self):

        row = df.iloc[self.index]

        done = sum(
            decisions.get(pid, {}).get("decision") in {
                "DUPLICATE",
                "DIFFERENT",
                "UNCERTAIN"
            }
            for pid in df.pair_id
        )

        self.header.config(
            text=(
                f"{row.pair_id} | "
                f"Pair {self.index+1}/{len(df)} | "
                f"Reviewed {done}/{len(df)}"
            )
        )

        self.progress["value"] = done

        conflict = (
            str(row.label_conflict).lower()
            == "true"
        )

        self.info.config(
            text=(
                f"pHash distance: {row.phash_distance}"
                f"    |    "
                f"dHash distance: {row.dhash_distance}\n"
                f"Relation: {row.relations}\n"
                f"Groups: {row.affected_groups}"
            ),
            fg="#ff6666" if conflict else "#dddddd"
        )

        self.title_a.config(
            text=(
                f"A | {label_name(row.label_a)}\n"
                f"{row.patients_a or 'Unknown patient'}"
            ),
            fg="#ff7777" if conflict else "white"
        )

        self.title_b.config(
            text=(
                f"B | {label_name(row.label_b)}\n"
                f"{row.patients_b or 'Unknown patient'}"
            ),
            fg="#ff7777" if conflict else "white"
        )

        self.photo_a = self.load_image(
            row.image_a
        )

        self.photo_b = self.load_image(
            row.image_b
        )

        self.panel_a.config(
            image=self.photo_a
        )

        self.panel_b.config(
            image=self.photo_b
        )

        info = decisions.get(
            row.pair_id, {}
        )

        decision = info.get(
            "decision", "PENDING"
        )

        self.status.config(
            text=(
                f"Decision: {decision}"
                + (
                    " | WARNING: LABEL CONFLICT"
                    if conflict else ""
                )
            )
        )

        self.note.delete(0, tk.END)

        self.note.insert(
            0, info.get("note", "")
        )

        self.root.focus_set()


    def move(self, offset):

        self.index = max(
            0,
            min(
                len(df)-1,
                self.index + offset
            )
        )

        self.show()


    def decide(self, decision):

        row = df.iloc[self.index]

        decisions[row.pair_id] = {

            "decision": decision,

            "note": self.note.get().strip(),

            "timestamp": (
                datetime.now()
                .isoformat(timespec="seconds")
            )
        }

        save()

        if self.index < len(df)-1:

            self.index += 1
            self.show()

        else:

            self.show()

            pending = [
                i for i, r in df.iterrows()
                if decisions.get(
                    r.pair_id, {}
                ).get("decision") not in {
                    "DUPLICATE",
                    "DIFFERENT",
                    "UNCERTAIN"
                }
            ]

            if pending:

                self.index = pending[0]
                self.show()

            else:

                messagebox.showinfo(
                    "Review completed",
                    "All pairs have been reviewed.\n"
                    "You may close the window."
                )


    def close(self):

        save()

        self.root.destroy()


if len(df):

    root = tk.Tk()

    app = Reviewer(root)

    root.mainloop()

else:

    save()


print("\n" + "=" * 70)
print("CLASSIFIER MIX - DUPLICATE REVIEW SUMMARY")
print("=" * 70)

counts = {
    key: 0
    for key in [
        "DUPLICATE",
        "DIFFERENT",
        "UNCERTAIN",
        "PENDING"
    ]
}

for pid in df.pair_id:

    value = decisions.get(
        pid, {}
    ).get("decision", "PENDING")

    counts[value] += 1

summary = {
    "total_pairs": len(df),
    **counts,
    "review_completed": counts["PENDING"] == 0,
    "test_accessed": False
}

(OUT / "review_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print(json.dumps(summary, indent=2))

print("\nRESULTS:", OUT)
print("Original images unchanged.")
print("No images removed.")
print("No model inference.")

