import csv
import sqlite3
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from datetime import datetime, timezone

from PIL import Image, ImageTk, ImageOps

EXP = Path(__file__).resolve().parent

OUT = EXP / "results" / "bonefract_manual_review"

MANIFEST = OUT / "bonefract_v5_unique_candidates.csv"

DB = OUT / "bonefract_v5_review.sqlite3"

EXPORT = OUT / "bonefract_v5_review_decisions.csv"

DECISIONS = {
    "1": "fracture",
    "2": "no_fracture",
    "3": "reject",
    "4": "uncertain",
}

def connect_db():
    OUT.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB)

    conn.execute("PRAGMA journal_mode=WAL")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS reviews (
            sha256 TEXT PRIMARY KEY,
            decision TEXT NOT NULL,
            reviewed_at TEXT NOT NULL
        )
    """)

    conn.commit()
    return conn

def load_candidates():
    if not MANIFEST.is_file():
        raise FileNotFoundError(MANIFEST)

    with MANIFEST.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    required = {
        "sha256",
        "image_path",
        "original_label",
        "label_conflict",
    }

    if not rows or not required.issubset(rows[0]):
        raise RuntimeError(
            "Kandidatu manifestas netinkamas."
        )

    hashes = [r["sha256"].strip().lower() for r in rows]

    if len(hashes) != len(set(hashes)):
        raise RuntimeError(
            "Kandidatu manifeste yra pasikartojanciu SHA256."
        )

    if len(rows) != 4844:
        raise RuntimeError(
            f"Tiketasi 4844 kandidatu, rasta {len(rows)}."
        )

    for row in rows:
        path = Path(row["image_path"])

        if not path.is_file():
            raise FileNotFoundError(path)

    def priority(row):
        if row["label_conflict"].strip().lower() in (
            "true", "1", "yes"
        ):
            return 0

        label = row["original_label"].strip().lower()

        if label == "positive":
            return 1

        if label == "negative":
            return 2

        return 3

    rows.sort(
        key=lambda r: (priority(r), r["sha256"])
    )

    return rows

class App:
    def __init__(self, root, rows, conn):
        self.root = root
        self.rows = rows
        self.conn = conn

        self.index = 0

        self.image = None
        self.photo = None

        self.zoom = 1.0

        self.decisions = {
            h: decision
            for h, decision in conn.execute(
                "SELECT sha256, decision FROM reviews"
            )
        }

        root.title("BoneFract V5 - Humerus Review")
        root.geometry("1350x930")
        root.configure(bg="#202020")

        self.header = tk.Label(
            root,
            text="BoneFract V5 – žastikaulio rentgenogramų atranka",
            font=("Segoe UI", 17, "bold"),
            bg="#202020",
            fg="white"
        )
        self.header.pack(pady=9)

        self.progress = tk.Label(
            root,
            font=("Segoe UI", 12),
            bg="#202020",
            fg="#dddddd"
        )
        self.progress.pack(pady=4)

        self.status = tk.Label(
            root,
            font=("Segoe UI", 11),
            bg="#202020",
            fg="#cccccc"
        )
        self.status.pack(pady=4)

        self.canvas = tk.Canvas(
            root,
            bg="black",
            highlightthickness=0
        )
        self.canvas.pack(
            fill="both",
            expand=True,
            padx=12,
            pady=8
        )

        self.buttons = tk.Frame(
            root,
            bg="#202020"
        )
        self.buttons.pack(pady=8)

        options = [
            ("1 – LŪŽIS", "fracture"),
            ("2 – BE LŪŽIO", "no_fracture"),
            ("3 – NETINKAMA", "reject"),
            ("4 – NEAIŠKU", "uncertain"),
        ]

        for label, decision in options:
            tk.Button(
                self.buttons,
                text=label,
                font=("Segoe UI", 11),
                width=17,
                command=lambda d=decision: self.mark(d)
            ).pack(side="left", padx=5)

        self.footer = tk.Label(
            root,
            text=(
                "1 / 2 / 3 / 4 – pasirinkimas | "
                "← / → – ankstesnis / kitas | "
                "Pelės ratukas – priartinimas | "
                "S – išsaugoti CSV"
            ),
            font=("Segoe UI", 10),
            bg="#202020",
            fg="white"
        )
        self.footer.pack(pady=8)

        root.bind("1", lambda e: self.mark("fracture"))
        root.bind("2", lambda e: self.mark("no_fracture"))
        root.bind("3", lambda e: self.mark("reject"))
        root.bind("4", lambda e: self.mark("uncertain"))

        root.bind("<Left>", lambda e: self.previous())
        root.bind("<Right>", lambda e: self.next())
        root.bind("<s>", lambda e: self.export())
        root.bind("<S>", lambda e: self.export())

        self.canvas.bind(
            "<MouseWheel>",
            self.mouse_zoom
        )

        self.canvas.bind(
            "<Configure>",
            lambda e: self.draw()
        )

        root.protocol(
            "WM_DELETE_WINDOW",
            self.close
        )

        # Pradedame nuo pirmo neperziureto kandidato.
        for i, row in enumerate(rows):
            if row["sha256"] not in self.decisions:
                self.index = i
                break
        else:
            self.index = 0

        root.after(100, self.show)

    def current(self):
        return self.rows[self.index]

    def show(self):
        row = self.current()

        try:
            with Image.open(row["image_path"]) as im:
                self.image = ImageOps.exif_transpose(im).convert("RGB")
                self.image.load()

        except Exception as exc:
            self.image = None

            messagebox.showerror(
                "Vaizdo klaida",
                f"{row['image_path']}\n\n{exc}"
            )
            return

        self.zoom = 1.0

        reviewed = len(self.decisions)

        self.progress.config(
            text=(
                f"Vaizdas {self.index + 1} / {len(self.rows)}"
                f"  |  Peržiūrėta: {reviewed}"
                f"  |  Liko: {len(self.rows) - reviewed}"
            )
        )

        decision = self.decisions.get(
            row["sha256"],
            "NEPERZIURETA"
        )

        conflict = (
            row["label_conflict"]
            .strip()
            .lower() in ("true", "1", "yes")
        )

        original_label = row["original_label"].strip().lower()

        if conflict:
            label_text = "CONFLICT - Positive ir Negative"
        elif original_label == "positive":
            label_text = "POSITIVE - originaliai pazymeta kaip LUZIS"
        elif original_label == "negative":
            label_text = "NEGATIVE - originaliai pazymeta kaip BE LUZIO"
        else:
            label_text = original_label.upper()

        self.status.config(
            text=(
                f"BONEFRACT ORIGINALI ZYMA: {label_text}"
                f"   |   TAVO SPRENDIMAS: {decision}"
            ),
            fg="#ff8888" if conflict else "#dddddd"
        )

        self.draw()

    def draw(self):
        self.canvas.delete("all")

        if self.image is None:
            return

        width = max(
            100,
            self.canvas.winfo_width() - 24
        )

        height = max(
            100,
            self.canvas.winfo_height() - 24
        )

        image = self.image.copy()

        image.thumbnail(
            (
                int(width * self.zoom),
                int(height * self.zoom)
            ),
            Image.Resampling.LANCZOS
        )

        self.photo = ImageTk.PhotoImage(image)

        self.canvas.create_image(
            self.canvas.winfo_width() // 2,
            self.canvas.winfo_height() // 2,
            anchor="center",
            image=self.photo
        )

    def mouse_zoom(self, event):
        if event.delta > 0:
            self.zoom = min(self.zoom * 1.20, 5.0)
        else:
            self.zoom = max(self.zoom / 1.20, 0.5)

        self.draw()

    def mark(self, decision):
        row = self.current()
        h = row["sha256"]

        stamp = datetime.now(
            timezone.utc
        ).isoformat()

        self.conn.execute(
            """
            INSERT INTO reviews
                (sha256, decision, reviewed_at)
            VALUES (?, ?, ?)
            ON CONFLICT(sha256)
            DO UPDATE SET
                decision=excluded.decision,
                reviewed_at=excluded.reviewed_at
            """,
            (h, decision, stamp)
        )

        self.conn.commit()

        self.decisions[h] = decision

        if self.index < len(self.rows) - 1:
            self.index += 1
            self.show()
        else:
            self.export()

            messagebox.showinfo(
                "Baigta",
                "Pasiektas paskutinis kandidatas."
            )

    def previous(self):
        if self.index > 0:
            self.index -= 1
            self.show()

    def next(self):
        if self.index < len(self.rows) - 1:
            self.index += 1
            self.show()

    def export(self):
        with EXPORT.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:
            writer = csv.writer(f)

            writer.writerow([
                "sha256",
                "image_path",
                "original_label",
                "label_conflict",
                "manual_decision",
                "reviewed_at",
                "v5_training_approved"
            ])

            timestamps = {
                h: (d, t)
                for h, d, t in self.conn.execute(
                    "SELECT sha256, decision, reviewed_at FROM reviews"
                )
            }

            for row in self.rows:
                decision, stamp = timestamps.get(
                    row["sha256"],
                    ("pending", "")
                )

                writer.writerow([
                    row["sha256"],
                    row["image_path"],
                    row["original_label"],
                    row["label_conflict"],
                    decision,
                    stamp,
                    "NO_PENDING_LEAKAGE_AUDIT"
                ])

        print(
            "CSV atnaujintas:",
            EXPORT,
            flush=True
        )

    def close(self):
        self.export()
        self.conn.commit()
        self.conn.close()
        self.root.destroy()

def main():
    rows = load_candidates()
    conn = connect_db()

    print("=" * 75)
    print("BONEFRACT V5 - RANKINE ATRANKA")
    print("=" * 75)
    print("Kandidatai:", len(rows))
    print("SQLite:", DB)
    print("V4 duomenys nekeiciami.")
    print("V5 mokymas nepaleidziamas.")

    root = tk.Tk()

    App(root, rows, conn)

    root.mainloop()

if __name__ == "__main__":
    main()
