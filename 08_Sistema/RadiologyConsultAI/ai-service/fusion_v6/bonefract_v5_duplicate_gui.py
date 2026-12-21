import csv
import sqlite3
import tkinter as tk

from tkinter import ttk, messagebox
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter, defaultdict

from PIL import Image, ImageTk, ImageOps

EXP = Path(__file__).resolve().parent

OUT = EXP / "results" / "bonefract_manual_review"

PAIRS = OUT / "bonefract_v5_visual_pairs_prioritized.csv"

DB = OUT / "bonefract_v5_duplicate_review.sqlite3"

EXPORT_PAIRS = OUT / "bonefract_v5_duplicate_decisions.csv"

EXPORT_CANDIDATES = OUT / "bonefract_v5_duplicate_candidate_summary.csv"

DECISIONS = {
    "1": "SAME",
    "2": "DIFFERENT",
    "3": "UNCERTAIN",
}

TEST_SOURCES = {
    "V4_TEST",
    "TEST400_LOCKED",
    "LOCKED_TEST_212",
    "BASELINE_TEST",
}

def norm(value):
    return str(value or "").strip().lower()

def pair_key(row):
    # Pora identifikuojama pagal abu konkrecius failu kelius.
    # Tai svarbu, kai vienas SHA atitinka kelis irasus.
    return (
        row["group"].strip()
        + "|" + row["reference_source"].strip()
        + "|" + row["candidate_sha256"].strip().lower()
        + "|" + row["reference_sha256"].strip().lower()
        + "|" + row["candidate_path"].strip().lower()
        + "|" + row["reference_path"].strip().lower()
    )

def connect_db():
    OUT.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB)

    conn.execute("PRAGMA journal_mode=WAL")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS pair_reviews (
            pair_key TEXT PRIMARY KEY,
            decision TEXT NOT NULL,
            reviewed_at TEXT NOT NULL
        )
    """)

    conn.commit()
    return conn

def load_pairs():
    if not PAIRS.is_file():
        raise FileNotFoundError(PAIRS)

    with PAIRS.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise RuntimeError("Nera itartinu poru.")

    required = {
        "group",
        "candidate_sha256",
        "candidate_path",
        "reference_source",
        "reference_sha256",
        "reference_path",
        "phash_distance",
        "dhash_distance",
    }

    if not required.issubset(rows[0]):
        raise RuntimeError(
            "Truksta butinu CSV stulpeliu."
        )

    keys = set()

    for row in rows:
        for column in ("candidate_path", "reference_path"):
            p = Path(row[column])

            if not p.is_file():
                raise FileNotFoundError(p)

        key = pair_key(row)

        if key in keys:
            raise RuntimeError(
                "Pasikartojanti pora: " + key
            )

        keys.add(key)

    # Pirmiausia TEST rizika, paskui V4 TRAIN/VALID,
    # galiausiai vidines BoneFract poros.
    def priority(row):
        source = row["reference_source"]

        if source in TEST_SOURCES:
            group = 0
        elif source in {"V4_TRAIN", "V4_VALID"}:
            group = 1
        else:
            group = 2

        return (
            group,
            int(row["phash_distance"])
            + int(row["dhash_distance"]),
            row["candidate_sha256"],
            row["reference_sha256"],
        )

    rows.sort(key=priority)

    return rows

class App:
    def __init__(self, root, rows, conn):
        self.root = root
        self.rows = rows
        self.conn = conn

        self.index = 0
        self.zoom = 1.0

        self.images = [None, None]
        self.photos = [None, None]

        self.decisions = {
            key: decision
            for key, decision in conn.execute(
                "SELECT pair_key, decision FROM pair_reviews"
            )
        }

        root.title(
            "BoneFract V5 - vizualiniu dublikatu patikra"
        )

        root.geometry("1560x950")
        root.minsize(1000, 650)
        root.configure(bg="#20242c")

        header = tk.Label(
            root,
            text="V5 – RENTGENOGRAMŲ PALYGINIMAS",
            font=("Segoe UI", 18, "bold"),
            fg="white",
            bg="#20242c",
        )
        header.pack(pady=(10, 5))

        self.progress = tk.Label(
            root,
            font=("Segoe UI", 12),
            fg="#eeeeee",
            bg="#20242c",
        )
        self.progress.pack(pady=3)

        self.details = tk.Label(
            root,
            font=("Segoe UI", 11),
            fg="#bbbbbb",
            bg="#20242c",
        )
        self.details.pack(pady=3)

        self.decision_label = tk.Label(
            root,
            font=("Segoe UI", 11, "bold"),
            fg="#ffdd88",
            bg="#20242c",
        )
        self.decision_label.pack(pady=3)

        self.container = tk.Frame(
            root,
            bg="#20242c"
        )
        self.container.pack(
            fill="both",
            expand=True,
            padx=10,
            pady=6
        )

        self.panels = []
        self.panel_titles = []

        for i in range(2):
            frame = tk.Frame(
                self.container,
                bg="#151515"
            )

            frame.pack(
                side="left",
                fill="both",
                expand=True,
                padx=4
            )

            title = tk.Label(
                frame,
                font=("Segoe UI", 12, "bold"),
                bg="#151515",
                fg="white",
                wraplength=650,
                justify="center",
            )

            title.pack(pady=6)

            canvas = tk.Canvas(
                frame,
                bg="black",
                highlightthickness=0
            )

            canvas.pack(
                fill="both",
                expand=True
            )

            canvas.bind(
                "<Configure>",
                lambda event: self.draw()
            )

            canvas.bind(
                "<MouseWheel>",
                self.mouse_zoom
            )

            self.panels.append(canvas)
            self.panel_titles.append(title)

        self.buttons = tk.Frame(
            root,
            bg="#20242c"
        )
        self.buttons.pack(pady=10)

        button_definitions = [
            ("1 – TAS PATS", "SAME", "#e1b5b5"),
            ("2 – SKIRTINGI", "DIFFERENT", "#b0dfb9"),
            ("3 – NEAIŠKU", "UNCERTAIN", "#e5d19b"),
        ]

        for label, decision, color in button_definitions:
            tk.Button(
                self.buttons,
                text=label,
                font=("Segoe UI", 12, "bold"),
                width=19,
                bg=color,
                command=lambda d=decision: self.mark(d),
            ).pack(
                side="left",
                padx=8
            )

        self.footer = tk.Label(
            root,
            text=(
                "1 / 2 / 3 – sprendimas | "
                "← / → – navigacija | "
                "Pelės ratukas – priartinimas | "
                "R – atstatyti | "
                "S – eksportuoti"
            ),
            font=("Segoe UI", 10),
            fg="#dddddd",
            bg="#20242c",
        )
        self.footer.pack(pady=(0, 10))

        for key, decision in DECISIONS.items():
            root.bind(
                key,
                lambda event, d=decision: self.mark(d)
            )

        root.bind(
            "<Left>",
            lambda event: self.previous()
        )

        root.bind(
            "<Right>",
            lambda event: self.next()
        )

        root.bind(
            "<r>",
            lambda event: self.reset_zoom()
        )

        root.bind(
            "<R>",
            lambda event: self.reset_zoom()
        )

        root.bind(
            "<s>",
            lambda event: self.export()
        )

        root.bind(
            "<S>",
            lambda event: self.export()
        )

        root.protocol(
            "WM_DELETE_WINDOW",
            self.close
        )

        # Pradedama nuo pirmos neperziuretos poros.
        for i, row in enumerate(self.rows):
            if pair_key(row) not in self.decisions:
                self.index = i
                break

        root.after(100, self.show)

    def current(self):
        return self.rows[self.index]

    def show(self):
        row = self.current()

        paths = [
            Path(row["candidate_path"]),
            Path(row["reference_path"]),
        ]

        new_images = []

        try:
            for path in paths:
                with Image.open(path) as src:
                    image = ImageOps.exif_transpose(src)
                    image = image.convert("RGB")
                    image.load()
                    new_images.append(image)

        except Exception as exc:
            messagebox.showerror(
                "Vaizdo klaida",
                str(exc)
            )
            return

        self.images = new_images
        self.zoom = 1.0

        reviewed = len(self.decisions)
        total = len(self.rows)

        unique_candidates = len({
            r["candidate_sha256"]
            for r in self.rows
        } | {
            r["reference_sha256"]
            for r in self.rows
            if r["reference_source"] == "V5_BONEFRACT"
        })

        self.progress.config(
            text=(
                f"PORA {self.index + 1} / {total}"
                f"    |    Peržiūrėta: {reviewed}"
                f"    |    Liko: {total - reviewed}"
                f"    |    Įtartini kandidatai: {unique_candidates}"
            )
        )

        source = row["reference_source"]

        self.panel_titles[0].config(
            text="NAUJAS BONEFRACT V5 KANDIDATAS"
        )

        self.panel_titles[1].config(
            text=f"PALYGINAMAS VAIZDAS – {source}",
            fg=(
                "#ff9999"
                if source in TEST_SOURCES
                else "white"
            )
        )

        pd = int(row["phash_distance"])
        dd = int(row["dhash_distance"])

        self.details.config(
            text=(
                f"pHash atstumas: {pd}    |    "
                f"dHash atstumas: {dd}    |    "
                f"Kairė: {self.images[0].width}×{self.images[0].height}"
                f"    |    "
                f"Dešinė: {self.images[1].width}×{self.images[1].height}"
            )
        )

        decision = self.decisions.get(
            pair_key(row),
            "NEPERŽIŪRĖTA"
        )

        self.decision_label.config(
            text=f"TAVO SPRENDIMAS: {decision}",
            fg=(
                "#a7e7b0"
                if decision == "DIFFERENT"
                else "#ffb3b3"
                if decision == "SAME"
                else "#ffdd88"
            )
        )

        self.draw()

    def draw(self):
        for i, canvas in enumerate(self.panels):
            canvas.delete("all")

            original = self.images[i]

            if original is None:
                continue

            width = max(
                100,
                canvas.winfo_width() - 20
            )

            height = max(
                100,
                canvas.winfo_height() - 20
            )

            image = original.copy()

            image.thumbnail(
                (
                    max(1, int(width * self.zoom)),
                    max(1, int(height * self.zoom)),
                ),
                Image.Resampling.LANCZOS
            )

            self.photos[i] = ImageTk.PhotoImage(image)

            canvas.create_image(
                canvas.winfo_width() // 2,
                canvas.winfo_height() // 2,
                image=self.photos[i],
                anchor="center"
            )

    def mouse_zoom(self, event):
        if event.delta > 0:
            self.zoom = min(
                self.zoom * 1.2,
                5.0
            )
        else:
            self.zoom = max(
                self.zoom / 1.2,
                0.5
            )

        self.draw()

    def reset_zoom(self):
        self.zoom = 1.0
        self.draw()

    def mark(self, decision):
        row = self.current()
        key = pair_key(row)

        stamp = datetime.now(
            timezone.utc
        ).isoformat()

        self.conn.execute(
            """
            INSERT INTO pair_reviews
                (pair_key, decision, reviewed_at)
            VALUES (?, ?, ?)
            ON CONFLICT(pair_key)
            DO UPDATE SET
                decision=excluded.decision,
                reviewed_at=excluded.reviewed_at
            """,
            (key, decision, stamp)
        )

        self.conn.commit()

        self.decisions[key] = decision

        if self.index < len(self.rows) - 1:
            self.index += 1
            self.show()
        else:
            self.export()

            messagebox.showinfo(
                "Peržiūra",
                "Pasiekta paskutinė pora."
            )

            self.show()

    def previous(self):
        if self.index > 0:
            self.index -= 1
            self.show()

    def next(self):
        if self.index < len(self.rows) - 1:
            self.index += 1
            self.show()

    def export(self):
        timestamps = {
            key: (decision, stamp)
            for key, decision, stamp in self.conn.execute(
                """
                SELECT pair_key, decision, reviewed_at
                FROM pair_reviews
                """
            )
        }

        pair_fields = [
            "pair_key",
            "candidate_sha256",
            "candidate_path",
            "reference_sha256",
            "reference_path",
            "reference_source",
            "phash_distance",
            "dhash_distance",
            "manual_duplicate_decision",
            "reviewed_at",
        ]

        with EXPORT_PAIRS.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=pair_fields
            )

            writer.writeheader()

            for row in self.rows:
                key = pair_key(row)

                decision, stamp = timestamps.get(
                    key,
                    ("PENDING", "")
                )

                writer.writerow({
                    "pair_key": key,
                    "candidate_sha256": row["candidate_sha256"],
                    "candidate_path": row["candidate_path"],
                    "reference_sha256": row["reference_sha256"],
                    "reference_path": row["reference_path"],
                    "reference_source": row["reference_source"],
                    "phash_distance": row["phash_distance"],
                    "dhash_distance": row["dhash_distance"],
                    "manual_duplicate_decision": decision,
                    "reviewed_at": stamp,
                })

        # Kandidatu suvestine.
        # Atskirai fiksuojami ir vidiniu V5 poru abu galai.
        # Joks kandidatas cia AUTOMATISKAI nepatvirtinamas mokymui.
        candidate_pairs = defaultdict(list)

        for row in self.rows:
            key = pair_key(row)
            candidate_pairs[norm(row["candidate_sha256"])].append(
                (row, key)
            )

            if row["reference_source"] == "V5_BONEFRACT":
                candidate_pairs[
                    norm(row["reference_sha256"])
                ].append((row, key))

        summary_fields = [
            "sha256",
            "total_related_pairs",
            "reviewed_related_pairs",
            "same_pairs",
            "different_pairs",
            "uncertain_pairs",
            "pending_pairs",
            "same_with_protected_test",
            "same_with_v4_train_valid",
            "same_with_v5",
            "status",
        ]

        with EXPORT_CANDIDATES.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=summary_fields
            )

            writer.writeheader()

            for h, entries in sorted(candidate_pairs.items()):
                # Poros unikalios pagal pair_key.
                unique = {
                    key: row
                    for row, key in entries
                }

                count = Counter()
                same_test = False
                same_train = False
                same_internal = False

                for key, row in unique.items():
                    decision = timestamps.get(
                        key,
                        ("PENDING", "")
                    )[0]

                    count[decision] += 1

                    if decision != "SAME":
                        continue

                    source = row["reference_source"]

                    if source == "V5_BONEFRACT":
                        same_internal = True

                    elif source in TEST_SOURCES:
                        same_test = True

                    elif source in ("V4_TRAIN", "V4_VALID"):
                        same_train = True

                if same_test:
                    status = "EXCLUDE_PROTECTED_TEST_DUPLICATE"
                elif count["UNCERTAIN"] or count["PENDING"]:
                    status = "REQUIRES_FURTHER_REVIEW"
                elif same_train:
                    status = "REVIEW_DUPLICATE_WITH_V4_TRAIN_VALID"
                elif same_internal:
                    status = "GROUP_INTERNAL_DUPLICATES"
                else:
                    status = "VISUAL_PAIRS_CLEARED_PENDING_OTHER_AUDITS"

                writer.writerow({
                    "sha256": h,
                    "total_related_pairs": len(unique),
                    "reviewed_related_pairs": (
                        len(unique) - count["PENDING"]
                    ),
                    "same_pairs": count["SAME"],
                    "different_pairs": count["DIFFERENT"],
                    "uncertain_pairs": count["UNCERTAIN"],
                    "pending_pairs": count["PENDING"],
                    "same_with_protected_test": same_test,
                    "same_with_v4_train_valid": same_train,
                    "same_with_v5": same_internal,
                    "status": status,
                })

        print(
            "\nIssaugota:",
            EXPORT_PAIRS,
            "\nKandidatu suvestine:",
            EXPORT_CANDIDATES,
            flush=True
        )

    def close(self):
        try:
            self.export()
        finally:
            self.conn.close()
            self.root.destroy()

def main():
    rows = load_pairs()
    conn = connect_db()

    print("=" * 75)
    print("BONEFRACT V5 - DUBLIKATU RANKINE PERZIURA")
    print("=" * 75)
    print("Itartinos poros:", len(rows))
    print("Sprendimai:", DB)
    print("V4 duomenys nekeičiami.")
    print("Mokymas nepaleidžiamas.")

    root = tk.Tk()

    App(root, rows, conn)

    root.mainloop()

if __name__ == "__main__":
    main()
