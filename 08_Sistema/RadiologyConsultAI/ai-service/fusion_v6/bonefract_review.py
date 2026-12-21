import argparse
import csv
import hashlib
import json
import sqlite3
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
EXP = Path(__file__).resolve().parent

OUT = EXP / "results" / "bonefract_manual_review"
DB = OUT / "review.sqlite3"

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def database():
    OUT.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS images (
            sha256 TEXT PRIMARY KEY,
            image_path TEXT NOT NULL,
            decision TEXT DEFAULT 'pending',
            note TEXT DEFAULT '',
            excluded_reason TEXT DEFAULT '',
            reviewed_at TEXT DEFAULT ''
        )
    """)
    conn.commit()
    return conn

def reference_hashes():
    used = set()
    protected = set()

    paths = [
        EXP / "data/splits/classification_v4_mixed_80_10_10/train.csv",
        EXP / "data/splits/classification_v4_mixed_80_10_10/val.csv",
        EXP / "data/splits/classification_v4_mixed_80_10_10/test.csv",
        EXP / "data/derived/detection_v4_mixed_v1/source_manifest.csv",
    ]

    paths += list(EXP.rglob("locked_test_212.csv"))
    paths += list(EXP.rglob("multisource_master_v2_corrected.csv"))

    for path in dict.fromkeys(paths):
        if not path.is_file():
            continue

        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)

            for row in reader:
                h = str(row.get("sha256", "")).lower().strip()

                if len(h) != 64:
                    continue

                if "classification_v4_mixed" in str(path).lower():
                    used.add(h)

                if "detection_v4_mixed" in str(path).lower():
                    used.add(h)

                if path.name == "locked_test_212.csv":
                    protected.add(h)

                for key in (
                    "blocked_v2",
                    "blocked_from_training",
                    "protected_exact_overlap",
                    "mura_protected_patient",
                ):
                    if str(row.get(key, "")).lower() in ("true", "1", "yes"):
                        protected.add(h)

    return used, protected

def find_source():
    candidates = [
        ROOT / "data" / "raw",
        ROOT / "data",
        EXP / "data" / "raw",
    ]

    for base in candidates:
        if not base.is_dir():
            continue

        for p in base.iterdir():
            if p.is_dir() and "bonefract" in p.name.lower():
                return p

    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()

    folder = filedialog.askdirectory(
        title="Pasirink BoneFract duomenu aplanka"
    )

    root.destroy()

    return Path(folder) if folder else None

def index(source):
    source = source.resolve()

    if not source.is_dir():
        raise RuntimeError("BoneFract aplankas nerastas")

    if source == EXP or EXP in source.parents:
        raise RuntimeError("Negalima indeksuoti eksperimento aplanko")

    print("=" * 75)
    print("BONEFRACT V5 - DUOMENU INDEKSAVIMAS")
    print("=" * 75)
    print("Saltinis:", source)

    used, protected = reference_hashes()

    print("V4 zinomi SHA256:", len(used))
    print("Apsaugoti SHA256:", len(protected))

    if not used:
        raise RuntimeError(
            "Nerasti V4 manifestai. "
            "Indeksavimas stabdomas del duomenu saugumo."
        )

    files = sorted(
        p for p in source.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTS
    )

    print("Rasta vaizdu failu:", len(files))

    conn = database()
    stats = Counter()

    for i, path in enumerate(files, 1):
        try:
            h = sha256(path)

            if h in used:
                decision = "excluded"
                reason = "already_in_v4"
            elif h in protected:
                decision = "excluded"
                reason = "protected"
            else:
                decision = "pending"
                reason = ""

            existing = conn.execute(
                "SELECT decision FROM images WHERE sha256=?",
                (h,)
            ).fetchone()

            if existing:
                stats["duplicates"] += 1

                if decision == "excluded":
                    conn.execute(
                        """
                        UPDATE images
                        SET decision='excluded',
                            excluded_reason=?
                        WHERE sha256=?
                        """,
                        (reason, h)
                    )
            else:
                conn.execute(
                    """
                    INSERT INTO images
                    (sha256,image_path,decision,excluded_reason)
                    VALUES (?,?,?,?)
                    """,
                    (h, str(path), decision, reason)
                )

                stats[decision] += 1

        except Exception as e:
            stats["errors"] += 1
            print("ERROR:", path, e)

        if i % 200 == 0:
            conn.commit()
            print(f"Patikrinta: {i}/{len(files)}", flush=True)

    conn.commit()
    print("\nINDEKSAVIMAS BAIGTAS")
    print(dict(stats))
    report(conn)
    conn.close()

def export(conn):
    path = OUT / "bonefract_review_all.csv"

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)

        writer.writerow([
            "sha256", "image_path", "decision",
            "note", "excluded_reason", "reviewed_at"
        ])

        writer.writerows(
            conn.execute("""
                SELECT sha256,image_path,decision,
                       note,excluded_reason,reviewed_at
                FROM images
                ORDER BY image_path
            """)
        )

    selected = OUT / "bonefract_v5_candidates.csv"

    with selected.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "sha256", "image_path", "fracture",
            "decision", "bbox_status", "approval"
        ])

        for h, p, d in conn.execute("""
            SELECT sha256,image_path,decision
            FROM images
            WHERE decision IN ('fracture','no_fracture')
        """):

            writer.writerow([
                h,
                p,
                1 if d == "fracture" else 0,
                d,
                "bbox_required" if d == "fracture" else "empty",
                "CANDIDATE_ONLY_AUDIT_REQUIRED"
            ])

    print("CSV:", path)
    print("V5 kandidatai:", selected)

def report(conn):
    print("\n" + "=" * 65)
    print("BONEFRACT ATRANKOS SUVESTINE")
    print("=" * 65)

    rows = conn.execute("""
        SELECT decision,COUNT(*)
        FROM images
        GROUP BY decision
    """).fetchall()

    for decision, count in rows:
        print(f"{decision:20s}: {count}")

    print("Duomenu baze:", DB)

def review(conn):
    import tkinter as tk
    from tkinter import ttk
    from PIL import Image, ImageTk, ImageOps

    rows = conn.execute("""
        SELECT sha256,image_path
        FROM images
        WHERE decision='pending'
        ORDER BY image_path
    """).fetchall()

    if not rows:
        print("Nera neperziuretu vaizdu.")
        return

    root = tk.Tk()
    root.title("BoneFract V5 - Rentgenogramu atranka")
    root.geometry("1250x900")

    title = ttk.Label(
        root,
        text="BoneFract V5 - rankine atranka",
        font=("Segoe UI", 15, "bold")
    )
    title.pack(pady=8)

    status = ttk.Label(root, font=("Segoe UI", 11))
    status.pack()

    canvas = tk.Canvas(
        root,
        bg="#111111",
        highlightthickness=0
    )
    canvas.pack(fill="both", expand=True, padx=10, pady=10)

    help_text = ttk.Label(
        root,
        text=(
            "1 - LUZIS | 2 - BE LUZIO | "
            "3 - NETINKAMA | 4 - NEAISKU | "
            "Rodykle i desine - PRALEISTI"
        )
    )
    help_text.pack(pady=6)

    index_value = [0]
    photo = [None]
    current_image = [None]

    def draw(event=None):
        canvas.delete("all")

        if current_image[0] is None:
            return

        image = current_image[0].copy()

        w = max(canvas.winfo_width() - 20, 100)
        h = max(canvas.winfo_height() - 20, 100)

        image.thumbnail((w, h))

        photo[0] = ImageTk.PhotoImage(image)

        canvas.create_image(
            canvas.winfo_width() // 2,
            canvas.winfo_height() // 2,
            image=photo[0]
        )

    def show():
        if index_value[0] >= len(rows):
            status.config(text="PERZIURA BAIGTA")
            current_image[0] = None
            canvas.delete("all")
            return

        h, path = rows[index_value[0]]

        status.config(
            text=f"{index_value[0]+1}/{len(rows)} | {Path(path).name}"
        )

        try:
            with Image.open(path) as im:
                image = ImageOps.exif_transpose(im)
                current_image[0] = image.convert("RGB").copy()

            draw()

        except Exception as e:
            current_image[0] = None
            canvas.delete("all")
            status.config(text=f"VAIZDO KLAIDA: {e}")

    def mark(decision):
        if index_value[0] >= len(rows):
            return

        h, _ = rows[index_value[0]]

        conn.execute("""
            UPDATE images
            SET decision=?,
                reviewed_at=datetime('now')
            WHERE sha256=?
        """, (decision, h))

        conn.commit()

        index_value[0] += 1
        show()

    def skip():
        index_value[0] += 1
        show()

    buttons = ttk.Frame(root)
    buttons.pack(pady=8)

    options = [
        ("1 - LUZIS", "fracture"),
        ("2 - BE LUZIO", "no_fracture"),
        ("3 - NETINKAMA", "reject"),
        ("4 - NEAISKU", "uncertain"),
    ]

    for label, decision in options:
        ttk.Button(
            buttons,
            text=label,
            command=lambda d=decision: mark(d)
        ).pack(side="left", padx=5)

    ttk.Button(
        buttons,
        text="PRALEISTI",
        command=skip
    ).pack(side="left", padx=5)

    root.bind("1", lambda e: mark("fracture"))
    root.bind("2", lambda e: mark("no_fracture"))
    root.bind("3", lambda e: mark("reject"))
    root.bind("4", lambda e: mark("uncertain"))
    root.bind("<Right>", lambda e: skip())

    canvas.bind("<Configure>", draw)

    def closing():
        conn.commit()
        export(conn)
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", closing)

    root.after(100, show)
    root.mainloop()

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--index", action="store_true")
    parser.add_argument("--review", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--source", type=Path)

    args = parser.parse_args()

    if sum((args.index, args.review, args.report)) != 1:
        parser.error("Pasirink --index, --review arba --report")

    if args.index:
        source = args.source or find_source()

        if source is None:
            raise RuntimeError("Nepasirinktas BoneFract aplankas")

        index(source)
        return

    conn = database()

    if args.review:
        review(conn)

    if args.report:
        report(conn)
        export(conn)

    conn.close()

if __name__ == "__main__":
    main()
