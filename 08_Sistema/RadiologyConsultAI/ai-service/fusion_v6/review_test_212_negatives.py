from pathlib import Path
import csv
import io
import os
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk, ImageEnhance

ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")
EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

TEST = EXP / "data/splits/locked_test_212/locked_test_212.csv"

OUT = EXP / "data/test_212_annotations"
OUT.mkdir(parents=True, exist_ok=True)

STATUS = OUT / "negative_review_status.csv"

FIELDS = [
    "test_id",
    "sha256",
    "status",
    "review_note"
]

VALID_STATUSES = {
    "CONFIRMED_NEGATIVE",
    "SUSPECTED_FRACTURE",
    "UNCERTAIN"
}

def load_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def atomic_write(path, content):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8-sig")
    os.replace(tmp, path)

test = [
    r for r in load_csv(TEST)
    if r["gt_fracture"].strip() == "0"
]

if len(test) != 106:
    raise RuntimeError(
        f"Tiketasi 106 neigiamu vaizdu, rasta {len(test)}."
    )

saved = {}

if STATUS.exists():
    for row in load_csv(STATUS):
        saved[row["sha256"].strip().lower()] = row


class NegativeReviewApp:

    def __init__(self, root):
        self.root = root
        self.root.title("TEST-212 | No Fracture Review")
        self.root.geometry("1250x900")
        self.root.minsize(850, 600)

        self.items = test
        self.index = 0

        self.image = None
        self.photo = None

        self.brightness = tk.DoubleVar(value=1.0)
        self.contrast = tk.DoubleVar(value=1.0)

        self.progress = tk.StringVar()
        self.info = tk.StringVar()

        self.create_ui()

        # Tesiam nuo pirmo neperziureto vaizdo.
        for i, item in enumerate(self.items):
            sha = item["sha256"].strip().lower()

            if saved.get(sha, {}).get("status") not in VALID_STATUSES:
                self.index = i
                break

        self.load_current()

    def create_ui(self):

        header = ttk.Frame(self.root, padding=10)
        header.pack(fill="x")

        ttk.Label(
            header,
            text="TEST-212 | Rentgenogramu be luzio perziura",
            font=("Arial", 16, "bold")
        ).pack(anchor="w")

        ttk.Label(
            header,
            textvariable=self.progress,
            font=("Arial", 11)
        ).pack(anchor="w", pady=5)

        ttk.Label(
            header,
            textvariable=self.info
        ).pack(anchor="w")

        # Apatiniai valdymo mygtukai visada matomi.
        bottom = ttk.Frame(self.root, padding=10)
        bottom.pack(side="bottom", fill="x")

        actions = ttk.Frame(bottom)
        actions.pack(fill="x", pady=5)

        ttk.Button(
            actions,
            text="1 – Patvirtinti: be luzio",
            command=lambda: self.save("CONFIRMED_NEGATIVE")
        ).pack(side="left", padx=4)

        ttk.Button(
            actions,
            text="2 – Itariamas luzis",
            command=lambda: self.save("SUSPECTED_FRACTURE")
        ).pack(side="left", padx=4)

        ttk.Button(
            actions,
            text="3 – Neaiskus atvejis",
            command=lambda: self.save("UNCERTAIN")
        ).pack(side="left", padx=4)

        navigation = ttk.Frame(bottom)
        navigation.pack(fill="x", pady=5)

        ttk.Button(
            navigation,
            text="← Ankstesnis",
            command=self.previous
        ).pack(side="left", padx=4)

        ttk.Button(
            navigation,
            text="Kitas →",
            command=self.next
        ).pack(side="left", padx=4)

        ttk.Label(
            navigation,
            text="Pastaba:"
        ).pack(side="left", padx=(20, 5))

        self.note = ttk.Entry(navigation, width=55)
        self.note.pack(side="left", fill="x", expand=True)

        adjustments = ttk.Frame(bottom)
        adjustments.pack(fill="x", pady=5)

        ttk.Label(
            adjustments,
            text="Ryskumas"
        ).pack(side="left", padx=5)

        ttk.Scale(
            adjustments,
            from_=0.5,
            to=2.5,
            variable=self.brightness,
            orient="horizontal",
            length=170,
            command=lambda _: self.draw_image()
        ).pack(side="left")

        ttk.Label(
            adjustments,
            text="Kontrastas"
        ).pack(side="left", padx=(20, 5))

        ttk.Scale(
            adjustments,
            from_=0.5,
            to=3.0,
            variable=self.contrast,
            orient="horizontal",
            length=170,
            command=lambda _: self.draw_image()
        ).pack(side="left")

        ttk.Button(
            adjustments,
            text="Atstatyti vaizda",
            command=self.reset_image
        ).pack(side="left", padx=20)

        ttk.Label(
            bottom,
            text=(
                "Klavišai: 1 – be lūžio | "
                "2 – įtariamas lūžis | "
                "3 – neaiškus | "
                "rodyklės – navigacija"
            )
        ).pack(anchor="w")

        self.canvas = tk.Canvas(
            self.root,
            bg="#202020"
        )
        self.canvas.pack(
            fill="both",
            expand=True,
            padx=10,
            pady=5
        )

        self.canvas.bind(
            "<Configure>",
            lambda e: self.draw_image()
        )

        self.root.bind(
            "<KeyPress-1>",
            lambda e: self.save("CONFIRMED_NEGATIVE")
        )

        self.root.bind(
            "<KeyPress-2>",
            lambda e: self.save("SUSPECTED_FRACTURE")
        )

        self.root.bind(
            "<KeyPress-3>",
            lambda e: self.save("UNCERTAIN")
        )

        self.root.bind(
            "<Left>",
            lambda e: self.previous()
        )

        self.root.bind(
            "<Right>",
            lambda e: self.next()
        )

    def load_current(self):

        item = self.items[self.index]

        path = Path(item["image_path"])

        if not path.is_file():
            messagebox.showerror(
                "Klaida",
                f"Nerastas vaizdas:\n{path}"
            )
            return

        with Image.open(path) as im:
            self.image = im.convert("RGB")

        sha = item["sha256"].strip().lower()

        previous = saved.get(sha, {})

        self.note.delete(0, tk.END)
        self.note.insert(
            0,
            previous.get("review_note", "")
        )

        reviewed = sum(
            saved.get(
                r["sha256"].strip().lower(), {}
            ).get("status") in VALID_STATUSES
            for r in self.items
        )

        self.progress.set(
            f"Vaizdas {self.index + 1}/106 "
            f"| Perziureta: {reviewed}/106"
        )

        self.info.set(
            f"TEST ID: {item['test_id']} "
            f"| Pradine klase: No fracture "
            f"| Busena: {previous.get('status', 'PENDING')}"
        )

        self.reset_image()

    def draw_image(self):

        if self.image is None:
            return

        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()

        if cw < 50 or ch < 50:
            return

        image = self.image.copy()

        image = ImageEnhance.Brightness(image).enhance(
            self.brightness.get()
        )

        image = ImageEnhance.Contrast(image).enhance(
            self.contrast.get()
        )

        image.thumbnail(
            (max(1, cw - 25), max(1, ch - 25)),
            Image.Resampling.LANCZOS
        )

        self.photo = ImageTk.PhotoImage(image)

        self.canvas.delete("all")

        self.canvas.create_image(
            cw // 2,
            ch // 2,
            image=self.photo,
            anchor="center"
        )

    def reset_image(self):
        self.brightness.set(1.0)
        self.contrast.set(1.0)
        self.draw_image()

    def save_status(self):

        buffer = io.StringIO(newline="")

        writer = csv.DictWriter(
            buffer,
            fieldnames=FIELDS
        )

        writer.writeheader()

        for sha, row in sorted(saved.items()):
            writer.writerow({
                key: row.get(key, "")
                for key in FIELDS
            })

        atomic_write(
            STATUS,
            buffer.getvalue()
        )

    def save(self, status):

        item = self.items[self.index]
        sha = item["sha256"].strip().lower()

        saved[sha] = {
            "test_id": item["test_id"],
            "sha256": sha,
            "status": status,
            "review_note": self.note.get().strip()
        }

        self.save_status()

        if self.index < len(self.items) - 1:
            self.index += 1
            self.load_current()
        else:
            messagebox.showinfo(
                "Perziura baigta",
                "Pasiektas paskutinis TEST vaizdas."
            )
            self.load_current()

    def next(self):
        if self.index < len(self.items) - 1:
            self.index += 1
            self.load_current()

    def previous(self):
        if self.index > 0:
            self.index -= 1
            self.load_current()


if __name__ == "__main__":
    root = tk.Tk()
    app = NegativeReviewApp(root)
    root.mainloop()
