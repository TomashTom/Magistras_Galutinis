from pathlib import Path
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import messagebox
import csv
import hashlib
import json
import os
import tempfile

EXP = Path(__file__).resolve().parent

SPLITS = EXP / "data/splits/classification_v5_mixed_v2"

TEST212 = (
    EXP / "data/splits/locked_test_212/locked_test_212.csv"
)

OUT = EXP / "data/annotations_v5_bonefract_bbox"
LABELS = OUT / "labels"
REVIEWS = OUT / "reviews"

LABELS.mkdir(parents=True, exist_ok=True)
REVIEWS.mkdir(parents=True, exist_ok=True)

def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, temp_path = tempfile.mkstemp(
        prefix=".tmp_bbox_",
        dir=str(path.parent)
    )

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())

        os.replace(temp_path, path)

    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)

print("=" * 75)
print("V5 BONEFRACT - BBOX ANOTAVIMO PROGRAMA")
print("=" * 75)

train = read_csv(SPLITS / "train.csv")
valid = read_csv(SPLITS / "val.csv")
test = read_csv(SPLITS / "test.csv")
test212 = read_csv(TEST212)

if (len(train), len(valid), len(test), len(test212)) != (
    5132, 634, 515, 212
):
    raise RuntimeError("Pasikeite V5 arba TEST212 dydziai.")

protected = {
    str(r["sha256"]).strip().lower()
    for r in test + test212
}

items = []

for split, rows in (("train", train), ("val", valid)):
    for row in rows:
        if (
            row.get("previous_split", "").strip().lower()
            == "v5_manual_review"
            and str(row["class_id"]).strip() == "1"
            and row["source"].strip().lower() == "bonefract"
        ):
            h = row["sha256"].strip().lower()

            if h in protected:
                raise RuntimeError(
                    "TEST vaizdas pateko i anotavimo eile: " + h
                )

            image_path = Path(row["image_path"])

            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            items.append({
                "sha256": h,
                "image_path": image_path,
                "split": split,
            })

items.sort(
    key=lambda x: (
        0 if x["split"] == "train" else 1,
        x["sha256"]
    )
)

if len(items) != 216:
    raise RuntimeError(
        f"Tiketasi 216 nauju teigiamu vaizdu, rasta {len(items)}"
    )

if sum(x["split"] == "train" for x in items) != 192:
    raise RuntimeError("TRAIN nauju teigiamu vaizdu skaicius pasikeite.")

if sum(x["split"] == "val" for x in items) != 24:
    raise RuntimeError("VALID nauju teigiamu vaizdu skaicius pasikeite.")

if len({x["sha256"] for x in items}) != 216:
    raise RuntimeError("Anotavimo eileje yra SHA256 dublikatu.")

def label_path(item):
    return LABELS / (item["sha256"] + ".txt")

def review_path(item):
    return REVIEWS / (item["sha256"] + ".json")

def is_saved(item):
    return label_path(item).is_file()

def is_review(item):
    return review_path(item).is_file()

print("Nauji vaizdai su luziais:", len(items))
print("TRAIN:", sum(x["split"] == "train" for x in items))
print("VALID:", sum(x["split"] == "val" for x in items))
print("Anotaciju katalogas:", OUT)

class BBoxApp:
    def __init__(self, root):
        self.root = root
        self.root.title("V5 BoneFract - Fracture BBox Annotation")
        self.root.geometry("1450x900")
        self.root.minsize(1000, 650)

        self.index = 0

        self.image = None
        self.tk_image = None

        self.boxes = []
        self.start = None
        self.preview = None

        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.zoom = 1.0

        self.dirty = False

        self.build_ui()

        self.root.after(200, self.start_first)

    def build_ui(self):
        top = tk.Frame(self.root, bg="#20252b", height=80)
        top.pack(fill="x")

        self.title_label = tk.Label(
            top,
            text="V5 BoneFract BBox",
            font=("Arial", 16, "bold"),
            fg="white",
            bg="#20252b"
        )
        self.title_label.pack(anchor="w", padx=12, pady=(8, 2))

        self.info = tk.Label(
            top,
            text="",
            font=("Arial", 11),
            fg="#d0d0d0",
            bg="#20252b"
        )
        self.info.pack(anchor="w", padx=12, pady=(0, 8))

        self.canvas = tk.Canvas(
            self.root,
            bg="#111111",
            highlightthickness=0,
            cursor="crosshair"
        )
        self.canvas.pack(fill="both", expand=True)

        bar = tk.Frame(self.root, bg="#20252b")
        bar.pack(fill="x")

        buttons = [
            ("Ankstesnis", self.previous),
            ("Kitas", self.next),
            ("Issaugoti BBox", self.save),
            ("Atsaukti BBox", self.undo),
            ("Isvalyti BBox", self.clear),
            ("Reikia perziuros", self.mark_review),
            ("Padidinti +", self.zoom_in),
            ("Sumazinti -", self.zoom_out),
            ("100 %", self.reset_zoom),
            ("Kitas nepazymetas", self.next_pending),
        ]

        for title, command in buttons:
            tk.Button(
                bar,
                text=title,
                command=command,
                padx=8,
                pady=9,
                font=("Arial", 10)
            ).pack(side="left", padx=3, pady=5)

        self.status = tk.Label(
            self.root,
            text="",
            anchor="w",
            font=("Arial", 10),
            bg="#30363d",
            fg="white",
            padx=12,
            pady=6
        )
        self.status.pack(fill="x")

        self.canvas.bind(
            "<ButtonPress-1>",
            self.mouse_down
        )

        self.canvas.bind(
            "<B1-Motion>",
            self.mouse_move
        )

        self.canvas.bind(
            "<ButtonRelease-1>",
            self.mouse_up
        )

        self.canvas.bind(
            "<Configure>",
            lambda event: self.render()
        )

        self.root.bind("<Control-s>", lambda e: self.save())
        self.root.bind("<Control-z>", lambda e: self.undo())

        self.root.bind("<Right>", lambda e: self.next())
        self.root.bind("<Left>", lambda e: self.previous())

        self.root.bind("<plus>", lambda e: self.zoom_in())
        self.root.bind("<minus>", lambda e: self.zoom_out())

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close
        )

    def start_first(self):
        for i, item in enumerate(items):
            if not is_saved(item) and not is_review(item):
                self.index = i
                break

        self.load()

    def current(self):
        return items[self.index]

    def confirm_discard(self):
        if not self.dirty:
            return True

        return messagebox.askyesno(
            "Neissaugoti pakeitimai",
            "Dabartiniai BBox neissaugoti. "
            "Ar tikrai norite juos atmesti?"
        )

    def load(self):
        item = self.current()

        try:
            if sha_file(item["image_path"]) != item["sha256"]:
                raise RuntimeError(
                    "Vaizdo SHA256 neatitinka V5 manifesto."
                )

            self.image = Image.open(
                item["image_path"]
            ).convert("RGB")

        except Exception as e:
            messagebox.showerror(
                "Vaizdo klaida",
                str(e)
            )
            raise

        self.boxes = []
        self.zoom = 1.0
        self.dirty = False

        path = label_path(item)

        if path.is_file():
            for line in path.read_text(
                encoding="utf-8-sig"
            ).splitlines():

                parts = line.split()

                if len(parts) != 5 or parts[0] != "0":
                    raise RuntimeError(
                        "Netinkama issaugota anotacija: "
                        + str(path)
                    )

                x, y, w, h = map(float, parts[1:])

                if not (
                    0 <= x <= 1 and 0 <= y <= 1
                    and 0 < w <= 1 and 0 < h <= 1
                    and x-w/2 >= -1e-6
                    and y-h/2 >= -1e-6
                    and x+w/2 <= 1+1e-6
                    and y+h/2 <= 1+1e-6
                ):
                    raise RuntimeError(
                        "Netinkamos issaugotos BBox koordinates."
                    )

                iw, ih = self.image.size

                self.boxes.append((
                    (x-w/2)*iw,
                    (y-h/2)*ih,
                    (x+w/2)*iw,
                    (y+h/2)*ih
                ))

        self.update_info()
        self.render()

    def update_info(self):
        item = self.current()

        saved = sum(is_saved(x) for x in items)
        reviews = sum(
            is_review(x) and not is_saved(x)
            for x in items
        )

        pending = len(items) - saved - reviews

        state = (
            "ISS AUGOTA" if is_saved(item)
            else "REVIEW" if is_review(item)
            else "NEPAZY META"
        )

        self.title_label.config(
            text=(
                f"V5 BoneFract | {self.index+1}/{len(items)} "
                f"| {item['split'].upper()}"
            )
        )

        self.info.config(
            text=(
                f"{item['image_path'].name} | "
                f"BBox: {len(self.boxes)} | "
                f"Busena: {state}"
            )
        )

        self.status.config(
            text=(
                f"Issaugota: {saved}/216 | "
                f"Papildoma perziura: {reviews} | "
                f"Liko: {pending} | "
                f"Ctrl+S = issaugoti, Ctrl+Z = atsaukti"
            )
        )

    def render(self):
        if self.image is None:
            return

        self.canvas.delete("all")

        cw = max(self.canvas.winfo_width(), 500)
        ch = max(self.canvas.winfo_height(), 400)

        iw, ih = self.image.size

        fit = min(cw/iw, ch/ih) * 0.96
        self.scale = fit * self.zoom

        dw = max(1, round(iw*self.scale))
        dh = max(1, round(ih*self.scale))

        self.offset_x = (cw-dw)/2
        self.offset_y = (ch-dh)/2

        resized = self.image.resize(
            (dw, dh),
            Image.Resampling.LANCZOS
        )

        self.tk_image = ImageTk.PhotoImage(resized)

        self.canvas.create_image(
            self.offset_x,
            self.offset_y,
            image=self.tk_image,
            anchor="nw"
        )

        for i, box in enumerate(self.boxes, 1):
            x1, y1, x2, y2 = box

            a = self.to_canvas(x1, y1)
            b = self.to_canvas(x2, y2)

            self.canvas.create_rectangle(
                *a, *b,
                outline="#00ff66",
                width=3
            )

            self.canvas.create_text(
                a[0]+5,
                a[1]-8,
                text=f"BBox {i}",
                fill="#00ff66",
                anchor="sw",
                font=("Arial", 11, "bold")
            )

    def to_canvas(self, x, y):
        return (
            self.offset_x+x*self.scale,
            self.offset_y+y*self.scale
        )

    def to_image(self, x, y):
        iw, ih = self.image.size

        xx = (x-self.offset_x)/self.scale
        yy = (y-self.offset_y)/self.scale

        return (
            max(0, min(iw, xx)),
            max(0, min(ih, yy))
        )

    def inside_image(self, x, y):
        iw, ih = self.image.size
        ix = (x-self.offset_x)/self.scale
        iy = (y-self.offset_y)/self.scale

        return 0 <= ix <= iw and 0 <= iy <= ih

    def mouse_down(self, event):
        if self.image is None:
            return

        if not self.inside_image(event.x, event.y):
            return

        self.start = self.to_image(event.x, event.y)

    def mouse_move(self, event):
        if self.start is None:
            return

        self.canvas.delete("preview")

        a = self.to_canvas(*self.start)
        end = self.to_image(event.x, event.y)
        b = self.to_canvas(*end)

        self.canvas.create_rectangle(
            *a, *b,
            outline="yellow",
            width=2,
            dash=(5, 3),
            tags="preview"
        )

    def mouse_up(self, event):
        if self.start is None:
            return

        end = self.to_image(event.x, event.y)

        x1 = min(self.start[0], end[0])
        x2 = max(self.start[0], end[0])
        y1 = min(self.start[1], end[1])
        y2 = max(self.start[1], end[1])

        self.start = None

        # Apsauga nuo atsitiktinio paspaudimo.
        if x2-x1 < 4 or y2-y1 < 4:
            self.render()
            return

        self.boxes.append((x1, y1, x2, y2))
        self.dirty = True

        self.render()
        self.update_info()

    def undo(self):
        if self.boxes:
            self.boxes.pop()
            self.dirty = True
            self.render()
            self.update_info()

    def clear(self):
        if not self.boxes:
            return

        if messagebox.askyesno(
            "Isvalyti",
            "Pasalinti visus dabartinius BBox?"
        ):
            self.boxes.clear()
            self.dirty = True
            self.render()
            self.update_info()

    def save(self):
        if not self.boxes:
            messagebox.showwarning(
                "Nera BBox",
                "Sis vaizdas pazymetas kaip turintis luzi. "
                "Pirmiausia pazymekite bent viena BBox "
                "arba pasirinkite 'Reikia perziuros'."
            )
            return

        item = self.current()

        if item["sha256"] in protected:
            raise RuntimeError("TEST vaizdas negali buti anotuotas.")

        iw, ih = self.image.size

        lines = []

        for x1, y1, x2, y2 in self.boxes:
            x = ((x1+x2)/2)/iw
            y = ((y1+y2)/2)/ih
            w = (x2-x1)/iw
            h = (y2-y1)/ih

            if not (
                0 <= x <= 1 and 0 <= y <= 1
                and 0 < w <= 1 and 0 < h <= 1
            ):
                raise RuntimeError("Netinkamas BBox.")

            lines.append(
                f"0 {x:.8f} {y:.8f} {w:.8f} {h:.8f}"
            )

        atomic_write(
            label_path(item),
            "\n".join(lines)+"\n"
        )

        if review_path(item).exists():
            review_path(item).unlink()

        self.dirty = False
        self.update_info()

        print(
            "SAVED:",
            item["split"],
            item["sha256"],
            "boxes=", len(self.boxes),
            flush=True
        )

    def mark_review(self):
        item = self.current()

        if not self.confirm_discard():
            return

        atomic_write(
            review_path(item),
            json.dumps({
                "sha256": item["sha256"],
                "split": item["split"],
                "status": "REVIEW_REQUIRED",
                "reason": "Manual bbox review required"
            }, indent=2)
        )

        self.dirty = False
        self.update_info()

        self.next()

    def go(self, index):
        if not self.confirm_discard():
            return

        self.index = index % len(items)
        self.load()

    def next(self):
        self.go(self.index+1)

    def previous(self):
        self.go(self.index-1)

    def next_pending(self):
        for step in range(1, len(items)+1):
            i = (self.index+step) % len(items)

            if not is_saved(items[i]) and not is_review(items[i]):
                self.go(i)
                return

        messagebox.showinfo(
            "Baigta",
            "Nerasta daugiau neanotuotu vaizdu. "
            "Patikrinkite papildomai perziurai atidetus atvejus."
        )

    def zoom_in(self):
        self.zoom = min(self.zoom*1.25, 4.0)
        self.render()

    def zoom_out(self):
        self.zoom = max(self.zoom/1.25, 0.5)
        self.render()

    def reset_zoom(self):
        self.zoom = 1.0
        self.render()

    def close(self):
        if self.confirm_discard():
            self.root.destroy()

root = tk.Tk()
app = BBoxApp(root)
root.mainloop()

print("\nV5 BBox anotavimo programa uzdaryta.")
print("Issaugotos anotacijos liko kataloge:", LABELS)
