from pathlib import Path
import csv
import os
import io
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk, ImageEnhance

ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")
EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

TEST = EXP / "data/splits/locked_test_212/locked_test_212.csv"

ANN = EXP / "data/test_212_annotations"
NEG_STATUS = ANN / "negative_review_status.csv"

OUT = ANN / "suspected_negative_review"
LABELS = OUT / "labels"
STATUS = OUT / "review_status.csv"

LABELS.mkdir(parents=True, exist_ok=True)

FIELDS = [
    "test_id", "sha256", "review_decision",
    "reviewed_zone", "bbox_count", "label_path",
    "review_note"
]

def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def atomic_write(path, content):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8-sig")
    os.replace(tmp, path)

test = load_csv(TEST)
negative_reviews = {
    r["sha256"].strip().lower(): r
    for r in load_csv(NEG_STATUS)
}

items = [
    r for r in test
    if r["gt_fracture"].strip() == "0"
    and negative_reviews.get(
        r["sha256"].strip().lower(), {}
    ).get("status") == "SUSPECTED_FRACTURE"
]

if len(items) != 7:
    raise RuntimeError(
        f"Tiketasi 7 itartinu vaizdu, rasta {len(items)}. "
        "Patikrink negative_review_status.csv."
    )

saved = {}

if STATUS.exists():
    saved = {
        r["sha256"].strip().lower(): r
        for r in load_csv(STATUS)
    }

def read_boxes(path, width, height):
    boxes = []
    if not path.exists():
        return boxes

    for line in path.read_text(
        encoding="utf-8-sig"
    ).splitlines():

        parts = line.split()
        if len(parts) != 5:
            continue

        try:
            cls = int(parts[0])
            cx, cy, w, h = map(float, parts[1:])
        except ValueError:
            continue

        if cls != 0:
            continue

        x1 = (cx-w/2)*width
        y1 = (cy-h/2)*height
        x2 = (cx+w/2)*width
        y2 = (cy+h/2)*height

        if (
            x1 >= -0.01 and y1 >= -0.01
            and x2 <= width+0.01
            and y2 <= height+0.01
            and x2 > x1 and y2 > y1
        ):
            boxes.append((x1, y1, x2, y2))

    return boxes

def to_yolo(boxes, width, height):
    lines = []

    for x1, y1, x2, y2 in boxes:
        cx = (x1+x2)/(2*width)
        cy = (y1+y2)/(2*height)
        w = (x2-x1)/width
        h = (y2-y1)/height

        lines.append(
            f"0 {cx:.8f} {cy:.8f} {w:.8f} {h:.8f}"
        )

    return "\n".join(lines) + ("\n" if lines else "")

class App:

    def __init__(self, root):
        self.root = root
        root.title("TEST-212 | 7 itartinu luzio atveju perziura")
        root.geometry("1250x900")
        root.minsize(850, 600)

        self.index = 0
        self.image = None
        self.photo = None
        self.boxes = []
        self.start = None

        self.scale = 1
        self.ox = 0
        self.oy = 0

        self.zone = tk.StringVar(value="Uncertain")
        self.brightness = tk.DoubleVar(value=1.0)
        self.contrast = tk.DoubleVar(value=1.0)

        self.info = tk.StringVar()

        header = ttk.Frame(root, padding=10)
        header.pack(fill="x")

        ttk.Label(
            header,
            text="7 įtartinų TEST rentgenogramų peržiūra",
            font=("Arial", 16, "bold")
        ).pack(anchor="w")

        ttk.Label(
            header,
            textvariable=self.info,
            wraplength=1150
        ).pack(anchor="w", pady=5)

        bottom = ttk.Frame(root, padding=10)
        bottom.pack(side="bottom", fill="x")

        row1 = ttk.Frame(bottom)
        row1.pack(fill="x", pady=4)

        ttk.Label(
            row1, text="Lūžio zona:"
        ).pack(side="left")

        ttk.Combobox(
            row1,
            textvariable=self.zone,
            values=[
                "Proximal", "Shaft",
                "Distal", "Uncertain"
            ],
            state="readonly",
            width=14
        ).pack(side="left", padx=8)

        ttk.Button(
            row1,
            text="Atšaukti BBox",
            command=self.undo
        ).pack(side="left", padx=5)

        ttk.Button(
            row1,
            text="Ištrinti visus BBox",
            command=self.clear
        ).pack(side="left", padx=5)

        row2 = ttk.Frame(bottom)
        row2.pack(fill="x", pady=4)

        ttk.Button(
            row2,
            text="PATVIRTINU ĮTARIAMĄ LŪŽĮ",
            command=lambda: self.save("USER_CONFIRMED_FRACTURE")
        ).pack(side="left", padx=5)

        ttk.Button(
            row2,
            text="Palikti įtartiną",
            command=lambda: self.save("SUSPECTED_FRACTURE")
        ).pack(side="left", padx=5)

        ttk.Button(
            row2,
            text="Atšaukti įtarimą",
            command=lambda: self.save("NO_FRACTURE_ON_REVIEW")
        ).pack(side="left", padx=5)

        row3 = ttk.Frame(bottom)
        row3.pack(fill="x", pady=4)

        ttk.Button(
            row3,
            text="← Ankstesnis",
            command=self.previous
        ).pack(side="left", padx=5)

        ttk.Button(
            row3,
            text="Kitas →",
            command=self.next
        ).pack(side="left", padx=5)

        ttk.Label(
            row3, text="Pastaba:"
        ).pack(side="left", padx=(15,5))

        self.note = ttk.Entry(row3, width=50)
        self.note.pack(side="left", fill="x", expand=True)

        row4 = ttk.Frame(bottom)
        row4.pack(fill="x", pady=4)

        ttk.Label(
            row4, text="Ryškumas"
        ).pack(side="left")

        ttk.Scale(
            row4,
            from_=0.5,
            to=2.5,
            variable=self.brightness,
            length=160,
            command=lambda _: self.draw()
        ).pack(side="left", padx=8)

        ttk.Label(
            row4, text="Kontrastas"
        ).pack(side="left", padx=(15, 0))

        ttk.Scale(
            row4,
            from_=0.5,
            to=3.0,
            variable=self.contrast,
            length=160,
            command=lambda _: self.draw()
        ).pack(side="left", padx=8)

        ttk.Button(
            row4,
            text="Atstatyti",
            command=self.reset
        ).pack(side="left", padx=10)

        self.canvas = tk.Canvas(
            root,
            bg="#202020",
            cursor="cross"
        )
        self.canvas.pack(
            fill="both", expand=True,
            padx=10, pady=5
        )

        self.canvas.bind(
            "<Configure>",
            lambda e: self.draw()
        )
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

        for i, item in enumerate(items):
            sha = item["sha256"].strip().lower()
            if sha not in saved:
                self.index = i
                break

        self.load_current()

    def load_current(self):
        item = items[self.index]
        sha = item["sha256"].strip().lower()

        with Image.open(item["image_path"]) as im:
            self.image = im.convert("RGB")

        w, h = self.image.size
        self.boxes = read_boxes(
            LABELS / f"{sha}.txt", w, h
        )

        previous = saved.get(sha, {})
        self.zone.set(
            previous.get("reviewed_zone", "Uncertain")
        )

        self.note.delete(0, tk.END)
        self.note.insert(
            0,
            previous.get(
                "review_note",
                negative_reviews.get(
                    sha, {}
                ).get("review_note", "")
            )
        )

        self.info.set(
            f"Vaizdas {self.index+1}/7 "
            f"| ID: {item['test_id']} "
            f"| Pradinė klasė: No fracture "
            f"| BBox: {len(self.boxes)} "
            f"| Sprendimas: "
            f"{previous.get('review_decision', 'PENDING')}"
        )

        self.reset()

    def reset(self):
        self.brightness.set(1.0)
        self.contrast.set(1.0)
        self.draw()

    def draw(self):
        if self.image is None:
            return

        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()

        if cw < 50 or ch < 50:
            return

        iw, ih = self.image.size

        self.scale = min(
            (cw-30)/iw,
            (ch-30)/ih
        )

        dw = int(iw*self.scale)
        dh = int(ih*self.scale)

        self.ox = (cw-dw)/2
        self.oy = (ch-dh)/2

        img = self.image.copy()

        img = ImageEnhance.Brightness(img).enhance(
            self.brightness.get()
        )
        img = ImageEnhance.Contrast(img).enhance(
            self.contrast.get()
        )

        img = img.resize(
            (dw, dh),
            Image.Resampling.LANCZOS
        )

        self.photo = ImageTk.PhotoImage(img)

        self.canvas.delete("all")

        self.canvas.create_image(
            self.ox, self.oy,
            image=self.photo,
            anchor="nw"
        )

        for i, (x1,y1,x2,y2) in enumerate(
            self.boxes, 1
        ):
            self.canvas.create_rectangle(
                self.ox+x1*self.scale,
                self.oy+y1*self.scale,
                self.ox+x2*self.scale,
                self.oy+y2*self.scale,
                outline="#00ff00",
                width=3
            )

    def position(self, x, y):
        iw, ih = self.image.size

        ix = (x-self.ox)/self.scale
        iy = (y-self.oy)/self.scale

        return (
            max(0, min(iw, ix)),
            max(0, min(ih, iy))
        )

    def mouse_down(self, event):
        self.start = self.position(
            event.x, event.y
        )

    def mouse_move(self, event):
        if self.start is None:
            return

        self.draw()

        x1,y1 = self.start
        x2,y2 = self.position(
            event.x, event.y
        )

        self.canvas.create_rectangle(
            self.ox+x1*self.scale,
            self.oy+y1*self.scale,
            self.ox+x2*self.scale,
            self.oy+y2*self.scale,
            outline="yellow",
            width=2
        )

    def mouse_up(self, event):
        if self.start is None:
            return

        x1,y1 = self.start
        x2,y2 = self.position(
            event.x, event.y
        )

        self.start = None

        x1,x2 = sorted((x1,x2))
        y1,y2 = sorted((y1,y2))

        if x2-x1 >= 5 and y2-y1 >= 5:
            self.boxes.append(
                (x1,y1,x2,y2)
            )

        self.draw()

    def undo(self):
        if self.boxes:
            self.boxes.pop()
            self.draw()

    def clear(self):
        if messagebox.askyesno(
            "Patvirtinimas",
            "Ištrinti visus šio vaizdo BBox?"
        ):
            self.boxes.clear()
            self.draw()

    def save(self, decision):
        item = items[self.index]
        sha = item["sha256"].strip().lower()

        if (
            decision == "USER_CONFIRMED_FRACTURE"
            and not self.boxes
        ):
            messagebox.showwarning(
                "Trūksta BBox",
                "Pirmiausia pažymėk įtariamo "
                "lūžio vietą."
            )
            return

        w,h = self.image.size
        path = LABELS / f"{sha}.txt"

        # Tik nepriklausomas anotaciju katalogas.
        atomic_write(
            path,
            to_yolo(self.boxes,w,h)
        )

        saved[sha] = {
            "test_id": item["test_id"],
            "sha256": sha,
            "review_decision": decision,
            "reviewed_zone": self.zone.get(),
            "bbox_count": str(len(self.boxes)),
            "label_path": str(path),
            "review_note": self.note.get().strip()
        }

        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(
            buffer, fieldnames=FIELDS
        )
        writer.writeheader()

        for row in sorted(
            saved.values(),
            key=lambda r:r["test_id"]
        ):
            writer.writerow(row)

        atomic_write(
            STATUS,
            buffer.getvalue()
        )

        if self.index < len(items)-1:
            self.index += 1
            self.load_current()
        else:
            messagebox.showinfo(
                "Baigta",
                "Visi 7 vaizdai pasiekti. "
                "Rezultatai išsaugoti."
            )
            self.load_current()

    def next(self):
        if self.index < len(items)-1:
            self.index += 1
            self.load_current()

    def previous(self):
        if self.index > 0:
            self.index -= 1
            self.load_current()


root = tk.Tk()
app = App(root)
root.mainloop()

print("\nPERZIUROS REZULTATAI")

if STATUS.exists():
    from collections import Counter
    rows = load_csv(STATUS)

    print("Perziureta:", len(rows), "/ 7")
    print(
        "Sprendimai:",
        dict(Counter(
            r["review_decision"] for r in rows
        ))
    )
    print("Rezultatai:", STATUS)
