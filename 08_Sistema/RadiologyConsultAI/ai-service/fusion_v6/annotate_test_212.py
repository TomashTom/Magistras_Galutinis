from pathlib import Path
import csv
import json
import os
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")
EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

TEST = EXP / "data/splits/locked_test_212/locked_test_212.csv"
BBOX = EXP / "data/registry_v3/fracture_bbox_registry_v3_extended.csv"

OUT = EXP / "data/test_212_annotations"
LABELS = OUT / "labels"
STATUS = OUT / "review_status.csv"

LABELS.mkdir(parents=True, exist_ok=True)

def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(str(path))
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def atomic_text(path, content):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content, encoding="utf-8")
    os.replace(temp, path)

test = [
    r for r in read_csv(TEST)
    if r["gt_fracture"].strip() == "1"
]

bbox_registry = {}

for r in read_csv(BBOX):
    sha = r["sha256"].strip().lower()
    bbox_registry.setdefault(sha, []).append(r)

saved_status = {}

if STATUS.exists():
    for r in read_csv(STATUS):
        saved_status[r["sha256"]] = r

def resolve_path(value):
    if not value:
        return None

    p = Path(value)

    for candidate in [p, ROOT / p, EXP / p]:
        if candidate.is_file():
            return candidate

    return None

def read_boxes(path, width, height):
    boxes = []

    if not path or not path.is_file():
        return boxes

    for line in path.read_text(
        encoding="utf-8-sig"
    ).splitlines():

        parts = line.strip().split()

        if not parts:
            continue

        if len(parts) != 5:
            continue

        try:
            cls = int(parts[0])
            cx, cy, w, h = map(float, parts[1:])
        except ValueError:
            continue

        if cls != 0:
            continue

        if not (
            0 <= cx <= 1
            and 0 <= cy <= 1
            and 0 < w <= 1
            and 0 < h <= 1
        ):
            continue

        x1 = (cx - w / 2) * width
        y1 = (cy - h / 2) * height
        x2 = (cx + w / 2) * width
        y2 = (cy + h / 2) * height

        if (
            x1 < 0 or y1 < 0
            or x2 > width or y2 > height
        ):
            continue

        boxes.append((x1, y1, x2, y2))

    return boxes

def boxes_to_yolo(boxes, width, height):
    result = []

    for x1, y1, x2, y2 in boxes:
        cx = ((x1 + x2) / 2) / width
        cy = ((y1 + y2) / 2) / height
        w = (x2 - x1) / width
        h = (y2 - y1) / height

        result.append(
            f"0 {cx:.8f} {cy:.8f} {w:.8f} {h:.8f}"
        )

    return "\n".join(result) + ("\n" if result else "")

class AnnotationApp:

    def __init__(self, root):
        self.root = root
        self.root.title("TEST-212 | Fracture BBox Annotation")
        self.root.geometry("1250x900")

        self.items = test
        self.index = 0

        self.image = None
        self.photo = None
        self.boxes = []

        self.scale = 1
        self.offset_x = 0
        self.offset_y = 0

        self.start = None
        self.preview = None

        self.zone = tk.StringVar(value="Uncertain")
        self.info = tk.StringVar()
        self.progress = tk.StringVar()

        self.create_ui()

        # Pradedame nuo pirmo nepatvirtinto vaizdo.
        for i, item in enumerate(self.items):
            sha = item["sha256"].strip().lower()
            state = saved_status.get(sha, {}).get("status", "")

            if state not in {"CONFIRMED", "UNCERTAIN"}:
                self.index = i
                break

        self.load_current()

    def create_ui(self):

        top = ttk.Frame(self.root, padding=10)
        top.pack(fill="x")

        ttk.Label(
            top,
            text="TEST-212 | Lūžių anotavimas",
            font=("Arial", 16, "bold")
        ).pack(anchor="w")

        ttk.Label(
            top,
            textvariable=self.progress,
            font=("Arial", 11)
        ).pack(anchor="w", pady=5)

        ttk.Label(
            top,
            textvariable=self.info,
            wraplength=1150
        ).pack(anchor="w")

        self.canvas = tk.Canvas(
            self.root,
            bg="#202020",
            cursor="cross"
        )
        self.canvas.pack(
            fill="both",
            expand=True,
            padx=10,
            pady=5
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

        self.canvas.bind(
            "<Configure>",
            lambda e: self.draw_image()
        )

        controls = ttk.Frame(self.root, padding=10)
        controls.pack(fill="x")

        ttk.Label(
            controls,
            text="Anatominė zona:"
        ).pack(side="left")

        self.zone_combo = ttk.Combobox(
            controls,
            textvariable=self.zone,
            values=[
                "Proximal",
                "Shaft",
                "Distal",
                "Uncertain"
            ],
            state="readonly",
            width=13
        )
        self.zone_combo.pack(side="left", padx=8)

        ttk.Button(
            controls,
            text="Atšaukti paskutinį BBox",
            command=self.undo
        ).pack(side="left", padx=5)

        ttk.Button(
            controls,
            text="Ištrinti visus BBox",
            command=self.clear
        ).pack(side="left", padx=5)

        ttk.Button(
            controls,
            text="Patvirtinti ir išsaugoti",
            command=lambda: self.save("CONFIRMED")
        ).pack(side="left", padx=5)

        ttk.Button(
            controls,
            text="Neaiškus atvejis",
            command=lambda: self.save("UNCERTAIN")
        ).pack(side="left", padx=5)

        navigation = ttk.Frame(self.root, padding=10)
        navigation.pack(fill="x")

        ttk.Button(
            navigation,
            text="← Ankstesnis",
            command=self.previous
        ).pack(side="left", padx=5)

        ttk.Button(
            navigation,
            text="Kitas →",
            command=self.next
        ).pack(side="left", padx=5)

        ttk.Label(
            navigation,
            text=(
                "Pele braižyk BBox. "
                "S – išsaugoti, "
                "Z – atšaukti, "
                "rodyklės – navigacija."
            )
        ).pack(side="left", padx=20)

        self.root.bind(
            "<KeyPress-s>",
            lambda e: self.save("CONFIRMED")
        )

        self.root.bind(
            "<KeyPress-z>",
            lambda e: self.undo()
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

        sha = item["sha256"].strip().lower()
        path = resolve_path(item["image_path"])

        if path is None:
            messagebox.showerror(
                "Klaida",
                "Nerastas vaizdas:\n" + item["image_path"]
            )
            return

        self.image = Image.open(path).convert("RGB")
        width, height = self.image.size

        custom_label = LABELS / f"{sha}.txt"

        source_label = None
        source_name = "NĖRA"

        if custom_label.exists():
            source_label = custom_label
            source_name = "IŠSAUGOTA TEST ANOTACIJA"

        else:
            candidates = bbox_registry.get(sha, [])

            for candidate in candidates:
                if candidate.get("label_status") not in {
                    "VALID",
                    "VALID_PREVIOUS_AUDIT"
                }:
                    continue

                p = resolve_path(
                    candidate.get("label_path", "")
                )

                if p is not None:
                    source_label = p
                    source_name = candidate.get(
                        "annotation_source", "REGISTRAS"
                    )
                    break

        self.boxes = read_boxes(
            source_label, width, height
        )

        previous = saved_status.get(sha)

        if previous:
            selected_zone = previous.get(
                "reviewed_zone", "Uncertain"
            )
        else:
            selected_zone = item.get(
                "gt_zone", "Uncertain"
            )

        if selected_zone not in {
            "Proximal", "Shaft", "Distal", "Uncertain"
        }:
            selected_zone = "Uncertain"

        self.zone.set(selected_zone)

        completed = sum(
            saved_status.get(
                x["sha256"].strip().lower(), {}
            ).get("status") in {"CONFIRMED", "UNCERTAIN"}
            for x in self.items
        )

        self.progress.set(
            f"Vaizdas {self.index + 1}/{len(self.items)}"
            f" | Peržiūrėta: {completed}/{len(self.items)}"
        )

        previous_status = (
            previous.get("status", "PENDING")
            if previous else "PENDING"
        )

        self.info.set(
            f"TEST ID: {item['test_id']}"
            f" | Zona pagal registrą: {item['gt_zone']}"
            f" | BBox šaltinis: {source_name}"
            f" | BBox: {len(self.boxes)}"
            f" | Būsena: {previous_status}"
        )

        self.draw_image()

    def draw_image(self):

        if self.image is None:
            return

        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()

        if cw < 50 or ch < 50:
            return

        iw, ih = self.image.size

        self.scale = min(
            (cw - 30) / iw,
            (ch - 30) / ih
        )

        dw = max(1, int(iw * self.scale))
        dh = max(1, int(ih * self.scale))

        self.offset_x = (cw - dw) / 2
        self.offset_y = (ch - dh) / 2

        resized = self.image.resize(
            (dw, dh),
            Image.Resampling.LANCZOS
        )

        self.photo = ImageTk.PhotoImage(resized)

        self.canvas.delete("all")

        self.canvas.create_image(
            self.offset_x,
            self.offset_y,
            image=self.photo,
            anchor="nw"
        )

        for i, (x1, y1, x2, y2) in enumerate(
            self.boxes, 1
        ):

            X1 = self.offset_x + x1 * self.scale
            Y1 = self.offset_y + y1 * self.scale

            X2 = self.offset_x + x2 * self.scale
            Y2 = self.offset_y + y2 * self.scale

            self.canvas.create_rectangle(
                X1, Y1, X2, Y2,
                outline="#00ff00",
                width=3
            )

            self.canvas.create_text(
                X1 + 5,
                Y1 + 5,
                text=f"BBox {i}",
                fill="#00ff00",
                anchor="nw"
            )

    def canvas_to_image(self, x, y):

        iw, ih = self.image.size

        ix = (x - self.offset_x) / self.scale
        iy = (y - self.offset_y) / self.scale

        ix = max(0, min(iw, ix))
        iy = max(0, min(ih, iy))

        return ix, iy

    def mouse_down(self, event):

        if self.image is None:
            return

        self.start = self.canvas_to_image(
            event.x, event.y
        )

    def mouse_move(self, event):

        if self.start is None:
            return

        self.draw_image()

        x1, y1 = self.start
        x2, y2 = self.canvas_to_image(
            event.x, event.y
        )

        self.canvas.create_rectangle(
            self.offset_x + x1 * self.scale,
            self.offset_y + y1 * self.scale,
            self.offset_x + x2 * self.scale,
            self.offset_y + y2 * self.scale,
            outline="yellow",
            width=2,
            dash=(5, 3)
        )

    def mouse_up(self, event):

        if self.start is None:
            return

        x1, y1 = self.start

        x2, y2 = self.canvas_to_image(
            event.x, event.y
        )

        self.start = None

        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))

        if x2 - x1 < 5 or y2 - y1 < 5:
            self.draw_image()
            return

        self.boxes.append(
            (x1, y1, x2, y2)
        )

        self.draw_image()

    def undo(self):

        if self.boxes:
            self.boxes.pop()
            self.draw_image()

    def clear(self):

        if messagebox.askyesno(
            "Patvirtinimas",
            "Ištrinti visus šio vaizdo BBox?"
        ):
            self.boxes = []
            self.draw_image()

    def save_status(self):

        fields = [
            "test_id",
            "sha256",
            "status",
            "reviewed_zone",
            "bbox_count",
            "label_path"
        ]

        lines = []

        import io

        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(
            buffer, fieldnames=fields
        )

        writer.writeheader()

        for sha, row in sorted(saved_status.items()):
            writer.writerow({
                key: row.get(key, "")
                for key in fields
            })

        atomic_text(STATUS, buffer.getvalue())

    def save(self, status):

        item = self.items[self.index]

        sha = item["sha256"].strip().lower()
        width, height = self.image.size

        if status == "CONFIRMED" and not self.boxes:
            messagebox.showwarning(
                "Trūksta BBox",
                "Teigiamai rentgenogramai būtina "
                "pažymėti bent vieną lūžio BBox.\n\n"
                "Jeigu vieta neaiški, rinkis "
                "'Neaiškus atvejis'."
            )
            return

        label_path = LABELS / f"{sha}.txt"

        content = boxes_to_yolo(
            self.boxes, width, height
        )

        atomic_text(label_path, content)

        saved_status[sha] = {
            "test_id": item["test_id"],
            "sha256": sha,
            "status": status,
            "reviewed_zone": self.zone.get(),
            "bbox_count": str(len(self.boxes)),
            "label_path": str(label_path)
        }

        self.save_status()

        if self.index < len(self.items) - 1:
            self.index += 1
            self.load_current()
        else:
            messagebox.showinfo(
                "Baigta",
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

    if len(test) != 106:
        raise RuntimeError(
            f"Tiketasi 106 teigiamu TEST vaizdu, "
            f"rasta {len(test)}."
        )

    root = tk.Tk()
    app = AnnotationApp(root)
    root.mainloop()
