from pathlib import Path
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk, ImageOps
import csv
import json
import os

ROOT = Path(__file__).resolve().parent

PEDIA_CSV = (
    ROOT / "results/v4_pediashf_original_vs_manual_review_v1"
    / "PediaSHF_97_original_vs_manual.csv"
)

V4_CSV = (
    ROOT / "results/v4_detection_matching_audit_v1"
    / "V4_all_5188_detection_matching.csv"
)

OUT = ROOT / "results/v4_manual_bbox_annotations_v1"

CANVAS_W = 1100
CANVAS_H = 780

def load_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def read_boxes(path):
    if not path or not Path(path).is_file():
        return []

    boxes = []

    for line in Path(path).read_text(
        encoding="utf-8-sig"
    ).splitlines():

        if not line.strip():
            continue

        values = [float(x) for x in line.split()]

        if len(values) != 5:
            raise ValueError(f"Invalid annotation: {path}")

        cls, x, y, w, h = values

        if (
            cls != 0
            or w <= 0 or h <= 0
            or x - w / 2 < -1e-6
            or y - h / 2 < -1e-6
            or x + w / 2 > 1 + 1e-6
            or y + h / 2 > 1 + 1e-6
        ):
            raise ValueError(f"Invalid coordinates: {path}")

        boxes.append((x, y, w, h))

    return boxes

def load_existing_records():
    path = OUT / "review_records.json"

    if not path.is_file():
        return {}

    return json.loads(path.read_text(encoding="utf-8"))

def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")

    temp.write_text(content, encoding="utf-8")
    os.replace(temp, path)

class Annotator:
    def __init__(self, root):
        self.root = root
        self.root.title("V4 – Žastikaulio lūžių BBox anotavimas")
        self.root.geometry("1250x1040")

        self.pedia = load_csv(PEDIA_CSV)

        all_v4 = load_csv(V4_CSV)

        self.bone = [
            row for row in all_v4
            if row["source"].strip().lower() == "bonefract"
            and row["decision"] == "NEW_BBOX_REQUIRED"
            and int(row["class_id"]) == 1
        ]

        if len(self.pedia) != 97 or len(self.bone) != 200:
            raise RuntimeError(
                f"Expected PediaSHF=97, BoneFract=200; "
                f"got {len(self.pedia)}, {len(self.bone)}"
            )


        # V4: remaining positive images without fracture BBox.
        reviewed_pedia_sha = {
            row["sha256"].strip().lower()
            for row in self.pedia
        }

        self.remaining = [
            row for row in all_v4
            if row["decision"] == "NEW_BBOX_REQUIRED"
            and int(row["class_id"]) == 1
            and (
                row["source"].strip().lower() == "mura"
                or (
                    row["source"].strip().lower() == "pediashf"
                    and row["sha256"].strip().lower()
                        not in reviewed_pedia_sha
                )
            )
        ]

        self.remaining.sort(
            key=lambda r: (
                r["source"],
                r["v4_split"],
                r["sha256"]
            )
        )

        source_counts = {
            "MURA": sum(
                r["source"].strip().lower() == "mura"
                for r in self.remaining
            ),
            "PediaSHF": sum(
                r["source"].strip().lower() == "pediashf"
                for r in self.remaining
            ),
        }

        if (
            len(self.remaining) != 25
            or source_counts["MURA"] != 18
            or source_counts["PediaSHF"] != 7
        ):
            raise RuntimeError(
                "Expected 18 MURA + 7 PediaSHF; "
                f"found {source_counts}"
            )

        self.records = load_existing_records()
        self.mode = tk.StringVar(value="PediaSHF")
        self.index = 0

        self.image = None
        self.photo = None
        self.boxes = []
        self.saved = True

        self.img_w = 0
        self.img_h = 0
        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0

        self.drag_start = None
        self.temp_rect = None

        self.create_ui()
        self.load_current()

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.on_close
        )

    def create_ui(self):
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill="x")

        ttk.Label(
            top,
            text="Rinkinys:"
        ).pack(side="left")

        mode = ttk.Combobox(
            top,
            textvariable=self.mode,
            values=["PediaSHF", "BoneFract", "Like 25"],
            width=18,
            state="readonly"
        )

        mode.pack(side="left", padx=8)
        mode.bind(
            "<<ComboboxSelected>>",
            self.change_mode
        )

        ttk.Button(
            top, text="◀ Ankstesnis",
            command=self.previous
        ).pack(side="left", padx=4)

        ttk.Button(
            top, text="Kitas ▶",
            command=self.next
        ).pack(side="left", padx=4)

        ttk.Button(
            top, text="Tik nepatvirtinti",
            command=self.next_pending
        ).pack(side="left", padx=10)

        self.status = ttk.Label(
            self.root,
            font=("Segoe UI", 11, "bold")
        )
        self.status.pack(pady=5)

        self.canvas = tk.Canvas(
            self.root,
            width=CANVAS_W,
            height=CANVAS_H,
            bg="#111111",
            cursor="crosshair"
        )
        self.canvas.pack()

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

        controls = ttk.Frame(
            self.root, padding=12
        )
        controls.pack(fill="x")

        self.original_btn = ttk.Button(
            controls,
            text="Raudonas – originalus",
            command=self.use_original
        )

        self.original_btn.pack(
            side="left", padx=4
        )

        self.manual_btn = ttk.Button(
            controls,
            text="Žalias – V3 manual",
            command=self.use_manual
        )

        self.manual_btn.pack(
            side="left", padx=4
        )

        ttk.Button(
            controls,
            text="↶ Atšaukti paskutinį BBox",
            command=self.undo
        ).pack(side="left", padx=4)

        ttk.Button(
            controls,
            text="Išvalyti BBox",
            command=self.clear
        ).pack(side="left", padx=4)

        ttk.Button(
            controls,
            text="✓ Patvirtinti ir išsaugoti",
            command=self.approve
        ).pack(side="left", padx=12)

        self.notes = tk.StringVar()

        notes_row = ttk.Frame(
            self.root, padding=(12, 0)
        )
        notes_row.pack(fill="x")

        ttk.Label(
            notes_row,
            text="Pastabos:"
        ).pack(side="left")

        ttk.Entry(
            notes_row,
            textvariable=self.notes,
            width=100
        ).pack(
            side="left",
            fill="x",
            expand=True,
            padx=8
        )

        self.help_label = ttk.Label(
            self.root,
            text=(
                "BBox piešimas: laikyk kairį pelės klavišą "
                "ir apibrėžk lūžio sritį. "
                "Galima pažymėti kelis BBox."
            ),
            wraplength=1100
        )
        self.help_label.pack(pady=8)

    def dataset(self):
        mode = self.mode.get()

        if mode == "PediaSHF":
            return self.pedia

        if mode == "BoneFract":
            return self.bone

        if mode == "Like 25":
            return self.remaining

        raise ValueError(f"Unknown mode: {mode}")

    def current(self):
        return self.dataset()[self.index]

    def current_key(self):
        return (
            self.mode.get()
            + ":"
            + self.current()["sha256"].lower()
        )

    def has_unsaved_changes(self):
        if self.saved:
            return False

        return not messagebox.askyesno(
            "Neišsaugoti pakeitimai",
            "Yra neišsaugotų pakeitimų. Juos atmesti?"
        )

    def change_mode(self, event=None):
        if self.has_unsaved_changes():
            self.mode.set(self.loaded_mode)
            return

        self.index = 0
        self.load_current()

    def previous(self):
        if self.has_unsaved_changes():
            return

        self.index = max(0, self.index - 1)
        self.load_current()

    def next(self):
        if self.has_unsaved_changes():
            return

        self.index = min(
            len(self.dataset()) - 1,
            self.index + 1
        )
        self.load_current()

    def next_pending(self):
        if self.has_unsaved_changes():
            return

        data = self.dataset()

        for idx in range(
            self.index + 1,
            len(data)
        ):
            key = (
                self.mode.get()
                + ":"
                + data[idx]["sha256"].lower()
            )

            if key not in self.records:
                self.index = idx
                self.load_current()
                return

        messagebox.showinfo(
            "Peržiūra",
            "Daugiau nepatvirtintų vaizdų šiame rinkinyje nėra."
        )

    def load_current(self):
        self.loaded_mode = self.mode.get()

        row = self.current()
        image_path = Path(row["image_path"])

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        with Image.open(image_path) as source:
            self.image = ImageOps.exif_transpose(
                source
            ).convert("RGB").copy()

        self.img_w, self.img_h = self.image.size

        self.scale = min(
            CANVAS_W / self.img_w,
            CANVAS_H / self.img_h
        )

        width = round(self.img_w * self.scale)
        height = round(self.img_h * self.scale)

        self.offset_x = (CANVAS_W - width) // 2
        self.offset_y = (CANVAS_H - height) // 2

        resized = self.image.resize(
            (width, height),
            Image.Resampling.LANCZOS
        )

        self.photo = ImageTk.PhotoImage(resized)

        self.canvas.delete("all")

        self.canvas.create_image(
            self.offset_x,
            self.offset_y,
            anchor="nw",
            image=self.photo
        )

        self.drag_start = None
        self.temp_rect = None

        key = self.current_key()
        saved_record = self.records.get(key)

        if saved_record:
            label_path = Path(saved_record["label_path"])

            self.boxes = read_boxes(label_path)
            self.notes.set(
                saved_record.get("notes", "")
            )
        else:
            self.boxes = []
            self.notes.set("")

        self.saved = True

        if self.mode.get() == "PediaSHF":
            self.original_btn.configure(
                state="normal"
            )
            self.manual_btn.configure(
                state="normal"
            )
        else:
            self.original_btn.configure(
                state="disabled"
            )
            self.manual_btn.configure(
                state="disabled"
            )

        self.redraw_boxes()
        self.update_status()

    def update_status(self):
        total = len(self.dataset())

        prefix = self.mode.get() + ":"

        completed = sum(
            key.startswith(prefix)
            for key in self.records
        )

        row = self.current()

        approved = (
            "PATVIRTINTA"
            if self.current_key() in self.records
            else "NEPATVIRTINTA"
        )

        self.status.config(
            text=(
                f"{self.mode.get()} | "
                f"{self.index + 1}/{total} | "
                f"{row['v4_split'].upper()} | "
                f"BBox: {len(self.boxes)} | "
                f"{approved} | "
                f"Progresas: {completed}/{total}"
            )
        )

    def to_canvas_box(self, box):
        x, y, w, h = box

        x1 = self.offset_x + (
            x - w / 2
        ) * self.img_w * self.scale

        y1 = self.offset_y + (
            y - h / 2
        ) * self.img_h * self.scale

        x2 = self.offset_x + (
            x + w / 2
        ) * self.img_w * self.scale

        y2 = self.offset_y + (
            y + h / 2
        ) * self.img_h * self.scale

        return x1, y1, x2, y2

    def redraw_boxes(self):
        self.canvas.delete("bbox")

        for idx, box in enumerate(
            self.boxes, start=1
        ):
            coords = self.to_canvas_box(box)

            self.canvas.create_rectangle(
                *coords,
                outline="#00ff66",
                width=3,
                tags="bbox"
            )

            self.canvas.create_text(
                coords[0] + 5,
                coords[1] + 5,
                text=str(idx),
                fill="#00ff66",
                anchor="nw",
                tags="bbox"
            )

        self.update_status()

    def use_original(self):
        if self.mode.get() != "PediaSHF":
            return

        self.boxes = read_boxes(
            self.current()["original_bbox_path"]
        )

        self.saved = False
        self.redraw_boxes()

    def use_manual(self):
        if self.mode.get() != "PediaSHF":
            return

        self.boxes = read_boxes(
            self.current()["manual_bbox_path"]
        )

        self.saved = False
        self.redraw_boxes()

    def clamp(self, x, y):
        left = self.offset_x
        top = self.offset_y

        right = left + self.img_w * self.scale
        bottom = top + self.img_h * self.scale

        x = max(left, min(right, x))
        y = max(top, min(bottom, y))

        return x, y

    def mouse_down(self, event):
        x, y = self.clamp(event.x, event.y)

        self.drag_start = (x, y)

    def mouse_move(self, event):
        if self.drag_start is None:
            return

        x, y = self.clamp(event.x, event.y)

        if self.temp_rect:
            self.canvas.delete(self.temp_rect)

        self.temp_rect = self.canvas.create_rectangle(
            self.drag_start[0],
            self.drag_start[1],
            x,
            y,
            outline="yellow",
            width=2,
            dash=(5, 3)
        )

    def mouse_up(self, event):
        if self.drag_start is None:
            return

        x2, y2 = self.clamp(event.x, event.y)
        x1, y1 = self.drag_start

        self.drag_start = None

        if self.temp_rect:
            self.canvas.delete(self.temp_rect)
            self.temp_rect = None

        left, right = sorted([x1, x2])
        top, bottom = sorted([y1, y2])

        if right - left < 6 or bottom - top < 6:
            return

        xc = (
            ((left + right) / 2 - self.offset_x)
            / (self.img_w * self.scale)
        )

        yc = (
            ((top + bottom) / 2 - self.offset_y)
            / (self.img_h * self.scale)
        )

        w = (
            (right - left)
            / (self.img_w * self.scale)
        )

        h = (
            (bottom - top)
            / (self.img_h * self.scale)
        )

        self.boxes.append((xc, yc, w, h))
        self.saved = False

        self.redraw_boxes()

    def undo(self):
        if self.boxes:
            self.boxes.pop()
            self.saved = False
            self.redraw_boxes()

    def clear(self):
        if self.boxes:
            if not messagebox.askyesno(
                "Išvalyti",
                "Pašalinti visus šio vaizdo BBox?"
            ):
                return

        self.boxes = []
        self.saved = False
        self.redraw_boxes()

    def approve(self):
        if not self.boxes:
            messagebox.showwarning(
                "Trūksta BBox",
                "Teigiamai rentgenogramai "
                "būtina pažymėti bent vieną lūžio BBox."
            )
            return

        for x, y, w, h in self.boxes:
            if (
                w <= 0 or h <= 0
                or x - w / 2 < -1e-6
                or y - h / 2 < -1e-6
                or x + w / 2 > 1 + 1e-6
                or y + h / 2 > 1 + 1e-6
            ):
                messagebox.showerror(
                    "Klaida",
                    "BBox koordinatės netinkamos."
                )
                return

        row = self.current()
        sha = row["sha256"].lower()

        label_path = (
            OUT
            / self.mode.get()
            / "labels"
            / f"{sha}.txt"
        )

        lines = []

        for x, y, w, h in self.boxes:
            lines.append(
                f"0 {x:.8f} {y:.8f} "
                f"{w:.8f} {h:.8f}"
            )

        content = "\n".join(lines) + "\n"

        atomic_write(label_path, content)

        key = self.current_key()

        self.records[key] = {
            "sha256": sha,
            "source": self.mode.get(),
            "v4_split": row["v4_split"],
            "image_path": row["image_path"],
            "label_path": str(label_path),
            "bbox_count": len(self.boxes),
            "notes": self.notes.get(),
            "reviewed_at": datetime.now().isoformat(),
            "review_status": "MANUALLY_APPROVED"
        }

        atomic_write(
            OUT / "review_records.json",
            json.dumps(
                self.records,
                indent=2,
                ensure_ascii=False
            )
        )

        self.saved = True
        self.update_status()

        if self.index < len(self.dataset()) - 1:
            self.index += 1
            self.load_current()
        else:
            messagebox.showinfo(
                "Baigta",
                "Pasiektas paskutinis šio rinkinio vaizdas."
            )

    def on_close(self):
        if self.has_unsaved_changes():
            return

        self.root.destroy()

def main():
    OUT.mkdir(parents=True, exist_ok=True)

    root = tk.Tk()
    app = Annotator(root)

    root.mainloop()

if __name__ == "__main__":
    main()
