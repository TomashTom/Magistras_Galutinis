from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import pandas as pd
import json
import shutil
import os
from datetime import datetime

ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")
EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

SOURCE = EXP / "results/manual_fracture_review_v1/manual_annotations.csv"
OUT = EXP / "results/manual_fracture_review_v2"
RESULTS = OUT / "manual_annotations_corrected.csv"

ZONES = ["Proximal", "Shaft", "Distal", "Uncertain"]

if not SOURCE.is_file():
    raise FileNotFoundError(SOURCE)

OUT.mkdir(parents=True, exist_ok=True)

# Pirma karta nukopijuojame originalias anotacijas.
# Jei pataisytas failas jau yra, tesime nuo jo.
if not RESULTS.exists():
    shutil.copy2(SOURCE, RESULTS)
    print("Sukurta pradine anotaciju kopija:", RESULTS)
else:
    print("Tesiamas ankstesnis zonu taisymas:", RESULTS)

df = pd.read_csv(RESULTS, dtype=str, keep_default_na=False)

if len(df) != 58:
    raise RuntimeError(f"Tiketasi 58 atveju, rasta {len(df)}")

if df["sha256"].duplicated().any():
    raise RuntimeError("SHA256 dublikatai")

required = {"sha256", "image_path", "boxes_json"}
if not required.issubset(df.columns):
    raise RuntimeError("Truksta butinu anotaciju stulpeliu")


class ZoneEditor:

    def __init__(self, root):
        self.root = root
        self.root.title("Humerus - anatominiu zonu taisymas")
        self.root.geometry("1220x900")

        self.index = 0
        self.image = None
        self.photo = None
        self.boxes = []
        self.selected_box = None

        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0

        self.zone = tk.StringVar(value="Uncertain")

        self.build_ui()
        self.load_case()

    def build_ui(self):
        top = ttk.Frame(self.root)
        top.pack(fill="x", padx=12, pady=10)

        self.counter = ttk.Label(
            top, font=("Arial", 15, "bold")
        )
        self.counter.pack(side="left")

        self.status = ttk.Label(top)
        self.status.pack(side="right")

        self.canvas = tk.Canvas(
            self.root,
            width=1000,
            height=650,
            bg="#202020"
        )
        self.canvas.pack(padx=10, pady=5)

        self.canvas.bind("<Button-1>", self.select_box)

        controls = ttk.Frame(self.root)
        controls.pack(fill="x", padx=12, pady=10)

        ttk.Label(
            controls,
            text="Pasirinktas stačiakampis:"
        ).pack(side="left", padx=5)

        self.box_selector = ttk.Combobox(
            controls,
            state="readonly",
            width=22
        )
        self.box_selector.pack(side="left", padx=5)
        self.box_selector.bind(
            "<<ComboboxSelected>>",
            self.box_changed
        )

        ttk.Label(
            controls,
            text="Anatominė zona:"
        ).pack(side="left", padx=5)

        ttk.Combobox(
            controls,
            textvariable=self.zone,
            values=ZONES,
            state="readonly",
            width=15
        ).pack(side="left", padx=5)

        ttk.Button(
            controls,
            text="PRISKIRTI ZONĄ",
            command=self.assign_zone
        ).pack(side="left", padx=10)

        buttons = ttk.Frame(self.root)
        buttons.pack(pady=10)

        ttk.Button(
            buttons,
            text="Ankstesnis",
            command=self.previous
        ).pack(side="left", padx=5)

        ttk.Button(
            buttons,
            text="Išsaugoti",
            command=self.save
        ).pack(side="left", padx=5)

        ttk.Button(
            buttons,
            text="Išsaugoti ir kitas",
            command=self.next
        ).pack(side="left", padx=5)

        ttk.Button(
            buttons,
            text="Kitas neapibrėžtas",
            command=self.next_uncertain
        ).pack(side="left", padx=5)

        self.help_label = ttk.Label(
            self.root,
            text=(
                "Pasirink žalią stačiakampį pele arba sąraše. "
                "Pasirink zoną ir spausk PRISKIRTI ZONĄ."
            ),
            font=("Arial", 11)
        )
        self.help_label.pack(pady=5)

    def get_boxes(self, index):
        raw = df.iloc[index]["boxes_json"]

        if not raw:
            return []

        boxes = json.loads(raw)

        if not isinstance(boxes, list):
            raise RuntimeError("Neteisingas boxes_json")

        return boxes

    def load_case(self):
        row = df.iloc[self.index]

        path = Path(row["image_path"])

        if not path.is_file():
            raise FileNotFoundError(path)

        with Image.open(path) as im:
            self.image = im.convert("RGB").copy()

        self.boxes = self.get_boxes(self.index)
        self.selected_box = 0 if self.boxes else None

        self.box_selector["values"] = [
            f"Box {i+1}: {box.get('zone', 'Uncertain')}"
            for i, box in enumerate(self.boxes)
        ]

        if self.boxes:
            self.box_selector.current(0)
            self.zone.set(
                self.boxes[0].get("zone", "Uncertain")
            )
        else:
            self.box_selector.set("")
            self.zone.set("Uncertain")

        self.counter.config(
            text=f"Rentgenograma {self.index+1} / {len(df)}"
        )

        uncertain = sum(
            1
            for box in self.boxes
            if box.get("zone") == "Uncertain"
        )

        self.status.config(
            text=(
                f"Stačiakampiai: {len(self.boxes)} | "
                f"Neapibrėžtos zonos: {uncertain}"
            )
        )

        self.draw()

    def draw(self):
        self.canvas.delete("all")

        width, height = self.image.size

        self.scale = min(
            1000 / width,
            650 / height
        )

        new_w = round(width * self.scale)
        new_h = round(height * self.scale)

        resized = self.image.resize(
            (new_w, new_h),
            Image.Resampling.LANCZOS
        )

        self.photo = ImageTk.PhotoImage(resized)

        self.offset_x = (1000 - new_w) / 2
        self.offset_y = (650 - new_h) / 2

        self.canvas.create_image(
            self.offset_x,
            self.offset_y,
            image=self.photo,
            anchor="nw"
        )

        for i, box in enumerate(self.boxes):
            x1, y1, x2, y2 = box["bbox"]

            xx1 = self.offset_x + x1 * self.scale
            yy1 = self.offset_y + y1 * self.scale
            xx2 = self.offset_x + x2 * self.scale
            yy2 = self.offset_y + y2 * self.scale

            selected = i == self.selected_box

            color = "yellow" if selected else "#00ff80"

            self.canvas.create_rectangle(
                xx1, yy1, xx2, yy2,
                outline=color,
                width=4 if selected else 2
            )

            self.canvas.create_text(
                xx1 + 4,
                max(12, yy1 - 12),
                text=f"{i+1}: {box.get('zone', 'Uncertain')}",
                fill=color,
                anchor="w",
                font=("Arial", 11, "bold")
            )

    def select_box(self, event):
        x = (event.x - self.offset_x) / self.scale
        y = (event.y - self.offset_y) / self.scale

        for i, box in enumerate(self.boxes):
            x1, y1, x2, y2 = box["bbox"]

            if x1 <= x <= x2 and y1 <= y <= y2:
                self.selected_box = i
                self.box_selector.current(i)
                self.zone.set(
                    box.get("zone", "Uncertain")
                )
                self.draw()
                return

    def box_changed(self, event=None):
        idx = self.box_selector.current()

        if idx >= 0:
            self.selected_box = idx
            self.zone.set(
                self.boxes[idx].get("zone", "Uncertain")
            )
            self.draw()

    def assign_zone(self):
        if self.selected_box is None:
            messagebox.showwarning(
                "Nėra stačiakampio",
                "Šioje rentgenogramoje nėra pažymėto BBox."
            )
            return

        self.boxes[self.selected_box]["zone"] = self.zone.get()

        self.box_selector["values"] = [
            f"Box {i+1}: {box.get('zone', 'Uncertain')}"
            for i, box in enumerate(self.boxes)
        ]
        self.box_selector.current(self.selected_box)

        self.draw()
        self.status.config(
            text=f"Priskirta: {self.zone.get()} (dar neišsaugota)"
        )

    def save(self):
        global df

        df.at[self.index, "boxes_json"] = json.dumps(
            self.boxes,
            ensure_ascii=False
        )

        temp = RESULTS.with_suffix(".tmp")

        df.to_csv(temp, index=False)
        os.replace(temp, RESULTS)

        print(
            f"SAVED {self.index+1}/{len(df)} | "
            f"boxes={len(self.boxes)}"
        )

    def next(self):
        self.save()

        if self.index < len(df) - 1:
            self.index += 1
            self.load_case()
        else:
            messagebox.showinfo(
                "Baigta",
                "Pasiektas paskutinis atvejis."
            )

    def previous(self):
        self.save()

        if self.index > 0:
            self.index -= 1
            self.load_case()

    def next_uncertain(self):
        self.save()

        for idx in range(self.index + 1, len(df)):
            boxes = self.get_boxes(idx)

            if any(
                box.get("zone") == "Uncertain"
                for box in boxes
            ):
                self.index = idx
                self.load_case()
                return

        messagebox.showinfo(
            "Baigta",
            "Daugiau neapibrėžtų zonų nerasta."
        )


root = tk.Tk()
app = ZoneEditor(root)
root.mainloop()

