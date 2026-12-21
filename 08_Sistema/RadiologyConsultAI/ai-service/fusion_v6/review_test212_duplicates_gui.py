from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageOps, ImageTk
import pandas as pd
import hashlib
import os

EXP = Path(r"C:\Users\smols\Documents\Magistras_v2\Magistras_Naujas_Nepriklausomas_Tyrimas")

INPUT = EXP / "results/audits/test212_visual_duplicates_v5_complete/all_suspected_pairs.csv"

OUT_DIR = EXP / "results/audits/test212_manual_duplicate_review"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = OUT_DIR / "manual_duplicate_review.csv"

if not INPUT.is_file():
    raise FileNotFoundError(INPUT)

df = pd.read_csv(INPUT, dtype=str).fillna("")

required = {
    "test_id",
    "test_path",
    "train_path",
    "train_source",
    "phash_distance",
    "dhash_distance",
}

if not required.issubset(df.columns):
    raise RuntimeError("CSV truksta reikalingu stulpeliu.")

df["phash_distance"] = pd.to_numeric(
    df["phash_distance"], errors="raise"
)

df["dhash_distance"] = pd.to_numeric(
    df["dhash_distance"], errors="raise"
)

# Pirmiausia tik auksciausio prioriteto poros.
df = df[
    (df["phash_distance"] <= 10) &
    (df["dhash_distance"] <= 10)
].copy()

# Atpazistame ta pati TRAIN vaizda skirtinguose rinkiniuose.
# Jei failo pavadinimas nera SHA256, apskaiciuojame tikra SHA256.
sha_cache = {}

def file_sha(path):
    path = str(Path(path).resolve())

    if path not in sha_cache:
        h = hashlib.sha256()

        with open(path, "rb") as f:
            for chunk in iter(
                lambda: f.read(1024 * 1024),
                b""
            ):
                h.update(chunk)

        sha_cache[path] = h.hexdigest()

    return sha_cache[path]


for col in ("train_path", "test_path"):
    for path in df[col].unique():
        if not Path(path).is_file():
            raise FileNotFoundError(path)

df["train_sha"] = df["train_path"].map(file_sha)
df["test_sha"] = df["test_path"].map(file_sha)

df["pair_id"] = (
    df["test_sha"] + "__" + df["train_sha"]
)

df["combined"] = (
    df["phash_distance"] + df["dhash_distance"]
)

df = df.sort_values(
    ["combined", "phash_distance", "dhash_distance"]
)

# Vienas fizinis vaizdas gali buti keliuose rinkiniuose.
df = df.drop_duplicates("pair_id").reset_index(drop=True)

df["decision"] = ""
df["reviewed_at"] = ""

if OUTPUT.is_file():
    previous = pd.read_csv(
        OUTPUT, dtype=str
    ).fillna("")

    if "pair_id" in previous.columns:
        previous = previous.drop_duplicates(
            "pair_id", keep="last"
        )

        old = previous.set_index("pair_id")

        for i, row in df.iterrows():
            key = row["pair_id"]

            if key in old.index:
                df.at[i, "decision"] = old.at[key, "decision"]
                df.at[i, "reviewed_at"] = old.at[key, "reviewed_at"]


def save():
    # Atnaujiname tik savo audito CSV.
    # Rasome i laikina faila, paskui atomiskai pakeiciame.
    temporary = OUTPUT.with_suffix(".tmp")

    df.to_csv(
        temporary,
        index=False,
        encoding="utf-8-sig"
    )

    os.replace(temporary, OUTPUT)


class ReviewApp:

    def __init__(self, root):

        self.root = root
        self.root.title(
            "TEST-212 | Nepriklausomumo auditas"
        )

        self.root.geometry("1450x900")
        self.root.minsize(1000, 650)

        self.index = 0

        self.image_refs = []

        self.header = ttk.Label(
            root,
            font=("Arial", 16, "bold")
        )
        self.header.pack(pady=12)

        self.info = ttk.Label(
            root,
            font=("Arial", 11)
        )
        self.info.pack(pady=5)

        self.images_frame = ttk.Frame(root)
        self.images_frame.pack(
            fill="both",
            expand=True,
            padx=15,
            pady=10
        )

        self.left_frame = ttk.Frame(self.images_frame)
        self.left_frame.pack(
            side="left",
            fill="both",
            expand=True
        )

        self.right_frame = ttk.Frame(self.images_frame)
        self.right_frame.pack(
            side="right",
            fill="both",
            expand=True
        )

        self.left_title = ttk.Label(
            self.left_frame,
            text="TRAIN / VALID",
            font=("Arial", 14, "bold")
        )
        self.left_title.pack(pady=5)

        self.right_title = ttk.Label(
            self.right_frame,
            text="LOCKED TEST-212",
            font=("Arial", 14, "bold")
        )
        self.right_title.pack(pady=5)

        self.left_image = ttk.Label(self.left_frame)
        self.left_image.pack(expand=True)

        self.right_image = ttk.Label(self.right_frame)
        self.right_image.pack(expand=True)

        self.status = ttk.Label(
            root,
            font=("Arial", 12, "bold")
        )
        self.status.pack(pady=8)

        buttons = ttk.Frame(root)
        buttons.pack(pady=10)

        choices = [
            ("1 - TAS PATS VAIZDAS", "same_image"),
            ("2 - GALIMAI TAS PATS PACIENTAS", "possible_same_patient"),
            ("3 - SKIRTINGI", "different"),
            ("4 - NEAISKU", "uncertain"),
        ]

        for title, value in choices:

            ttk.Button(
                buttons,
                text=title,
                command=lambda v=value: self.decide(v)
            ).pack(
                side="left",
                padx=6,
                ipadx=7,
                ipady=8
            )

        navigation = ttk.Frame(root)
        navigation.pack(pady=8)

        ttk.Button(
            navigation,
            text="< Ankstesne",
            command=self.previous
        ).pack(side="left", padx=12)

        ttk.Button(
            navigation,
            text="Kita >",
            command=self.next
        ).pack(side="left", padx=12)

        ttk.Button(
            navigation,
            text="Kitas neivertintas",
            command=self.next_unreviewed
        ).pack(side="left", padx=12)

        root.bind("1", lambda e: self.decide("same_image"))
        root.bind("2", lambda e: self.decide("possible_same_patient"))
        root.bind("3", lambda e: self.decide("different"))
        root.bind("4", lambda e: self.decide("uncertain"))

        root.bind("<Left>", lambda e: self.previous())
        root.bind("<Right>", lambda e: self.next())

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close
        )

        self.next_unreviewed(first=True)


    def load_image(self, path, label):

        with Image.open(path) as original:
            image = ImageOps.exif_transpose(
                original
            ).convert("RGB")

        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()

        max_w = max(350, min(680, screen_w // 2 - 85))
        max_h = max(300, min(630, screen_h - 300))

        image.thumbnail(
            (max_w, max_h),
            Image.Resampling.LANCZOS
        )

        photo = ImageTk.PhotoImage(image)

        label.configure(image=photo)
        self.image_refs.append(photo)


    def show(self):

        if df.empty:
            messagebox.showinfo(
                "Rezultatas",
                "Nera prioritetiniu poru."
            )
            return

        row = df.iloc[self.index]

        self.image_refs = []

        reviewed = int(
            df["decision"].ne("").sum()
        )

        self.header.configure(
            text=(
                f"PORA {self.index + 1} / {len(df)}"
                f"     |     Ivertinta: {reviewed}/{len(df)}"
            )
        )

        self.info.configure(
            text=(
                f"TEST ID: {row['test_id']}    |    "
                f"Saltinis: {row['train_source']}    |    "
                f"pHash: {int(row['phash_distance'])}    |    "
                f"dHash: {int(row['dhash_distance'])}"
            )
        )

        self.load_image(
            row["train_path"],
            self.left_image
        )

        self.load_image(
            row["test_path"],
            self.right_image
        )

        decision = row["decision"]

        if decision:
            self.status.configure(
                text=f"Ankstesnis ivertinimas: {decision}"
            )
        else:
            self.status.configure(
                text="Pasirink 1, 2, 3 arba 4"
            )


    def decide(self, value):

        if df.empty:
            return

        df.at[self.index, "decision"] = value

        df.at[self.index, "reviewed_at"] = (
            pd.Timestamp.now().isoformat()
        )

        save()

        if self.index < len(df) - 1:
            self.index += 1
            self.show()
        else:
            self.next_unreviewed()


    def previous(self):

        if self.index > 0:
            self.index -= 1
            self.show()


    def next(self):

        if self.index < len(df) - 1:
            self.index += 1
            self.show()


    def next_unreviewed(self, first=False):

        missing = df.index[
            df["decision"].eq("")
        ].tolist()

        if missing:
            self.index = missing[0]
            self.show()
        else:
            if not first:
                messagebox.showinfo(
                    "Baigta",
                    "Visos atrinktos poros ivertintos!"
                )

            if not df.empty:
                self.index = min(
                    self.index,
                    len(df) - 1
                )
                self.show()


    def close(self):
        save()
        self.root.destroy()


print("=" * 70)
print("TEST-212 RANKINIO DUBLIKATU AUDITO PROGRAMA")
print("=" * 70)
print("Unikaliu prioritetiniu poru:", len(df))
print("Jau ivertinta:", int(df["decision"].ne("").sum()))
print("Rezultatu CSV:", OUTPUT)
print("TEST-212 nekeiciamas.")
print("=" * 70)

root = tk.Tk()

app = ReviewApp(root)

root.mainloop()

print("Programa uzdaryta.")
print("Rezultatai issaugoti:", OUTPUT)
