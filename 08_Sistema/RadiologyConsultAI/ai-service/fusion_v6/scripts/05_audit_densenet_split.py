from pathlib import Path
from PIL import Image, ImageOps
import pandas as pd
import numpy as np
import hashlib
import json
import re


# =====================================================
# KELIAI
# =====================================================

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent

assert ROOT.name == "Magistras_v2"
assert EXP.name == "Magistras_Naujas_Nepriklausomas_Tyrimas"

SPLITS = EXP / "data/splits/densenet161_new_baseline"

LOCKED = EXP / (
    "data/splits/locked_test_212/locked_test_212.csv"
)

OUT = EXP / "data/metadata"

PAIRS_CSV = OUT / "densenet_near_duplicates_audit.csv"
SUMMARY_JSON = OUT / "densenet_final_split_audit.json"


# =====================================================
# FUNKCIJOS
# =====================================================

def read(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def resolve_image(row):

    for field in (
        "image_path",
        "resolved_image_path",
        "canonical_source_ref",
        "source_ref",
    ):

        value = str(row.get(field, "")).strip()

        if not value:
            continue

        value = value.replace("\\", "/")

        path = Path(value)

        candidates = [path]

        if not path.is_absolute():
            candidates.extend([
                ROOT / "data/raw" / path,
                ROOT / path,
            ])

        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()

    raise FileNotFoundError(
        "Nerastas vaizdas: "
        + str(row.get("canonical_source_ref", ""))
    )


def patient_ids(row):

    patients = set()

    for field in (
        "mura_patient_id",
        "canonical_source_ref",
        "source_ref",
        "all_source_refs",
        "image_path",
        "resolved_image_path",
    ):

        value = str(row.get(field, ""))
        value = value.replace("\\", "/")

        for patient in re.findall(
            r"MURA-v1\.1/(?:train|valid)/"
            r"XR_[A-Z_]+/(patient\d+)",
            value,
            re.I
        ):
            patients.add(patient.lower())

        if field == "mura_patient_id":
            for patient in value.split(";"):
                patient = patient.strip().lower()

                if re.fullmatch(r"patient\d+", patient):
                    patients.add(patient)

    source = str(
        row.get("canonical_source", row.get("source", ""))
    ).strip().upper()

    patient = str(
        row.get("patient_id", "")
    ).strip().lower()

    if source == "MURA" and re.fullmatch(
        r"patient\d+", patient
    ):
        patients.add(patient)

    return patients


# =====================================================
# DCT 64-BIT pHash
# =====================================================

N = 32
K = 8

x = np.arange(N)
u = np.arange(K)[:, None]

DCT = np.cos(
    np.pi * (2 * x + 1) * u / (2 * N)
)

DCT[0] *= np.sqrt(1 / N)
DCT[1:] *= np.sqrt(2 / N)


def bits_to_int(bits):
    result = 0

    for bit in bits:
        result = (result << 1) | int(bit)

    return result


def image_hashes(path):

    with Image.open(path) as original:

        image = ImageOps.exif_transpose(
            original
        ).convert("L")

        small = image.resize(
            (32, 32),
            Image.Resampling.LANCZOS
        )

        pixels = np.asarray(
            small,
            dtype=np.float64
        )

        low = DCT @ pixels @ DCT.T

        values = low.flatten()

        median = np.median(values[1:])

        phash = bits_to_int(
            values > median
        )

        small_d = image.resize(
            (9, 8),
            Image.Resampling.LANCZOS
        )

        pixels_d = np.asarray(
            small_d,
            dtype=np.int16
        )

        dhash = bits_to_int(
            (
                pixels_d[:, 1:]
                >
                pixels_d[:, :-1]
            ).flatten()
        )

    return phash, dhash


# =====================================================
# 1. NUSKAITOME IMTIS
# =====================================================

print("\n=== DENSENET161 GALUTINIS DUOMENU AUDITAS ===")

datasets = {
    "train": read(SPLITS / "train.csv"),
    "val": read(SPLITS / "val.csv"),
    "test": read(SPLITS / "test.csv"),
    "secondary": read(
        SPLITS / "secondary_evaluation.csv"
    ),
    "locked_212": read(LOCKED),
}

expected = {
    "train": 505,
    "val": 108,
    "test": 108,
    "secondary": 102,
    "locked_212": 212,
}

for name, df in datasets.items():

    if len(df) != expected[name]:
        raise RuntimeError(
            f"{name}: neteisingas irasu skaicius"
        )

    if df["sha256"].str.lower().duplicated().any():
        raise RuntimeError(
            f"{name}: pasikartojantys SHA256"
        )

    print(f"{name}: {len(df)}")


# =====================================================
# 2. SHA IR PACIENTU PATIKRA
# =====================================================

print("\n=== SHA256 IR PACIENTU PATIKRA ===")

sha_sets = {}
patient_sets = {}

for name, df in datasets.items():

    sha_sets[name] = set(
        df["sha256"].str.strip().str.lower()
    )

    patients = set()

    for _, row in df.iterrows():
        patients.update(patient_ids(row))

    patient_sets[name] = patients


names = list(datasets)

for i, name_a in enumerate(names):

    for name_b in names[i + 1:]:

        sha_overlap = (
            sha_sets[name_a] & sha_sets[name_b]
        )

        patient_overlap = (
            patient_sets[name_a]
            & patient_sets[name_b]
        )

        print(
            f"{name_a} / {name_b}: "
            f"SHA={len(sha_overlap)}, "
            f"pacientai={len(patient_overlap)}"
        )

        if sha_overlap or patient_overlap:
            raise RuntimeError(
                f"Duomenu persidengimas: "
                f"{name_a} / {name_b}"
            )


# =====================================================
# 3. VAIZDU SKAITYMAS IR HASH
# =====================================================

print("\n=== VAIZDU HASH TIKRINIMAS ===")

processed = {}

for name, df in datasets.items():

    items = []

    for i, row in df.iterrows():

        path = resolve_image(row)

        actual_sha = sha256_file(path)
        expected_sha = str(
            row["sha256"]
        ).strip().lower()

        if actual_sha != expected_sha:
            raise RuntimeError(
                f"SHA neatitikimas: {name}, {path}"
            )

        phash, dhash = image_hashes(path)

        items.append({
            "dataset": name,
            "sha256": actual_sha,
            "path": str(path),
            "phash": phash,
            "dhash": dhash,
        })

        if (len(items) % 100) == 0:
            print(
                f"{name}: {len(items)}/{len(df)}"
            )

    processed[name] = items

    print(
        f"{name}: perskaityta {len(items)}"
    )


# =====================================================
# 4. ARTIMU DUBLIKATU PAIESKA
# =====================================================

print("\n=== ARTIMU DUBLIKATU PAIESKA ===")

pairs = []
compared = 0

for i, name_a in enumerate(names):

    for name_b in names[i + 1:]:

        for a in processed[name_a]:

            for b in processed[name_b]:

                compared += 1

                p_dist = (
                    a["phash"] ^ b["phash"]
                ).bit_count()

                d_dist = (
                    a["dhash"] ^ b["dhash"]
                ).bit_count()

                suspicious = (
                    (p_dist <= 6 and d_dist <= 8)
                    or p_dist <= 3
                )

                if suspicious:

                    pairs.append({
                        "dataset_a": name_a,
                        "dataset_b": name_b,
                        "sha_a": a["sha256"],
                        "sha_b": b["sha256"],
                        "phash_distance": p_dist,
                        "dhash_distance": d_dist,
                        "image_a": a["path"],
                        "image_b": b["path"],
                    })


print("Palyginta poru:", compared)
print("Itartinos poros:", len(pairs))

if pairs:

    print("\n=== PANASIAUSIOS POROS ===")

    pairs = sorted(
        pairs,
        key=lambda r: (
            r["phash_distance"],
            r["dhash_distance"]
        )
    )

    for pair in pairs[:15]:
        print(
            pair["dataset_a"],
            "/",
            pair["dataset_b"],
            "| pHash:",
            pair["phash_distance"],
            "| dHash:",
            pair["dhash_distance"]
        )

else:

    print(
        "Pagal pasirinktus kriterijus "
        "artimu dublikatu nenustatyta."
    )


# =====================================================
# 5. REZULTATU ISSAUGOJIMAS
# =====================================================

for output in (PAIRS_CSV, SUMMARY_JSON):

    if output.exists():
        raise FileExistsError(
            f"Failas jau egzistuoja: {output}"
        )


OUT.mkdir(
    parents=True,
    exist_ok=True
)

columns = [
    "dataset_a",
    "dataset_b",
    "sha_a",
    "sha_b",
    "phash_distance",
    "dhash_distance",
    "image_a",
    "image_b",
]

pd.DataFrame(
    pairs,
    columns=columns
).to_csv(
    PAIRS_CSV,
    index=False,
    encoding="utf-8-sig"
)

summary = {
    "datasets": expected,
    "sha256_overlap": 0,
    "mura_patient_overlap": 0,
    "pairs_compared": compared,
    "suspicious_near_duplicate_pairs": len(pairs),
    "hash_method": "64-bit DCT pHash and 64-bit dHash",
    "training_started": False,
}

SUMMARY_JSON.write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)


print("\n=== AUDITAS BAIGTAS ===")

print("Rezultatai:")
print(PAIRS_CSV)
print(SUMMARY_JSON)

print("\nOriginalus projektas nepakeistas.")

if pairs:
    print(
        "DEMESIO: itartinas poras reikia "
        "vizualiai patikrinti pries mokyma."
    )
else:
    print(
        "Pagal atliktas patikras galima "
        "pereiti prie mokymo paruosimo."
    )
