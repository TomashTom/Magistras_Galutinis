from pathlib import Path
from collections import Counter
import csv
import sqlite3
import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn
from scipy.spatial.distance import cdist

EXP = Path(__file__).resolve().parent
ROOT = EXP.parent

OUT = EXP / "results/bonefract_manual_review"
OUT.mkdir(parents=True, exist_ok=True)

DB = OUT / "bonefract_v5_review.sqlite3"
CANDIDATES = OUT / "bonefract_v5_unique_candidates.csv"

PAIR_CSV = OUT / "bonefract_v5_visual_suspected_pairs.csv"
SUMMARY_CSV = OUT / "bonefract_v5_visual_coverage.csv"

SOURCES = {
    "V4_TRAIN": EXP / "data/splits/classification_v4_mixed_80_10_10/train.csv",
    "V4_VALID": EXP / "data/splits/classification_v4_mixed_80_10_10/val.csv",
    "V4_TEST": EXP / "data/splits/classification_v4_mixed_80_10_10/test.csv",
    "TEST400_LOCKED": EXP / "results/classification_test400_LOCKED_v1/TEST400_LOCKED.csv",
    "LOCKED_TEST_212": EXP / "data/splits/locked_test_212/locked_test_212.csv",
    "BASELINE_TEST": EXP / "data/splits/densenet161_new_baseline/test.csv",
}

PATH_KEYS = (
    "image_path",
    "file_path",
    "filepath",
    "path",
    "original_path",
    "source_path",
    "image",
    "filename",
)

def read_csv(path):
    if not path.is_file():
        return None
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def resolve_path(row, manifest_path):
    for key in PATH_KEYS:
        value = row.get(key)
        if not value:
            continue

        value = str(value).strip().strip('"')
        if not value:
            continue

        p = Path(value)

        possibilities = [
            p,
            manifest_path.parent / p,
            EXP / p,
            ROOT / p,
        ]

        for candidate in possibilities:
            if candidate.is_file():
                return candidate.resolve()

    return None

def hashes(path):
    with Image.open(path) as original:
        im = ImageOps.exif_transpose(original).convert("L")

        small = im.resize((32, 32), Image.Resampling.LANCZOS)
        arr = np.asarray(small, dtype=np.float32)

        coeff = dctn(arr, norm="ortho")[:8, :8]
        values = coeff.flatten()[1:]
        threshold = np.median(values)

        p = (coeff > threshold).flatten()

        dh = im.resize((9, 8), Image.Resampling.LANCZOS)
        dh = np.asarray(dh, dtype=np.uint8)
        d = (dh[:, 1:] > dh[:, :-1]).flatten()

        return p.astype(np.uint8), d.astype(np.uint8)

def build_items(rows, source_name, manifest):
    items = []
    missing = 0

    for row in rows:
        path = resolve_path(row, manifest)

        if path is None:
            missing += 1
            continue

        items.append({
            "source": source_name,
            "sha256": str(row.get("sha256", "")).lower().strip(),
            "path": str(path),
        })

    return items, missing

print("=" * 85)
print("BONEFRACT V5 - PHASH / DHASH NEPRIKLAUSOMUMO AUDITAS")
print("=" * 85)

if not DB.is_file():
    raise FileNotFoundError(DB)

candidate_rows = read_csv(CANDIDATES)

if candidate_rows is None:
    raise FileNotFoundError(CANDIDATES)

with sqlite3.connect(
    f"file:{DB.as_posix()}?mode=ro",
    uri=True
) as conn:
    decisions = dict(
        conn.execute("SELECT sha256, decision FROM reviews").fetchall()
    )

approved = [
    row for row in candidate_rows
    if decisions.get(row["sha256"].strip().lower())
    in ("fracture", "no_fracture")
]

if not approved:
    raise RuntimeError("Nera patvirtintu kandidatu.")

print("\nRankiniu budu atrinkta:", len(approved))

if len(approved) != 1208:
    print("DEMESIO: atrinktu vaizdu kiekis pasikeite.")

candidate_items, missing_candidates = build_items(
    approved, "V5_BONEFRACT", CANDIDATES
)

if missing_candidates:
    raise RuntimeError(
        f"Nepasiekiami {missing_candidates} V5 kandidatu vaizdai."
    )

reference_items = []
coverage = []

print("\nREFERENCINIU RINKINIU PATIKRA")
print("-" * 85)

for source_name, manifest in SOURCES.items():
    rows = read_csv(manifest)

    if rows is None:
        print(f"{source_name}: MANIFESTAS NERASTAS")
        coverage.append([source_name, 0, 0, 0, "MISSING_MANIFEST"])
        continue

    items, missing = build_items(rows, source_name, manifest)

    reference_items.extend(items)

    state = "COMPLETE" if missing == 0 and rows else "INCOMPLETE"

    coverage.append([
        source_name,
        len(rows),
        len(items),
        missing,
        state
    ])

    print(
        f"{source_name:22s} "
        f"eiluciu={len(rows):5d} "
        f"pasiekiama={len(items):5d} "
        f"truksta={missing:5d} "
        f"{state}"
    )

with SUMMARY_CSV.open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.writer(f)
    writer.writerow([
        "source", "manifest_rows", "resolved_images",
        "missing_images", "status"
    ])
    writer.writerows(coverage)

print("\nSKAICIUOJAMI VAIZDU PHASH IR DHASH")
print("-" * 85)

all_items = candidate_items + reference_items

unique_paths = list(dict.fromkeys(x["path"] for x in all_items))

hash_cache = {}
errors = []

for i, path in enumerate(unique_paths, 1):
    try:
        hash_cache[path] = hashes(Path(path))
    except Exception as exc:
        errors.append((path, str(exc)))

    if i % 250 == 0:
        print(
            f"Patikrinta {i}/{len(unique_paths)}",
            flush=True
        )

if errors:
    print("\nNEPAVYKO NUSKAITYTI:", len(errors))
    for path, error in errors[:10]:
        print(path, error)

    raise RuntimeError(
        "Yra nenuskaitytu vaizdu. "
        "Auditas neskaiciuojamas kaip pilnas."
    )

def get_matrix(items, index):
    return np.stack([
        hash_cache[item["path"]][index]
        for item in items
    ]).astype(np.uint8)

candidate_p = get_matrix(candidate_items, 0)
candidate_d = get_matrix(candidate_items, 1)

reference_p = (
    get_matrix(reference_items, 0)
    if reference_items else None
)
reference_d = (
    get_matrix(reference_items, 1)
    if reference_items else None
)

suspected = []
counts = Counter()

# pHash <= 10 yra jautresnis pirminis filtras.
# dHash <= 10 naudojamas kaip papildoma salyga.
# Tai NERA automatinis klinikinis dublikato patvirtinimas.
PHASH_LIMIT = 10
DHASH_LIMIT = 10

def add_pair(a, b, pd, dd, group):
    suspected.append({
        "group": group,
        "candidate_sha256": a["sha256"],
        "candidate_path": a["path"],
        "reference_source": b["source"],
        "reference_sha256": b["sha256"],
        "reference_path": b["path"],
        "phash_distance": int(pd),
        "dhash_distance": int(dd),
        "review_status": "REQUIRES_VISUAL_REVIEW",
    })

print("\nLYGINAMA SU V4 IR APSAUGOTAIS TEST")
print("-" * 85)

if reference_items:
    for start in range(0, len(candidate_items), 32):
        end = min(start + 32, len(candidate_items))

        pdist = cdist(
            candidate_p[start:end],
            reference_p,
            metric="hamming"
        ) * 64

        # dHash apskaiciuojame tik pHash filtru atrinktoms poroms.
        matched_rows, matched_cols = np.where(
            pdist <= PHASH_LIMIT
        )

        for ri, ci in zip(matched_rows, matched_cols):
            ai = start + int(ri)
            bi = int(ci)

            dd = np.count_nonzero(
                candidate_d[ai] != reference_d[bi]
            )

            if dd <= DHASH_LIMIT:
                add_pair(
                    candidate_items[ai],
                    reference_items[bi],
                    pdist[ri, ci],
                    dd,
                    "CANDIDATE_VS_REFERENCE"
                )

                counts["candidate_reference_pairs"] += 1

print("Itartinos poros:", counts["candidate_reference_pairs"])

print("\nLYGINAMI V5 KANDIDATAI TARPUSAVYJE")
print("-" * 85)

for start in range(0, len(candidate_items), 32):
    end = min(start + 32, len(candidate_items))

    pdist = cdist(
        candidate_p[start:end],
        candidate_p,
        metric="hamming"
    ) * 64

    matched_rows, matched_cols = np.where(
        pdist <= PHASH_LIMIT
    )

    for ri, ci in zip(matched_rows, matched_cols):
        ai = start + int(ri)
        bi = int(ci)

        if bi <= ai:
            continue

        dd = np.count_nonzero(
            candidate_d[ai] != candidate_d[bi]
        )

        if dd <= DHASH_LIMIT:
            add_pair(
                candidate_items[ai],
                candidate_items[bi],
                pdist[ri, ci],
                dd,
                "CANDIDATE_INTERNAL"
            )

            counts["candidate_internal_pairs"] += 1

fields = [
    "group",
    "candidate_sha256",
    "candidate_path",
    "reference_source",
    "reference_sha256",
    "reference_path",
    "phash_distance",
    "dhash_distance",
    "review_status",
]

suspected.sort(
    key=lambda r: (
        r["phash_distance"] + r["dhash_distance"],
        r["group"]
    )
)

with PAIR_CSV.open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(suspected)

print("\n" + "=" * 85)
print("V5 VIZUALINIO AUDITO SUVESTINE")
print("=" * 85)

print("V5 atrinkti kandidatai:", len(candidate_items))
print("Referenciniai vaizdu irasai:", len(reference_items))

print(
    "Itartinos poros su referenciniais rinkiniais:",
    counts["candidate_reference_pairs"]
)

print(
    "Itartinos poros tarp V5 kandidatu:",
    counts["candidate_internal_pairs"]
)

print("\nItartinu poru CSV:", PAIR_CSV)
print("Duomenu pasiekiamumo CSV:", SUMMARY_CSV)

incomplete = [
    row[0] for row in coverage
    if row[-1] != "COMPLETE"
]

if incomplete:
    print("\nDEMESIO: NEPILNA VAIZDU APRĖPTIS")
    for name in incomplete:
        print(" -", name)
    print("Nulines sutapimu reiksmes siose grupese nera garantija.")

print("\nSVARBU:")
print("pHash/dHash yra kandidatu paieska, o ne absoliutus")
print("dublikatu nebuvimo irodymas.")
print("Itartinos poros turi buti perziuretos.")
print("Kiti apsaugoti vaizdu saltiniai dar gali reikalauti patikros.")
print("V5 TRAIN/VALID dar nesudaromi.")

print("\nV4 duomenys: NEPAKEISTI")
print("GPU mokymas: NEPALEISTAS")
