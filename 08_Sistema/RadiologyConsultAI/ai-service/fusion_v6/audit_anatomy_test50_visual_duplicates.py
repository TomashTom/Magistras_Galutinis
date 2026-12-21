from pathlib import Path
from collections import Counter
import csv
import hashlib
import numpy as np
from PIL import Image, ImageOps

EXP = Path(__file__).resolve().parent

SELECTED = (
    EXP / "results/anatomy_test50_final_selection/"
    "test50_selected_candidates.csv"
)

SPLITS = EXP / "data/splits/classification_v5_mixed_v2"

ANATOMY = (
    EXP / "data/anatomy_segmentation_v5_final/"
    "source_manifest.csv"
)

OUT = EXP / "results/anatomy_test50_visual_duplicate_audit"
OUT.mkdir(parents=True, exist_ok=True)

PHASH_LIMIT = 8
DHASH_LIMIT = 8

def load(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def norm(value):
    return str(value or "").strip().lower()

def dhash(img):
    small = img.resize(
        (9, 8), Image.Resampling.LANCZOS
    )

    a = np.asarray(small, dtype=np.int16)
    bits = a[:, 1:] > a[:, :-1]

    result = 0

    for bit in bits.flat:
        result = (result << 1) | int(bit)

    return result

def phash(img):
    import cv2

    small = img.resize(
        (32, 32), Image.Resampling.LANCZOS
    )

    arr = np.asarray(small, dtype=np.float32)
    dct = cv2.dct(arr)

    low = dct[:8, :8].copy()
    median = np.median(low.flatten()[1:])

    bits = low > median

    result = 0

    for bit in bits.flat:
        result = (result << 1) | int(bit)

    return result

def hashes(path):
    with Image.open(path) as raw:
        img = ImageOps.exif_transpose(raw).convert("L")
        return phash(img), dhash(img)

def distance(a, b):
    return (a ^ b).bit_count()

selected = load(SELECTED)

references = []

for split in ("train", "val"):
    for row in load(SPLITS / f"{split}.csv"):
        references.append({
            "source": "V5_CLASSIFICATION",
            "split": split,
            "sha": norm(row["sha256"]),
            "path": row["image_path"]
        })

for row in load(ANATOMY):
    split = norm(row["split"])

    if split not in ("train", "val"):
        continue

    references.append({
        "source": "V5_ANATOMY",
        "split": split,
        "sha": norm(row["original_sha256"]),
        "path": row["image_path"]
    })

print("=" * 85)
print("ANATOMY TEST50 - VIZUALINIU DUBLIKATU AUDITAS")
print("=" * 85)

print("\nTEST kandidatai:", len(selected))
print("TRAIN/VAL nuorodos:", len(references))

# Vienodus failus skirtinguose rinkiniuose
# skaiciuojame tik viena karta pagal kelia.
unique_refs = {}

for row in references:
    path = Path(row["path"])
    key = str(path).lower()

    if key not in unique_refs:
        unique_refs[key] = row

print("Unikalus referenciniai failai:", len(unique_refs))

reference_hashes = []
missing = []

for i, row in enumerate(unique_refs.values(), 1):
    path = Path(row["path"])

    if not path.is_file():
        missing.append(str(path))
        continue

    try:
        p, d = hashes(path)
    except Exception as e:
        raise RuntimeError(
            f"Nepavyko nuskaityti {path}: {e}"
        )

    reference_hashes.append((row, p, d))

    if i % 500 == 0:
        print(f"Apdorota TRAIN/VAL: {i}/{len(unique_refs)}")

if missing:
    print("\nNERASTI REFERENCINIAI FAILAI:", len(missing))
    for path in missing[:15]:
        print("  ", path)

    raise RuntimeError(
        "Auditas nebaigtas: truksta referenciniu vaizdu."
    )

pairs = []
candidate_stats = []

for i, row in enumerate(selected, 1):
    rid = row["review_id"]
    path = Path(row["image_path"])

    if not path.is_file():
        raise FileNotFoundError(path)

    p, d = hashes(path)

    matches = []

    for ref, rp, rd in reference_hashes:
        pd = distance(p, rp)
        dd = distance(d, rd)

        if pd <= PHASH_LIMIT and dd <= DHASH_LIMIT:
            match = {
                "review_id": rid,
                "candidate_sha": row["sha256"],
                "candidate_path": str(path),
                "reference_source": ref["source"],
                "reference_split": ref["split"],
                "reference_sha": ref["sha"],
                "reference_path": ref["path"],
                "phash_distance": pd,
                "dhash_distance": dd,
                "review_decision": "PENDING"
            }

            pairs.append(match)
            matches.append(match)

    candidate_stats.append({
        "review_id": rid,
        "suspicious_pairs": len(matches),
        "status": (
            "REVIEW_REQUIRED" if matches else
            "NO_MATCH_AT_THRESHOLDS"
        )
    })

    print(
        f"{rid}: itartinos poros = {len(matches)}"
    )

pair_fields = [
    "review_id",
    "candidate_sha",
    "candidate_path",
    "reference_source",
    "reference_split",
    "reference_sha",
    "reference_path",
    "phash_distance",
    "dhash_distance",
    "review_decision"
]

with (OUT / "suspected_pairs.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(f, fieldnames=pair_fields)
    writer.writeheader()
    writer.writerows(pairs)

with (OUT / "candidate_status.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(candidate_stats[0].keys())
    )
    writer.writeheader()
    writer.writerows(candidate_stats)

affected = [
    r for r in candidate_stats
    if r["suspicious_pairs"] > 0
]

print("\n" + "=" * 85)
print("AUDITO REZULTATAI")
print("=" * 85)

print("Patikrinti TEST kandidatai:", len(selected))
print("Referenciniai vaizdai:", len(reference_hashes))
print("Itartinos poros:", len(pairs))
print("Kandidatai su itartinomis poromis:", len(affected))
print("Kandidatai be itartinu poru:", 50 - len(affected))

print("\nRezultatai:", OUT)
print("Poros:", OUT / "suspected_pairs.csv")
print("Kandidatu suvestine:", OUT / "candidate_status.csv")

print("\nSVARBU:")
print("pHash/dHash sutapimas nera automatinis dublikato irodymas.")
print("Sios ribos taip pat negarantuoja visu dublikatu aptikimo.")
print("Istorine V3 ekspozicija lieka metodiniu apribojimu.")
print("Duomenys nepakeisti. GPU nenaudotas.")
