from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import sqlite3

EXP = Path(__file__).resolve().parent
OUT = EXP / "results" / "bonefract_manual_review"

DB = OUT / "bonefract_v5_review.sqlite3"
CANDIDATES = OUT / "bonefract_v5_unique_candidates.csv"

REPORT = OUT / "bonefract_v5_protected_audit.csv"

SOURCES = {
    "V4_TEST_515":
        EXP / "data/splits/classification_v4_mixed_80_10_10/test.csv",

    "TEST400_LOCKED":
        EXP / "results/classification_test400_LOCKED_v1/TEST400_LOCKED.csv",

    "LOCKED_TEST_212":
        EXP / "data/splits/locked_test_212/locked_test_212.csv",

    "DENSENET_BASELINE_TEST":
        EXP / "data/splits/densenet161_new_baseline/test.csv",

    "DENSENET_V2_TEST":
        EXP / "data/splits/densenet161_v2/test.csv",

    "DENSENET_V2_FINAL_TEST":
        EXP / "data/splits/densenet161_v2_final/test.csv",

    "BLOCKED_V2":
        EXP / "data/candidate_manifests/"
        / "densenet161_v2_multisource_inventory_v2/blocked_v2.csv",

    "LOCKED_TEST212_SOURCES":
        EXP / "results/dataset_audit/"
        / "multisource_raw_sha_provenance_v1/"
        / "locked212_original_sources.csv",
}

def read_csv(path):
    if not path.is_file():
        return None

    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def normalize_hash(value):
    h = str(value or "").strip().lower()

    if len(h) != 64:
        return None

    if any(c not in "0123456789abcdef" for c in h):
        return None

    return h

def file_hash(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()

def extract_hashes(rows):
    hashes = set()
    hash_fields = set()
    path_fields = set()
    missing = 0

    if not rows:
        return hashes, hash_fields, path_fields, missing

    for row in rows:
        found = set()

        for key, value in row.items():
            key_lower = str(key).lower()

            if "sha256" in key_lower or key_lower in (
                "sha", "hash", "image_hash"
            ):
                h = normalize_hash(value)

                if h:
                    found.add(h)
                    hash_fields.add(key)

        if not found:
            for key, value in row.items():
                key_lower = str(key).lower()

                if key_lower not in (
                    "image_path",
                    "file_path",
                    "filepath",
                    "path",
                    "original_path",
                    "source_path"
                ):
                    continue

                if not value:
                    continue

                path_fields.add(key)
                path = Path(str(value).strip())

                if not path.is_absolute():
                    path = EXP / path

                if path.is_file():
                    found.add(file_hash(path))
                    break

        if not found:
            missing += 1

        hashes.update(found)

    return hashes, hash_fields, path_fields, missing

print("=" * 85)
print("BONEFRACT V5 - APSAUGOTU TEST RINKINIU AUDITAS")
print("=" * 85)

if not DB.is_file():
    raise FileNotFoundError(DB)

candidates = read_csv(CANDIDATES)

if not candidates:
    raise RuntimeError("Nerastas kandidatu manifestas.")

candidate_map = {
    row["sha256"].strip().lower(): row
    for row in candidates
}

with sqlite3.connect(
    f"file:{DB.as_posix()}?mode=ro",
    uri=True
) as conn:
    decisions = dict(
        conn.execute(
            "SELECT sha256, decision FROM reviews"
        ).fetchall()
    )

approved = {
    str(h).strip().lower(): decision
    for h, decision in decisions.items()
    if decision in ("fracture", "no_fracture")
}

print("\nRANKINES ATRANKOS REZULTATAI")
print("Tinkami kandidatai:", len(approved))
print("Su luziu:", sum(x == "fracture" for x in approved.values()))
print("Be luzio:", sum(x == "no_fracture" for x in approved.values()))

if len(approved) != 1208:
    print("DEMESIO: patvirtintu kandidatu skaicius pasikeite.")

print("\nAPSAUGOTU RINKINIU PATIKRA")
print("-" * 85)

protected = defaultdict(set)
source_complete = {}

for source_name, path in SOURCES.items():
    rows = read_csv(path)

    if rows is None:
        print(f"\n{source_name}: FAILAS NERASTAS")
        source_complete[source_name] = False
        continue

    hashes, hash_fields, path_fields, missing = extract_hashes(rows)

    source_complete[source_name] = (
        len(rows) > 0 and missing == 0
    )

    overlap = set(approved) & hashes

    print(f"\n{source_name}")
    print("  Manifesto eiluciu:", len(rows))
    print("  Atpazintu unikaliu SHA256:", len(hashes))
    print("  SHA256 stulpeliai:", sorted(hash_fields))
    print("  Keliu stulpeliai:", sorted(path_fields))
    print("  Eiluciu be nustatyto SHA256:", missing)
    print("  Sutampa su 1208 atrinktu:", len(overlap))
    print(
        "  Patikros busena:",
        "PILNA" if source_complete[source_name] else "NEPILNA"
    )

    for h in overlap:
        protected[h].add(source_name)

print("\n" + "=" * 85)
print("BENDRA SUVESTINE")
print("=" * 85)

blocked = set(protected)
remaining = set(approved) - blocked

print("Rankiniu budu atrinkta:", len(approved))
print("Sutampa su apsaugotais saltiniais:", len(blocked))
print("Be nustatytu tiksliu sutapimu:", len(remaining))

print("\nLIKUSIU KANDIDATU KLASES")
print("Su luziu:", sum(approved[h] == "fracture" for h in remaining))
print("Be luzio:", sum(approved[h] == "no_fracture" for h in remaining))

with REPORT.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:
    fields = [
        "sha256",
        "manual_decision",
        "image_path",
        "protected_overlap",
        "matching_sources",
        "v5_training_status",
    ]

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for h, decision in sorted(approved.items()):
        row = candidate_map.get(h, {})

        is_protected = h in protected

        writer.writerow({
            "sha256": h,
            "manual_decision": decision,
            "image_path": row.get("image_path", ""),
            "protected_overlap": is_protected,
            "matching_sources": ";".join(sorted(protected[h])),
            "v5_training_status": (
                "EXCLUDED_PROTECTED"
                if is_protected
                else "PENDING_FURTHER_AUDIT"
            )
        })

print("\nATASKAITA:", REPORT)

incomplete = [
    name for name, complete in source_complete.items()
    if not complete
]

if incomplete:
    print("\nDEMESIO: DALIS PATIKRU NEPILNOS")
    for name in incomplete:
        print(" -", name)

print("\nSVARBU:")
print("SHA256 auditas nera vizualiniu dublikatu patikra.")
print("Kiti apsaugoti manifestai dar gali reikalauti patikros.")
print("Joks kandidatas siame etape nepatvirtintas mokymui.")

print("\nV4 duomenys: NEPAKEISTI")
print("V5 TRAIN/VALID: DAR NESUDARYTI")
print("GPU mokymas: NEPALEISTAS")
