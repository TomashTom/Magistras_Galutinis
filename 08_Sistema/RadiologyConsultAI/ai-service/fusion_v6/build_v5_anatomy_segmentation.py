from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json
import re
import shutil
import math

EXP = Path(__file__).resolve().parent
DATA = EXP / "data"

SEG = DATA / "anatomy_segmentation_v4_expanded"
V5 = DATA / "splits/classification_v5_mixed_v2"
LOCKED = DATA / "splits/locked_test_212/locked_test_212.csv"

OUT = DATA / "anatomy_segmentation_v5"
TEMP = DATA / "anatomy_segmentation_v5_BUILDING"

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
UNKNOWN = {"", "unknown", "none", "null", "nan", "n/a", "-", "missing"}

def load(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def norm(x):
    return str(x or "").strip().lower()

def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def canonical_source(value):
    s = norm(value)
    if "mura" in s:
        return "mura"
    if "pedia" in s:
        return "pedia"
    if "bonefract" in s:
        return "bonefract"
    if "mendeley" in s:
        return "mendeley"
    return s

def patient_keys(source, value):
    result = set()
    for part in re.split(r"[,;|]", norm(value)):
        part = part.strip()
        if part in UNKNOWN:
            continue
        if ":" in part:
            prefix, patient = part.split(":", 1)
            src = canonical_source(prefix)
        else:
            src = canonical_source(source)
            patient = part
        patient = patient.strip()
        if src and patient.startswith("patient"):
            result.add(f"{src}:{patient}")
    return result

def valid_segmentation(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    lines = [
        x.strip()
        for x in path.read_text(
            encoding="utf-8-sig", errors="replace"
        ).splitlines()
        if x.strip()
    ]
    if not lines:
        raise RuntimeError(f"Tuscia segmentavimo anotacija: {path}")

    for line in lines:
        parts = line.split()
        if len(parts) < 7 or len(parts) % 2 != 1:
            raise RuntimeError(f"Netinkamas poligonas: {path}")
        try:
            cls = int(parts[0])
            coords = [float(x) for x in parts[1:]]
        except ValueError:
            raise RuntimeError(f"Netinkami skaiciai: {path}")
        if cls not in (0, 1, 2):
            raise RuntimeError(f"Netinkama klase: {path}")
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in coords):
            raise RuntimeError(f"Netinkamos koordinates: {path}")
    return len(lines)

print("=" * 85)
print("V5 ANATOMIJOS SEGMENTAVIMO RINKINIO KURIMAS")
print("=" * 85)

if OUT.exists() or TEMP.exists():
    raise RuntimeError(
        "V5 galutinis arba BUILDING katalogas jau egzistuoja. "
        "Automatinis perrasymas draudziamas."
    )

base = load(SEG / "split_manifest.csv")
extra = load(SEG / "v4_expansion_manifest.csv")
v5_rows = {s: load(V5 / f"{s}.csv") for s in ("train", "val", "test")}
locked = load(LOCKED)

if (len(base), len(extra)) != (351, 129):
    raise RuntimeError("Pasikeite V4 segmentavimo manifestai.")

if tuple(len(v5_rows[s]) for s in ("train", "val", "test")) != (5132, 634, 515):
    raise RuntimeError("Pasikeite V5 klasifikavimo rinkiniai.")

if len(locked) != 212:
    raise RuntimeError("Pasikeite TEST212.")

orig = {}
for origin, rows in (("BASE351", base), ("EXTRA129", extra)):
    for row in rows:
        sha = norm(row["sha256"])
        if sha in orig:
            raise RuntimeError(f"Dublikatas manifestuose: {sha}")
        orig[sha] = (origin, row)

if len(orig) != 480:
    raise RuntimeError("Nera 480 unikaliu originaliu SHA.")

v5_sha_role = {}
v5_patient_roles = defaultdict(set)

for split, rows in v5_rows.items():
    for row in rows:
        sha = norm(row["sha256"])
        if sha in v5_sha_role:
            raise RuntimeError(f"V5 SHA kartojasi: {sha}")
        v5_sha_role[sha] = split

        for p in patient_keys(row.get("source"), row.get("patient_group")):
            v5_patient_roles[p].add(split)

locked_shas = {norm(x["sha256"]) for x in locked}
locked_patients = set()

for row in locked:
    locked_patients |= patient_keys(
        row.get("source"), row.get("mura_patient_id")
    )

# TEST apsauga turi pirmenybe pries visus kitus paskirstymus.
protected_patients = locked_patients | {
    p for p, roles in v5_patient_roles.items() if "test" in roles
}

records = []
seen_original = set()
seen_stems = set()

for old_split in ("train", "val"):
    image_dir = SEG / "images" / old_split
    label_dir = SEG / "labels" / old_split

    for image_path in sorted(image_dir.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in EXTS:
            continue

        label_path = label_dir / f"{image_path.stem}.txt"
        polygon_count = valid_segmentation(label_path)

        actual_sha = sha_file(image_path)

        candidates = set()
        if actual_sha in orig:
            candidates.add(actual_sha)
        if norm(image_path.stem) in orig:
            candidates.add(norm(image_path.stem))

        if len(candidates) != 1:
            raise RuntimeError(f"Neaiski vaizdo kilme: {image_path}")

        original_sha = next(iter(candidates))

        if original_sha in seen_original:
            raise RuntimeError(f"Pasikartojantis originalus SHA: {original_sha}")

        seen_original.add(original_sha)

        if image_path.stem in seen_stems:
            raise RuntimeError(f"Pasikartojantis failo vardas: {image_path.stem}")

        seen_stems.add(image_path.stem)

        origin, manifest_row = orig[original_sha]

        patients = patient_keys(
            manifest_row.get("source"),
            manifest_row.get("patient_ids")
        )

        protected_sha = (
            original_sha in locked_shas
            or actual_sha in locked_shas
            or v5_sha_role.get(original_sha) == "test"
            or v5_sha_role.get(actual_sha) == "test"
        )

        protected_patient = bool(patients & protected_patients)

        record = {
            "old_split": old_split,
            "original_sha": original_sha,
            "actual_sha": actual_sha,
            "image": image_path,
            "label": label_path,
            "origin": origin,
            "source": manifest_row.get("source", ""),
            "patients": patients,
            "polygons": polygon_count,
            "protected_sha": protected_sha,
            "protected_patient": protected_patient,
        }
        records.append(record)

if len(records) != 480 or len(seen_original) != 480:
    raise RuntimeError(
        f"Neteisingas V4 segmentavimo padengimas: {len(records)}"
    )

# Sujungiame visus zinomu pacientu ryšiais susijusius vaizdus.
parent = list(range(len(records)))

def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

patient_owner = {}
for i, r in enumerate(records):
    for p in r["patients"]:
        if p in patient_owner:
            union(i, patient_owner[p])
        else:
            patient_owner[p] = i

groups = defaultdict(list)
for i in range(len(records)):
    groups[find(i)].append(i)

stats = Counter()

# Skirstome pacientu grupemis, ne pavieniais vaizdais.
for indexes in groups.values():
    group_records = [records[i] for i in indexes]

    protected = any(
        r["protected_sha"] or r["protected_patient"]
        for r in group_records
    )

    roles = set()

    for r in group_records:
        for sha in (r["original_sha"], r["actual_sha"]):
            if sha in v5_sha_role:
                roles.add(v5_sha_role[sha])

        for p in r["patients"]:
            roles |= v5_patient_roles.get(p, set())

    if protected or "test" in roles:
        target = "protected_test"

    elif "train" in roles and "val" in roles:
        # Jokio tylaus perskirstymo, jei identifikuota grupe
        # konfliktuoja su V5 TRAIN ir VALID.
        target = "quarantine_split_conflict"

    elif "val" in roles:
        target = "val"

    elif "train" in roles:
        target = "train"

    else:
        # Jei V5 neturi atitikmens, islaikome V4 paskirstyma.
        target = (
            "val"
            if any(r["old_split"] == "val" for r in group_records)
            else "train"
        )

    for r in group_records:
        r["new_split"] = target
        stats[target] += 1

print("\n1. PLANUOJAMAS PASKIRSTYMAS")
print("-" * 85)

for key in sorted(stats):
    print(f"{key:30s}: {stats[key]}")

if stats["protected_test"] < 14:
    raise RuntimeError(
        "Apsaugotu TEST vaizdu maziau nei ankstesniame audite."
    )

# Negalima tyliai prarasti neapsaugotu anotaciju.
if stats["quarantine_split_conflict"]:
    raise RuntimeError(
        "Aptiktos V5 TRAIN/VAL konfliktuojancios pacientu grupes: "
        f"{stats['quarantine_split_conflict']} vaizdu. "
        "Pirmiausia reikia jas istirti."
    )

# Pakartotine SHA ir zinomu pacientu apsauga.
train_items = [r for r in records if r["new_split"] == "train"]
val_items = [r for r in records if r["new_split"] == "val"]

train_sha = {r["original_sha"] for r in train_items}
val_sha = {r["original_sha"] for r in val_items}

train_pat = set().union(*(r["patients"] for r in train_items))
val_pat = set().union(*(r["patients"] for r in val_items))

if train_sha & val_sha or train_pat & val_pat:
    raise RuntimeError("Segmentavimo TRAIN/VAL persidengimas.")

if (train_pat | val_pat) & protected_patients:
    raise RuntimeError("Segmentavimo TRAIN/VAL sutampa su TEST pacientais.")

if any(
    r["protected_sha"] or r["protected_patient"]
    for r in train_items + val_items
):
    raise RuntimeError("Apsaugotas TEST vaizdas pateko i TRAIN/VAL.")

# Tik dabar kuriame nauja duomenu rinkini.
TEMP.mkdir(parents=True, exist_ok=False)
manifest = []

try:
    for split in ("train", "val", "protected_test"):
        (TEMP / "images" / split).mkdir(parents=True, exist_ok=True)
        (TEMP / "labels" / split).mkdir(parents=True, exist_ok=True)

    for r in records:
        split = r["new_split"]

        image_dst = (
            TEMP / "images" / split
            / f"{r['original_sha']}{r['image'].suffix.lower()}"
        )
        label_dst = (
            TEMP / "labels" / split
            / f"{r['original_sha']}.txt"
        )

        shutil.copy2(r["image"], image_dst)
        shutil.copy2(r["label"], label_dst)

        if sha_file(image_dst) != r["actual_sha"]:
            raise RuntimeError("Vaizdo kopijos SHA neatitinka.")

        if sha_file(label_dst) != sha_file(r["label"]):
            raise RuntimeError("Anotacijos kopijos SHA neatitinka.")

        valid_segmentation(label_dst)

        manifest.append({
            "original_sha256": r["original_sha"],
            "actual_sha256": r["actual_sha"],
            "source": r["source"],
            "origin": r["origin"],
            "old_split": r["old_split"],
            "new_split": split,
            "patient_keys": ";".join(sorted(r["patients"])),
            "patient_id_status": (
                "KNOWN" if r["patients"] else "UNKNOWN"
            ),
            "polygon_count": r["polygons"],
            "image_path": str(
                OUT / "images" / split / image_dst.name
            ),
            "annotation_path": str(
                OUT / "labels" / split / label_dst.name
            ),
        })

    with (TEMP / "source_manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(manifest[0].keys())
        )
        writer.writeheader()
        writer.writerows(manifest)

    yaml_text = f"""path: '{OUT.as_posix()}'
train: images/train
val: images/val

names:
  0: Distal
  1: Proximal
  2: Shaft
"""

    (TEMP / "data.yaml").write_text(
        yaml_text, encoding="utf-8"
    )

    summary = {
        "dataset": "anatomy_segmentation_v5",
        "source": "anatomy_segmentation_v4_expanded",
        "original_annotations": 480,
        "base351": 351,
        "roboflow_extra129": 129,
        "splits": dict(stats),
        "protected_test_separated": True,
        "patient_independence": (
            "Known IDs checked; unknown IDs remain a limitation"
        ),
        "manual_annotation_quality": (
            "Existing V4 annotations reused without modification"
        ),
        "classes": {
            "0": "Distal",
            "1": "Proximal",
            "2": "Shaft",
        },
    }

    (TEMP / "build_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    TEMP.rename(OUT)

except Exception:
    print(
        "\nKLAIDA. Galimas nebaigtas BUILDING katalogas:",
        TEMP
    )
    raise

print("\n" + "=" * 85)
print("V5 ANATOMIJOS SEGMENTAVIMO RINKINYS PARUOSTAS")
print("=" * 85)

print("Pradines V4 anotacijos:", len(records))
print("TRAIN:", stats["train"])
print("VAL:", stats["val"])
print("Atskirtos TEST anotacijos:", stats["protected_test"])

print(
    "V5 mokymui ir validacijai:",
    stats["train"] + stats["val"]
)

print("\nRinkinys:", OUT)
print("Konfiguracija:", OUT / "data.yaml")
print("Manifestas:", OUT / "source_manifest.csv")

print("\nV4 segmentavimo duomenys nepakeisti.")
print("V5 klasifikavimo duomenys nepakeisti.")
print("V5 detekcijos duomenys nepakeisti.")
print("GPU mokymas nepaleistas.")
