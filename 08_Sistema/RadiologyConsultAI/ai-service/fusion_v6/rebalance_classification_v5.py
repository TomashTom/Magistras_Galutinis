from pathlib import Path
from collections import Counter, defaultdict
import csv
import json
import random
import hashlib
import shutil
import re

EXP = Path(__file__).resolve().parent

V4 = EXP / "data/splits/classification_v4_mixed_80_10_10"

OLD = EXP / "data/splits/classification_v5_mixed"

NEW = EXP / "data/splits/classification_v5_mixed_v2"

TEST212 = EXP / "data/splits/locked_test_212/locked_test_212.csv"

SEED = 20261208
VALID_FRACTION = 0.11

FIELDS = [
    "image_path",
    "class_id",
    "original_label",
    "source",
    "previous_split",
    "patient_group",
    "sha256",
    "group_id",
]

def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

def norm(value):
    return str(value or "").strip().lower()

def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def patient_ids(row):
    if norm(row.get("source")) != "bonefract":
        return set()

    combined = (
        str(row.get("image_path", ""))
        + " "
        + str(row.get("patient_group", ""))
    )

    return {
        x.lower()
        for x in re.findall(r"patient\d+", combined, re.I)
    }

def is_new(row):
    return norm(row.get("previous_split")) == "v5_manual_review"

def stratum(row):
    source = norm(row.get("source"))
    label = str(row.get("class_id", "")).strip()
    origin = "NEW" if is_new(row) else "OLD"

    return (origin, source, label)

print("=" * 85)
print("V5 - TRAIN / VALID SUBALANSUOTAS PERSKIRSTYMAS")
print("=" * 85)

if NEW.exists():
    raise RuntimeError(
        "Naujos versijos katalogas jau egzistuoja: "
        + str(NEW)
        + "\nEsamu duomenu neperrasome."
    )

old_train = read_csv(OLD / "train.csv")
old_val = read_csv(OLD / "val.csv")
old_test = read_csv(OLD / "test.csv")

v4_train = read_csv(V4 / "train.csv")
v4_val = read_csv(V4 / "val.csv")
v4_test = read_csv(V4 / "test.csv")

test212 = read_csv(TEST212)

pool = old_train + old_val

if len(pool) != 5766:
    raise RuntimeError(
        f"Netiketas TRAIN/VALID dydis: {len(pool)}"
    )

if len(old_test) != 515:
    raise RuntimeError("Netinkamas V5 TEST dydis.")

if len(v4_test) != 515 or len(test212) != 212:
    raise RuntimeError("Netinkami apsaugotu TEST dydziai.")

for row in pool:
    if str(row.get("class_id")) not in ("0", "1"):
        raise RuntimeError("Neatpazinta klase.")

    if not row.get("group_id"):
        raise RuntimeError("Truksta grupes ID.")

    if not Path(row["image_path"]).is_file():
        raise FileNotFoundError(row["image_path"])

pool_hashes = [norm(r["sha256"]) for r in pool]

if len(pool_hashes) != len(set(pool_hashes)):
    raise RuntimeError("TRAIN/VALID fonde yra SHA256 dublikatu.")

test_hashes = {
    norm(r["sha256"])
    for r in v4_test
}

test212_hashes = {
    norm(r["sha256"])
    for r in test212
}

if set(pool_hashes) & (test_hashes | test212_hashes):
    raise RuntimeError(
        "TRAIN/VALID turi sutapimu su apsaugotais TEST."
    )

if (OLD / "test.csv").read_bytes() != (V4 / "test.csv").read_bytes():
    raise RuntimeError("Esamas V5 TEST nesutampa su V4 TEST.")

v4_pool_hashes = {
    norm(r["sha256"])
    for r in v4_train + v4_val
}

if not v4_pool_hashes.issubset(set(pool_hashes)):
    raise RuntimeError("Prarasti V4 TRAIN/VALID vaizdai.")

new_count = sum(is_new(row) for row in pool)

if new_count != 1093:
    raise RuntimeError(
        f"Netiketas nauju BoneFract skaicius: {new_count}"
    )

print("\nBENDRAS FONDAS")
print("TRAIN + VALID:", len(pool))
print("Nauji BoneFract:", new_count)
print("V4 vaizdai:", len(pool) - new_count)

# V5 jau sukurtos grupes yra fiksuotos.
# Nei vienos ju neskaldome.

groups = defaultdict(list)

for i, row in enumerate(pool):
    groups[str(row["group_id"])].append(i)

group_list = list(groups.items())

print("Nedalomos grupes:", len(group_list))
print(
    "Didziausia grupe:",
    max(len(indices) for _, indices in group_list)
)

# Patikriname, kad vienas BoneFract pacientas
# nebutu keliose skirtingose grupese.

patient_groups = defaultdict(set)

for row in pool:
    for pid in patient_ids(row):
        patient_groups[pid].add(str(row["group_id"]))

bad_patients = {
    p: g for p, g in patient_groups.items()
    if len(g) > 1
}

if bad_patients:
    raise RuntimeError(
        "Tas pats BoneFract pacientas skirtingose grupese: "
        + str(list(bad_patients.items())[:5])
    )

# Papildoma apsauga nuo originaliu BoneFract
# pacientu sutapimo su TEST515 ir TEST212.

protected_patients = set()

for row in v4_test + test212:
    protected_patients.update(patient_ids(row))

patient_overlap = set(patient_groups) & protected_patients

if patient_overlap:
    raise RuntimeError(
        "BoneFract pacientu ID sutampa su TEST: "
        + str(sorted(patient_overlap)[:10])
    )

# Kiekvienai duomenu saltinio / klases /
# naujumo grupei nustatome VALID tiksla.

all_strata = Counter(stratum(row) for row in pool)

target_strata = {
    k: round(v * VALID_FRACTION)
    for k, v in all_strata.items()
}

target_total = round(len(pool) * VALID_FRACTION)

print("\nVALID TIKSLAI")
print("Bendras VALID:", target_total)

for k, n in sorted(target_strata.items()):
    print(
        f"{str(k):48s} "
        f"visi={all_strata[k]:5d} "
        f"VALID_tikslas={n:4d}"
    )

# Atsitiktine atranka vyksta tik grupiu lygmeniu.
# Palyginame daug deterministiniu bandymu ir
# pasirenkame ta, kuris geriausiai atitinka
# saltiniu ir klasiu proporcijas.
#
# Tai nera modelio hiperparametru derinimas:
# TEST prognozes ir metrikos nenaudojamos.

group_data = []

for gid, indices in group_list:
    counts = Counter(stratum(pool[i]) for i in indices)

    group_data.append(
        (gid, indices, counts)
    )

def score_selection(val_count, val_strata):
    # Bendro dydzio ir kiekvieno saltinio/klases
    # nuokrypiai vertinami atskirai.
    #
    # Naujiems BoneFract suteikiame papildoma
    # prioriteta, kad VALID butu atstovaujami.
    score = 2.0 * abs(val_count - target_total)

    for k, target in target_strata.items():
        delta = abs(val_strata[k] - target)

        weight = 1.0

        if k[0] == "NEW":
            weight = 3.0

        score += weight * delta

    return score

best = None
best_score = float("inf")

ATTEMPTS = 400

for attempt in range(ATTEMPTS):
    rng = random.Random(SEED + attempt)

    val_group_ids = set()
    val_strata = Counter()
    val_count = 0

    # Stratifikacija grupiu lygmeniu:
    # atskirai randame grupes pagal dominuojanti
    # saltini, klase ir naujuma.

    buckets = defaultdict(list)

    for gid, indices, counts in group_data:
        dominant = max(
            sorted(counts),
            key=lambda k: counts[k]
        )
        buckets[dominant].append(
            (gid, indices, counts)
        )

    for bucket_key in sorted(buckets):
        entries = list(buckets[bucket_key])
        rng.shuffle(entries)

        for gid, indices, counts in entries:
            # Vienodas tikimybinis pasirinkimas
            # su fiksuotu atsitiktinumo saltiniu.
            if rng.random() < VALID_FRACTION:
                val_group_ids.add(gid)
                val_count += len(indices)
                val_strata.update(counts)

    current_score = score_selection(
        val_count, val_strata
    )

    # Papildomas patikrinimas, kad nauji BoneFract
    # butu VALID abiejose klasese.

    new_positive = val_strata.get(
        ("NEW", "bonefract", "1"), 0
    )
    new_negative = val_strata.get(
        ("NEW", "bonefract", "0"), 0
    )

    if new_positive < 15:
        current_score += 1000

    if new_negative < 70:
        current_score += 1000

    if current_score < best_score:
        best_score = current_score
        best = val_group_ids.copy()

if best is None:
    raise RuntimeError("Nepavyko sudaryti paskirstymo.")

valid = []
train = []

for row in pool:
    item = {
        field: str(row.get(field, ""))
        for field in FIELDS
    }

    if str(row["group_id"]) in best:
        valid.append(item)
    else:
        train.append(item)

if not train or not valid:
    raise RuntimeError("TRAIN arba VALID yra tuscias.")

# Galutines proporcijos.

def new_class_counts(rows):
    return Counter(
        str(row["class_id"])
        for row in rows
        if is_new(row)
    )

train_new = new_class_counts(train)
valid_new = new_class_counts(valid)

print("\nNAUJU BONEFRACT PASKIRSTYMAS")
print("TRAIN:", dict(train_new))
print("VALID:", dict(valid_new))

if valid_new["1"] < 15 or valid_new["0"] < 70:
    raise RuntimeError(
        "VALID vis dar nepakanka nauju BoneFract "
        "abieju klasiu vaizdu."
    )

if not 560 <= len(valid) <= 710:
    raise RuntimeError(
        "VALID bendras dydis per daug nutolo nuo tikslo: "
        + str(len(valid))
    )

# Nepriklausomas galutinis tikrinimas.

train_sha = {norm(r["sha256"]) for r in train}
valid_sha = {norm(r["sha256"]) for r in valid}

if train_sha & valid_sha:
    raise RuntimeError("TRAIN/VALID SHA256 sutapimai.")

if (train_sha | valid_sha) != set(pool_hashes):
    raise RuntimeError("Pasikeite bendro fondo sudetis.")

if (train_sha | valid_sha) & test_hashes:
    raise RuntimeError("Sutapimai su TEST515.")

if (train_sha | valid_sha) & test212_hashes:
    raise RuntimeError("Sutapimai su TEST212.")

train_groups = {r["group_id"] for r in train}
valid_groups = {r["group_id"] for r in valid}

if train_groups & valid_groups:
    raise RuntimeError("TRAIN/VALID grupiu sutapimai.")

train_patients = set()
valid_patients = set()

for row in train:
    train_patients.update(patient_ids(row))

for row in valid:
    valid_patients.update(patient_ids(row))

if train_patients & valid_patients:
    raise RuntimeError("TRAIN/VALID BoneFract pacientu sutapimai.")

if (train_patients | valid_patients) & protected_patients:
    raise RuntimeError("BoneFract pacientu sutapimai su TEST.")

rng = random.Random(SEED)
rng.shuffle(train)
rng.shuffle(valid)

# Tik po visu patikru sukuriame nauja versija.

NEW.mkdir(parents=True, exist_ok=False)

write_csv(NEW / "train.csv", train)
write_csv(NEW / "val.csv", valid)

# TEST kopijuojamas baitas i baita is V4.
shutil.copyfile(V4 / "test.csv", NEW / "test.csv")

test_digest_v4 = sha256_file(V4 / "test.csv")
test_digest_v5 = sha256_file(NEW / "test.csv")

if test_digest_v4 != test_digest_v5:
    raise RuntimeError("V5 TEST nera identiskas V4 TEST.")

summary = {
    "version": "V5_MIXED_V2",
    "seed": SEED,
    "target_valid_fraction": VALID_FRACTION,
    "train": len(train),
    "valid": len(valid),
    "test": 515,
    "total": len(train) + len(valid) + 515,
    "new_bonefract_total": 1093,
    "new_bonefract_train": sum(train_new.values()),
    "new_bonefract_valid": sum(valid_new.values()),
    "new_bonefract_train_classes": dict(train_new),
    "new_bonefract_valid_classes": dict(valid_new),
    "train_classes": dict(
        Counter(r["class_id"] for r in train)
    ),
    "valid_classes": dict(
        Counter(r["class_id"] for r in valid)
    ),
    "group_overlap": 0,
    "sha_overlap_train_valid": 0,
    "sha_overlap_test515": 0,
    "sha_overlap_test212": 0,
    "bonefract_patient_overlap": 0,
    "v4_test_sha256": test_digest_v4,
    "v5_test_sha256": test_digest_v5,
    "distribution_score": best_score,
    "training_started": False,
    "status": "CREATED_PENDING_FINAL_APPROVAL",
}

(NEW / "summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n" + "=" * 85)
print("V5 SUBALANSUOTAS RINKINYS SUKURTAS")
print("=" * 85)

print("\nVISI VAIZDAI")
print("TRAIN:", len(train))
print("VALID:", len(valid))
print("TEST:", 515)
print("IS VISO:", len(train) + len(valid) + 515)

print("\nNAUJI BONEFRACT")
print("TRAIN:", sum(train_new.values()))
print("  Su luziu:", train_new["1"])
print("  Be luzio:", train_new["0"])
print("VALID:", sum(valid_new.values()))
print("  Su luziu:", valid_new["1"])
print("  Be luzio:", valid_new["0"])

print("\nNEPRIKLAUSOMUMO PATIKRA")
print("TRAIN/VALID SHA sutapimai: 0")
print("TRAIN/TEST515 SHA sutapimai: 0")
print("VALID/TEST515 SHA sutapimai: 0")
print("TRAIN/VALID vs TEST212 SHA sutapimai: 0")
print("TRAIN/VALID grupiu sutapimai: 0")
print("BoneFract pacientu ID sutapimai: 0")
print("TEST515 identiskas V4:", test_digest_v4 == test_digest_v5)

print("\nNAUJAS KATALOGAS:")
print(NEW)

print("\nSENAS V5 PASKIRSTYMAS: NEPAKEISTAS")
print("V4 DUOMENYS: NEPAKEISTI")
print("GPU MOKYMAS: NEPALEISTAS")
