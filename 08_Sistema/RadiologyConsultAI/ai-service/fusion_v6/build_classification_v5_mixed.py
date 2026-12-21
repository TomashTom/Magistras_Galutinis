from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
import csv
import hashlib
import json
import random
import re
import shutil
import sqlite3

EXP = Path(__file__).resolve().parent

V4 = EXP / "data/splits/classification_v4_mixed_80_10_10"

OUT = EXP / "data/splits/classification_v5_mixed"

AUDIT = EXP / "results/bonefract_manual_review"

CANDIDATES = AUDIT / "bonefract_v5_unique_candidates.csv"
PAIRS = AUDIT / "bonefract_v5_duplicate_final_risk_audit.csv"
REVIEW_DB = AUDIT / "bonefract_v5_review.sqlite3"

TEST212 = EXP / "data/splits/locked_test_212/locked_test_212.csv"

SEED = 20261208
TRAIN_FRACTION = 0.89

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

def norm(value):
    return str(value or "").strip().lower()

def sha(value):
    value = norm(value)

    if len(value) != 64 or any(
        c not in "0123456789abcdef"
        for c in value
    ):
        raise RuntimeError("Netinkamas SHA256: " + value)

    return value

def truth(value):
    return norm(value) in ("true", "1", "yes")

def patient_ids(value):
    return {
        x.lower()
        for x in re.findall(
            r"patient\d+", str(value or ""), re.I
        )
    }

def digest_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()

class DSU:
    def __init__(self):
        self.parent = {}

    def add(self, x):
        if x not in self.parent:
            self.parent[x] = x

    def find(self, x):
        self.add(x)

        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])

        return self.parent[x]

    def union(self, a, b):
        a = self.find(a)
        b = self.find(b)

        if a != b:
            self.parent[max(a, b)] = min(a, b)

print("=" * 85)
print("V5 - BENDRO KLASIFIKAVIMO RINKINIO SUDARYMAS")
print("=" * 85)

if OUT.exists():
    raise RuntimeError(
        "V5 paskirstymo katalogas jau egzistuoja. "
        "Kad neperrasytume, operacija sustabdyta: "
        + str(OUT)
    )

v4_train = read_csv(V4 / "train.csv")
v4_val = read_csv(V4 / "val.csv")
v4_test = read_csv(V4 / "test.csv")
test212 = read_csv(TEST212)

if (len(v4_train), len(v4_val), len(v4_test)) != (
    4150, 523, 515
):
    raise RuntimeError("V4 rinkiniu dydziai pasikeite.")

if len(test212) != 212:
    raise RuntimeError("TEST212 dydis pasikeite.")

v4_all = v4_train + v4_val + v4_test

for row in v4_all:
    if not set(FIELDS).issubset(row):
        raise RuntimeError("Neteisinga V4 struktura.")

v4_hashes = {
    split: {sha(r["sha256"]) for r in rows}
    for split, rows in (
        ("train", v4_train),
        ("val", v4_val),
        ("test", v4_test),
    )
}

for split, rows in (
    ("train", v4_train),
    ("val", v4_val),
    ("test", v4_test),
):
    if len(v4_hashes[split]) != len(rows):
        raise RuntimeError(
            "V4 rinkinyje yra SHA256 dublikatu: " + split
        )

for a, b in (
    ("train", "val"),
    ("train", "test"),
    ("val", "test"),
):
    if v4_hashes[a] & v4_hashes[b]:
        raise RuntimeError(
            f"V4 {a}/{b} turi tiksliu dublikatu."
        )

test212_hashes = {
    sha(row["sha256"])
    for row in test212
}

protected_hashes = (
    v4_hashes["test"] | test212_hashes
)

print("\nV4 duomenys")
print("TRAIN:", len(v4_train))
print("VALID:", len(v4_val))
print("TEST:", len(v4_test))
print("TEST212:", len(test212))

candidates = read_csv(CANDIDATES)
pairs = read_csv(PAIRS)

with sqlite3.connect(
    f"file:{REVIEW_DB.as_posix()}?mode=ro",
    uri=True
) as conn:
    decisions = {
        sha(h): norm(d)
        for h, d in conn.execute(
            "SELECT sha256, decision FROM reviews"
        )
    }

approved = {}

for row in candidates:
    h = sha(row["sha256"])

    if decisions.get(h) in ("fracture", "no_fracture"):
        approved[h] = row

if len(approved) != 1208:
    raise RuntimeError(
        "Atrinktu BoneFract vaizdu skaicius pasikeite: "
        + str(len(approved))
    )

dsu = DSU()

for h in approved:
    dsu.add(h)

v4_duplicates = set()
test_risks = set()

for pair in pairs:
    decision = norm(pair["manual_decision"]).upper()
    source = pair["resolved_source"]

    a = sha(pair["candidate_sha256"])
    b = sha(pair["reference_sha256"])

    if a not in approved:
        continue

    if source in (
        "V4_TEST_515",
        "LOCKED_TEST_212",
        "BASELINE_TEST",
    ):
        if decision != "DIFFERENT":
            test_risks.add(a)

    elif source in ("V4_TRAIN", "V4_VALID"):
        if decision == "SAME":
            v4_duplicates.add(a)
        elif decision != "DIFFERENT":
            raise RuntimeError(
                "Neisprestas V4 dublikatas: " + a
            )

    elif source == "V5_BONEFRACT":
        if decision == "SAME":
            if b not in approved:
                raise RuntimeError(
                    "Vidine pora nera tarp atrinktu: " + b
                )
            dsu.union(a, b)
        elif decision != "DIFFERENT":
            raise RuntimeError(
                "Neisprestas vidinis dublikatas."
            )

    else:
        raise RuntimeError(
            "Neatpazintas palyginimo saltinis: " + source
        )

if test_risks:
    raise RuntimeError(
        "Yra neisprestu sutapimu su apsaugotais TEST: "
        + str(len(test_risks))
    )

groups = defaultdict(list)

for h in approved:
    groups[dsu.find(h)].append(h)

selected = []
excluded_duplicates = set()
excluded_labels = set()

for members in groups.values():
    # Jei bent viena grupes kopija jau yra V4,
    # visa nauju kopiju grupe atmetama.
    if any(h in v4_duplicates for h in members):
        excluded_duplicates.update(members)
        continue

    # Jei grupeje rankines diagnozes skiriasi,
    # saugiai atidedame visa grupe.
    labels = {
        decisions[h]
        for h in members
    }

    if len(labels) != 1:
        excluded_labels.update(members)
        continue

    # Tikriname VISU kopiju originalias zymas.
    problematic = False

    for h in members:
        row = approved[h]
        original = norm(row["original_label"])
        manual = decisions[h]

        conflict = truth(row.get("label_conflict"))

        disagreement = (
            (original == "positive" and manual == "no_fracture")
            or
            (original == "negative" and manual == "fracture")
        )

        if conflict or disagreement:
            problematic = True

    if problematic:
        excluded_labels.update(members)
        continue

    keep = sorted(members)[0]
    selected.append(keep)

    excluded_duplicates.update(
        h for h in members if h != keep
    )

selected = sorted(selected)

new_rows = []

for h in selected:
    row = approved[h]
    decision = decisions[h]

    if h in protected_hashes:
        raise RuntimeError(
            "Naujas vaizdas sutampa su TEST: " + h
        )

    if h in (
        v4_hashes["train"] | v4_hashes["val"]
    ):
        raise RuntimeError(
            "Naujas vaizdas sutampa su V4 TRAIN/VALID."
        )

    image_path = Path(row["image_path"])

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    if digest_file(image_path) != h:
        raise RuntimeError(
            "Vaizdo turinys nesutampa su manifestu: "
            + str(image_path)
        )

    ids = sorted(
        patient_ids(row.get("patient_ids"))
        | patient_ids(row.get("image_path"))
    )

    if not ids:
        raise RuntimeError(
            "BoneFract be paciento ID: " + h
        )

    new_rows.append({
        "image_path": str(image_path),
        "class_id": "1" if decision == "fracture" else "0",
        "original_label": (
            "Positive" if decision == "fracture"
            else "Negative"
        ),
        "source": "BoneFract",
        "previous_split": "V5_MANUAL_REVIEW",
        "patient_group": "BoneFract:" + ids[0],
        "sha256": h,
        "group_id": "",
        "_patient_ids": ids,
    })

print("\nNAUJU VAIZDU SUVESTINE")
print("Rankiniu budu atrinkta:", len(approved))
print("Atideta del dublikatu:", len(excluded_duplicates))
print("Atideta del diagnoziu:", len(excluded_labels))
print("Paruosta nauju vaizdu:", len(new_rows))

if not new_rows:
    raise RuntimeError("Nera nauju vaizdu.")

# Kuriame bendra TRAIN/VALID fonda.
pool = []

for origin, rows in (
    ("V4_TRAIN", v4_train),
    ("V4_VALID", v4_val),
):
    for row in rows:
        item = dict(row)
        item["_origin"] = origin
        pool.append(item)

for row in new_rows:
    item = dict(row)
    item["_origin"] = "BONEFRACT_NEW"
    pool.append(item)

if len(pool) != 4673 + len(new_rows):
    raise RuntimeError("Netinkamas bendro fondo dydis.")

# Grupavimas pagal V4 grupes, pacientus ir
# patvirtintus BoneFract paciento identifikatorius.
group_dsu = DSU()
first_by_key = {}

for index, row in enumerate(pool):
    node = f"row:{index}"
    group_dsu.add(node)

    keys = []

    source = norm(row["source"])
    patient_group = norm(row.get("patient_group"))
    group_id = norm(row.get("group_id"))

    if patient_group:
        keys.append("patient:" + patient_group)

    # V4 group_id saugome kaip papildoma grupavimo rysi.
    if row["_origin"] != "BONEFRACT_NEW" and group_id:
        keys.append("v4_group:" + group_id)

    if source == "bonefract":
        ids = (
            row.get("_patient_ids")
            if row["_origin"] == "BONEFRACT_NEW"
            else sorted(patient_ids(row["image_path"]))
        )

        for pid in ids:
            keys.append("bonefract:" + pid.lower())

    for key in keys:
        if key in first_by_key:
            group_dsu.union(node, first_by_key[key])
        else:
            first_by_key[key] = node

# Jeigu kuri V4 TRAIN/VALID grupe susijusi su
# uzrakinto TEST grupe, mokymo nestartuojame.
protected_patient_keys = set()
protected_group_keys = set()

for row in v4_test:
    pg = norm(row.get("patient_group"))
    gid = norm(row.get("group_id"))

    if pg:
        protected_patient_keys.add(pg)

    if gid:
        protected_group_keys.add(gid)

    if norm(row["source"]) == "bonefract":
        for pid in patient_ids(row["image_path"]):
            protected_patient_keys.add("bonefract:" + pid)

for row in test212:
    source = norm(row.get("source"))
    pg = norm(row.get("patient_group"))

    if pg:
        protected_patient_keys.add(pg)

    if source == "bonefract":
        for field in ("image_path", "source_ref"):
            for pid in patient_ids(row.get(field)):
                protected_patient_keys.add("bonefract:" + pid)

for row in pool:
    pg = norm(row.get("patient_group"))
    gid = norm(row.get("group_id"))

    if pg and pg in protected_patient_keys:
        raise RuntimeError(
            "Paciento grupe sutampa su TEST: " + pg
        )

    if (
        row["_origin"] != "BONEFRACT_NEW"
        and gid
        and gid in protected_group_keys
    ):
        raise RuntimeError(
            "V4 grupes ID sutampa su TEST: " + gid
        )

    if norm(row["source"]) == "bonefract":
        ids = (
            row.get("_patient_ids", [])
            if row["_origin"] == "BONEFRACT_NEW"
            else patient_ids(row["image_path"])
        )

        for pid in ids:
            if "bonefract:" + pid in protected_patient_keys:
                raise RuntimeError(
                    "BoneFract pacientas sutampa su TEST: " + pid
                )

group_members = defaultdict(list)

for i, row in enumerate(pool):
    group_members[group_dsu.find(f"row:{i}")].append(i)

# Patikriname klases.
for row in pool:
    if str(row["class_id"]) not in ("0", "1"):
        raise RuntimeError("Neatpazinta klase.")

# Grupinis, klasiu proporcijas palaikantis paskirstymas.
rng = random.Random(SEED)

groups_sorted = list(group_members.items())
rng.shuffle(groups_sorted)
groups_sorted.sort(key=lambda x: len(x[1]), reverse=True)

total_class = Counter(str(r["class_id"]) for r in pool)
target_val = {
    c: round(count * (1 - TRAIN_FRACTION))
    for c, count in total_class.items()
}

target_val_total = round(
    len(pool) * (1 - TRAIN_FRACTION)
)

assigned_val = set()
val_class = Counter()
val_total = 0

def score(total, by_class):
    return (
        abs(total - target_val_total)
        + sum(
            abs(by_class[c] - target_val[c])
            for c in ("0", "1")
        )
    )

for group, indices in groups_sorted:
    group_counts = Counter(
        str(pool[i]["class_id"])
        for i in indices
    )

    new_val_counts = val_class + group_counts

    score_if_train = score(val_total, val_class)

    score_if_val = score(
        val_total + len(indices),
        new_val_counts
    )

    if score_if_val < score_if_train:
        assigned_val.update(indices)
        val_class = new_val_counts
        val_total += len(indices)

train = []
valid = []

# Sukuriame naujus bendrus group_id.
group_id_map = {
    group: str(i)
    for i, group in enumerate(sorted(group_members), 1)
}

for i, row in enumerate(pool):
    item = {
        key: str(row.get(key, ""))
        for key in FIELDS
    }

    group = group_dsu.find(f"row:{i}")
    item["group_id"] = group_id_map[group]

    if i in assigned_val:
        valid.append(item)
    else:
        train.append(item)

rng.shuffle(train)
rng.shuffle(valid)

if not train or not valid:
    raise RuntimeError(
        "Nepavyko suformuoti TRAIN ir VALID."
    )

train_h = {sha(r["sha256"]) for r in train}
val_h = {sha(r["sha256"]) for r in valid}

if train_h & val_h:
    raise RuntimeError("TRAIN ir VALID SHA256 sutampa.")

if (train_h | val_h) & protected_hashes:
    raise RuntimeError("TRAIN/VALID sutampa su apsaugotais TEST.")

if len(train_h) != len(train) or len(val_h) != len(valid):
    raise RuntimeError("Rasti SHA256 dublikatai.")

all_v4_pool_hashes = (
    v4_hashes["train"] | v4_hashes["val"]
)

if not all_v4_pool_hashes.issubset(train_h | val_h):
    raise RuntimeError("Prarasti V4 TRAIN/VALID vaizdai.")

if len(train) + len(valid) != len(pool):
    raise RuntimeError("Nesutampa bendras vaizdu skaicius.")

train_groups = {r["group_id"] for r in train}
val_groups = {r["group_id"] for r in valid}

if train_groups & val_groups:
    raise RuntimeError("TRAIN ir VALID grupes persidengia.")

# Pries rasant dar karta tikriname uzrakinta TEST.
test_original = (V4 / "test.csv").read_bytes()
test_original_digest = hashlib.sha256(
    test_original
).hexdigest()

OUT.mkdir(parents=True, exist_ok=False)

def write_csv(path, rows):
    with path.open(
        "x",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

write_csv(OUT / "train.csv", train)
write_csv(OUT / "val.csv", valid)

# TEST kopijuojamas baitas i baita, neperrasant CSV.
shutil.copyfile(V4 / "test.csv", OUT / "test.csv")

if hashlib.sha256(
    (OUT / "test.csv").read_bytes()
).hexdigest() != test_original_digest:
    raise RuntimeError("V5 TEST neatitinka V4 TEST.")

summary = {
    "seed": SEED,
    "train_fraction_requested": TRAIN_FRACTION,
    "v4_train_valid_preserved": 4673,
    "new_bonefract_accepted": len(new_rows),
    "new_bonefract_duplicate_deferred": len(excluded_duplicates),
    "new_bonefract_label_review_deferred": len(excluded_labels),
    "v5_train": len(train),
    "v5_valid": len(valid),
    "v5_test": len(v4_test),
    "v5_train_classes": dict(
        Counter(r["class_id"] for r in train)
    ),
    "v5_valid_classes": dict(
        Counter(r["class_id"] for r in valid)
    ),
    "v5_test_sha256_file": test_original_digest,
    "test212_exact_overlap": 0,
    "train_valid_group_overlap": 0,
    "status": "CREATED_PENDING_FINAL_AUDIT",
    "training_started": False,
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n" + "=" * 85)
print("V5 RINKINYS SUKURTAS")
print("=" * 85)

print("V5 TRAIN:", len(train))
print("V5 VALID:", len(valid))
print("V5 TEST:", len(v4_test))
print("V5 IS VISO:", len(train) + len(valid) + len(v4_test))
print()
print("TRAIN klases:", summary["v5_train_classes"])
print("VALID klases:", summary["v5_valid_classes"])
print()
print("V4 TRAIN/VALID vaizdai: VISI ISSAUGOTI")
print("V4 TEST515: IDENTISKAS")
print("TEST212 tikslus SHA sutapimai: 0")
print("TRAIN/VALID grupiu persidengimas: 0")
print()
print("Naujas katalogas:", OUT)
print("Busena: PENDING FINAL AUDIT")
print("MOKYMAS: NEPALEISTAS")
