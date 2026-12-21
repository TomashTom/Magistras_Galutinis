from pathlib import Path
import pandas as pd
import numpy as np
import hashlib
import re
import json
from datetime import datetime
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")
EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

OLD = EXP / "data/splits/densenet161_v2_final"

TRAIN = OLD / "train.csv"
VAL = OLD / "val.csv"

BONE = (
    EXP / "results/classification_test400_LOCKED_v1"
    / "TEST400_LOCKED.csv"
)

OUT = EXP / "data/splits/classification_v4_mixed"
LOG = EXP / "V4_ALL_EXPERIMENT_LOG.txt"

EXPECTED_BONE_SHA = (
    "eff59bb4a6c834dbf1aac70c2096a79"
    "a5394ace9de3825a0c58aa57f56061730"
)

SEED = 20261207
rng = np.random.default_rng(SEED)

report = []

def log(*args):
    message = " ".join(map(str, args))
    print(message, flush=True)
    report.append(message)

def save_log():
    LOG.write_text(
        "\n".join(report) + "\n",
        encoding="utf-8"
    )

log("=" * 85)
log("V4 - MISRIU DUOMENU EKSPERIMENTO PARUOSIMAS")
log("=" * 85)
log("Data:", datetime.now().isoformat(timespec="seconds"))

for path in [TRAIN, VAL, BONE]:
    if not path.is_file():
        raise FileNotFoundError(path)

if hashlib.sha256(BONE.read_bytes()).hexdigest() != EXPECTED_BONE_SHA:
    raise RuntimeError("Uzrakintas TEST-400 manifestas pasikeite.")

old_train = pd.read_csv(TRAIN, dtype=str, keep_default_na=False)
old_val = pd.read_csv(VAL, dtype=str, keep_default_na=False)
bone = pd.read_csv(BONE, dtype=str, keep_default_na=False)

log("\n1. PRADINIAI RINKINIAI")
log("TRAIN:", len(old_train))
log("VALID:", len(old_val))
log("BoneFract:", len(bone))

if (len(old_train), len(old_val), len(bone)) != (4088, 700, 400):
    raise RuntimeError("Pradiniu rinkiniu dydziai neatitinka plano.")

log("\n2. PRADINIU CSV STULPELIAI")
for name, frame in [
    ("TRAIN", old_train),
    ("VALID", old_val),
    ("BONEFRACT", bone),
]:
    log(name, ":", list(frame.columns))

PATH_COLUMNS = [
    "canonical_source_ref",
    "image_path",
    "path",
    "file_path",
    "source_ref",
]

LABEL_COLUMNS = [
    "class_id",
    "label",
    "gt_fracture",
    "original_label",
]

def get_column(frame, options):
    for name in options:
        if name in frame.columns:
            return name
    raise RuntimeError(
        f"Nerastas reikalingas stulpelis. Yra: {list(frame.columns)}"
    )

def resolve_path(value):
    p = Path(str(value))
    if p.is_file():
        return p.resolve()
    for base in [EXP, ROOT]:
        q = base / p
        if q.is_file():
            return q.resolve()
    raise FileNotFoundError(str(value))

def parse_label(value):
    s = str(value).strip().lower()
    if s in ["1", "positive", "fracture", "true"]:
        return 1
    if s in ["0", "negative", "no fracture", "false"]:
        return 0
    raise RuntimeError(f"Neatpazinta klase: {value!r}")

def source_name(path, fallback="Legacy"):
    s = str(path).lower().replace("\\", "/")
    if "bonefract" in s:
        return "BoneFract"
    if "mura" in s:
        return "MURA"
    if "pediashf" in s or "pedia" in s:
        return "PediaSHF"
    if "mendeley" in s:
        return "Mendeley"
    if "fracatlas" in s:
        return "FracAtlas"
    return fallback

def patient_from_row(row, path, source):
    for col in [
        "mura_patient_id",
        "patient_id",
        "patient_identifier",
    ]:
        if col in row.index:
            value = str(row[col]).strip()
            if value and value.lower() not in ("nan", "none"):
                return f"{source}:{value}"

    match = re.search(
        r"patient[_-]?(\d+)",
        str(path),
        flags=re.IGNORECASE
    )
    if match:
        return f"{source}:patient{match.group(1)}"
    return ""

def normalize(frame, origin):
    path_col = get_column(frame, PATH_COLUMNS)
    label_col = get_column(frame, LABEL_COLUMNS)

    result = []
    for _, row in frame.iterrows():
        path = resolve_path(row[path_col])
        label = parse_label(row[label_col])

        source = (
            "BoneFract"
            if origin == "BoneFract"
            else source_name(path)
        )

        patient = patient_from_row(row, path, source)

        result.append({
            "image_path": str(path),
            "class_id": label,
            "original_label": (
                "Positive" if label == 1 else "Negative"
            ),
            "source": source,
            "previous_split": origin,
            "patient_group": patient,
        })

    return pd.DataFrame(result)

log("\n3. DUOMENU SUVEDIMAS")

combined = pd.concat([
    normalize(old_train, "V3_TRAIN"),
    normalize(old_val, "V3_VALID"),
    normalize(bone, "BoneFract"),
], ignore_index=True)

log("Bendras vaizdu kiekis:", len(combined))

if len(combined) != 5188:
    raise RuntimeError("Neteisingas bendras vaizdu skaicius.")

log("\n4. SHA256 SKAICIAVIMAS")

hashes = []
for i, path in enumerate(combined["image_path"]):
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    hashes.append(digest)

    if (i + 1) % 500 == 0:
        log("Patikrinta:", i + 1, "/", len(combined))

combined["sha256"] = hashes

conflicts = combined.groupby("sha256")["class_id"].nunique()
if (conflicts > 1).any():
    raise RuntimeError(
        "Rasti identiski vaizdai su priestaraujanciomis klasemis."
    )

log("Unikalus SHA256:", combined["sha256"].nunique())
log("Dublikatu irasai:",
    len(combined) - combined["sha256"].nunique())

# SHA ir zinomo paciento rysiai sujungiami i grupes,
# kad neatsidurtu skirtinguose rinkiniuose.
parent = list(range(len(combined)))

def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

seen_sha = {}
seen_patient = {}

for i, row in combined.iterrows():
    h = row["sha256"]
    p = row["patient_group"]

    if h in seen_sha:
        union(i, seen_sha[h])
    else:
        seen_sha[h] = i

    if p:
        if p in seen_patient:
            union(i, seen_patient[p])
        else:
            seen_patient[p] = i

combined["group_id"] = [
    str(find(i)) for i in range(len(combined))
]

unknown = int(combined["patient_group"].eq("").sum())
log("Irasai be patikimo paciento ID:", unknown)
log("Unikalios atskyrimo grupes:", combined["group_id"].nunique())

# Nesalinsime ir neperzymesime duomenu tyliai.
# Pirmenybe teikiama grupiu atskyrimui.
log("\n5. PASKIRSTYMO PARINKIMAS")

y = combined["class_id"].to_numpy()
groups = combined["group_id"].to_numpy()

best = None

for trial in range(100):
    seed = SEED + trial

    first = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=seed
    )

    train_idx, rest_idx = next(
        first.split(combined, y, groups)
    )

    rest = combined.iloc[rest_idx].reset_index(drop=True)

    second = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=seed + 10000
    )

    val_local, test_local = next(
        second.split(
            rest,
            rest["class_id"],
            rest["group_id"]
        )
    )

    val_idx = rest_idx[val_local]
    test_idx = rest_idx[test_local]

    parts = [
        combined.iloc[train_idx],
        combined.iloc[val_idx],
        combined.iloc[test_idx],
    ]

    # Siekiame artimo 70/15/15 dydzio bei
    # klasiu ir saltiniu balanso.
    score = 0.0
    targets = [0.70, 0.15, 0.15]
    global_pos = combined["class_id"].mean()

    for part, target in zip(parts, targets):
        score += abs(len(part) / len(combined) - target) * 5
        score += abs(part["class_id"].mean() - global_pos) * 3

        for source in combined["source"].unique():
            global_share = (combined["source"] == source).mean()
            local_share = (part["source"] == source).mean()
            score += abs(local_share - global_share)

    if best is None or score < best[0]:
        best = (score, train_idx, val_idx, test_idx)

_, train_idx, val_idx, test_idx = best

splits = {
    "train": combined.iloc[train_idx].copy(),
    "val": combined.iloc[val_idx].copy(),
    "test": combined.iloc[test_idx].copy(),
}

log("\n6. GALUTINIS V4 PASKIRSTYMAS")

for name, frame in splits.items():
    log("\n", name.upper())
    log("Vaizdai:", len(frame))
    log("Positive:", int((frame["class_id"] == 1).sum()))
    log("Negative:", int((frame["class_id"] == 0).sum()))
    log("Saltiniai:")
    log(frame["source"].value_counts().to_string())

for a in splits:
    for b in splits:
        if a >= b:
            continue

        aa = splits[a]
        bb = splits[b]

        if set(aa["sha256"]) & set(bb["sha256"]):
            raise RuntimeError("SHA256 sutapimai tarp rinkiniu.")

        if set(aa["group_id"]) & set(bb["group_id"]):
            raise RuntimeError("Pacientu grupiu sutapimai.")

log("\n7. AUTOMATINES PATIKROS")

log("SHA256 sutapimai: 0")
log("Zinomu pacientu grupiu sutapimai: 0")

# Atskiras TEST-212 apsaugos auditas jau atliktas
# ankstesniame eksperimente. Jo failu nelieciame.
# Sis skriptas naujo kryzminio pHash audito neatlieka.

if OUT.exists():
    raise RuntimeError(
        "V4 paskirstymo katalogas jau egzistuoja. "
        "Nieko neperrasome."
    )

OUT.mkdir(parents=True)

for name, frame in splits.items():
    frame = frame.sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)

    frame.to_csv(
        OUT / f"{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

combined.to_csv(
    OUT / "source_manifest.csv",
    index=False,
    encoding="utf-8-sig"
)

summary = {
    "experiment": "V4_mixed",
    "seed": SEED,
    "original_images": len(combined),
    "unique_sha256": int(combined["sha256"].nunique()),
    "split_sizes": {
        name: len(frame) for name, frame in splits.items()
    },
    "unknown_patient_ids": unknown,
    "source_test400_manifest_sha256": EXPECTED_BONE_SHA,
    "notes": [
        "Original V3 datasets unchanged.",
        "Original BoneFract TEST-400 unchanged.",
        "Known patient groups separated.",
        "Exact SHA256 duplicates grouped.",
        "V4 is a new mixed-data experiment.",
        "Historical TEST-400 was already evaluated.",
        "Unknown patient IDs and perceptual duplicates "
        "require cautious interpretation."
    ]
}

(OUT / "split_audit.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

log("\n" + "=" * 85)
log("V4 DUOMENU PASKIRSTYMAS SUKURTAS")
log("=" * 85)

log("TRAIN:", len(splits["train"]))
log("VALID:", len(splits["val"]))
log("TEST:", len(splits["test"]))
log("Rezultatu katalogas:", OUT)

log("\nToliau: V4 klasifikatoriu mokymo paleidimo programa.")
save_log()

print("\nBENDRAS TXT ZURNALAS:")
print(LOG)
