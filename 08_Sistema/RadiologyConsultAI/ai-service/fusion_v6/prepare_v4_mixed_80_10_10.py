from pathlib import Path
import pandas as pd
import numpy as np
import hashlib
import json
from datetime import datetime
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")
EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

SOURCE = (
    EXP / "data/splits/classification_v4_mixed"
    / "source_manifest.csv"
)

OLD_BONE = (
    EXP / "results/classification_test400_LOCKED_v1"
    / "TEST400_LOCKED.csv"
)

OUT = EXP / "data/splits/classification_v4_mixed_80_10_10"
LOG = EXP / "V4_ALL_EXPERIMENT_LOG.txt"

EXPECTED_BONE_SHA = (
    "eff59bb4a6c834dbf1aac70c2096a79"
    "a5394ace9de3825a0c58aa57f56061730"
)

SEED = 20261207

def log(*args):
    message = " ".join(map(str, args))
    print(message, flush=True)

    with LOG.open("a", encoding="utf-8") as f:
        f.write(message + "\n")

if OUT.exists():
    raise RuntimeError(
        "Galutinis V4 katalogas jau egzistuoja. "
        "Failu neperrasome."
    )

if not SOURCE.is_file():
    raise FileNotFoundError(SOURCE)

if not OLD_BONE.is_file():
    raise FileNotFoundError(OLD_BONE)

actual_bone_sha = hashlib.sha256(
    OLD_BONE.read_bytes()
).hexdigest()

if actual_bone_sha != EXPECTED_BONE_SHA:
    raise RuntimeError("Originalus TEST-400 pasikeite.")

df = pd.read_csv(
    SOURCE,
    dtype=str,
    keep_default_na=False
)

required = {
    "image_path",
    "class_id",
    "source",
    "sha256",
    "group_id",
    "patient_group",
}

if not required.issubset(df.columns):
    raise RuntimeError(
        f"Truksta stulpeliu: {required-set(df.columns)}"
    )

if len(df) != 5188:
    raise RuntimeError(
        f"Tiketasi 5188 vaizdu, gauta {len(df)}."
    )

if df["sha256"].nunique() != 5188:
    raise RuntimeError("Rasti SHA256 dublikatai.")

if set(df["class_id"]) != {"0", "1"}:
    raise RuntimeError("Neteisingos klasifikavimo zymos.")

if df["group_id"].eq("").any():
    raise RuntimeError("Truksta atskyrimo grupiu.")

bone = pd.read_csv(
    OLD_BONE,
    dtype=str,
    keep_default_na=False
)

actual_bone = set(
    df.loc[
        df["source"] == "BoneFract",
        "sha256"
    ]
)

if actual_bone != set(bone["sha256"]):
    raise RuntimeError(
        "BoneFract 400 vaizdu fondas nesutampa."
    )

log("=" * 90)
log("V4 - GALUTINIS MISRIU DUOMENU PASKIRSTYMAS 80/10/10")
log("=" * 90)

log("Data:", datetime.now().isoformat(timespec="seconds"))
log("Bendras vaizdu kiekis:", len(df))
log("Unikalus SHA256:", df["sha256"].nunique())
log("Unikalios grupes:", df["group_id"].nunique())

targets = {
    "train": 0.80,
    "val": 0.10,
    "test": 0.10,
}

global_pos = (df["class_id"] == "1").mean()
sources = sorted(df["source"].unique())

global_source = {
    source: (df["source"] == source).mean()
    for source in sources
}

groups = df["group_id"].to_numpy()
y = df["class_id"].astype(int).to_numpy()

best = None

log("\n1. PASKIRSTYMO PAIESKA")

for trial in range(500):

    seed = SEED + trial

    first = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=seed
    )

    train_idx, rest_idx = next(
        first.split(df, y, groups)
    )

    rest = df.iloc[rest_idx].reset_index(drop=True)

    second = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=seed + 10000
    )

    val_local, test_local = next(
        second.split(
            rest,
            rest["class_id"].astype(int),
            rest["group_id"]
        )
    )

    val_idx = rest_idx[val_local]
    test_idx = rest_idx[test_local]

    parts = {
        "train": df.iloc[train_idx],
        "val": df.iloc[val_idx],
        "test": df.iloc[test_idx],
    }

    score = 0.0

    for name, part in parts.items():

        target = targets[name]

        size_difference = abs(
            len(part) / len(df) - target
        )

        class_difference = abs(
            (part["class_id"] == "1").mean()
            - global_pos
        )

        score += size_difference * 8
        score += class_difference * 4

        for source in sources:

            actual_share = (
                part["source"] == source
            ).mean()

            score += abs(
                actual_share - global_source[source]
            )

    # Reikalaujame BoneFract ir abieju klasiu
    # kiekviename rinkinyje.
    if any(
        (
            (part["source"] == "BoneFract").sum() == 0
            or part["class_id"].nunique() != 2
        )
        for part in parts.values()
    ):
        continue

    if best is None or score < best[0]:
        best = (
            score,
            train_idx.copy(),
            val_idx.copy(),
            test_idx.copy()
        )

if best is None:
    raise RuntimeError("Nepavyko suformuoti rinkiniu.")

_, train_idx, val_idx, test_idx = best

splits = {
    "train": df.iloc[train_idx].copy(),
    "val": df.iloc[val_idx].copy(),
    "test": df.iloc[test_idx].copy(),
}

log("\n2. GALUTINIAI RINKINIAI")

for name, frame in splits.items():

    log("\n" + "-" * 70)
    log(name.upper())
    log("-" * 70)

    log("Vaizdai:", len(frame))
    log("Procentai:", f"{len(frame)/len(df)*100:.2f}%")

    log(
        "Positive:",
        int((frame["class_id"] == "1").sum())
    )

    log(
        "Negative:",
        int((frame["class_id"] == "0").sum())
    )

    log("\nSaltiniai:")
    log(frame["source"].value_counts().to_string())

log("\n3. GALUTINES PATIKROS")

for a, b in [
    ("train", "val"),
    ("train", "test"),
    ("val", "test"),
]:

    aa = splits[a]
    bb = splits[b]

    sha_overlap = (
        set(aa["sha256"])
        & set(bb["sha256"])
    )

    group_overlap = (
        set(aa["group_id"])
        & set(bb["group_id"])
    )

    known_a = set(
        aa.loc[
            aa["patient_group"] != "",
            "patient_group"
        ]
    )

    known_b = set(
        bb.loc[
            bb["patient_group"] != "",
            "patient_group"
        ]
    )

    patient_overlap = known_a & known_b

    log(
        f"{a} vs {b}:",
        f"SHA={len(sha_overlap)},",
        f"grupes={len(group_overlap)},",
        f"zinomi_pacientai={len(patient_overlap)}"
    )

    if sha_overlap or group_overlap or patient_overlap:
        raise RuntimeError(
            f"Nepriklausomumo klaida: {a} vs {b}"
        )

all_indices = (
    set(train_idx)
    | set(val_idx)
    | set(test_idx)
)

if len(all_indices) != 5188:
    raise RuntimeError(
        "Dalis vaizdu prarasta arba paskirstyta kelis kartus."
    )

log("\nVisi 5188 vaizdai paskirstyti.")
log("Tikslus SHA sutapimu tarp rinkiniu: 0")
log("Zinomu pacientu grupiu sutapimu: 0")

log("\n4. REZULTATU ISSAUGOJIMAS")

OUT.mkdir(parents=True, exist_ok=False)

file_hashes = {}

for name, frame in splits.items():

    frame = frame.sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)

    path = OUT / f"{name}.csv"

    frame.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    file_hashes[name] = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    log(
        f"{name}.csv:",
        len(frame),
        "vaizdai"
    )

summary = {
    "experiment": "V4_mixed_80_10_10",
    "seed": SEED,
    "source_manifest": str(SOURCE),
    "source_manifest_sha256": hashlib.sha256(
        SOURCE.read_bytes()
    ).hexdigest(),
    "original_test400_sha256": EXPECTED_BONE_SHA,
    "total_images": 5188,
    "split_sizes": {
        name: len(frame)
        for name, frame in splits.items()
    },
    "split_sha256": file_hashes,
    "source_overlap_with_previous_experiments": True,
    "notes": [
        "V4 TRAIN/VALID/TEST are newly redistributed.",
        "Original V3 results remain unchanged.",
        "Original TEST-400 remains unchanged.",
        "V4 TEST is not a new external holdout.",
        "Known patient groups separated.",
        "Exact SHA256 overlaps between V4 splits: zero.",
        "No new perceptual duplicate audit performed."
    ],
}

(OUT / "split_audit.json").write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

log("\n" + "=" * 90)
log("V4 80/10/10 PASKIRSTYMAS PARUOSTAS")
log("=" * 90)

log("Katalogas:", OUT)
log("Originalus TEST-400 nepakeistas.")
log("Originalus TEST-212 nepakeistas.")
log("Modeliai nebuvo mokomi.")

log("\nToliau: vienas bendras V4 mokymo paleidimas.")
