import ast
import json
import hashlib
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/classifier_mix_v1"
INSPECTION = ROOT / "dataset_inspection"
OUT = ROOT / "dataset_links_final"

OUT.mkdir(parents=True, exist_ok=True)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()

def safe(path):
    p = Path(path).resolve()

    if not p.is_relative_to(MAIN.resolve()):
        raise RuntimeError(f"Outside project: {p}")

    if any(
        any(k in part.lower() for k in [
            "test", "locked", "holdout", "secondary"
        ])
        for part in p.parts
    ):
        raise RuntimeError(f"Protected path: {p}")

    return p

def read_split(path, expected):
    path = safe(path)
    df = pd.read_csv(path)

    assert len(df) == expected, (
        f"Unexpected row count: {path}"
    )

    assert "sha256" in df.columns

    hashes = df.sha256.astype(str).str.lower()

    assert hashes.str.fullmatch(
        r"[0-9a-f]{64}"
    ).all()

    assert hashes.nunique() == len(df)

    df["sha256"] = hashes

    col = next(
        (c for c in ["label", "class_id"]
         if c in df.columns),
        None
    )

    assert col is not None

    df["binary_label"] = pd.to_numeric(
        df[col], errors="raise"
    ).astype(int)

    assert set(df.binary_label) <= {0, 1}

    return df

print("=" * 80)
print("CLASSIFIER DATASET LINKS - FINALIZATION")
print("=" * 80)

# V2A source datasets

v2a_dir = (
    EXP / "data/splits/"
    "densenet161_v2a_consensus_455_val108_v1"
)

v2a_train = safe(v2a_dir / "train.csv")
v2a_valid = safe(v2a_dir / "val.csv")

# Identify V2B dataset from original training source.

source_path = (
    EXP / "src/training/"
    "train_densenet161_v2b_negative_572.py"
)

source = source_path.read_text(
    encoding="utf-8-sig"
)

print("\nV2B original dataset references:")

for node in ast.walk(ast.parse(source)):
    if isinstance(node, ast.Assign):
        segment = ast.get_source_segment(
            source, node
        ) or ""

        if "train_candidates_572.csv" in segment:
            print(segment)

# Search for the exact expected manifest.

candidates = []

for folder in [EXP / "data", EXP / "results"]:

    for p in folder.rglob("train_candidates_572.csv"):

        try:
            p = safe(p)
        except RuntimeError:
            continue

        candidates.append(p)

candidates = sorted(set(candidates))

print("\nV2B candidate manifests:", len(candidates))

for p in candidates:
    print(p.relative_to(EXP))

assert candidates, "V2B manifest not found."

assert len({
    sha(p) for p in candidates
}) == 1, "Different V2B manifests found."

v2b_train = candidates[0]

a = read_split(v2a_train, 455)
b = read_split(v2b_train, 572)
v = read_split(v2a_valid, 108)

a_hashes = set(a.sha256)
b_hashes = set(b.sha256)
v_hashes = set(v.sha256)

extra = b[~b.sha256.isin(a_hashes)]

print("\nDATASET VERIFICATION")

print("V2A TRAIN:", len(a))
print("V2B TRAIN:", len(b))
print("Shared VALID:", len(v))

print("V2A retained in V2B:",
      len(a_hashes & b_hashes))

print("Additional V2B images:", len(extra))

print("Additional positive:",
      int((extra.binary_label == 1).sum()))

print("Additional negative:",
      int((extra.binary_label == 0).sum()))

print("V2A TRAIN vs VALID overlap:",
      len(a_hashes & v_hashes))

print("V2B TRAIN vs VALID overlap:",
      len(b_hashes & v_hashes))

assert a_hashes <= b_hashes
assert len(extra) == 117

assert (extra.binary_label == 0).all()

assert not (a_hashes & v_hashes)
assert not (b_hashes & v_hashes)

assert a.binary_label.value_counts().to_dict() == {
    0: 291, 1: 164
}

assert b.binary_label.value_counts().to_dict() == {
    0: 408, 1: 164
}

assert v.binary_label.value_counts().to_dict() == {
    0: 72, 1: 36
}

# Check that labels of reused images were preserved.

shared = a[["sha256", "binary_label"]].merge(
    b[["sha256", "binary_label"]],
    on="sha256",
    suffixes=("_a", "_b")
)

assert (
    shared.binary_label_a ==
    shared.binary_label_b
).all()

def patients(df):
    assert "patient_id" in df.columns

    values = (
        df.patient_id.dropna()
        .astype(str)
        .str.strip()
        .str.lower()
    )

    return {
        p for p in values
        if p not in {"", "unknown", "nan", "none"}
        and not p.startswith("unknown_")
    }

ap = patients(a)
bp = patients(b)
vp = patients(v)

print("V2A known patient overlap:",
      len(ap & vp))

print("V2B known patient overlap:",
      len(bp & vp))

assert not (ap & vp)
assert not (bp & vp)

# Finalize original dataset links.

links = pd.read_csv(
    INSPECTION / "model_dataset_links.csv"
).fillna("")

replacements = {
    ("IND_DenseNet_V2A", "TRAIN"): v2a_train,
    ("IND_DenseNet_V2A", "VALID"): v2a_valid,
    ("IND_DenseNet_V2B", "TRAIN"): v2b_train,
    ("IND_DenseNet_V2B", "VALID"): v2a_valid,
}

records = []

for row in links.to_dict("records"):

    key = (row["model_id"], row["split"])

    if key in replacements:

        path = replacements[key]
        evidence = "TRAINING_SOURCE_AND_CONTENT_CHECK"

    else:

        assert row["status"] in {
            "VERIFIED_FINGERPRINT",
            "EXPLICIT_CONFIG_PATH"
        }, key

        paths = [
            safe(p)
            for p in row["candidate_paths"].split(" | ")
        ]

        assert paths

        assert len({
            sha(p) for p in paths
        }) == 1

        # Prefer the final dataset when identical copies exist.

        paths.sort(
            key=lambda p: (
                "_final" not in str(p.parent),
                str(p)
            )
        )

        path = paths[0]
        evidence = row["status"]

    df = read_split(
        path, int(row["expected_rows"])
    )

    records.append({
        "model_id": row["model_id"],
        "group": row["group"],
        "architecture": row["architecture"],
        "split": row["split"],
        "csv_path": str(path),
        "csv_sha256": sha(path),
        "images": len(df),
        "positive": int(
            (df.binary_label == 1).sum()
        ),
        "negative": int(
            (df.binary_label == 0).sum()
        ),
        "evidence": evidence
    })

final = pd.DataFrame(records)

assert len(final) == 74
assert final.model_id.nunique() == 37

final.to_csv(
    OUT / "final_model_dataset_links.csv",
    index=False,
    encoding="utf-8-sig"
)

extra.to_csv(
    OUT / "v2b_additional_117_images.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 80)
print("FINAL DATASET GROUPS")
print("=" * 80)

summary = (
    final.groupby([
        "split", "csv_sha256"
    ])
    .agg(
        models=("model_id", "size"),
        images=("images", "first"),
        positive=("positive", "first"),
        negative=("negative", "first"),
        csv_path=("csv_path", "first")
    )
    .reset_index()
)

summary.to_csv(
    OUT / "unique_dataset_groups.csv",
    index=False,
    encoding="utf-8-sig"
)

print(summary[[
    "split", "models", "images",
    "positive", "negative"
]].to_string(index=False))

report = {
    "status": "COMPLETED",
    "models": 37,
    "dataset_links": 74,
    "unique_train_csv": int(
        final[final.split == "TRAIN"]
        .csv_sha256.nunique()
    ),
    "unique_valid_csv": int(
        final[final.split == "VALID"]
        .csv_sha256.nunique()
    ),
    "v2b_additional_negative_images": 117,
    "test_accessed": False,
    "inference_performed": False
}

(OUT / "_COMPLETED.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)
print("Original datasets unchanged.")
print("No inference or retraining.")
print("TEST datasets remain protected.")

