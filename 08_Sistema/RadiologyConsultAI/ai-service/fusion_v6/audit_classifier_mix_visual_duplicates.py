import json
import hashlib
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/classifier_mix_v1"

OUT = ROOT / "visual_duplicate_audit"
OUT.mkdir(parents=True, exist_ok=True)

PHASH_THRESHOLD = 8
DHASH_THRESHOLD = 8

F = pd.read_csv(
    ROOT / "image_fingerprints/image_fingerprints.csv",
    dtype={
        "phash": str,
        "dhash": str,
        "expected_sha256": str
    }
)

assert len(F) == 6490
assert (F.status == "VERIFIED").all()
assert F.expected_sha256.is_unique

F = F.set_index("expected_sha256")

links = pd.read_csv(
    ROOT / "dataset_links_final/final_model_dataset_links.csv"
)

groups = json.loads(
    (ROOT / "valid_candidates/model_groups.json")
    .read_text(encoding="utf-8-sig")
)

identity = pd.read_csv(
    ROOT / "valid_candidates/image_identity_metadata.csv"
).fillna("").set_index("sha256")


def file_sha(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def distance(a, b):
    return (int(a, 16) ^ int(b, 16)).bit_count()


print("=" * 85)
print("CLASSIFIER MIX - VISUAL DUPLICATE AUDIT")
print("=" * 85)

# Load unique TRAIN and VALID identities.

datasets = {}

for row in links.itertuples(index=False):

    key = row.csv_sha256

    if key in datasets:
        continue

    assert file_sha(row.csv_path) == key

    frame = pd.read_csv(row.csv_path)

    datasets[key] = set(
        frame.sha256.astype(str).str.lower()
    )

train_by_model = {}

for row in links.itertuples(index=False):

    if row.split == "TRAIN":

        train_by_model[row.model_id] = (
            datasets[row.csv_sha256]
        )

train_by_group = {}

valid_by_group = {}

for group, members in groups.items():

    train_by_group[group] = set().union(
        *(train_by_model[m] for m in members)
    )

    frame = pd.read_csv(
        ROOT / "valid_candidates" /
        f"{group}_candidates.csv"
    )

    valid_by_group[group] = set(
        frame.sha256
    )

all_train = set().union(
    *train_by_group.values()
)

all_valid = set().union(
    *valid_by_group.values()
)

print("Unique TRAIN images:", len(all_train))
print("Unique VALID candidates:", len(all_valid))
print("Groups:", len(groups))

assert all_train <= set(F.index)
assert all_valid <= set(F.index)

# Convert hashes to unsigned 64-bit integers.

hash_ids = F.index.tolist()

index_by_sha = {
    digest: i
    for i, digest in enumerate(hash_ids)
}

phashes = np.array([
    int(v, 16) for v in F.phash
], dtype=np.uint64)

dhashes = np.array([
    int(v, 16) for v in F.dhash
], dtype=np.uint64)

train_ids = sorted(all_train)

train_idx = np.array([
    index_by_sha[h]
    for h in train_ids
], dtype=int)

# Compatible vectorized bit-count implementation.

lut = np.array([
    i.bit_count() for i in range(256)
], dtype=np.uint8)


def vector_distance(value, values):

    x = np.bitwise_xor(value, values)

    return lut[
        x.view(np.uint8).reshape(-1, 8)
    ].sum(axis=1)


def labels(digest):

    return str(identity.loc[digest, "labels"])


def patients(digest):

    return str(identity.loc[digest, "patients"])


def label_conflict(a, b):

    return labels(a) != labels(b)


pairs = {}

# ==================================================
# TRAIN versus VALID
# ==================================================

print("\nChecking TRAIN vs VALID...")

valid_ids = sorted(all_valid)

for number, v in enumerate(valid_ids, 1):

    vi = index_by_sha[v]

    pdist = vector_distance(
        phashes[vi],
        phashes[train_idx]
    )

    first = np.flatnonzero(
        pdist <= PHASH_THRESHOLD
    )

    if len(first):

        ddist = vector_distance(
            dhashes[vi],
            dhashes[train_idx[first]]
        )

        for local in np.flatnonzero(
            ddist <= DHASH_THRESHOLD
        ):

            j = first[local]
            t = train_ids[j]

            if t == v:
                continue

            affected = [
                group
                for group in groups
                if (
                    v in valid_by_group[group]
                    and t in train_by_group[group]
                )
            ]

            if not affected:
                continue

            key = tuple(sorted((v, t)))

            if key not in pairs:

                pairs[key] = {
                    "relations": set(),
                    "groups": set(),
                    "train_valid_groups": set(),
                    "valid_valid_groups": set(),
                    "orientations": []
                }

            record = pairs[key]

            record["relations"].add("TRAIN_VALID")
            record["groups"].update(affected)
            record["train_valid_groups"].update(affected)

            record["orientations"].append({
                "valid_sha256": v,
                "train_sha256": t,
                "groups": affected
            })

    if number % 250 == 0 or number == len(valid_ids):

        print(
            f"VALID checked: {number}/{len(valid_ids)}",
            flush=True
        )

# ==================================================
# VALID versus VALID
# ==================================================

print("\nChecking VALID vs VALID...")

for i, a in enumerate(valid_ids):

    remaining = valid_ids[i+1:]

    if not remaining:
        continue

    ai = index_by_sha[a]

    idx = np.array([
        index_by_sha[h] for h in remaining
    ], dtype=int)

    pdist = vector_distance(
        phashes[ai],
        phashes[idx]
    )

    first = np.flatnonzero(
        pdist <= PHASH_THRESHOLD
    )

    if len(first):

        ddist = vector_distance(
            dhashes[ai],
            dhashes[idx[first]]
        )

        for local in np.flatnonzero(
            ddist <= DHASH_THRESHOLD
        ):

            j = first[local]
            b = remaining[j]

            affected = [
                group
                for group in groups
                if (
                    a in valid_by_group[group]
                    and b in valid_by_group[group]
                )
            ]

            if not affected:
                continue

            key = tuple(sorted((a, b)))

            if key not in pairs:

                pairs[key] = {
                    "relations": set(),
                    "groups": set(),
                    "train_valid_groups": set(),
                    "valid_valid_groups": set(),
                    "orientations": []
                }

            record = pairs[key]

            record["relations"].add("VALID_VALID")
            record["groups"].update(affected)
            record["valid_valid_groups"].update(affected)

# ==================================================
# Prepare review queue
# ==================================================

records = []

for (a, b), info in pairs.items():

    ar = F.loc[a]
    br = F.loc[b]

    records.append({
        "sha256_a": a,
        "sha256_b": b,
        "image_a": ar.image_path,
        "image_b": br.image_path,
        "phash_distance": distance(ar.phash, br.phash),
        "dhash_distance": distance(ar.dhash, br.dhash),
        "label_a": labels(a),
        "label_b": labels(b),
        "label_conflict": label_conflict(a, b),
        "patients_a": patients(a),
        "patients_b": patients(b),
        "relations": ";".join(sorted(info["relations"])),
        "affected_groups": ";".join(sorted(info["groups"])),
        "train_valid_groups": ";".join(
            sorted(info["train_valid_groups"])
        ),
        "valid_valid_groups": ";".join(
            sorted(info["valid_valid_groups"])
        ),
        "train_valid_orientations": json.dumps(
            info["orientations"]
        ),
        "affected_group_count": len(info["groups"]),
        "decision": "PENDING"
    })

columns = [
    "sha256_a", "sha256_b",
    "image_a", "image_b",
    "phash_distance", "dhash_distance",
    "label_a", "label_b", "label_conflict",
    "patients_a", "patients_b",
    "relations", "affected_groups",
    "train_valid_groups", "valid_valid_groups",
    "train_valid_orientations",
    "affected_group_count", "decision"
]

result = pd.DataFrame(records, columns=columns)

if not result.empty:

    result = result.sort_values(
        [
            "label_conflict",
            "affected_group_count",
            "phash_distance",
            "dhash_distance"
        ],
        ascending=[False, False, True, True]
    ).reset_index(drop=True)

result.insert(
    0, "pair_id",
    [
        f"CLF-DUP-{i:05d}"
        for i in range(1, len(result)+1)
    ]
)

result.to_csv(
    OUT / "visual_duplicate_review_queue.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Group summary
# ==================================================

summary = []

for group in groups:

    rows = result[
        result.affected_groups.map(
            lambda v: group in v.split(";")
        )
    ]

    train_valid = rows[
        rows.train_valid_groups.map(
            lambda v: group in v.split(";")
        )
    ]

    valid_valid = rows[
        rows.valid_valid_groups.map(
            lambda v: group in v.split(";")
        )
    ]

    summary.append({
        "group": group,
        "valid_candidates": len(valid_by_group[group]),
        "train_valid_pairs": len(train_valid),
        "valid_valid_pairs": len(valid_valid),
        "unique_review_pairs": len(rows),
        "label_conflict_pairs": int(
            rows.label_conflict.sum()
        )
    })

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "group_duplicate_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

report = {
    "status": "REVIEW_REQUIRED" if len(result) else "COMPLETED",
    "phash_threshold": PHASH_THRESHOLD,
    "dhash_threshold": DHASH_THRESHOLD,
    "unique_train_images": len(all_train),
    "unique_valid_candidates": len(all_valid),
    "unique_review_pairs": len(result),
    "train_valid_pairs": int(
        result.relations.str.contains(
            "TRAIN_VALID"
        ).sum()
    ),
    "valid_valid_pairs": int(
        result.relations.str.contains(
            "VALID_VALID"
        ).sum()
    ),
    "label_conflict_pairs": int(
        result.label_conflict.sum()
    ),
    "confirmed_duplicates": 0,
    "images_removed": 0,
    "inference_performed": False,
    "test_accessed": False
}

(OUT / "visual_duplicate_summary.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 85)
print("GROUP DUPLICATE SUMMARY")
print("=" * 85)

print(summary.to_string(index=False))

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)
print("No images removed.")
print("No inference or retraining.")
print("Original datasets unchanged.")
print("TEST datasets remain protected.")

