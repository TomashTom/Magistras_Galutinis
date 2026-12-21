import hashlib
import json
from pathlib import Path
from collections import defaultdict

import pandas as pd

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/classifier_mix_v1"
OUT = ROOT / "validation_final"

OUT.mkdir(parents=True, exist_ok=True)

CANDIDATES = ROOT / "valid_candidates"
REVIEW = ROOT / "duplicate_review"
FINGERPRINTS = ROOT / "image_fingerprints"
LINKS = ROOT / "dataset_links_final"

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()

def tokens(value):
    return {
        x.strip()
        for x in str(value).split(";")
        if x.strip()
    }

def safe(path):
    p = Path(path).resolve()
    assert p.is_relative_to(MAIN.resolve()), p

    for part in p.parts:
        s = part.lower()
        assert not (
            "locked" in s
            or "holdout" in s
            or "test50" in s
            or "test212" in s
            or "test515" in s
            or "test400" in s
            or s.startswith("test_")
            or s == "secondary_evaluation"
        ), p

    return p

groups = json.loads(
    (CANDIDATES / "model_groups.json")
    .read_text(encoding="utf-8-sig")
)

links = pd.read_csv(
    LINKS / "final_model_dataset_links.csv"
)

fingerprints = pd.read_csv(
    FINGERPRINTS / "image_fingerprints.csv",
    dtype=str
).fillna("").set_index("expected_sha256")

identity = pd.read_csv(
    CANDIDATES / "image_identity_metadata.csv",
    dtype=str
).fillna("").set_index("sha256")

decisions = pd.read_csv(
    REVIEW / "duplicate_decisions.csv",
    dtype=str
).fillna("")

progress = json.loads(
    (REVIEW / "review_progress.json")
    .read_text(encoding="utf-8-sig")
)

queue_path = (
    ROOT / "visual_duplicate_audit/"
    "visual_duplicate_review_queue.csv"
)

assert sha(queue_path) == progress["queue_sha256"]

queue = pd.read_csv(
    queue_path, dtype=str
).fillna("")

assert len(decisions) == len(queue) == 44
assert decisions.pair_id.is_unique
assert set(decisions.pair_id) == set(queue.pair_id)

checked = queue.merge(
    decisions,
    on="pair_id",
    suffixes=("_queue", "_review"),
    validate="one_to_one"
)

for col in ["sha256_a", "sha256_b"]:
    assert (
        checked[f"{col}_queue"]
        == checked[f"{col}_review"]
    ).all()

for row in decisions.itertuples(index=False):
    assert (
        progress["decisions"][row.pair_id]["decision"]
        == row.decision
    )

assert decisions.decision.isin([
    "DUPLICATE", "DIFFERENT"
]).all()

confirmed = decisions[
    decisions.decision == "DUPLICATE"
].copy()

assert len(confirmed) == 7

assert (fingerprints.status == "VERIFIED").all()
assert fingerprints.index.is_unique

print("=" * 85)
print("CLASSIFIER MIX - FINAL VALIDATION")
print("=" * 85)

print("Reviewed pairs:", len(decisions))
print("Confirmed duplicates:", len(confirmed))

# ==================================================
# Duplicate identity components
# ==================================================

parent = {
    digest: digest
    for digest in fingerprints.index
}

def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def union(a, b):
    a = find(a)
    b = find(b)

    if a != b:
        parent[max(a, b)] = min(a, b)

for row in confirmed.itertuples(index=False):
    union(row.sha256_a, row.sha256_b)

# Collect patient and label provenance across
# all confirmed copies of the same image.

component_patients = defaultdict(set)
component_labels = defaultdict(set)

for digest, row in identity.iterrows():

    key = find(digest)

    component_patients[key].update(
        tokens(row.patients)
    )

    component_labels[key].update(
        tokens(row.labels)
    )

component_table = []

for digest in fingerprints.index:

    key = find(digest)

    component_table.append({
        "sha256": digest,
        "image_identity": key,
        "patients": ";".join(
            sorted(component_patients[key])
        ),
        "labels": ";".join(
            sorted(component_labels[key])
        )
    })

pd.DataFrame(component_table).to_csv(
    OUT / "final_image_identity_map.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Reuse original TRAIN / VALID manifests
# ==================================================

dataset_cache = {}

for row in links.itertuples(index=False):

    if row.csv_sha256 in dataset_cache:
        continue

    path = safe(row.csv_path)

    assert sha(path) == row.csv_sha256

    df = pd.read_csv(path)

    assert len(df) == row.images

    dataset_cache[row.csv_sha256] = df

train_by_model = {}

valid_by_model = {}

for row in links.itertuples(index=False):

    hashes = set(
        dataset_cache[row.csv_sha256]
        .sha256.astype(str).str.lower()
    )

    if row.split == "TRAIN":
        train_by_model[row.model_id] = hashes
    else:
        valid_by_model[row.model_id] = hashes

# ==================================================
# Finalize common validation groups
# ==================================================

summary = []
exclusions = []
saved_manifests = []

for group, members in groups.items():

    train_hashes = set().union(
        *(train_by_model[m] for m in members)
    )

    train_identities = {
        find(h) for h in train_hashes
    }

    train_patients = set()

    for key in train_identities:
        train_patients.update(
            component_patients[key]
        )

    candidates = pd.read_csv(
        CANDIDATES / f"{group}_candidates.csv",
        dtype={"sha256": str}
    )

    accepted = []

    for row in candidates.to_dict("records"):

        digest = row["sha256"]
        key = find(digest)

        patients = component_patients[key]
        labels = component_labels[key]

        reason = None

        if key in train_identities:
            reason = "TRAIN_DUPLICATE_IDENTITY"

        elif patients & train_patients:
            reason = "TRAIN_PATIENT_OVERLAP"

        elif len(labels) != 1:
            reason = "LABEL_CONFLICT"

        elif len(patients) > 1:
            reason = "PATIENT_ID_CONFLICT"

        elif labels != {str(int(row["label"]))}:
            reason = "LABEL_MISMATCH"

        if reason:

            exclusions.append({
                "group": group,
                "sha256": digest,
                "reason": reason
            })

            continue

        fp = fingerprints.loc[digest]

        accepted.append({
            "group": group,
            "sha256": digest,
            "image_identity": key,
            "image_path": str(safe(fp.image_path)),
            "label": int(row["label"]),
            "source": row["source"],
            "patients": ";".join(sorted(patients)),
            "patient_known": bool(patients),
            "own_group_valid": bool(row["own_group_valid"]),
            "source_csv": row["source_csv"],
            "width": int(fp.width),
            "height": int(fp.height)
        })

    # Prefer original group VALID records,
    # known patient IDs and higher resolution.
    # No model predictions are used for selection.

    frame = pd.DataFrame(accepted)

    assert not frame.empty, group

    frame["pixels"] = frame.width * frame.height

    frame = frame.sort_values(
        [
            "own_group_valid",
            "patient_known",
            "pixels",
            "sha256"
        ],
        ascending=[False, False, False, True]
    )

    repeated = frame[
        frame.duplicated(
            "image_identity", keep="first"
        )
    ]

    for row in repeated.itertuples(index=False):

        exclusions.append({
            "group": group,
            "sha256": row.sha256,
            "reason": "VALID_DUPLICATE_IDENTITY"
        })

    frame = frame.drop_duplicates(
        "image_identity", keep="first"
    ).drop(columns="pixels")

    frame = frame.sort_values(
        "sha256"
    ).reset_index(drop=True)

    frame.insert(
        0, "case_id",
        [
            f"{group}-{i:04d}"
            for i in range(1, len(frame)+1)
        ]
    )

    # Final independence checks.

    assert frame.sha256.is_unique
    assert frame.image_identity.is_unique

    assert not (
        set(frame.sha256) & train_hashes
    )

    assert not (
        set(frame.image_identity)
        & train_identities
    )

    for value in frame.patients:
        assert not (
            tokens(value) & train_patients
        )

    assert set(frame.label) == {0, 1}

    # Ensure no confirmed duplicate pair
    # remains inside the final validation group.

    final_hashes = set(frame.sha256)

    for row in confirmed.itertuples(index=False):

        assert not (
            row.sha256_a in final_hashes
            and row.sha256_b in final_hashes
        )

    path = OUT / f"{group}_validation.csv"

    frame.to_csv(
        path, index=False, encoding="utf-8-sig"
    )

    saved_manifests.append({
        "group": group,
        "path": str(path),
        "sha256": sha(path),
        "images": len(frame)
    })

    summary.append({
        "group": group,
        "models": len(members),
        "before": len(candidates),
        "removed": len(candidates) - len(frame),
        "final_valid": len(frame),
        "positive": int((frame.label == 1).sum()),
        "negative": int((frame.label == 0).sum()),
        "known_patient": int(frame.patient_known.sum()),
        "unknown_patient": int((~frame.patient_known).sum()),
        "original_valid_retained": int(
            frame.own_group_valid.sum()
        ),
        "exact_train_overlap": 0,
        "duplicate_identity_overlap": 0,
        "known_patient_overlap": 0
    })

# ==================================================
# Preserve original validation sets for
# historical metric reproduction
# ==================================================

original_groups = {
    "ORIGINAL_V2_V3": "IND_DenseNet_V2_Independent",
    "ORIGINAL_V4": "V4_DenseNet_A",
    "ORIGINAL_V5": "V5_DenseNet_A"
}

original_summary = []

for name, representative in original_groups.items():

    link = links[
        (links.model_id == representative)
        & (links.split == "VALID")
    ].iloc[0]

    original = dataset_cache[
        link.csv_sha256
    ].copy()

    rows = []

    for row in original.to_dict("records"):

        digest = str(row["sha256"]).lower()

        fp = fingerprints.loc[digest]

        label_col = (
            "label"
            if "label" in original.columns
            else "class_id"
        )

        rows.append({
            "sha256": digest,
            "image_identity": find(digest),
            "image_path": str(safe(fp.image_path)),
            "label": int(row[label_col]),
            "patients": ";".join(
                sorted(component_patients[find(digest)])
            )
        })

    result = pd.DataFrame(rows)

    path = OUT / f"{name}_validation.csv"

    result.to_csv(
        path, index=False, encoding="utf-8-sig"
    )

    original_summary.append({
        "group": name,
        "images": len(result),
        "positive": int((result.label == 1).sum()),
        "negative": int((result.label == 0).sum()),
        "manifest_sha256": sha(path),
        "purpose": "HISTORICAL_METRIC_REPRODUCTION"
    })

# ==================================================
# Save final summaries and frozen configuration
# ==================================================

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "validation_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    exclusions,
    columns=["group", "sha256", "reason"]
).to_csv(
    OUT / "excluded_candidates.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(original_summary).to_csv(
    OUT / "original_validation_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

confirmed.to_csv(
    OUT / "confirmed_duplicate_pairs.csv",
    index=False,
    encoding="utf-8-sig"
)

lock = {
    "status": "FROZEN",
    "models": 37,
    "common_validation_groups": len(groups),
    "original_validation_groups": 3,
    "reviewed_duplicate_pairs": 44,
    "confirmed_duplicate_pairs": 7,
    "uncertain_pairs": 0,
    "manifests": saved_manifests,
    "original_manifests": original_summary,
    "duplicate_decisions_sha256": sha(
        REVIEW / "duplicate_decisions.csv"
    ),
    "dataset_links_sha256": sha(
        LINKS / "final_model_dataset_links.csv"
    ),
    "model_groups_sha256": sha(
        CANDIDATES / "model_groups.json"
    ),
    "selected_before_inference": True,
    "full_patient_independence_established": False,
    "test_accessed": False
}

(OUT / "_FROZEN.json").write_text(
    json.dumps(lock, indent=2),
    encoding="utf-8"
)

print("\nFINAL VALIDATION GROUPS")

print(summary[[
    "group",
    "models",
    "before",
    "removed",
    "final_valid",
    "positive",
    "negative"
]].to_string(index=False))

print("\nORIGINAL VALIDATION SETS")

print(pd.DataFrame(original_summary)[[
    "group", "images", "positive", "negative"
]].to_string(index=False))

print("\nEXCLUSION REASONS")

if exclusions:

    print(
        pd.DataFrame(exclusions)
        .reason.value_counts().to_string()
    )
else:
    print("None")

print("\n" + "=" * 85)
print("VALIDATION MANIFESTS FROZEN")
print("=" * 85)

print("Common validation groups:", len(groups))
print("Original validation groups:", 3)
print("Exact TRAIN overlap: 0")
print("Confirmed duplicate identity overlap: 0")
print("Known patient overlap: 0")
print("Original datasets unchanged.")
print("No model inference performed.")
print("TEST datasets remain protected.")
print("RESULTS:", OUT)

