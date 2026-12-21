from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/classifier_mix_v1"

LINKS = ROOT / "dataset_links_final"

OUT = ROOT / "valid_candidates"

OUT.mkdir(parents=True, exist_ok=True)

links = pd.read_csv(
    LINKS / "final_model_dataset_links.csv"
)

assert len(links) == 74
assert links.model_id.nunique() == 37


def sha(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024**2), b""
        ):
            h.update(block)

    return h.hexdigest()


def safe_csv(path):

    p = Path(path).resolve()

    if not p.is_relative_to(MAIN.resolve()):
        raise RuntimeError(f"Outside project: {p}")

    if any(
        any(k in part.lower() for k in [
            "test", "locked", "holdout", "secondary"
        ])
        for part in p.parts
    ):
        raise RuntimeError(f"Protected CSV: {p}")

    return p


def clean(value):

    if pd.isna(value):
        return ""

    return str(value).strip()


def first_value(row, columns):

    for col in columns:

        value = clean(row.get(col, ""))

        if value:
            return value

    return ""


def normalize_source(source):

    source = source.strip().lower()

    if "mura" in source:
        return "mura"

    if "bonefract" in source:
        return "bonefract"

    if "pedia" in source:
        return "pediashf"

    if "mendeley" in source:
        return "mendeley"

    if "fracatlas" in source:
        return "fracatlas"

    return source or "unknown"


def normalize_patient(value, source):

    value = clean(value).lower()

    if not value:
        return ""

    if value in {
        "nan", "none", "null", "unknown",
        "n/a", "na"
    }:
        return ""

    if value.startswith((
        "unknown_", "unknown:",
        "unknown-", "sha256", "sha_"
    )):
        return ""

    value = value.replace("::", ":")

    match = re.fullmatch(
        r"([a-z0-9_-]+):(.+)",
        value
    )

    if match:

        prefix = normalize_source(
            match.group(1)
        )

        patient = match.group(2).strip()

        return f"{prefix}:{patient}"

    if source == "unknown":
        return ""

    return f"{source}:{value}"


def patient_from_row(row, source, image_ref):

    patients = set()

    for col in ["patient_group", "patient_id"]:

        value = normalize_patient(
            row.get(col, ""), source
        )

        if value:
            patients.add(value)

    # MURA patient ID can also be recovered
    # directly from the original source path.

    path = image_ref.lower().replace("\\", "/")

    if "mura" in path:

        match = re.search(
            r"(?:^|/)(patient\d+)(?:/|$)",
            path
        )

        if match:
            patients.add(
                "mura:" + match.group(1)
            )

    return sorted(patients)


def load_dataset(path, expected_sha, split):

    path = safe_csv(path)

    if sha(path) != expected_sha:

        raise RuntimeError(
            f"CSV checksum changed: {path}"
        )

    frame = pd.read_csv(path)

    records = []

    for row in frame.to_dict("records"):

        digest = clean(
            row.get("sha256")
        ).lower()

        if not re.fullmatch(
            r"[0-9a-f]{64}", digest
        ):
            raise RuntimeError(
                f"Invalid SHA256 in {path}"
            )

        label = first_value(
            row, ["label", "class_id"]
        )

        numeric = float(label)

        if numeric not in {0.0, 1.0}:
            raise RuntimeError(
                f"Invalid class label: {label}"
            )

        label = int(numeric)

        image_ref = first_value(
            row, [
                "image_path",
                "canonical_source_ref",
                "canonical_raw_ref",
                "raw_image_path"
            ]
        )

        source = normalize_source(
            first_value(
                row, [
                    "canonical_source",
                    "source"
                ]
            )
        )

        patients = patient_from_row(
            row, source, image_ref
        )

        records.append({
            "sha256": digest,
            "label": label,
            "source": source,
            "image_ref": image_ref,
            "patients": ";".join(patients),
            "patient_known": bool(patients),
            "split": split,
            "csv_path": str(path),
            "csv_sha256": expected_sha
        })

    result = pd.DataFrame(records)

    assert result.sha256.nunique() == len(result)

    return result


print("=" * 90)
print("CLASSIFIER MIX - COMMON VALID CANDIDATES")
print("=" * 90)

# ==================================================
# Load each unique TRAIN / VALID CSV only once
# ==================================================

datasets = {}

for row in links.itertuples(index=False):

    key = (row.split, row.csv_sha256)

    if key in datasets:
        continue

    dataset = load_dataset(
        row.csv_path,
        row.csv_sha256,
        row.split
    )

    assert len(dataset) == row.images

    datasets[key] = dataset

print("Unique split CSVs:", len(datasets))

train_sets = {}
valid_sets = {}

for model, group in links.groupby("model_id"):

    train = group[
        group.split == "TRAIN"
    ].iloc[0]

    valid = group[
        group.split == "VALID"
    ].iloc[0]

    train_sets[model] = datasets[
        ("TRAIN", train.csv_sha256)
    ]

    valid_sets[model] = datasets[
        ("VALID", valid.csv_sha256)
    ]


# ==================================================
# Model groups
# ==================================================

models = links.drop_duplicates(
    "model_id"
).copy()

def ids(mask):

    return models.loc[
        mask, "model_id"
    ].tolist()


groups = {
    "ALL37":
        models.model_id.tolist(),

    "MODERN20":
        ids(models.group.isin(["V4", "V5"])),

    "V2_V3_HETEROGENEOUS":
        ids(
            models.group.isin([
                "V3",
                "INDEPENDENT_HETEROGENEOUS"
            ])
            | (
                models.model_id
                == "IND_DenseNet_V2_Independent"
            )
        ),

    "V4":
        ids(models.group == "V4"),

    "V5":
        ids(models.group == "V5"),

    "DENSENET25":
        ids(
            models.architecture == "DenseNet161"
        ),

    "NON_DENSENET12":
        ids(
            models.architecture != "DenseNet161"
        ),

    "LEGACY6":
        ids(
            models.group.isin([
                "MAIN_LEGACY",
                "INDEPENDENT_LEGACY"
            ])
            & (
                models.model_id
                != "IND_DenseNet_V2_Independent"
            )
        ),

    "V4_HETEROGENEOUS":
        ids(
            (models.group == "V4")
            & (
                models.architecture
                != "DenseNet161"
            )
        ),

    "V5_HETEROGENEOUS":
        ids(
            (models.group == "V5")
            & (
                models.architecture
                != "DenseNet161"
            )
        ),

    "MODERN_HETEROGENEOUS":
        ids(
            models.group.isin(["V4", "V5"])
            & (
                models.architecture
                != "DenseNet161"
            )
        ),
}

expected_groups = {
    "ALL37": 37,
    "MODERN20": 20,
    "V2_V3_HETEROGENEOUS": 11,
    "V4": 10,
    "V5": 10,
    "DENSENET25": 25,
    "NON_DENSENET12": 12,
    "LEGACY6": 6,
    "V4_HETEROGENEOUS": 4,
    "V5_HETEROGENEOUS": 4,
    "MODERN_HETEROGENEOUS": 8
}

for group, members in groups.items():

    assert len(members) == expected_groups[group], (
        group, len(members)
    )

(OUT / "model_groups.json").write_text(
    json.dumps(groups, indent=2),
    encoding="utf-8"
)


# ==================================================
# Combine known identity information by SHA256
# ==================================================

all_records = pd.concat(
    list(datasets.values()),
    ignore_index=True
)

identity_map = {}

for digest, frame in all_records.groupby("sha256"):

    patients = set()

    for value in frame.patients:

        patients.update(
            x for x in value.split(";") if x
        )

    labels = sorted(
        frame.label.unique().tolist()
    )

    identity_map[digest] = {
        "patients": patients,
        "labels": labels,
        "patient_conflict": len(patients) > 1,
        "label_conflict": len(labels) > 1
    }

# Only original VALID records are candidate cases.

valid_pool = pd.concat(
    [
        frame
        for (split, _), frame in datasets.items()
        if split == "VALID"
    ],
    ignore_index=True
)

print("Unique TRAIN/VALID SHA256:",
      len(identity_map))

print("Unique original VALID SHA256:",
      valid_pool.sha256.nunique())

identity_summary = []

for digest, info in identity_map.items():

    identity_summary.append({
        "sha256": digest,
        "patients": ";".join(
            sorted(info["patients"])
        ),
        "patient_known": bool(info["patients"]),
        "patient_conflict": info["patient_conflict"],
        "label_conflict": info["label_conflict"],
        "labels": ";".join(
            map(str, info["labels"])
        )
    })

pd.DataFrame(identity_summary).to_csv(
    OUT / "image_identity_metadata.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Audit each model group
# ==================================================

summary = []

all_candidates = []

for group, members in groups.items():

    train_hashes = set()

    for model in members:

        train_hashes.update(
            train_sets[model].sha256
        )

    train_patients = set()

    for digest in train_hashes:

        train_patients.update(
            identity_map[digest]["patients"]
        )

    own_valid_hashes = set()

    for model in members:

        own_valid_hashes.update(
            valid_sets[model].sha256
        )

    rows = []

    for digest, candidates in valid_pool.groupby("sha256"):

        info = identity_map[digest]

        patients = info["patients"]

        known_overlap = bool(
            patients & train_patients
        )

        exact_overlap = digest in train_hashes

        label_conflict = info["label_conflict"]

        patient_conflict = info["patient_conflict"]

        if exact_overlap:

            status = "EXCLUDED_TRAIN_SHA256"

        elif known_overlap:

            status = "EXCLUDED_TRAIN_PATIENT"

        elif label_conflict:

            status = "EXCLUDED_LABEL_CONFLICT"

        elif patient_conflict:

            status = "REVIEW_PATIENT_ID_CONFLICT"

        elif not patients:

            status = "CANDIDATE_PATIENT_UNKNOWN"

        else:

            status = "CANDIDATE_NO_KNOWN_OVERLAP"

        # Prefer records with explicit image references.
        # Actual image path and content verification
        # are performed in the next stage.

        ranked = candidates.copy()

        ranked["has_ref"] = (
            ranked.image_ref != ""
        )

        ranked["absolute_ref"] = (
            ranked.image_ref.map(
                lambda x: Path(x).is_absolute()
                if x else False
            )
        )

        ranked = ranked.sort_values(
            ["absolute_ref", "has_ref", "csv_path"],
            ascending=[False, False, True]
        )

        chosen = ranked.iloc[0]

        rows.append({
            "group": group,
            "sha256": digest,
            "label": int(chosen.label),
            "source": chosen.source,
            "image_ref": chosen.image_ref,
            "source_csv": chosen.csv_path,
            "patients": ";".join(sorted(patients)),
            "patient_known": bool(patients),
            "own_group_valid":
                digest in own_valid_hashes,
            "train_exact_overlap": exact_overlap,
            "train_patient_overlap": known_overlap,
            "label_conflict": label_conflict,
            "patient_conflict": patient_conflict,
            "status": status
        })

    frame = pd.DataFrame(rows)

    eligible = frame[
        frame.status.isin([
            "CANDIDATE_NO_KNOWN_OVERLAP",
            "CANDIDATE_PATIENT_UNKNOWN"
        ])
    ].copy()

    eligible.to_csv(
        OUT / f"{group}_candidates.csv",
        index=False,
        encoding="utf-8-sig"
    )

    all_candidates.append(frame)

    summary.append({
        "group": group,
        "models": len(members),
        "unique_train": len(train_hashes),
        "original_group_valid": len(own_valid_hashes),
        "excluded_sha256": int(
            (
                frame.status ==
                "EXCLUDED_TRAIN_SHA256"
            ).sum()
        ),
        "excluded_patient": int(
            (
                frame.status ==
                "EXCLUDED_TRAIN_PATIENT"
            ).sum()
        ),
        "excluded_label_conflict": int(
            (
                frame.status ==
                "EXCLUDED_LABEL_CONFLICT"
            ).sum()
        ),
        "patient_id_conflict": int(
            (
                frame.status ==
                "REVIEW_PATIENT_ID_CONFLICT"
            ).sum()
        ),
        "candidate_images": len(eligible),
        "positive": int(
            (eligible.label == 1).sum()
        ),
        "negative": int(
            (eligible.label == 0).sum()
        ),
        "known_patient": int(
            eligible.patient_known.sum()
        ),
        "unknown_patient": int(
            (~eligible.patient_known).sum()
        ),
        "own_valid_retained": int(
            eligible.own_group_valid.sum()
        ),
        "external_valid_candidates": int(
            (~eligible.own_group_valid).sum()
        )
    })


summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUT / "group_candidate_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.concat(
    all_candidates,
    ignore_index=True
).to_csv(
    OUT / "all_group_candidate_audit.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Cross-version TRAIN / VALID overlap matrix
# ==================================================

representatives = {
    "MAIN": "MAIN_DenseNet_Baseline",
    "IND_BASE": "IND_DenseNet_Baseline",
    "V2A": "IND_DenseNet_V2A",
    "V2B": "IND_DenseNet_V2B",
    "V2_V3": "IND_DenseNet_V2_Independent",
    "V4": "V4_DenseNet_A",
    "V5": "V5_DenseNet_A"
}

matrix = pd.DataFrame(
    index=representatives,
    columns=representatives,
    dtype=int
)

for train_name, train_model in representatives.items():

    train_hashes = set(
        train_sets[train_model].sha256
    )

    for valid_name, valid_model in representatives.items():

        valid_hashes = set(
            valid_sets[valid_model].sha256
        )

        matrix.loc[
            train_name, valid_name
        ] = len(train_hashes & valid_hashes)

matrix = matrix.astype(int)

matrix.to_csv(
    OUT / "train_vs_valid_overlap_matrix.csv",
    encoding="utf-8-sig"
)


# ==================================================
# Compact terminal output
# ==================================================

print("\nGROUP CANDIDATE SUMMARY")

print(summary_df[[
    "group",
    "models",
    "candidate_images",
    "positive",
    "negative",
    "known_patient",
    "unknown_patient"
]].to_string(index=False))

print("\nEXCLUSIONS")

print(summary_df[[
    "group",
    "excluded_sha256",
    "excluded_patient",
    "excluded_label_conflict",
    "patient_id_conflict"
]].to_string(index=False))

print("\nTRAIN VS VALID SHA256 OVERLAP")
print("Rows = TRAIN; Columns = VALID")
print(matrix.to_string())

report = {
    "status": "CANDIDATES_PREPARED",
    "models": 37,
    "groups": len(groups),
    "unique_split_csvs": len(datasets),
    "unique_images_in_metadata": len(identity_map),
    "unique_original_valid":
        int(valid_pool.sha256.nunique()),
    "csv_hashes_verified": True,
    "image_content_verified": False,
    "visual_duplicate_audit_completed": False,
    "full_patient_independence_established": False,
    "final_validation_frozen": False,
    "test_accessed": False,
    "inference_performed": False
}

(OUT / "candidate_summary.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 90)
print("VALID CANDIDATES PREPARED")
print("=" * 90)

print("RESULTS:", OUT)
print("No original dataset changes.")
print("No image files opened.")
print("No neural network inference.")
print("TEST datasets remain protected.")

