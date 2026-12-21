from __future__ import annotations

import os
import json
import hashlib
from pathlib import Path

import pandas as pd


EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/classifier_mix_v1"

INV = ROOT / "inventory"

OUT = ROOT / "dataset_inspection"

OUT.mkdir(parents=True, exist_ok=True)

inventory = pd.read_csv(
    INV / "classifier_model_inventory.csv"
)

metadata = json.loads(
    (INV / "model_configs_and_metadata.json")
    .read_text(encoding="utf-8-sig")
)


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()


def blocked(path):

    for part in Path(path).parts:

        p = part.lower()

        if (
            "test" in p
            or "locked" in p
            or "holdout" in p
            or "secondary" in p
            or p in {
                ".venv",
                ".git",
                "__pycache__",
                "recovery_backup",
            }
        ):

            return True

    return False


def safe_path(path):

    path = Path(path).resolve()

    if not (
        path.is_relative_to(MAIN.resolve())
    ):

        raise RuntimeError(
            f"Outside project: {path}"
        )

    if blocked(path):

        raise RuntimeError(
            f"Protected path: {path}"
        )

    return path


def json_print(value):

    print(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False
        )
    )


print("=" * 100)
print("CLASSIFIER MIX - DATASET INSPECTION")
print("=" * 100)

print("Registered models:", len(inventory))


# ==================================================
# 1. Read recorded training configuration metadata
# ==================================================

model_rows = []

for row in inventory.itertuples(index=False):

    info = metadata[row.model_id]

    cfg = info.get("config", {})

    ckpt = info.get(
        "checkpoint_metadata", {}
    )

    ckpt_cfg = ckpt.get("config", {})

    if not isinstance(ckpt_cfg, dict):

        ckpt_cfg = {}

    merged = {
        **ckpt_cfg,
        **cfg,
    }

    fingerprints = merged.get(
        "split_fingerprints", {}
    )

    if not isinstance(fingerprints, dict):

        fingerprints = {}

    model_rows.append({
        "model_id": row.model_id,
        "group": row.group,
        "architecture": row.architecture,
        "image_size": merged.get(
            "image_size",
            ckpt.get("image_size")
        ),
        "train_samples": merged.get(
            "train_samples",
            merged.get("train_images")
        ),
        "val_samples": merged.get(
            "val_samples",
            merged.get("val_images")
        ),
        "train_csv": merged.get(
            "train_csv", ""
        ),
        "val_csv": merged.get(
            "val_csv", ""
        ),
        "train_csv_sha256": fingerprints.get(
            "train_csv_sha256", ""
        ),
        "val_csv_sha256": fingerprints.get(
            "val_csv_sha256", ""
        ),
        "config_keys": ";".join(
            merged.keys()
        ),
    })

model_df = pd.DataFrame(model_rows)

model_df.to_csv(
    OUT / "model_dataset_metadata.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nMODEL DATASET METADATA")

print(
    model_df[[
        "model_id",
        "image_size",
        "train_samples",
        "val_samples",
    ]].to_string(index=False)
)


# ==================================================
# 2. Discover only TRAIN and VALID CSV files
# ==================================================

search_roots = [
    MAIN / "data/splits",
    EXP / "data/splits",
    EXP / "results/classification_v4_mixed",
    EXP / "results/classification_v5_mixed",
]

allowed_names = {
    "train.csv",
    "val.csv",
    "valid.csv",
    "validation.csv",
    "train_manifest.csv",
    "val_manifest.csv",
    "valid_manifest.csv",
    "validation_manifest.csv",
}

candidates = set()

for root in search_roots:

    if not root.is_dir():

        continue

    for directory, dirs, files in os.walk(root):

        current = Path(directory)

        dirs[:] = [
            name
            for name in dirs
            if not blocked(current / name)
        ]

        for name in files:

            if name.lower() not in allowed_names:

                continue

            path = current / name

            if not blocked(path):

                candidates.add(
                    safe_path(path)
                )


# Explicit paths from model configuration

for row in model_df.itertuples(index=False):

    for value in [
        row.train_csv,
        row.val_csv,
    ]:

        if not isinstance(value, str) or not value:

            continue

        path = Path(value)

        if not path.is_absolute():

            print(
                "Relative config path requires review:",
                row.model_id,
                value
            )

            continue

        if (
            path.is_file()
            and not blocked(path)
        ):

            candidates.add(
                safe_path(path)
            )


# ==================================================
# 3. Inspect CSV schemas and fingerprints
# ==================================================

dataset_rows = []

schemas = {}

print("\n" + "=" * 100)
print("TRAIN AND VALID CSV INVENTORY")
print("=" * 100)

for index, path in enumerate(
    sorted(candidates),
    1
):

    frame = pd.read_csv(
        path,
        low_memory=False
    )

    digest = sha256(path)

    split = (
        "TRAIN"
        if path.name.lower().startswith("train")
        else "VALID"
    )

    possible_label_cols = [
        c for c in frame.columns
        if c.lower() in {
            "label",
            "target",
            "class",
            "class_id",
            "y",
            "fracture",
            "fracture_label",
            "class_name",
            "label_name",
        }
    ]

    possible_patient_cols = [
        c for c in frame.columns
        if (
            "patient" in c.lower()
            or "study" in c.lower()
            or "group" in c.lower()
        )
    ]

    possible_image_cols = [
        c for c in frame.columns
        if (
            "image" in c.lower()
            or "path" in c.lower()
            or "filename" in c.lower()
        )
    ]

    possible_hash_cols = [
        c for c in frame.columns
        if "sha" in c.lower()
        or "hash" in c.lower()
    ]

    label_counts = {}

    for column in possible_label_cols:

        label_counts[column] = {
            str(k): int(v)
            for k, v in frame[column]
            .value_counts(dropna=False)
            .items()
        }

    relative_path = str(
        path.relative_to(MAIN)
    )

    info = {
        "path": str(path),
        "relative_path": relative_path,
        "sha256": digest,
        "split": split,
        "rows": len(frame),
        "columns": list(frame.columns),
        "label_columns": possible_label_cols,
        "patient_columns": possible_patient_cols,
        "image_columns": possible_image_cols,
        "hash_columns": possible_hash_cols,
        "label_counts": label_counts,
        "sample_rows": (
            frame.head(2)
            .fillna("")
            .astype(str)
            .to_dict("records")
        ),
    }

    schemas[str(path)] = info

    dataset_rows.append({
        "path": str(path),
        "relative_path": relative_path,
        "sha256": digest,
        "split": split,
        "rows": len(frame),
        "columns": ";".join(frame.columns),
    })

    print(
        f"\n[{index}/{len(candidates)}]",
        relative_path
    )

    print("Split:", split)

    print("Rows:", len(frame))

    print("Columns:", list(frame.columns))

    print("SHA256:", digest)

    print("Label counts:", label_counts)

    print("Patient columns:", possible_patient_cols)

    print("Image columns:", possible_image_cols)

    print("Hash columns:", possible_hash_cols)

    print("Sample rows:")

    print(
        frame.head(2).to_string(index=False)
    )


dataset_df = pd.DataFrame(dataset_rows)

if dataset_df.empty:

    raise RuntimeError(
        "No TRAIN/VALID CSV files found."
    )

dataset_df.to_csv(
    OUT / "dataset_csv_inventory.csv",
    index=False,
    encoding="utf-8-sig"
)

(OUT / "dataset_schemas.json").write_text(
    json.dumps(
        schemas,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)


# ==================================================
# 4. Link each classifier to its original splits
# ==================================================

def resolve_split(row, split):

    prefix = (
        "train"
        if split == "TRAIN"
        else "val"
    )

    explicit = getattr(
        row,
        f"{prefix}_csv"
    )

    fingerprint = getattr(
        row,
        f"{prefix}_csv_sha256"
    )

    expected_count = getattr(
        row,
        f"{prefix}_samples"
    )

    pool = dataset_df[
        dataset_df.split == split
    ].copy()

    matched = pool.iloc[0:0].copy()

    status = "UNRESOLVED"

    if isinstance(fingerprint, str) and fingerprint:

        matched = pool[
            pool.sha256 == fingerprint
        ]

        if not matched.empty:

            status = "VERIFIED_FINGERPRINT"

    if (
        matched.empty
        and isinstance(explicit, str)
        and explicit
    ):

        path = Path(explicit)

        if path.is_absolute():

            matched = pool[
                pool.path == str(path.resolve())
            ]

            if not matched.empty:

                if (
                    isinstance(fingerprint, str)
                    and fingerprint
                    and (
                        matched.sha256 != fingerprint
                    ).any()
                ):

                    status = "FINGERPRINT_MISMATCH"

                else:

                    status = "EXPLICIT_CONFIG_PATH"

    if (
        matched.empty
        and pd.notna(expected_count)
    ):

        matched = pool[
            pool.rows == int(expected_count)
        ]

        if not matched.empty:

            status = "COUNT_MATCH_REVIEW_REQUIRED"

    if (
        not matched.empty
        and pd.notna(expected_count)
        and (
            matched.rows != int(expected_count)
        ).any()
    ):

        status = "ROW_COUNT_MISMATCH"

    return {
        "model_id": row.model_id,
        "group": row.group,
        "architecture": row.architecture,
        "split": split,
        "expected_rows": expected_count,
        "status": status,
        "matching_files": len(matched),
        "unique_matching_hashes": (
            matched.sha256.nunique()
        ),
        "candidate_paths": " | ".join(
            matched.path.tolist()
        ),
        "candidate_hashes": " | ".join(
            matched.sha256.unique().tolist()
        ),
    }


links = []

for row in model_df.itertuples(index=False):

    for split in ["TRAIN", "VALID"]:

        links.append(
            resolve_split(row, split)
        )

link_df = pd.DataFrame(links)

link_df.to_csv(
    OUT / "model_dataset_links.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 100)
print("MODEL DATASET LINKS")
print("=" * 100)

print(
    link_df[[
        "model_id",
        "split",
        "expected_rows",
        "status",
        "matching_files",
        "unique_matching_hashes",
    ]].to_string(index=False)
)

print("\nLINK STATUS COUNTS")

print(
    link_df.groupby(
        ["status", "split"]
    ).size()
    .unstack(fill_value=0)
    .to_string()
)


# ==================================================
# 5. Discover existing dataset audit files
# ==================================================

audit_rows = []

audit_roots = [
    MAIN / "reports",
    MAIN / "data/metadata",
    MAIN / "data/splits",
    EXP / "results/dataset_audit",
    EXP / "results/densenet161_v2_planning",
    EXP / "data/metadata",
    EXP / "data/splits",
]

for root in audit_roots:

    if not root.is_dir():

        continue

    for directory, dirs, files in os.walk(root):

        current = Path(directory)

        dirs[:] = [
            name for name in dirs
            if not blocked(current / name)
        ]

        for name in files:

            path = current / name

            if blocked(path):

                continue

            if path.suffix.lower() not in {
                ".json",
                ".csv",
                ".txt",
            }:

                continue

            name_lower = name.lower()

            if not any(
                key in name_lower
                for key in [
                    "audit",
                    "overlap",
                    "duplicate",
                    "patient",
                    "provenance",
                    "split_metadata",
                    "split_manifest",
                    "source_manifest",
                ]
            ):

                continue

            audit_rows.append({
                "path": str(path),
                "relative_path": str(
                    path.relative_to(MAIN)
                ),
                "size_kb": round(
                    path.stat().st_size / 1024,
                    2
                ),
            })

audit_df = pd.DataFrame(audit_rows)

audit_df.to_csv(
    OUT / "existing_dataset_audits.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 100)
print("EXISTING DATASET AUDITS")
print("=" * 100)

if not audit_df.empty:

    print(
        audit_df[
            "relative_path"
        ].to_string(index=False)
    )

summary = {
    "models": len(inventory),
    "expected_dataset_links": len(inventory) * 2,
    "dataset_links": len(link_df),
    "csv_files_found": len(dataset_df),
    "unique_csv_hashes": int(
        dataset_df.sha256.nunique()
    ),
    "link_status_counts": {
        str(k): int(v)
        for k, v in
        link_df.status.value_counts().items()
    },
    "existing_audit_files_found": len(audit_df),
    "image_files_read": False,
    "inference_performed": False,
    "retraining_performed": False,
    "test_datasets_accessed": False,
}

(OUT / "inspection_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 100)
print("CLASSIFIER DATASET INSPECTION SUMMARY")
print("=" * 100)

json_print(summary)

print("\nRESULTS:", OUT)
print("Original datasets unchanged.")
print("Original models unchanged.")
print("No image inference.")
print("No retraining.")
print("TEST datasets not accessed.")

