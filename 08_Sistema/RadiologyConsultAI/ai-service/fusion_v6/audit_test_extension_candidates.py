import hashlib
import json
import time
from pathlib import Path
from collections import defaultdict

import pandas as pd

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

RESULTS = EXP / "results"

FINAL = RESULTS / "fusion_v6/final_component"

OUT = (
    RESULTS / "fusion_v6"
    / "final_test_evaluation"
    / "TEST_EXTENSION"
    / "candidate_audit"
)

OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp"
}

TARGET_SOURCES = [
    "FracAtlas",
    "BoneFract"
]

print("=" * 75)
print("TEST EXTENSION - UNUSED IMAGE CANDIDATE AUDIT")
print("=" * 75)


def sha(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def verify(item):

    path = Path(item["path"])

    assert path.is_file(), path

    assert sha(path) == item["sha256"], path

    return path


def save_table(frame, name):

    path = OUT / f"{name}.csv"

    frame.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    return path


def normalized(value):

    return "".join(
        c for c in str(value).lower()
        if c.isalnum()
    )


def identify_source(value):

    text = normalized(value)

    if "fracatlas" in text:

        return "FracAtlas"

    if (
        "bonefract" in text
        or "bonefracture" in text
    ):

        return "BoneFract"

    return None


def valid_sha(value):

    value = str(value).strip().lower()

    return (
        len(value) == 64
        and all(
            c in "0123456789abcdef"
            for c in value
        )
    )


# ==================================================
# 1. Verify complete Fusion V6 freeze.
# ==================================================

lock_path = FINAL / "fusion_v6_FROZEN.json"

lock = read_json(lock_path)

assert lock["status"] == "FULL_FUSION_V6_FROZEN"


def verify_frozen():

    assert sha(lock_path) == (

        FINAL / "fusion_v6_FROZEN.sha256"

    ).read_text(
        encoding="utf-8-sig"
    ).split()[0]

    verify(lock["configuration"])
    verify(lock["source_code"])

    for component in lock["frozen_components"].values():

        for item in component.values():

            verify(item)

    for item in lock["algorithm_dependencies"].values():

        verify(item)

    for item in lock["model_artifacts"].values():

        verify(item)

    verify(lock["protected_test_registry"])


verify_frozen()

print("Full Fusion V6 FROZEN: PASS")


# ==================================================
# 2. Locate original source directories.
# ==================================================


source_roots = [
    {
        "source": "FracAtlas",
        "path": str(
            (
                EXP / "data/external/FracAtlas"
                / "extracted/FracAtlas"
            ).resolve()
        )
    },
    {
        "source": "BoneFract",
        "path": str(
            (
                EXP / "data/staging"
                / "bonefract_v5_arm_review"
            ).resolve()
        )
    }
]

for source_root in source_roots:
    assert Path(source_root["path"]).is_dir(), source_root

source_roots = pd.DataFrame(
    source_roots,
    columns=["source", "path"]
).drop_duplicates()

print("\nORIGINAL SOURCE DIRECTORIES")

print(source_roots.to_string(index=False))

assert len(source_roots), (
    "FracAtlas/BoneFract directories not found "
    "under known data/raw locations."
)

save_table(
    source_roots,
    "original_source_directories"
)


# ==================================================
# 3. Inventory all original images.
#
# Labels inferred from directories are preliminary.
# ==================================================

raw_records = []

annotation_files = []

for root in source_roots.itertuples(index=False):

    directory = Path(root.path)

    files = sorted(
        p for p in directory.rglob("*")
        if p.is_file()
    )

    image_files = [

        p for p in files

        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    print(
        "\nInventory:",
        root.source,
        "| images:",
        len(image_files)
    )

    for path in image_files:

        relative = path.relative_to(directory)

        parts = [
            normalized(p)
            for p in relative.parts[:-1]
        ]

        label_hint = "UNKNOWN"

        if any(

            p in {

                "nofracture",

                "notfractured",

                "nonfractured",

                "nonfracture",

                "normal",

                "negative",

                "healthy",

                "unfractured"

            }

            for p in parts
        ):

            label_hint = "NO_FRACTURE"

        elif any(

            p in {

                "fracture",

                "fractured",

                "positive",

                "fractures"

            }

            for p in parts
        ):

            label_hint = "FRACTURE"

        anatomy_hint = (

            "ARM"

            if any(

                p in {

                    "arm",

                    "humerus",

                    "upperarm",

                    "elbow",

                    "shoulder"

                }

                for p in parts
            )

            else "UNKNOWN"
        )

        raw_records.append({

            "source": root.source,

            "image_id": path.stem,

            "sha256": sha(path),

            "image_path": str(path.resolve()),

            "relative_path": str(relative),

            "preliminary_label_hint": label_hint,

            "preliminary_anatomy_hint": anatomy_hint,

            "size_bytes": path.stat().st_size
        })

    for path in files:

        if path.suffix.lower() in {

            ".csv",

            ".json",

            ".yaml",

            ".yml",

            ".xml",

            ".txt"

        }:

            annotation_files.append({

                "source": root.source,

                "path": str(path.resolve()),

                "file": path.name,

                "suffix": path.suffix.lower(),

                "size_bytes": path.stat().st_size
            })

raw = pd.DataFrame(raw_records)

assert len(raw)

save_table(
    raw,
    "original_source_image_inventory"
)

annotations = pd.DataFrame(annotation_files)

save_table(
    annotations,
    "original_annotation_file_inventory"
)

print("\nORIGINAL IMAGE INVENTORY")

print(

    raw.groupby("source").agg(

        files=("sha256", "size"),

        unique_images=("sha256", "nunique")

    ).to_string()
)


# ==================================================
# 4. Protected TEST image registry.
# ==================================================

protected_path = verify(
    lock["protected_test_registry"]
)

protected = pd.read_csv(
    protected_path,
    dtype=str
)

protected_ids = set(protected.sha256)

protected_sets = defaultdict(set)

for row in protected.itertuples(index=False):

    protected_sets[row.sha256].add(
        row.test_set
    )

print("\nPROTECTED TEST REGISTRY")

print(

    protected.groupby("test_set")

    .sha256.nunique().to_string()
)


# ==================================================
# 5. Discover prior research manifests.
#
# Exact hash evidence is collected without
# treating all raw inventories as prior usage.
# ==================================================

search_roots = [

    MAIN / "data/splits",

    EXP / "data/splits",

    MAIN / "data/derived",

    EXP / "data/derived",

    MAIN / "results",

    EXP / "results"
]

target_hashes = set(raw.sha256)

manifest_records = []

usage_evidence = []

uncertain_evidence = []

seen_paths = set()

HASH_COLUMNS = {

    "sha256",

    "image_sha256",

    "original_sha256",

    "file_sha256",

    "image_file_sha256",

    "original_image_sha256",

    "test_sha",

    "train_sha"
}


def determine_usage(path, frame):

    name = path.stem.lower()

    parts = {
        str(p).lower()
        for p in path.parts
    }

    if any(

        marker in name

        for marker in [

            "inventory",

            "candidate",

            "provenance",

            "duplicate",

            "blocked",

            "protected",

            "overlap",

            "registry"

        ]
    ):

        return "REQUIRES_INTERPRETATION"

    if name in {

        "train",

        "training",

        "train_manifest"

    }:

        return "TRAIN"

    if name in {

        "val",

        "valid",

        "validation",

        "val_manifest",

        "valid_manifest"

    }:

        return "VALID"

    if name in {

        "test",

        "test_manifest"

    }:

        return "TEST"

    if "calibration" in name:

        return "CALIBRATION"

    if any(

        marker in name

        for marker in [

            "prediction",

            "per_image",

            "case_metrics",

            "case_results",

            "all_cases"

        ]
    ):

        return "PREVIOUS_EVALUATION"

    if "split" in frame.columns:

        return "EXPLICIT_SPLIT_COLUMN"

    if "train" in parts:

        return "TRAIN"

    if (

        "val" in parts

        or "valid" in parts

        or "validation" in parts
    ):

        return "VALID"

    if "test" in parts:

        return "TEST"

    return "REQUIRES_INTERPRETATION"


for search_root in search_roots:

    if not search_root.exists():

        continue

    print("\nScanning manifests:", search_root)

    for path in search_root.rglob("*.csv"):

        resolved = path.resolve()

        if resolved in seen_paths:

            continue

        seen_paths.add(resolved)

        if path.is_relative_to(OUT):

            continue

        if "thesis_results_archive" in path.parts:

            continue

        try:

            columns = list(

                pd.read_csv(

                    path,

                    nrows=0

                ).columns
            )

        except Exception:

            continue

        hash_columns = [

            c for c in columns

            if c.lower() in HASH_COLUMNS
        ]

        if not hash_columns:

            continue

        selected_columns = list(set(

            hash_columns

            + [

                c for c in columns

                if c.lower() in {

                    "split",

                    "source",

                    "label",

                    "class_id",

                    "image_path",

                    "patient_group"

                }

            ]
        ))

        try:

            frame = pd.read_csv(

                path,

                usecols=selected_columns,

                dtype=str,

                keep_default_na=False
            )

        except Exception:

            continue

        usage = determine_usage(path, frame)

        matched = set()

        for column in hash_columns:

            values = frame[column].str.lower()

            mask = values.isin(target_hashes)

            if not mask.any():

                continue

            subset = frame.loc[mask]

            for _, row in subset.iterrows():

                digest = row[column].lower()

                matched.add(digest)

                record = {

                    "sha256": digest,

                    "manifest": str(resolved),

                    "hash_column": column,

                    "usage_category": usage,

                    "declared_split": row.get(
                        "split", ""
                    )
                }

                if usage == (
                    "REQUIRES_INTERPRETATION"
                ):

                    uncertain_evidence.append(record)

                else:

                    usage_evidence.append(record)

        manifest_records.append({

            "manifest": str(resolved),

            "rows": len(frame),

            "usage_category": usage,

            "matching_source_images": len(matched)
        })

manifest_registry = pd.DataFrame(
    manifest_records
)

usage_columns = [

    "sha256",

    "manifest",

    "hash_column",

    "usage_category",

    "declared_split"
]

usage_frame = pd.DataFrame(

    usage_evidence,

    columns=usage_columns

).drop_duplicates()

uncertain_frame = pd.DataFrame(

    uncertain_evidence,

    columns=usage_columns

).drop_duplicates()

save_table(
    manifest_registry,
    "historical_manifest_registry"
)

save_table(
    usage_frame,
    "historical_usage_evidence"
)

save_table(
    uncertain_frame,
    "uncertain_historical_evidence"
)

used_hashes = set(usage_frame.sha256)

uncertain_hashes = set(uncertain_frame.sha256)

print("\nMANIFEST AUDIT SUMMARY")

print("Scanned hash-based manifests:",
      len(manifest_registry))

print("Prior usage evidence records:",
      len(usage_frame))

print("Unique previously used source images:",
      len(used_hashes))

print("Uncertain historical references:",
      len(uncertain_hashes))


# ==================================================
# 6. Check actual derived TRAIN/VALID/TEST images.
#
# Use image filenames when SHA256-based, and
# independently hash other image filenames.
# ==================================================

derived_records = []

for derived_root in [

    MAIN / "data/derived",

    EXP / "data/derived"
]:

    if not derived_root.exists():

        continue

    print("\nChecking derived image files:",
          derived_root)

    for path in derived_root.rglob("*"):

        if not path.is_file():

            continue

        if path.suffix.lower() not in IMAGE_EXTENSIONS:

            continue

        relative = path.relative_to(derived_root)

        parts = [
            part.lower()
            for part in relative.parts[:-1]
        ]

        split = next(

            (

                part for part in parts

                if part in {

                    "train",

                    "val",

                    "valid",

                    "validation",

                    "test",

                    "calibration",

                    "evaluation"

                }

            ),

            None
        )

        if split is None:

            continue

        stem = path.stem.lower()

        # Verify file content rather than trusting
        # a SHA-looking filename alone.

        actual_hash = sha(path)

        matches = set()

        if actual_hash in target_hashes:

            matches.add(actual_hash)

        if valid_sha(stem) and stem in target_hashes:

            matches.add(stem)

        for digest in matches:

            derived_records.append({

                "sha256": digest,

                "actual_file_sha256": actual_hash,

                "image_path": str(path.resolve()),

                "split": split,

                "match_type": (

                    "EXACT_FILE_HASH"

                    if actual_hash == digest

                    else "SOURCE_FILENAME_REFERENCE"
                )
            })

derived = pd.DataFrame(

    derived_records,

    columns=[

        "sha256",

        "actual_file_sha256",

        "image_path",

        "split",

        "match_type"

    ]
).drop_duplicates()

save_table(

    derived,

    "derived_dataset_usage_evidence"
)

derived_hashes = set(derived.sha256)

print("\nDerived dataset matches:",
      len(derived_hashes))


# ==================================================
# 7. Build conservative candidate inventory.
# ==================================================

unique = raw.drop_duplicates(

    ["source", "sha256"]

).copy()

unique["protected_test"] = (

    unique.sha256.isin(protected_ids)
)

unique["protected_test_sets"] = (

    unique.sha256.map(

        lambda digest:

            "|".join(
                sorted(protected_sets[digest])
            )

    )
)

unique["historical_usage_found"] = (

    unique.sha256.isin(used_hashes)
)

unique["derived_usage_found"] = (

    unique.sha256.isin(derived_hashes)
)

unique["uncertain_historical_reference"] = (

    unique.sha256.isin(uncertain_hashes)
)

unique["excluded_exact_usage"] = (

    unique.protected_test

    | unique.historical_usage_found

    | unique.derived_usage_found
)

unique["candidate_status"] = (
    "PRELIMINARY_UNUSED_CANDIDATE"
)

unique.loc[

    unique.uncertain_historical_reference,

    "candidate_status"

] = "REQUIRES_PROVENANCE_REVIEW"

unique.loc[

    unique.excluded_exact_usage,

    "candidate_status"

] = "EXCLUDED_PREVIOUS_USAGE"

unique["visual_duplicate_audit_completed"] = False

unique["patient_independence_verified"] = False

unique["clinical_annotation_verified"] = False

unique["approved_for_test_extension"] = False

save_table(

    unique,

    "complete_source_candidate_audit"
)

candidates = unique[

    ~unique.excluded_exact_usage

].copy()

save_table(

    candidates,

    "preliminary_unused_candidates"
)

clean_candidates = candidates[

    ~candidates.uncertain_historical_reference

].copy()

save_table(

    clean_candidates,

    "candidates_without_detected_exact_usage"
)


# ==================================================
# 8. Source-specific summary.
# ==================================================

summary = unique.groupby("source").agg(

    unique_source_images=("sha256", "size"),

    protected_test_images=("protected_test", "sum"),

    historical_usage_images=(

        "historical_usage_found",

        "sum"
    ),

    derived_usage_images=(

        "derived_usage_found",

        "sum"
    ),

    uncertain_historical_references=(

        "uncertain_historical_reference",

        "sum"
    ),

    excluded_exact_usage=(

        "excluded_exact_usage",

        "sum"
    )

).reset_index()

summary["remaining_candidates"] = (

    summary.unique_source_images

    - summary.excluded_exact_usage
)

save_table(

    summary,

    "source_candidate_summary"
)

print("\nSOURCE CANDIDATE SUMMARY")

print(summary.to_string(index=False))

print("\nCANDIDATE LABEL AND ANATOMY HINTS")

if len(candidates):

    print(

        candidates.groupby([

            "source",

            "preliminary_label_hint",

            "preliminary_anatomy_hint"

        ]).size().to_string()
    )

else:

    print("No remaining exact-hash candidates.")


# ==================================================
# 9. Original annotation structure.
# ==================================================

print("\nORIGINAL ANNOTATION FILE STRUCTURE")

if len(annotations):

    print(

        annotations.groupby([

            "source",

            "suffix"

        ]).size().to_string()
    )

    csv_files = annotations[

        annotations.suffix.eq(".csv")
    ]

    print("\nORIGINAL CSV ANNOTATION SCHEMAS")

    for row in csv_files.itertuples(index=False):

        try:

            columns = list(

                pd.read_csv(

                    row.path,

                    nrows=0

                ).columns
            )

            print("\nFILE:", row.path)

            print("Columns:", columns)

        except Exception:

            continue


# ==================================================
# 10. Final integrity and summary.
# ==================================================

verify_frozen()

report = {

    "status":

        "TEST_EXTENSION_PRELIMINARY_AUDIT_COMPLETE",

    "source_directories": len(source_roots),

    "original_image_files": len(raw),

    "unique_source_images": len(unique),

    "historical_manifests_scanned":

        len(manifest_registry),

    "historical_usage_evidence_records":

        len(usage_frame),

    "derived_usage_evidence_records":

        len(derived),

    "excluded_previous_usage_images":

        int(unique.excluded_exact_usage.sum()),

    "remaining_preliminary_candidates":

        len(candidates),

    "candidates_without_detected_exact_usage":

        len(clean_candidates),

    "original_annotation_files":

        len(annotations),

    "approved_test_extension_images": 0,

    "exact_hash_preliminary_audit_completed": True,

    "complete_historical_independence_verified": False,

    "visual_duplicate_audit_completed": False,

    "patient_overlap_audit_completed": False,

    "clinical_annotation_review_completed": False,

    "original_TEST212_modified": False,

    "new_model_inference": False,

    "new_model_training": False,

    "parameter_optimization": False,

    "frozen_integrity_verified": True,

    "runtime_seconds": time.perf_counter()-START
}

(OUT / "preliminary_candidate_audit_report.json").write_text(

    json.dumps(

        report,

        indent=2,

        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nPOST-AUDIT FROZEN INTEGRITY: PASS")

print("\nFINAL SUMMARY")

print(json.dumps(report,indent=2))

print("\nRESULTS:",OUT)

