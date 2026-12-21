import re
import json
from pathlib import Path
from collections import Counter

import pandas as pd

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

FUSION = EXP / "results/fusion_v6"

OUT = FUSION / "unused_original_source_audit"
OUT.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg",
    ".bmp", ".tif", ".tiff"
}

print("=" * 90)
print("FUSION V6 - ORIGINAL FRACTURE SOURCE AUDIT")
print("=" * 90)


# ==================================================
# 1. MURA original study labels.
# ==================================================

unknown_path = (
    FUSION / "unused_raw_zone_candidates"
    / "unused_unknown_status_candidates.csv"
)

mura = pd.read_csv(
    unknown_path,
    dtype=str,
    keep_default_na=False
)

assert len(mura) == 4839

print("\nMURA ORIGINAL SOURCE REFERENCES")

for column in [
    "canonical_source_ref",
    "canonical_raw_ref",
    "canonical_source_split"
]:

    if column in mura.columns:

        print("\nCOLUMN:", column)

        for value in mura[column].head(3):
            print(value)


def study_label(row):

    text = " ".join([

        row.get("canonical_source_ref", ""),

        row.get("canonical_raw_ref", "")

    ]).lower()

    positive = bool(re.search(
        r"study\d+_positive(?:[/\\]|$)",
        text
    ))

    negative = bool(re.search(
        r"study\d+_negative(?:[/\\]|$)",
        text
    ))

    if positive and negative:
        return "CONFLICT"

    if positive:
        return "POSITIVE"

    if negative:
        return "NEGATIVE"

    return "UNKNOWN"


mura["original_study_label"] = mura.apply(
    study_label,
    axis=1
)

print("\nMURA ORIGINAL STUDY LABELS")

print(pd.crosstab(

    mura.region,

    mura.original_study_label

).to_string())

positive = mura[
    mura.original_study_label.eq("POSITIVE")
].copy()

print("\nMURA POSITIVE CANDIDATES")

print(
    positive.region
    .value_counts().to_string()
)

print("Total positive images:", len(positive))

print(
    "Known patients:",
    positive.loc[
        positive.patient_id.ne(""),
        "patient_id"
    ].nunique()
)

positive.to_csv(

    OUT / "mura_unused_positive_studies.csv",

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# 2. BoneFract and FracAtlas source inventory.
# ==================================================

sources = {

    "BONEFRACT_MAIN":

        MAIN / "data/raw/BoneFract_Source",

    "BONEFRACT_EXTERNAL":

        EXP / "data/external/BoneFract",

    "FRACATLAS":

        EXP / "data/external/FracAtlas/extracted/FracAtlas"
}

source_records = []
metadata_records = []

for name, root in sources.items():

    print("\n" + "=" * 70)
    print("SOURCE:", name)
    print("PATH:", root)

    if not root.exists():

        print("SOURCE NOT FOUND")
        continue

    print("\nTOP LEVEL DIRECTORIES")

    for path in sorted(root.iterdir()):

        if path.is_dir():
            print(" ", path.name)

    images = []
    annotation_files = []
    metadata_files = []

    for path in root.rglob("*"):

        if not path.is_file():
            continue

        suffix = path.suffix.lower()

        if suffix in IMAGE_EXTENSIONS:

            images.append(path)

        elif suffix in {
            ".txt", ".xml", ".json"
        }:

            annotation_files.append(path)

        elif suffix in {
            ".csv", ".xlsx", ".xls"
        }:

            metadata_files.append(path)

    print("\nFILE INVENTORY")

    print("Image files:", len(images))

    print(
        "Annotation-like files:",
        len(annotation_files)
    )

    print("Metadata tables:", len(metadata_files))

    groups = Counter()

    for path in images:

        relative = path.relative_to(root)

        parent = "/".join(relative.parts[:-1])

        groups[parent] += 1

    print("\nIMAGE DIRECTORY GROUPS")

    for group, count in groups.most_common(30):

        print(f"{count:6d} | {group}")

        source_records.append({

            "source": name,

            "directory": group,

            "image_count": count
        })

    print("\nANNOTATION FILE TYPES")

    print(dict(Counter(

        p.suffix.lower()

        for p in annotation_files
    )))

    print("\nMETADATA FILES")

    for path in metadata_files[:30]:

        relative = path.relative_to(root)

        print("\nFILE:", relative)

        if path.suffix.lower() != ".csv":
            continue

        try:

            frame = pd.read_csv(

                path,

                low_memory=False
            )

            print("ROWS:", len(frame))
            print("COLUMNS:", list(frame.columns))

            metadata_records.append({

                "source": name,

                "path": str(path),

                "rows": len(frame),

                "columns": ";".join(
                    map(str, frame.columns)
                )
            })

            relevant = [

                col for col in frame.columns

                if any(

                    word in str(col).lower()

                    for word in [

                        "fracture",

                        "humerus",

                        "arm",

                        "bone",

                        "region",

                        "location",

                        "zone",

                        "class",

                        "split",

                        "label"
                    ]
                )
            ]

            for col in relevant[:12]:

                print("\nCOLUMN:", col)

                print(

                    frame[col]

                    .value_counts(dropna=False)

                    .head(12)

                    .to_string()
                )

        except Exception as exc:

            print("READ ERROR:", str(exc))


pd.DataFrame(source_records).to_csv(

    OUT / "source_directory_inventory.csv",

    index=False,

    encoding="utf-8-sig"
)

pd.DataFrame(metadata_records).to_csv(

    OUT / "source_metadata_inventory.csv",

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# Final summary.
# ==================================================

print("\nFINAL SUMMARY")

print(json.dumps({

    "status":

        "UNUSED_ORIGINAL_SOURCE_AUDIT_COMPLETE",

    "mura_unknown_candidates":

        len(mura),

    "mura_positive_study_candidates":

        len(positive),

    "mura_humerus_positive":

        int(positive.region.eq(
            "XR_HUMERUS"
        ).sum()),

    "mura_shoulder_positive":

        int(positive.region.eq(
            "XR_SHOULDER"
        ).sum()),

    "mura_unresolved_study_labels":

        int(mura.original_study_label.eq(
            "UNKNOWN"
        ).sum()),

    "source_directory_groups":

        len(source_records),

    "metadata_tables_inspected":

        len(metadata_records),

    "new_candidates_approved": 0,

    "model_inference_performed": False,

    "model_weights_modified": False

}, indent=2))

print("\nRESULTS:", OUT)

