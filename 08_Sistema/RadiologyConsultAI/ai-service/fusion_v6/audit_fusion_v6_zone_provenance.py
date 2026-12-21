import json
import hashlib
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"

AUDIT = FUSION / "zone_annotation_audit"

OUT = FUSION / "zone_provenance_audit"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("FUSION V6 - ZONE PROVENANCE AUDIT")
print("=" * 90)


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def sha256_file(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def entry(path):
    return {
        "path": str(Path(path).resolve()),
        "sha256": sha256_file(path)
    }


def verify(item):
    path = Path(item["path"])

    assert sha256_file(path) == item["sha256"], path

    return path


# ==================================================
# Verify previous research.
# ==================================================

audit_path = AUDIT / "zone_annotation_audit_report.json"

audit = read_json(audit_path)

assert audit["status"] == (
    "FUSION_V6_ZONE_ANNOTATION_AUDIT_COMPLETE"
)

assert audit["test_images_used"] is False

prep = read_json(
    verify(audit["preparation_report"])
)

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")

manifest = pd.read_csv(
    verify(audit["preliminary_zone_manifest"]),
    dtype={"sha256": str}
)

assert len(manifest) == 46
assert manifest.sha256.is_unique

digests = set(manifest.sha256)

print("Primary positive manifest: PASS")


# ==================================================
# Inspect only the five previously matched sources.
# ==================================================

SOURCES = {

    "CANDIDATES_V3":
        EXP / "data/registry_v3"
        / "fracture_detection_candidates_with_zones_v3.csv",

    "BBOX_EXTENDED_V3":
        EXP / "data/registry_v3"
        / "fracture_bbox_registry_v3_extended.csv",

    "BBOX_V3":
        EXP / "data/registry_v3"
        / "fracture_bbox_registry_v3.csv",

    "MASTER_V3":
        EXP / "data/registry_v3"
        / "unified_master_registry_v3.csv",

    "DETECTION_SPLIT_V1":
        EXP / "data/detection_dataset_v1"
        / "split_manifest.csv"
}

matched_frames = {}
source_records = []
provenance_records = []


def identify_sha_column(columns):

    for name in [
        "sha256",
        "image_sha256",
        "file_sha256",
        "original_sha256"
    ]:

        if name in columns:
            return name

    raise ValueError("No SHA256 column")


def clean(value):

    if pd.isna(value):
        return ""

    return str(value).strip()


for name, path in SOURCES.items():

    assert path.exists(), path

    frame = pd.read_csv(
        path,
        dtype=str,
        encoding="utf-8-sig"
    )

    sha_column = identify_sha_column(
        frame.columns
    )

    frame[sha_column] = (
        frame[sha_column]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    matched = frame[
        frame[sha_column].isin(digests)
    ].copy()

    matched = matched.rename(
        columns={sha_column: "sha256"}
    )

    matched_frames[name] = matched

    print("\n" + "=" * 70)
    print("SOURCE:", name)
    print("FILE:", path.relative_to(EXP))
    print("Matched images:", matched.sha256.nunique())
    print("Matched rows:", len(matched))
    print("COLUMNS:", list(frame.columns))

    columns = [

        column

        for column in matched.columns

        if any(

            term in column.lower()

            for term in [

                "zone",
                "region",
                "method",
                "evidence",
                "annotation",
                "provenance",
                "manual",
                "label_source",
                "bbox_source"
            ]
        )
    ]

    print("PROVENANCE COLUMNS:", columns)

    for column in columns:

        print("\nCOLUMN:", column)

        counts = (

            matched[column]

            .fillna("<MISSING>")

            .value_counts(dropna=False)
        )

        print(counts.head(15).to_string())

    for _, row in matched.iterrows():

        for column in columns:

            value = clean(row[column])

            if value:

                provenance_records.append({

                    "sha256": row.sha256,

                    "registry": name,

                    "field": column,

                    "value": value
                })

    source_records.append({

        "registry": name,

        "path": str(path),

        "sha256": sha256_file(path),

        "matched_images":
            int(matched.sha256.nunique()),

        "matched_rows": len(matched),

        "provenance_columns":
            ";".join(columns)
    })

    matched.to_csv(

        OUT / f"{name.lower()}_matched.csv",

        index=False,

        encoding="utf-8-sig"
    )


# ==================================================
# Join the preliminary zones to their recorded
# annotation methods.
# ==================================================

candidates = matched_frames["CANDIDATES_V3"]

assert candidates.sha256.is_unique

required = [
    "sha256",
    "zone",
    "zone_method"
]

assert set(required) <= set(candidates.columns)

combined = manifest.merge(

    candidates[required].rename(columns={

        "zone": "registry_zone",

        "zone_method": "registry_zone_method"
    }),

    on="sha256",

    how="left",

    validate="one_to_one"
)

combined["registry_zone"] = (
    combined.registry_zone.fillna("")
)

combined["registry_zone_method"] = (
    combined.registry_zone_method.fillna("")
)

print("\nZONE METHOD BY SOURCE")

print(

    combined.groupby([

        "source",

        "registry_zone_method"

    ], dropna=False).size().to_string()
)

print("\nZONE METHOD BY ANATOMICAL ZONE")

print(

    combined.groupby([

        "registry_zone_method",

        "registry_zone"

    ], dropna=False).size().to_string()
)


# ==================================================
# Compare the two zone registries.
# ==================================================

split = matched_frames["DETECTION_SPLIT_V1"]

comparison = pd.DataFrame()

if (

    split.sha256.is_unique

    and set(required) <= set(split.columns)
):

    comparison = candidates[required].merge(

        split[required],

        on="sha256",

        suffixes=("_registry", "_split"),

        validate="one_to_one"
    )

    comparison["zone_agreement"] = (

        comparison.zone_registry

        .fillna("")

        .str.strip()

        .str.lower()

        ==

        comparison.zone_split

        .fillna("")

        .str.strip()

        .str.lower()
    )

    comparison["method_agreement"] = (

        comparison.zone_method_registry

        .fillna("")

        .str.strip()

        .str.lower()

        ==

        comparison.zone_method_split

        .fillna("")

        .str.strip()

        .str.lower()
    )

    print("\nREGISTRY VS SPLIT AGREEMENT")

    print("Matched images:", len(comparison))

    print(
        "Same zone:",
        int(comparison.zone_agreement.sum())
    )

    print(
        "Same zone method:",
        int(comparison.method_agreement.sum())
    )

    print(
        "Different zone:",
        int((~comparison.zone_agreement).sum())
    )

else:

    print("\nRegistry comparison unavailable.")


# ==================================================
# Audit detailed evidence from extended BBox registry.
# ==================================================

extended = matched_frames["BBOX_EXTENDED_V3"]

print("\nEXTENDED BBOX ZONE EVIDENCE")

for column in [

    "region",

    "anatomical_zone",

    "zone_evidence"
]:

    if column in extended.columns:

        print("\nCOLUMN:", column)

        print(

            extended[column]

            .fillna("<MISSING>")

            .value_counts()

            .head(20)

            .to_string()
        )


# ==================================================
# Save audit artifacts.
# ==================================================

provenance = pd.DataFrame(

    provenance_records,

    columns=[

        "sha256",

        "registry",

        "field",

        "value"
    ]

).drop_duplicates()

source_summary = pd.DataFrame(
    source_records
)

# No zone is automatically promoted to verified GT.

combined["verified_gt_zone"] = ""
combined["ground_truth_verified"] = False
combined["requires_manual_review"] = True

files = {}

for name, frame in [

    ("zone_provenance_manifest", combined),

    ("zone_provenance_evidence", provenance),

    ("annotation_source_summary", source_summary),

    ("registry_split_comparison", comparison)
]:

    path = OUT / f"{name}.csv"

    frame.to_csv(

        path,

        index=False,

        encoding="utf-8-sig"
    )

    files[name] = entry(path)


# ==================================================
# Compact terminal summary.
# ==================================================

print("\nZONE PROVENANCE SUMMARY")

print(

    combined.groupby([

        "source",

        "registry_zone",

        "registry_zone_method"

    ], dropna=False).size().reset_index(

        name="images"

    ).to_string(index=False)
)

print("\nMANUAL REVIEW REQUIREMENTS")

print("Positive images:", len(combined))

print(

    "Images with existing zone:",

    int(combined.registry_zone.ne("").sum())
)

print(

    "Images without existing zone:",

    int(combined.registry_zone.eq("").sum())
)

print("Verified independent zone labels: 0")


# ==================================================
# Final report.
# ==================================================

report = {

    "status":

        "FUSION_V6_ZONE_PROVENANCE_AUDIT_COMPLETE",

    "positive_images": len(combined),

    "annotation_sources": len(SOURCES),

    "provenance_evidence_records":
        len(provenance),

    "images_with_existing_zone":

        int(combined.registry_zone.ne("").sum()),

    "images_without_existing_zone":

        int(combined.registry_zone.eq("").sum()),

    "images_with_recorded_zone_method":

        int(combined.registry_zone_method.ne("").sum()),

    "registry_split_comparison_images":
        len(comparison),

    "verified_ground_truth_zone_images": 0,

    "manual_review_required": True,

    "model_predictions_promoted_to_gt": False,

    "numeric_zone_encoding_guessed": False,

    "zone_algorithm_optimized": False,

    "new_gpu_inference": False,

    "model_weights_modified": False,

    "test_images_used": False,

    "fusion_algorithm_selected": False,

    "previous_audit": entry(audit_path),

    "results": files
}

(OUT / "zone_provenance_audit_report.json").write_text(

    json.dumps(

        report,

        indent=2,

        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in report.items()

    if not isinstance(value, dict)

}, indent=2))

print("\nRESULTS:", OUT)

