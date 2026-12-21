import json
import hashlib
from pathlib import Path
from collections import defaultdict

import pandas as pd

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

RESULTS = EXP / "results"
FUSION = RESULTS / "fusion_v6"

CLS = RESULTS / "classifier_mix_v1"
DET = RESULTS / "detector_mix_v1"
ANAT = RESULTS / "anatomy_mix_v1"

REG = EXP / "data/registry_v3"

OUT = FUSION / "unused_rare_zone_candidates"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("FUSION V6 - UNUSED PROXIMAL AND SHAFT CANDIDATES")
print("=" * 90)


def read_csv(path):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        low_memory=False,
        encoding="utf-8-sig"
    )


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def sha256_file(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1048576), b""
        ):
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


def resolve_path(value):

    path = Path(value)

    if path.is_absolute():
        return path

    for base in [EXP, MAIN]:

        candidate = base / path

        if candidate.exists():
            return candidate

    return path


def valid_hash(value):

    value = str(value).strip().lower()

    return (
        len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


# ==================================================
# Verify frozen components.
# ==================================================

prep = read_json(
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")


# ==================================================
# Unified used-image registry.
# ==================================================

used = defaultdict(set)

audit_records = []
errors = []


def add_hashes(frame, hash_column, role, path):

    assert hash_column in frame.columns

    hashes = {
        str(value).strip().lower()

        for value in frame[hash_column]

        if valid_hash(value)
    }

    before = len(used)

    for digest in hashes:

        used[digest].add(role)

    audit_records.append({

        "role": role,

        "path": str(path),

        "rows": len(frame),

        "unique_hashes": len(hashes),

        "invalid_or_missing_hash_rows":

            int(
                (~frame[hash_column].map(valid_hash))
                .sum()
            ),

        "new_unique_hashes":

            len(used) - before
    })

    return len(hashes)


# ==================================================
# 1. Classifier membership.
# ==================================================

print("\nCLASSIFIER MEMBERSHIP")

links_path = (
    CLS / "dataset_links_final"
    / "final_model_dataset_links.csv"
)

links = read_csv(links_path)

print("Registered classifiers:", links.model_id.nunique())

classifier_files = {}

for row in links.itertuples(index=False):

    path = resolve_path(row.csv_path)

    key = (
        str(path),
        str(row.csv_sha256).lower()
    )

    classifier_files.setdefault(
        key, set()
    ).add(
        str(row.split).upper()
    )

print("Unique linked datasets:", len(classifier_files))

for (filename, expected_hash), splits in classifier_files.items():

    path = Path(filename)

    try:

        assert path.exists(), "Missing linked CSV"

        assert valid_hash(expected_hash)

        assert sha256_file(path) == expected_hash

        frame = read_csv(path)

        hash_column = next(

            (
                column

                for column in [
                    "sha256",
                    "image_sha256"
                ]

                if column in frame.columns
            ),

            None
        )

        if hash_column is None:

            image_column = next(

                (
                    column

                    for column in [
                        "image_path",
                        "path",
                        "filepath",
                        "file_path"
                    ]

                    if column in frame.columns
                ),

                None
            )

            assert image_column is not None, (
                "No image hash or path column"
            )

            hashes = []

            for value in frame[image_column]:

                image_path = resolve_path(value)

                if not image_path.exists():

                    errors.append({

                        "role": "CLASSIFIER_IMAGE",

                        "path": str(image_path),

                        "error": "Image path not resolved"
                    })

                    hashes.append("")

                else:

                    hashes.append(
                        sha256_file(image_path)
                    )

            frame["computed_sha256"] = hashes

            hash_column = "computed_sha256"

        add_hashes(

            frame,

            hash_column,

            "CLASSIFIER_" + "_".join(sorted(splits)),

            path
        )

    except Exception as exc:

        errors.append({

            "role": "CLASSIFIER_MEMBERSHIP",

            "path": str(path),

            "error": str(exc)
        })

print("Unique used images so far:", len(used))


# ==================================================
# 2. Detector membership.
# ==================================================

print("\nDETECTOR MEMBERSHIP")

det_path = (
    DET / "dataset_membership"
    / "all_detector_dataset_membership.csv"
)

det = read_csv(det_path)

print("Registered detector datasets:",
      det.dataset_name.nunique())

for split, frame in det.groupby("split"):

    count = add_hashes(

        frame,

        "sha256",

        "DETECTOR_" + str(split).upper(),

        det_path
    )

    print(split, "| unique images:", count)

print("Unique used images so far:", len(used))


# ==================================================
# 3. Anatomy membership.
# ==================================================

print("\nANATOMY MEMBERSHIP")

anat_path = (
    ANAT / "inventory"
    / "dataset_inventory.csv"
)

anat = read_csv(anat_path)

print("Registered anatomy models:", anat.model.nunique())

for split, frame in anat.groupby("split"):

    count = add_hashes(

        frame,

        "image_sha256",

        "ANATOMY_" + str(split).upper(),

        anat_path
    )

    print(split, "| unique images:", count)

print("Unique used images so far:", len(used))


# ==================================================
# 4. Protected tests: metadata only.
# ==================================================

print("\nPROTECTED TEST EXCLUSION")

protected_path = verify(
    prep["protected_test_registry"]
)

protected = read_csv(protected_path)

for test_name, frame in protected.groupby("test_set"):

    count = add_hashes(

        frame,

        "sha256",

        "PROTECTED_" + test_name,

        protected_path
    )

    print(test_name, "| protected images:", count)


# ==================================================
# 5. Historical validation registries.
# ==================================================

print("\nHISTORICAL VALIDATION EXCLUSION")

valid_paths = sorted(

    (DET / "validation_final")
    .glob("*_validation.csv")
)

for path in valid_paths:

    frame = read_csv(path)

    add_hashes(

        frame,

        "sha256",

        "DETECTOR_VALIDATION_HISTORY",

        path
    )

primary_path = verify(
    prep["validation_manifest"]
)

add_hashes(

    read_csv(primary_path),

    "sha256",

    "FUSION_PRIMARY_VALID",

    primary_path
)

extended_path = (

    FUSION / "extended_validation_audit"
)

for path in sorted(extended_path.glob("*.csv")):

    frame = read_csv(path)

    if "sha256" in frame.columns:

        add_hashes(

            frame,

            "sha256",

            "FUSION_EXTENDED_VALID_HISTORY",

            path
        )

print("Unique used images so far:", len(used))


# ==================================================
# 6. Existing manual annotations.
# ==================================================

print("\nEXISTING MANUAL ZONE EXCLUSION")

for folder in [

    "manual_zone_annotations",

    "extended_manual_zone_annotations"
]:

    report = read_json(

        FUSION / folder
        / "manual_zone_annotation_report.json"
    )

    path = verify(report["annotation_file"])

    frame = read_csv(path)

    count = add_hashes(

        frame,

        "sha256",

        "MANUAL_ZONE_" + folder.upper(),

        path
    )

    print(folder, "| images:", count)


# ==================================================
# 7. Master holdout restrictions.
# ==================================================

master_path = REG / "unified_master_registry_v3.csv"

master = read_csv(master_path)

blocked = master[

    master.decision.str.upper().str.contains(
        "BLOCKED", regex=False
    )

    | master.locked_exact.str.lower().isin(
        ["true", "1", "yes"]
    )

    | master.locked_patient_match.str.lower().isin(
        ["true", "1", "yes"]
    )
]

add_hashes(

    blocked,

    "sha256",

    "MASTER_PROTECTED_IDENTITY",

    master_path
)


# ==================================================
# Save full exclusion registry.
# ==================================================

used_frame = pd.DataFrame([

    {

        "sha256": digest,

        "usage_roles": ";".join(sorted(roles)),

        "usage_role_count": len(roles)

    }

    for digest, roles in sorted(used.items())
])

used_path = OUT / "used_image_exclusion_registry.csv"

used_frame.to_csv(

    used_path,

    index=False,

    encoding="utf-8-sig"
)

print("\nUNIFIED EXCLUSION REGISTRY")
print("Unique excluded images:", len(used))


# ==================================================
# 8. Collect existing rare-zone candidates.
# ==================================================

zone_path = (
    REG
    / "fracture_detection_candidates_with_zones_v3.csv"
)

zone = read_csv(zone_path)

first = zone[

    zone.zone.isin([
        "Proximal",
        "Shaft"
    ])

].copy()

first["candidate_zone"] = first.zone

first["candidate_registry"] = "V3_ZONE_CANDIDATES"

first["zone_provenance"] = first.zone_method

extended_bbox_path = (
    REG
    / "fracture_bbox_registry_v3_extended.csv"
)

extended_bbox = read_csv(extended_bbox_path)

second = extended_bbox[

    extended_bbox.anatomical_zone.isin([
        "Proximal",
        "Shaft"
    ])

].copy()

second["candidate_zone"] = second.anatomical_zone

second["candidate_registry"] = "V3_EXTENDED_BBOX"

second["zone_provenance"] = second.zone_evidence

candidates = pd.concat(

    [first, second],

    ignore_index=True,

    sort=False
).fillna("")

assert candidates.sha256.map(valid_hash).all()

candidates["sha256"] = (

    candidates.sha256.str.strip().str.lower()
)

print("\nRAW RARE ZONE CANDIDATES")

print(

    pd.crosstab(

        candidates.candidate_registry,

        candidates.candidate_zone

    ).to_string()
)


# ==================================================
# 9. Resolve duplicate registry entries.
#
# Conflicting zone labels remain unresolved.
# ==================================================

records = []

for digest, frame in candidates.groupby("sha256"):

    zones = sorted(
        set(frame.candidate_zone)
    )

    row = frame.iloc[0].to_dict()

    row["candidate_zone"] = (

        zones[0]

        if len(zones) == 1

        else "Conflict"
    )

    row["all_candidate_zones"] = ";".join(zones)

    row["all_candidate_registries"] = ";".join(

        sorted(set(frame.candidate_registry))
    )

    row["registry_entries"] = len(frame)

    row["previously_used"] = digest in used

    row["usage_roles"] = ";".join(

        sorted(used.get(digest, set()))
    )

    records.append(row)

unique = pd.DataFrame(records)

print("\nUNIQUE RARE ZONE CANDIDATES")

print(

    unique.candidate_zone
    .value_counts().to_string()
)


# ==================================================
# 10. Filter known used images.
# ==================================================

unused = unique[

    ~unique.previously_used

    & unique.candidate_zone.isin([
        "Proximal",
        "Shaft"
    ])

].copy()

# These are preliminary candidates, not approved
# independent evaluation cases.

unused["manual_zone_verified"] = False

unused["patient_overlap_audited"] = False

unused["visual_duplicate_audited"] = False

unused["approved_for_evaluation"] = False

unused["candidate_image_exists"] = (

    unused.image_path.map(

        lambda value:
            bool(value)
            and resolve_path(value).is_file()
    )
)

unused["candidate_bbox_exists"] = (

    unused.label_path.map(

        lambda value:
            bool(value)
            and resolve_path(value).is_file()
    )
)

print("\nKNOWN USED / PRELIMINARY UNUSED")

print(

    pd.crosstab(

        unique.candidate_zone,

        unique.previously_used

    ).to_string()
)

print("\nPRELIMINARY UNUSED RARE ZONES")

print(

    unused.candidate_zone
    .value_counts().to_string()
)

print("\nPRELIMINARY UNUSED BY ANNOTATION SOURCE")

if len(unused):

    print(

        pd.crosstab(

            unused.annotation_source,

            unused.candidate_zone

        ).to_string()
    )

    print("\nPRELIMINARY UNUSED BY ZONE PROVENANCE")

    print(

        pd.crosstab(

            unused.zone_provenance,

            unused.candidate_zone

        ).to_string()
    )

print("\nCANDIDATE FILE COVERAGE")

print(

    "Existing image files:",

    int(unused.candidate_image_exists.eq(True).sum())
)

print(

    "Existing BBox files:",

    int(unused.candidate_bbox_exists.eq(True).sum())
)


# ==================================================
# 11. Save audit.
# ==================================================

unique_path = OUT / "all_unique_rare_zone_candidates.csv"

unused_path = OUT / "preliminary_unused_rare_zones.csv"

audit_path = OUT / "exclusion_source_audit.csv"

errors_path = OUT / "exclusion_read_errors.csv"

unique.to_csv(
    unique_path,
    index=False,
    encoding="utf-8-sig"
)

unused.to_csv(
    unused_path,
    index=False,
    encoding="utf-8-sig"
)

audit_df = pd.DataFrame(audit_records)

audit_df.to_csv(
    audit_path,
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(

    errors,

    columns=[
        "role",
        "path",
        "error"
    ]

).to_csv(

    errors_path,

    index=False,

    encoding="utf-8-sig"
)

invalid_hash_rows = int(

    audit_df.invalid_or_missing_hash_rows.sum()
)

print("\nEXCLUSION COVERAGE ISSUES")

print("Read errors:", len(errors))
print("Invalid or missing hash rows:", invalid_hash_rows)

for error in errors[:10]:

    print(
        error["role"],
        "|",
        error["path"],
        "|",
        error["error"]
    )


report = {

    "status":

        "PRELIMINARY_UNUSED_RARE_ZONE_DISCOVERY_COMPLETE",

    "registered_classifiers":

        int(links.model_id.nunique()),

    "registered_detector_datasets":

        int(det.dataset_name.nunique()),

    "registered_anatomy_models":

        int(anat.model.nunique()),

    "unique_excluded_images":

        len(used),

    "unique_rare_zone_candidates":

        len(unique),

    "preliminary_unused_proximal":

        int(
            unused.candidate_zone.eq("Proximal").sum()
        ),

    "preliminary_unused_shaft":

        int(
            unused.candidate_zone.eq("Shaft").sum()
        ),

    "preliminary_unused_total":

        len(unused),

    "exclusion_read_errors":

        len(errors),

    "invalid_or_missing_hash_rows":

        invalid_hash_rows,

    "listed_membership_hash_coverage_complete":

        len(errors) == 0 and invalid_hash_rows == 0,

    "complete_historical_usage_verified": False,

    "patient_overlap_audited": False,

    "visual_duplicate_audited": False,

    "new_candidates_approved": 0,

    "model_predictions_generated": False,

    "model_weights_modified": False,

    "protected_test_metadata_used_for_exclusion": True,

    "protected_test_image_content_inspected": False,

    "used_registry":

        entry(used_path),

    "all_candidates":

        entry(unique_path),

    "unused_candidates":

        entry(unused_path),

    "exclusion_audit":

        entry(audit_path),

    "errors":

        entry(errors_path)
}

(OUT / "unused_rare_zone_discovery_report.json").write_text(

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


