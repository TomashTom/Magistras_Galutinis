import json
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/detector_mix_v1"
OUT = ROOT / "bonefract_patient_provenance"

OUT.mkdir(parents=True, exist_ok=True)

overlaps = pd.read_csv(
    ROOT / "patient_conflict_audit/modern_detector_patient_overlaps.csv",
    dtype=str
).fillna("")

membership = pd.read_csv(
    ROOT / "annotation_registry/detector_membership_with_reviewed_annotations.csv",
    dtype=str
).fillna("")

target_hashes = set(overlaps.detector_sha256)

target_patients = {
    x.split(":")[-1].lower()
    for x in overlaps.matched_patient
}

print("=" * 80)
print("BONEFRACT - PATIENT PROVENANCE AUDIT")
print("=" * 80)

print("\nTARGET IMAGES:", len(target_hashes))
print("TARGET PATIENT TOKENS:", len(target_patients))

# Locate source manifests.

candidates = []

for base in [
    EXP / "data",
    EXP / "results",
    MAIN / "data"
]:

    if not base.exists():
        continue

    for path in base.rglob("*.csv"):

        relative = str(
            path.relative_to(base)
        ).lower()

        if "bonefract" not in relative:
            continue

        candidates.append(path.resolve())

candidates = sorted(set(candidates))

inventory = []
evidence = []

for path in candidates:

    try:

        df = pd.read_csv(
            path,
            dtype=str,
            low_memory=False
        ).fillna("")

    except Exception as exc:

        inventory.append({
            "path": str(path),
            "status": "READ_ERROR",
            "error": str(exc)
        })

        continue

    columns = list(df.columns)

    identity_columns = [
        c for c in columns
        if any(
            x in c.lower()
            for x in [
                "sha", "patient", "source",
                "original", "image", "path",
                "group", "origin"
            ]
        )
        and not any(
            x in c.lower()
            for x in [
                "prediction", "probability",
                "confidence", "score", "label"
            ]
        )
    ]

    inventory.append({
        "path": str(path),
        "rows": len(df),
        "columns": ";".join(columns),
        "identity_columns": ";".join(identity_columns),
        "status": "READ"
    })

    mask = pd.Series(
        False,
        index=df.index
    )

    for col in identity_columns:

        values = df[col].astype(str).str.lower()

        mask |= values.isin(target_hashes)

        for patient in target_patients:

            mask |= values.str.contains(
                patient,
                regex=False
            )

    for idx, row in df.loc[
        mask, identity_columns
    ].iterrows():

        evidence.append({
            "manifest": str(path),
            "row_index": int(idx),
            "identity_metadata": json.dumps(
                row.to_dict(),
                ensure_ascii=False
            )
        })

inventory = pd.DataFrame(inventory)

inventory.to_csv(
    OUT / "bonefract_manifest_inventory.csv",
    index=False,
    encoding="utf-8-sig"
)

evidence = pd.DataFrame(
    evidence,
    columns=[
        "manifest",
        "row_index",
        "identity_metadata"
    ]
)

evidence.to_csv(
    OUT / "bonefract_patient_evidence.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nBONEFRACT MANIFESTS")

if len(inventory):

    print(
        inventory[[
            "path",
            "status"
        ]].to_string(index=False)
    )

print("\nMATCHING MANIFEST EVIDENCE")

if len(evidence):

    summary = evidence.groupby(
        "manifest"
    ).size().rename("matched_rows")

    print(summary.to_string())

    print("\nMETADATA EXAMPLES")

    for row in evidence.head(15).itertuples(
        index=False
    ):

        print(
            "\nMANIFEST:",
            Path(row.manifest).name
        )

        print(row.identity_metadata)

else:

    print("No matching source metadata found.")

# Preserve existing dataset evidence.

selected = membership[
    membership.sha256.isin(target_hashes)
][[
    "sha256",
    "dataset_name",
    "split",
    "source",
    "patient_id",
    "original_image_reference",
    "image_path"
]].drop_duplicates()

selected.to_csv(
    OUT / "target_detector_memberships.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nTARGET SOURCE COVERAGE")

print(
    selected.groupby([
        "source",
        "dataset_name",
        "split"
    ]).size().rename("memberships").to_string()
)

report = {
    "status": "BONEFRACT_PROVENANCE_EVIDENCE_COLLECTED",
    "target_images": len(target_hashes),
    "target_patient_tokens": len(target_patients),
    "bonefract_csv_files_found": len(candidates),
    "matching_metadata_rows": len(evidence),
    "patient_namespace_conflict_suspected": True,
    "patient_namespace_conflict_confirmed": False,
    "patient_conflicts_resolved": False,
    "test_datasets_modified": False,
    "new_image_files_opened": False,
    "new_training_performed": False,
    "new_inference_performed": False
}

(OUT / "provenance_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)
