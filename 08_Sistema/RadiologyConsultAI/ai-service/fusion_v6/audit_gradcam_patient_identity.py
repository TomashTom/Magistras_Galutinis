import json
import re
import hashlib

from pathlib import Path
from collections import defaultdict

import pandas as pd

EXP = Path(__file__).resolve().parent

CLS = EXP / "results/classifier_mix_v1"
DET = EXP / "results/detector_mix_v1"
GRAD = EXP / "results/gradcam_mix_v1"

PRE = GRAD / "validation_audit"

OUT = GRAD / "patient_identity_audit"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("GRAD-CAM MIX - PATIENT AND IDENTITY AUDIT")
print("=" * 90)


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(block)

    return h.hexdigest()


def clean(value):

    if pd.isna(value):
        return ""

    value = str(value).strip()

    if value.lower() in {
        "", "nan", "none", "null",
        "unknown", "na", "n/a"
    }:
        return ""

    return value


def split_tokens(value):

    value = clean(value)

    if not value:
        return set()

    return {

        x.strip().lower()

        for x in re.split(
            r"[;|,]",
            value
        )

        if clean(x)
    }


def normalize_patient(value, source=""):

    value = clean(value).lower()

    source = clean(source).lower()

    if not value:
        return None

    if value in {
        "unknown",
        "none",
        "nan"
    }:
        return None

    if value.startswith((
        "unknown:",
        "sha:",
        "sha256:",
        "image:",
        "singleton:",
        "unknown_",
        "sha_",
        "image_"
    )):
        return None

    if re.fullmatch(
        r"[0-9a-f]{64}",
        value
    ):
        return None

    # Preserve source-qualified patient identities.

    if ":" in value:

        prefix, patient = value.split(
            ":", 1
        )

        if prefix == "mura":

            match = re.fullmatch(
                r"patient[_-]?(\d+)",
                patient
            )

            if match:

                return (
                    f"mura:patient{int(match.group(1)):05d}"
                )

        return value

    # Avoid automatically treating a patient number
    # from another source as a MURA patient.

    if source == "mura":

        match = re.fullmatch(
            r"patient[_-]?(\d+)",
            value
        )

        if match:

            return (
                f"mura:patient{int(match.group(1)):05d}"
            )

    if source and re.fullmatch(
        r"patient[_-]?\d+",
        value
    ):

        return f"{source}:{value}"

    # Unqualified identifiers are kept separately.
    # Their semantic equivalence is not assumed.

    return f"unqualified:{value}"


# ==================================================
# Verify previous audit.
# ==================================================

preliminary = read_json(
    PRE / "preliminary_validation_audit_report.json"
)

assert preliminary["status"] == (
    "GRADCAM_PRELIMINARY_VALIDATION_AUDIT_COMPLETE"
)

assert preliminary["exact_hash_audit_complete"]

inventory = pd.read_csv(
    CLS / "inventory/classifier_model_inventory.csv"
)

assert len(inventory) == 37

config = read_json(
    CLS / "final_component/classifier_mix_config.json"
)

groups = {

    "ALL_37":
        inventory.model_id.tolist(),

    "MODERN_20":

        inventory.loc[
            inventory.group.isin(["V4", "V5"]),
            "model_id"
        ].tolist(),

    "MIX_B_8":
        config["methods"]["MIX_B"]["models"],

    "V4_10":

        inventory.loc[
            inventory.group.eq("V4"),
            "model_id"
        ].tolist(),

    "V5_10":

        inventory.loc[
            inventory.group.eq("V5"),
            "model_id"
        ].tolist(),

    "DENSENET_25":

        inventory.loc[
            inventory.architecture.eq("DenseNet161"),
            "model_id"
        ].tolist(),

    "HETEROGENEOUS_12":

        inventory.loc[
            inventory.architecture.ne("DenseNet161"),
            "model_id"
        ].tolist()
}


# ==================================================
# Existing verified image identity registry.
# ==================================================

identity_path = (

    DET / "duplicate_decisions_final"
    / "final_detector_identity_registry.csv"
)

identity = pd.read_csv(
    identity_path,
    dtype={"sha256": str}
)

assert identity.sha256.is_unique

identity_lookup = identity.set_index(
    "sha256"
).to_dict("index")

known_identities = {}

patient_map = defaultdict(set)

for row in identity.itertuples(index=False):

    digest = row.sha256

    visual_identity = clean(
        row.image_identity
    )

    if visual_identity:

        known_identities[digest] = (
            visual_identity
        )

    for token in split_tokens(row.patients):

        patient = normalize_patient(token)

        if patient:

            patient_map[digest].add(patient)

print("Identity registry images:", len(identity))

print(
    "Images with registry patient tokens:",
    sum(bool(v) for v in patient_map.values())
)


# ==================================================
# Load verified classifier TRAIN and VALID metadata.
# ==================================================

links = pd.read_csv(

    CLS / "dataset_links_final"
    / "final_model_dataset_links.csv"
)

assert set(links.model_id) == (
    set(inventory.model_id)
)

datasets = {}

train_hashes = defaultdict(set)
own_valid_hashes = defaultdict(set)

metadata_records = []

patient_fields = [

    "patients",

    "patient_id",

    "patient_group",

    "mura_patient_id"
]

for row in links.itertuples(index=False):

    path = Path(row.csv_path)

    if not path.is_absolute():
        path = EXP / path

    path = path.resolve()

    assert path.is_file()

    key = str(path)

    if key not in datasets:

        assert sha256_file(path) == (
            row.csv_sha256
        )

        frame = pd.read_csv(
            path,
            dtype={"sha256": str}
        )

        assert frame.sha256.notna().all()

        frame["sha256"] = (
            frame.sha256.str.lower()
        )

        hashes = set(frame.sha256)

        fields = [

            c for c in patient_fields

            if c in frame.columns
        ]

        manifest_patients = set()

        for item in frame.to_dict("records"):

            digest = item["sha256"]

            source = (

                clean(item.get("source"))

                or clean(
                    item.get("canonical_source")
                )
            )

            for field in fields:

                for token in split_tokens(
                    item.get(field)
                ):

                    patient = normalize_patient(
                        token,
                        source
                    )

                    if patient:

                        patient_map[digest].add(
                            patient
                        )

                        manifest_patients.add(
                            patient
                        )

        datasets[key] = {

            "sha256": sha256_file(path),

            "hashes": hashes,

            "rows": len(frame)
        }

        metadata_records.append({

            "path": key,

            "images": len(hashes),

            "rows": len(frame),

            "patient_fields":
                ";".join(fields),

            "patient_tokens":
                len(manifest_patients)
        })

    cached = datasets[key]

    assert cached["sha256"] == (
        row.csv_sha256
    )

    split = str(row.split).upper()

    if split == "TRAIN":

        train_hashes[row.model_id].update(
            cached["hashes"]
        )

    elif split in {"VALID", "VAL"}:

        own_valid_hashes[row.model_id].update(
            cached["hashes"]
        )

pd.DataFrame(metadata_records).to_csv(

    OUT / "manifest_patient_metadata.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nClassifier manifests:", len(datasets))

print(
    "Images with combined patient metadata:",
    sum(bool(v) for v in patient_map.values())
)


# ==================================================
# Protected test metadata.
# ==================================================

protected = pd.read_csv(

    CLS / "optimization_validation"
    / "protected_test_identities.csv",

    dtype={"sha256": str}
)

protected_sha = set(
    protected.sha256.str.lower()
)

assert len(protected_sha) == 1083

protected_identities = set()

protected_patients = set()

for row in protected.to_dict("records"):

    digest = row["sha256"]

    image_identity = clean(
        row.get("image_identity")
    )

    if image_identity:

        protected_identities.add(
            image_identity
        )

    if digest in known_identities:

        protected_identities.add(
            known_identities[digest]
        )

    for token in split_tokens(
        row.get("patients")
    ):

        patient = normalize_patient(token)

        if patient:

            patient_map[digest].add(patient)

    protected_patients.update(
        patient_map[digest]
    )

print("\nProtected test images:", len(protected_sha))

print(
    "Protected image identities:",
    len(protected_identities)
)

print(
    "Protected patient tokens:",
    len(protected_patients)
)


# ==================================================
# Derive group-specific TRAIN identities.
# ==================================================

group_reference = {}

for group_name, members in groups.items():

    train = set().union(

        *[

            train_hashes[model_id]

            for model_id in members
        ]
    )

    own_valid = set().union(

        *[

            own_valid_hashes[model_id]

            for model_id in members
        ]
    )

    train_identities = {

        known_identities[digest]

        for digest in train

        if digest in known_identities
    }

    train_patients = set().union(

        *[

            patient_map.get(digest, set())

            for digest in train
        ]
    )

    group_reference[group_name] = {

        "train": train,

        "own_valid": own_valid,

        "train_identities":
            train_identities,

        "train_patients":
            train_patients
    }

print("\nTRAIN REFERENCE COVERAGE")

for name, ref in group_reference.items():

    print(

        f"{name:<22}"

        f" | TRAIN={len(ref['train']):>5}"

        f" | identities={len(ref['train_identities']):>5}"

        f" | patient tokens={len(ref['train_patients']):>5}"
    )


# ==================================================
# Previously eligible exact-hash cases.
# ==================================================

cases = pd.read_csv(

    PRE / "preliminary_eligible_cases.csv",

    dtype={"sha256": str}
)

assert len(cases) == (
    preliminary["eligible_case_records"]
)

assert not (
    set(cases.sha256) & protected_sha
)

records = []

for row in cases.to_dict("records"):

    digest = row["sha256"]

    group_name = row["classifier_group"]

    ref = group_reference[group_name]

    image_identity = known_identities.get(
        digest,
        ""
    )

    patients = patient_map.get(
        digest,
        set()
    )

    train_exact = (
        digest in ref["train"]
    )

    train_identity = bool(

        image_identity

        and image_identity in
        ref["train_identities"]
    )

    train_patient_matches = (

        patients

        & ref["train_patients"]
    )

    protected_identity = bool(

        image_identity

        and image_identity in
        protected_identities
    )

    protected_patient_matches = (

        patients

        & protected_patients
    )

    reasons = []

    if train_exact:

        reasons.append(
            "CLASSIFIER_TRAIN_EXACT"
        )

    if train_identity:

        reasons.append(
            "CLASSIFIER_TRAIN_IDENTITY"
        )

    if train_patient_matches:

        reasons.append(
            "CLASSIFIER_TRAIN_PATIENT"
        )

    if protected_identity:

        reasons.append(
            "PROTECTED_TEST_IDENTITY"
        )

    if protected_patient_matches:

        reasons.append(
            "PROTECTED_TEST_PATIENT"
        )

    eligible = not reasons

    records.append({

        **row,

        "image_identity":
            image_identity,

        "patient_tokens":

            ";".join(sorted(patients)),

        "patient_metadata_available":

            bool(patients),

        "classifier_train_exact":
            train_exact,

        "classifier_train_identity":
            train_identity,

        "classifier_train_patient":

            bool(train_patient_matches),

        "train_patient_matches":

            ";".join(
                sorted(train_patient_matches)
            ),

        "protected_identity":
            protected_identity,

        "protected_patient":

            bool(protected_patient_matches),

        "protected_patient_matches":

            ";".join(
                sorted(protected_patient_matches)
            ),

        "eligible_after_identity_audit":
            eligible,

        "exclusion_reasons":

            ";".join(reasons)
    })

audit = pd.DataFrame(records)

audit.to_csv(

    OUT / "all_patient_identity_checks.csv",

    index=False,

    encoding="utf-8-sig"
)

clean_cases = audit[

    audit.eligible_after_identity_audit

].copy()

clean_cases.to_csv(

    OUT / "eligible_after_patient_identity.csv",

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# Summarize eligible groups.
# ==================================================

summary_records = []

for (det_group, cls_group), frame in (

    audit.groupby([

        "detector_group",

        "classifier_group"
    ])
):

    eligible = frame[

        frame.eligible_after_identity_audit
    ]

    known = eligible[

        eligible.patient_metadata_available
    ]

    summary_records.append({

        "detector_group": det_group,

        "classifier_group": cls_group,

        "before": len(frame),

        "positive_before":
            int(frame.label.sum()),

        "train_identity_overlap":
            int(frame.classifier_train_identity.sum()),

        "train_patient_overlap":
            int(frame.classifier_train_patient.sum()),

        "protected_identity_overlap":
            int(frame.protected_identity.sum()),

        "protected_patient_overlap":
            int(frame.protected_patient.sum()),

        "excluded":
            len(frame) - len(eligible),

        "eligible":
            len(eligible),

        "positive":
            int(eligible.label.sum()),

        "negative":
            int(eligible.label.eq(0).sum()),

        "known_patient":
            len(known),

        "unknown_patient":
            len(eligible) - len(known),

        "known_patient_positive":
            int(known.label.sum())
    })

summary = pd.DataFrame(
    summary_records
)

summary.to_csv(

    OUT / "patient_identity_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nPATIENT AND IDENTITY AUDIT SUMMARY")

print(

    summary[[

        "detector_group",

        "classifier_group",

        "before",

        "excluded",

        "eligible",

        "positive",

        "negative",

        "known_patient",

        "unknown_patient"

    ]].to_string(index=False)
)


# ==================================================
# Proposed main research cohorts.
# ==================================================

PROPOSED = {

    "ALL_MODELS":

        (

            "MODERN_24_ANATOMY_CLEAN_154",

            "ALL_37"
        ),

    "MODERN_COMMON":

        (

            "MODERN_24_ANATOMY_CLEAN_154",

            "MODERN_20"
        ),

    "V4_EXTENDED":

        (

            "V4_12_ANATOMY_CLEAN_552",

            "V4_10"
        ),

    "V5_EXTENDED":

        (

            "V5_12_ANATOMY_CLEAN_518",

            "V5_10"
        ),

    "FUSION_COMMON":

        (

            "MODERN_24_ANATOMY_CLEAN_154",

            "MIX_B_8"
        )
}

cohorts = {}

cohort_sets = {}

for name, (det_group, cls_group) in (

    PROPOSED.items()
):

    frame = clean_cases[

        clean_cases.detector_group.eq(
            det_group
        )

        & clean_cases.classifier_group.eq(
            cls_group
        )

    ].copy()

    assert frame.sha256.is_unique

    path = OUT / f"{name}_candidate.csv"

    frame.to_csv(

        path,

        index=False,

        encoding="utf-8-sig"
    )

    cohort_sets[name] = set(frame.sha256)

    cohorts[name] = {

        "images": len(frame),

        "positive":
            int(frame.label.sum()),

        "negative":
            int(frame.label.eq(0).sum()),

        "known_patient":

            int(
                frame.patient_metadata_available.sum()
            ),

        "path": str(path),

        "sha256": sha256_file(path)
    }

print("\nPROPOSED RESEARCH COHORTS")

for name, cfg in cohorts.items():

    print(

        f"{name:<20}"

        f" | images={cfg['images']:>4}"

        f" | positive={cfg['positive']:>4}"

        f" | negative={cfg['negative']:>4}"

        f" | known patient={cfg['known_patient']:>4}"
    )


# ==================================================
# Check relationships between cohorts.
# ==================================================

overlap_records = []

for name_a, set_a in cohort_sets.items():

    for name_b, set_b in cohort_sets.items():

        overlap_records.append({

            "cohort_a": name_a,

            "cohort_b": name_b,

            "common_images":
                len(set_a & set_b)
        })

overlap = pd.DataFrame(
    overlap_records
)

overlap.to_csv(

    OUT / "cohort_overlap.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nCOHORT OVERLAP MATRIX")

print(

    overlap.pivot(

        index="cohort_a",

        columns="cohort_b",

        values="common_images"

    ).to_string()
)


# ==================================================
# Preserve specific exclusions for review.
# ==================================================

excluded = audit[

    ~audit.eligible_after_identity_audit
]

excluded.to_csv(

    OUT / "excluded_patient_identity_cases.csv",

    index=False,

    encoding="utf-8-sig"
)

primary_excluded = excluded[

    excluded.detector_group.eq(
        "MODERN_24_ANATOMY_CLEAN_154"
    )

    & excluded.classifier_group.eq(
        "MODERN_20"
    )
]

print("\nMODERN COMMON EXCLUSIONS")

if len(primary_excluded):

    print(

        primary_excluded[[

            "sha256",

            "source",

            "label",

            "exclusion_reasons"

        ]].to_string(index=False)
    )

else:

    print("None")


# ==================================================
# Report known metadata limitations.
# ==================================================

report = {

    "status":

        "GRADCAM_KNOWN_PATIENT_IDENTITY_AUDIT_COMPLETE",

    "classifier_models":
        len(inventory),

    "classifier_manifests":
        len(datasets),

    "protected_unique_images":
        len(protected_sha),

    "audited_case_records":
        len(audit),

    "eligible_case_records":
        len(clean_cases),

    "excluded_case_records":
        len(excluded),

    "cohorts": cohorts,

    "exact_sha256_audit_complete": True,

    "known_identity_overlap_audit_complete":
        True,

    "available_patient_token_audit_complete":
        True,

    "new_visual_duplicate_search_performed":
        False,

    "full_visual_independence_established":
        False,

    "full_patient_independence_established":
        False,

    "patient_token_semantic_equivalence_verified":
        False,

    "validation_final_frozen":
        False,

    "image_pixels_opened":
        False,

    "test_images_used":
        False,

    "new_model_training":
        False,

    "model_weights_modified":
        False
}

(OUT / "patient_identity_audit_report.json").write_text(

    json.dumps(
        report,
        indent=2
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(
    json.dumps(report, indent=2)
)

print("\nRESULTS:", OUT)

