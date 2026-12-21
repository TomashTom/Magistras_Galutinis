import json
import re
import hashlib

from pathlib import Path
from collections import defaultdict
from itertools import combinations

import pandas as pd

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/classifier_mix_v1"
VALID = ROOT / "validation_final"
INF = ROOT / "inference_corrected"
OUT = ROOT / "optimization_validation"

OUT.mkdir(parents=True, exist_ok=True)

TEST_PATHS = {
    "TEST50":
        EXP / "results/anatomy_test50_final_selection/"
              "test50_selected_candidates.csv",

    "TEST212":
        EXP / "data/splits/locked_test_212/"
              "locked_test_212.csv",

    "TEST400":
        EXP / "results/classification_test400_LOCKED_v1/"
              "TEST400_LOCKED.csv",

    "TEST515":
        EXP / "data/splits/classification_v5_mixed_v2/"
              "test.csv"
}

EXPECTED = {
    "TEST50": 50,
    "TEST212": 212,
    "TEST400": 400,
    "TEST515": 515
}


def sha(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024**2), b""
        ):
            h.update(block)

    return h.hexdigest()


def clean(value):

    if pd.isna(value):
        return ""

    return str(value).strip()


def tokens(value):

    return {
        x.strip().lower()
        for x in clean(value).split(";")
        if x.strip()
    }


def normalize_source(source):

    s = clean(source).lower()

    if "mura" in s:
        return "mura"

    if "bonefract" in s:
        return "bonefract"

    if "pedia" in s:
        return "pediashf"

    if "mendeley" in s:
        return "mendeley"

    if "fracatlas" in s:
        return "fracatlas"

    return s or "unknown"


def normalize_patient(value, source):

    value = clean(value).lower()

    if not value:
        return ""

    if value in {
        "none", "nan", "null", "unknown",
        "n/a", "na"
    }:
        return ""

    if value.startswith((
        "unknown_", "unknown:",
        "unknown-", "sha256", "sha_"
    )):
        return ""

    if ":" in value:

        prefix, patient = value.split(":", 1)

        prefix = normalize_source(prefix)
        patient = patient.strip()

        if not patient or patient.startswith("unknown"):
            return ""

        return f"{prefix}:{patient}"

    if source == "unknown":
        return ""

    return f"{source}:{value}"


print("=" * 80)
print("CLASSIFIER MIX - PROTECTED OPTIMIZATION VALIDATION")
print("=" * 80)

# ==================================================
# Verify frozen validation and prediction registries
# ==================================================

lock_path = VALID / "_FROZEN.json"

lock = json.loads(
    lock_path.read_text(encoding="utf-8-sig")
)

inference = json.loads(
    (INF / "inference_summary.json")
    .read_text(encoding="utf-8-sig")
)

assert lock["status"] == "FROZEN"

assert sha(lock_path) == (
    inference["validation_lock_sha256"]
)

assert sha(
    INF / "all_classifier_predictions.csv"
) == inference["prediction_registry_sha256"]

links_path = (
    ROOT / "dataset_links_final/"
    "final_model_dataset_links.csv"
)

assert sha(links_path) == lock["dataset_links_sha256"]

links = pd.read_csv(links_path)

group_path = (
    ROOT / "valid_candidates/model_groups.json"
)

assert sha(group_path) == lock["model_groups_sha256"]

groups = json.loads(
    group_path.read_text(encoding="utf-8-sig")
)

identity = pd.read_csv(
    VALID / "final_image_identity_map.csv",
    dtype=str
).fillna("")

assert identity.sha256.is_unique

image_identity = dict(zip(
    identity.sha256,
    identity.image_identity
))

patient_by_sha = {
    row.sha256: tokens(row.patients)
    for row in identity.itertuples(index=False)
}

component_patients = defaultdict(set)

for row in identity.itertuples(index=False):

    component_patients[
        row.image_identity
    ].update(tokens(row.patients))


# ==================================================
# Read protected TEST identities only.
# No labels or prediction values are loaded.
# ==================================================

protected_sets = {}
protected_metadata = []
manifest_records = []

for name, path in TEST_PATHS.items():

    header = pd.read_csv(path, nrows=0)

    allowed = [
        c for c in [
            "sha256",
            "patient_id",
            "patient_group",
            "mura_patient_id",
            "source",
            "source_ref",
            "image_path"
        ]
        if c in header.columns
    ]

    df = pd.read_csv(
        path,
        usecols=allowed,
        dtype=str,
        low_memory=False
    ).fillna("")

    assert len(df) == EXPECTED[name]

    df["sha256"] = (
        df.sha256.str.strip().str.lower()
    )

    assert df.sha256.str.fullmatch(
        r"[0-9a-f]{64}"
    ).all()

    assert df.sha256.is_unique

    hashes = set(df.sha256)

    identities = {
        image_identity.get(h, h)
        for h in hashes
    }

    patients = set()
    known_images = 0

    for row in df.to_dict("records"):

        digest = row["sha256"]

        source = normalize_source(
            row.get("source", "")
        )

        if name == "TEST400":
            source = "bonefract"

        case_patients = set(
            patient_by_sha.get(digest, set())
        )

        for col in [
            "patient_id",
            "patient_group",
            "mura_patient_id"
        ]:

            patient_source = (
                "mura"
                if col == "mura_patient_id"
                else source
            )

            patient = normalize_patient(
                row.get(col, ""),
                patient_source
            )

            if patient:
                case_patients.add(patient)

        # Recover MURA IDs from existing path metadata.

        ref = (
            clean(row.get("source_ref", ""))
            + " "
            + clean(row.get("image_path", ""))
        ).lower().replace("\\", "/")

        if "mura" in ref:

            match = re.search(
                r"(?:^|/)(patient\d+)(?:/|$)",
                ref
            )

            if match:

                case_patients.add(
                    "mura:" + match.group(1)
                )

        key = image_identity.get(digest, digest)

        case_patients.update(
            component_patients.get(key, set())
        )

        patients.update(case_patients)

        known_images += int(bool(case_patients))

        protected_metadata.append({
            "test_set": name,
            "sha256": digest,
            "image_identity": key,
            "patients": ";".join(
                sorted(case_patients)
            ),
            "patient_known": bool(case_patients)
        })

    protected_sets[name] = {
        "hashes": hashes,
        "identities": identities,
        "patients": patients
    }

    manifest_records.append({
        "test_set": name,
        "manifest_sha256": sha(path),
        "images": len(hashes),
        "known_patient_images": known_images,
        "unknown_patient_images":
            len(hashes) - known_images
    })

print("\nPROTECTED TEST SETS")

print(
    pd.DataFrame(manifest_records)
    .drop(columns="manifest_sha256")
    .to_string(index=False)
)

print("\nCROSS-TEST EXACT OVERLAPS")

for a, b in combinations(protected_sets, 2):

    overlap = len(
        protected_sets[a]["hashes"]
        & protected_sets[b]["hashes"]
    )

    print(f"{a} vs {b}: {overlap}")


all_protected_hashes = set().union(
    *(v["hashes"] for v in protected_sets.values())
)

all_protected_identities = set().union(
    *(v["identities"] for v in protected_sets.values())
)

all_protected_patients = set().union(
    *(v["patients"] for v in protected_sets.values())
)

pd.DataFrame(protected_metadata).to_csv(
    OUT / "protected_test_identities.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Filter frozen validation groups.
# ==================================================

summary = []
exclusions = []
saved = []

for entry in lock["manifests"]:

    group = entry["group"]

    path = Path(entry["path"])

    assert sha(path) == entry["sha256"]

    frame = pd.read_csv(
        path,
        dtype={"sha256": str}
    ).fillna("")

    retained = []

    for row in frame.to_dict("records"):

        digest = row["sha256"]
        key = row["image_identity"]

        patients = tokens(row["patients"])

        reasons = []
        affected_tests = set()

        for name, info in protected_sets.items():

            if digest in info["hashes"]:

                reasons.append(
                    "TEST_EXACT_SHA256"
                )

                affected_tests.add(name)

            if key in info["identities"]:

                reasons.append(
                    "TEST_DUPLICATE_IDENTITY"
                )

                affected_tests.add(name)

            if patients & info["patients"]:

                reasons.append(
                    "TEST_KNOWN_PATIENT"
                )

                affected_tests.add(name)

        if reasons:

            exclusions.append({
                "group": group,
                "sha256": digest,
                "reasons": ";".join(
                    sorted(set(reasons))
                ),
                "affected_test_sets": ";".join(
                    sorted(affected_tests)
                )
            })

        else:

            retained.append(row)

    result = pd.DataFrame(
        retained, columns=frame.columns
    )

    assert result.sha256.is_unique
    assert result.image_identity.is_unique

    assert not (
        set(result.sha256)
        & all_protected_hashes
    )

    assert not (
        set(result.image_identity)
        & all_protected_identities
    )

    for value in result.patients:

        assert not (
            tokens(value)
            & all_protected_patients
        )

    output = (
        OUT / f"{group}_optimization.csv"
    )

    result.to_csv(
        output,
        index=False,
        encoding="utf-8-sig"
    )

    known = sum(
        bool(tokens(v))
        for v in result.patients
    )

    known_patients = set()

    for value in result.patients:
        known_patients.update(tokens(value))

    positive = int(
        (result.label == 1).sum()
    )

    negative = int(
        (result.label == 0).sum()
    )

    saved.append({
        "group": group,
        "path": str(output),
        "sha256": sha(output),
        "images": len(result),
        "models": groups[group]
    })

    summary.append({
        "group": group,
        "models": len(groups[group]),
        "before": len(frame),
        "excluded": len(frame) - len(result),
        "optimization_images": len(result),
        "positive": positive,
        "negative": negative,
        "known_patient_images": known,
        "unknown_patient_images":
            len(result) - known,
        "unique_known_patients":
            len(known_patients),
        "both_classes_present":
            positive > 0 and negative > 0
    })


summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "optimization_validation_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    exclusions,
    columns=[
        "group",
        "sha256",
        "reasons",
        "affected_test_sets"
    ]
).to_csv(
    OUT / "excluded_test_related_cases.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Model-specific TEST eligibility.
# ==================================================

dataset_cache = {}
eligibility = []

for row in links.itertuples(index=False):

    if row.csv_sha256 not in dataset_cache:

        path = Path(row.csv_path)

        assert sha(path) == row.csv_sha256

        df = pd.read_csv(
            path,
            usecols=["sha256"],
            dtype=str
        )

        hashes = set(
            df.sha256.str.strip().str.lower()
        )

        identities = {
            image_identity.get(h, h)
            for h in hashes
        }

        patients = set()

        for h in hashes:

            patients.update(
                patient_by_sha.get(h, set())
            )

        dataset_cache[row.csv_sha256] = {
            "hashes": hashes,
            "identities": identities,
            "patients": patients
        }

    dataset = dataset_cache[row.csv_sha256]

    for name, test in protected_sets.items():

        eligibility.append({
            "model_id": row.model_id,
            "model_group": row.group,
            "split": row.split,
            "test_set": name,

            "exact_overlap": len(
                dataset["hashes"]
                & test["hashes"]
            ),

            "known_identity_overlap": len(
                dataset["identities"]
                & test["identities"]
            ),

            "known_patient_overlap": len(
                dataset["patients"]
                & test["patients"]
            )
        })

eligibility = pd.DataFrame(eligibility)

eligibility.to_csv(
    OUT / "model_test_overlap_details.csv",
    index=False,
    encoding="utf-8-sig"
)

model_summary = (
    eligibility.groupby(
        ["model_id", "model_group", "test_set"]
    )[[
        "exact_overlap",
        "known_identity_overlap",
        "known_patient_overlap"
    ]]
    .sum()
    .reset_index()
)

model_summary["no_detected_overlap"] = (
    (
        model_summary[[
            "exact_overlap",
            "known_identity_overlap",
            "known_patient_overlap"
        ]] == 0
    ).all(axis=1)
)

model_summary.to_csv(
    OUT / "model_test_eligibility.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nMODELS WITHOUT DETECTED TEST OVERLAP")

print(
    model_summary.groupby("test_set")
    .no_detected_overlap.sum()
    .to_string()
)


# ==================================================
# Verify all retained cases have cached predictions.
# ==================================================

predictions = pd.read_csv(
    INF / "all_classifier_predictions.csv",
    usecols=["model_id", "sha256"]
)

available = {
    name: set(frame.sha256)
    for name, frame in predictions.groupby("model_id")
}

required_pairs = set()

for entry in saved:

    frame = pd.read_csv(
        entry["path"],
        usecols=["sha256"]
    )

    hashes = set(frame.sha256)

    for model in entry["models"]:

        assert hashes <= available[model]

        required_pairs.update(
            (model, h) for h in hashes
        )


# ==================================================
# Freeze optimization manifests.
# ==================================================

final = {
    "status": "FROZEN",
    "optimization_groups": len(saved),
    "protected_test_sets": 4,
    "unique_protected_sha256":
        len(all_protected_hashes),
    "protected_manifest_records":
        manifest_records,
    "optimization_manifests": saved,
    "required_cached_predictions":
        len(required_pairs),
    "missing_predictions": 0,
    "exact_test_overlap_remaining": 0,
    "known_test_identity_overlap_remaining": 0,
    "known_test_patient_overlap_remaining": 0,
    "test_visual_duplicate_audit_complete": False,
    "full_patient_independence_established": False,
    "historical_test_exposure_exists": True,
    "original_validation_preserved": True,
    "prediction_registry_sha256":
        inference["prediction_registry_sha256"],
    "test_images_accessed": False,
    "test_labels_loaded": False,
    "new_inference_performed": False
}

(OUT / "_FROZEN.json").write_text(
    json.dumps(final, indent=2),
    encoding="utf-8"
)

print("\nFINAL OPTIMIZATION VALIDATION GROUPS")

print(summary[[
    "group",
    "models",
    "before",
    "excluded",
    "optimization_images",
    "positive",
    "negative"
]].to_string(index=False))

print("\nFINAL SUMMARY")

print(json.dumps({
    "status": final["status"],
    "groups": len(saved),
    "unique_protected_images":
        len(all_protected_hashes),
    "required_cached_predictions":
        len(required_pairs),
    "missing_predictions": 0,
    "exact_test_overlap": 0,
    "known_test_identity_overlap": 0,
    "known_test_patient_overlap": 0,
    "new_inference": False
}, indent=2))

print("\nRESULTS:", OUT)
print("Original validation manifests unchanged.")
print("Original predictions unchanged.")
print("No TEST images or labels loaded.")

