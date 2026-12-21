from __future__ import annotations

import re
import itertools
from collections import defaultdict
from pathlib import Path

import pandas as pd

import prepare_anatomy_mix_inventory as inv
import audit_anatomy_mix_candidates as audit


EXP = Path(__file__).resolve().parent

ROOT = EXP / "results/anatomy_mix_v1"

INVENTORY = ROOT / "inventory"
AUDIT = ROOT / "candidate_audit"
REVIEW = ROOT / "duplicate_review"

OUT = ROOT / "patient_provenance"

GROUPS = {
    "ALL": [
        "A1_V1",
        "A2_V2",
        "A3_V3",
        "A4_V4",
        "A5_V5_Original",
        "A6_V5_Refined",
        "A7_V5_Refined_V2",
    ],

    "MODERN": [
        "A4_V4",
        "A5_V5_Original",
        "A6_V5_Refined",
        "A7_V5_Refined_V2",
    ],

    "V5": [
        "A5_V5_Original",
        "A6_V5_Refined",
        "A7_V5_Refined_V2",
    ],

    "LEGACY": [
        "A1_V1",
        "A2_V2",
        "A3_V3",
    ],
}

UNKNOWN = {
    "",
    "unknown",
    "nan",
    "none",
    "null",
    "n/a",
    "na",
    "unavailable",
}


def clean_hash(value):

    text = str(value).strip().lower()

    if re.fullmatch(r"[0-9a-f]{64}", text):
        return text

    return None


def normalize_patients(value):

    if pd.isna(value):
        return set()

    text = str(value).strip().lower()

    if text in UNKNOWN:
        return set()

    result = set()

    for number in re.findall(
        r"mura[:/\\_\s-]*patient[_\s-]*(\d+)",
        text
    ):

        result.add(f"mura:patient{number}")

    for token in re.split(r"[;,|]+", text):

        token = token.strip()

        if ":" not in token:
            continue

        namespace, identifier = token.split(":", 1)

        namespace = namespace.strip()
        identifier = identifier.strip()

        if (
            namespace not in UNKNOWN
            and identifier not in UNKNOWN
            and namespace != "mura"
        ):

            result.add(
                f"{namespace}:{identifier}"
            )

    return result


def patient_set(value):

    if pd.isna(value):
        return set()

    return {
        item.strip()
        for item in str(value).split(";")
        if item.strip().lower() not in UNKNOWN
    }


class UnionFind:

    def __init__(self):
        self.parent = {}

    def add(self, value):

        if value not in self.parent:
            self.parent[value] = value

    def find(self, value):

        self.add(value)

        if self.parent[value] != value:

            self.parent[value] = self.find(
                self.parent[value]
            )

        return self.parent[value]

    def union(self, a, b):

        a = self.find(a)
        b = self.find(b)

        if a != b:

            first, second = sorted([a, b])

            self.parent[second] = first


def load_review():

    pairs = pd.read_csv(
        AUDIT / "train_candidate_duplicate_pairs.csv"
    )

    decisions = pd.read_csv(
        REVIEW / "duplicate_decisions.csv"
    )

    expected = set(zip(
        pairs.candidate_sha256,
        pairs.train_sha256
    ))

    reviewed = set(zip(
        decisions.candidate_sha256,
        decisions.train_sha256
    ))

    if expected != reviewed:
        raise RuntimeError("Duplicate review incomplete")

    if len(decisions) != len(reviewed):
        raise RuntimeError("Repeated review decisions")

    if not decisions.decision.isin([
        "DUPLICATE",
        "DIFFERENT",
        "UNCERTAIN",
    ]).all():

        raise RuntimeError("Unknown review decision")

    return decisions


def load_provenance(images, decisions):

    manifests = pd.read_csv(
        AUDIT / "available_manifests.csv"
    )

    aliases = UnionFind()

    patients_by_hash = defaultdict(set)

    actual_hashes = set(images.image_sha256)

    records = []

    for value in actual_hashes:
        aliases.add(value)

    for path in sorted(set(manifests.manifest)):

        path = inv.safe_path(Path(path))

        df = pd.read_csv(path)

        matched = 0

        print("\nMANIFEST:", path.name)
        print("Rows:", len(df))

        for row in df.to_dict("records"):

            hashes = set()

            for key in [
                "sha256",
                "original_sha256",
                "actual_sha256",
            ]:

                value = clean_hash(row.get(key))

                if value:
                    hashes.add(value)

            if not hashes:
                continue

            if hashes & actual_hashes:
                matched += 1

            for value in hashes:
                aliases.add(value)

            for a, b in itertools.combinations(
                sorted(hashes), 2
            ):

                aliases.union(a, b)

            patients = set()

            for key in [
                "patient_ids",
                "patient_group",
            ]:

                patients |= normalize_patients(
                    row.get(key)
                )

            for value in hashes:

                patients_by_hash[value].update(
                    patients
                )

            records.append({
                "manifest": str(path),
                "hashes": ";".join(sorted(hashes)),
                "patients": ";".join(sorted(patients)),
                "source": str(row.get("source", "")),
            })

        print("Matched inventory records:", matched)

    # Reuse manually confirmed duplicates.

    for row in decisions.itertuples(index=False):

        if row.decision == "DUPLICATE":

            aliases.union(
                row.candidate_sha256,
                row.train_sha256
            )

    root_patients = defaultdict(set)

    for image_hash, patients in patients_by_hash.items():

        root_patients[
            aliases.find(image_hash)
        ].update(patients)

    return aliases, root_patients, pd.DataFrame(records)


def main():

    print("=" * 100)
    print("ANATOMY MIX - PATIENT PROVENANCE AUDIT")
    print("=" * 100)

    models = pd.read_csv(
        INVENTORY / "model_inventory.csv"
    )

    images = pd.read_csv(
        INVENTORY / "dataset_inventory.csv"
    )

    if len(models) != 7:
        raise RuntimeError("Expected seven models")

    if not (models.status == "OK").all():
        raise RuntimeError("Incomplete model inventory")

    decisions = load_review()

    print("\nEXISTING DUPLICATE DECISIONS")

    print(
        decisions.decision
        .value_counts()
        .to_string()
    )

    aliases, root_patients, records = (
        load_provenance(images, decisions)
    )

    # -------------------------------------------------
    # Image identity and patient mapping
    # -------------------------------------------------

    identity_rows = []

    for image_hash in sorted(
        set(images.image_sha256)
    ):

        identity = aliases.find(image_hash)

        patients = root_patients.get(
            identity, set()
        )

        identity_rows.append({
            "image_sha256": image_hash,
            "identity": identity,
            "patients": ";".join(sorted(patients)),
            "patient_known": bool(patients),
            "multiple_patient_ids": len(patients) > 1,
        })

    identities = pd.DataFrame(identity_rows)

    data = images.merge(
        identities,
        on="image_sha256",
        how="left",
        validate="many_to_one"
    )

    coverage = (
        data.groupby(["model", "split"])
        .agg(
            images=("image_sha256", "size"),
            known_patients=("patient_known", "sum"),
            ambiguous_identities=(
                "multiple_patient_ids",
                "sum"
            ),
        )
        .reset_index()
    )

    coverage["unknown_patients"] = (
        coverage.images - coverage.known_patients
    )

    coverage["known_pct"] = (
        coverage.known_patients
        / coverage.images
        * 100
    )

    print("\n" + "=" * 100)
    print("PATIENT IDENTIFICATION COVERAGE")
    print("=" * 100)

    print(
        coverage.round(2)
        .to_string(index=False)
    )

    # -------------------------------------------------
    # Fingerprints calculated once per unique image
    # -------------------------------------------------

    unique = data.drop_duplicates(
        "image_sha256"
    )

    fingerprints = {}

    print("\nPREPARING IMAGE FINGERPRINTS")

    for index, row in enumerate(
        unique.itertuples(index=False), 1
    ):

        if inv.sha256(Path(row.image_path)) != row.image_sha256:

            raise RuntimeError(
                f"Inventory image changed: {row.image_path}"
            )

        fingerprints[row.image_sha256] = (
            audit.image_hashes(row.image_path)
        )

        if index % 100 == 0 or index == len(unique):

            print(
                index, "/", len(unique)
            )

    train_all = data[
        data.split == "train"
    ].copy()

    valid_all = data[
        (data.split == "val")
        & data.annotation_exists
    ].copy()

    valid_pool = valid_all.drop_duplicates(
        "image_sha256"
    )

    reviewed_pairs = {}

    for row in decisions.itertuples(index=False):

        key = tuple(sorted([
            row.candidate_sha256,
            row.train_sha256,
        ]))

        reviewed_pairs[key] = row.decision

    summaries = []
    group_results = []
    visual_rows = []

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    # -------------------------------------------------
    # Separate evaluation groups
    # -------------------------------------------------

    for group_name, members in GROUPS.items():

        print("\n" + "=" * 100)
        print("GROUP:", group_name)
        print("MODELS:", ", ".join(members))
        print("=" * 100)

        train = train_all[
            train_all.model.isin(members)
        ].drop_duplicates("image_sha256")

        train_hashes = set(train.image_sha256)

        train_identities = set(train.identity)

        known_train_patients = set()

        for value in train.patients:

            known_train_patients.update(
                patient_set(value)
            )

        rows = []

        for row in valid_pool.itertuples(index=False):

            image_hash = row.image_sha256

            patients = patient_set(row.patients)

            exact_overlap = (
                image_hash in train_hashes
            )

            identity_overlap = (
                row.identity in train_identities
            )

            patient_overlap = bool(
                patients & known_train_patients
            )

            visual_matches = []

            if not (
                identity_overlap
                or patient_overlap
            ):

                candidate = fingerprints[image_hash]

                for other_hash in train_hashes:

                    other = fingerprints[other_hash]

                    same_pixels = (
                        candidate["pixel_sha256"]
                        == other["pixel_sha256"]
                    )

                    pdist = audit.distance(
                        candidate["phash"],
                        other["phash"]
                    )

                    ddist = audit.distance(
                        candidate["dhash"],
                        other["dhash"]
                    )

                    if not (
                        same_pixels
                        or (
                            pdist <= audit.PHASH_THRESHOLD
                            and ddist <= audit.DHASH_THRESHOLD
                        )
                    ):

                        continue

                    key = tuple(sorted([
                        image_hash,
                        other_hash,
                    ]))

                    decision = reviewed_pairs.get(
                        key, "PENDING"
                    )

                    if same_pixels:
                        decision = "EXACT_PIXELS"

                    if decision == "DIFFERENT":
                        continue

                    visual_matches.append(decision)

                    visual_rows.append({
                        "group": group_name,
                        "candidate_sha256": image_hash,
                        "train_sha256": other_hash,
                        "candidate_path": row.image_path,
                        "train_path": train.loc[
                            train.image_sha256 == other_hash,
                            "image_path"
                        ].iloc[0],
                        "phash_distance": pdist,
                        "dhash_distance": ddist,
                        "decision": decision,
                    })

            if exact_overlap:

                status = "EXCLUDE_EXACT_HASH"

            elif identity_overlap:

                status = "EXCLUDE_IMAGE_IDENTITY"

            elif patient_overlap:

                status = "EXCLUDE_KNOWN_PATIENT"

            elif any(
                value in ["DUPLICATE", "EXACT_PIXELS"]
                for value in visual_matches
            ):

                status = "EXCLUDE_VISUAL_DUPLICATE"

            elif visual_matches:

                status = "VISUAL_REVIEW_REQUIRED"

            elif row.multiple_patient_ids:

                status = "PATIENT_ID_CONFLICT"

            elif not row.patient_known:

                status = "ELIGIBLE_PATIENT_UNKNOWN"

            else:

                status = "ELIGIBLE_NO_KNOWN_OVERLAP"

            rows.append({
                "group": group_name,
                "image_sha256": image_hash,
                "identity": row.identity,
                "image_path": row.image_path,
                "annotation_path": row.annotation_path,
                "source_model": row.model,
                "patients": row.patients,
                "patient_known": row.patient_known,
                "exact_overlap": exact_overlap,
                "identity_overlap": identity_overlap,
                "patient_overlap": patient_overlap,
                "visual_matches": len(visual_matches),
                "status": status,
            })

        result = pd.DataFrame(rows)

        group_results.append(result)

        counts = result.status.value_counts()

        print(counts.to_string())

        known = int(
            counts.get(
                "ELIGIBLE_NO_KNOWN_OVERLAP", 0
            )
        )

        unknown = int(
            counts.get(
                "ELIGIBLE_PATIENT_UNKNOWN", 0
            )
        )

        pending = int(
            counts.get(
                "VISUAL_REVIEW_REQUIRED", 0
            )
        )

        eligible = result[
            result.status.str.startswith("ELIGIBLE")
        ]

        print("\nTRAIN unique:", len(train))

        print(
            "TRAIN unknown patient:",
            int((~train.patient_known).sum())
        )

        print("Eligible known patient:", known)
        print("Eligible unknown patient:", unknown)
        print("Total provisional eligible:", known + unknown)

        print(
            "Unique eligible image identities:",
            eligible.identity.nunique()
        )

        print("Additional visual review:", pending)

        result.to_csv(
            OUT / f"{group_name}_candidates.csv",
            index=False,
            encoding="utf-8-sig"
        )

        summaries.append({
            "group": group_name,
            "models": len(members),
            "train_unique": len(train),
            "train_unknown_patient": int(
                (~train.patient_known).sum()
            ),
            "eligible_known_patient": known,
            "eligible_unknown_patient": unknown,
            "provisional_eligible": known + unknown,
            "unique_eligible_identities":
                eligible.identity.nunique(),
            "visual_review_required": pending,
            "patient_id_conflict": int(
                counts.get("PATIENT_ID_CONFLICT", 0)
            ),
        })

    # -------------------------------------------------
    # Save results
    # -------------------------------------------------

    summary = pd.DataFrame(summaries)

    summary.to_csv(
        OUT / "group_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    identities.to_csv(
        OUT / "image_identity_map.csv",
        index=False,
        encoding="utf-8-sig"
    )

    records.to_csv(
        OUT / "manifest_provenance.csv",
        index=False,
        encoding="utf-8-sig"
    )

    coverage.to_csv(
        OUT / "patient_coverage.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.concat(
        group_results,
        ignore_index=True
    ).to_csv(
        OUT / "all_group_candidates.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(
        visual_rows,
        columns=[
            "group",
            "candidate_sha256",
            "train_sha256",
            "candidate_path",
            "train_path",
            "phash_distance",
            "dhash_distance",
            "decision",
        ]
    ).to_csv(
        OUT / "additional_visual_pairs.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 100)
    print("ANATOMY MIX GROUP SUMMARY")
    print("=" * 100)

    print(summary.to_string(index=False))

    print("\nALL GROUP - REMAINING CASES")

    all_cases = group_results[0]

    eligible = all_cases[
        all_cases.status.str.startswith("ELIGIBLE")
    ]

    print(
        eligible[[
            "source_model",
            "patients",
            "status"
        ]].to_string(index=False)
    )

    print("\n" + "=" * 100)
    print("PATIENT PROVENANCE AUDIT COMPLETED")
    print("=" * 100)

    print("Previous 39 duplicate decisions reused.")
    print("Known patient overlaps excluded.")
    print("Unknown patient IDs remain a limitation.")
    print("Candidate groups are provisional.")
    print("No images or annotations modified.")
    print("TEST datasets not accessed.")
    print("RESULTS:", OUT)


if __name__ == "__main__":
    main()

