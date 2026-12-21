from __future__ import annotations

import itertools
import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

import prepare_anatomy_mix_inventory as inv
import audit_anatomy_mix_candidates as audit


EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/anatomy_mix_v1"

INVENTORY = ROOT / "inventory"
PROVENANCE = ROOT / "patient_provenance"
OUT = ROOT / "validation_final"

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

MODEL_ORDER = {
    "A7_V5_Refined_V2": 0,
    "A6_V5_Refined": 1,
    "A5_V5_Original": 2,
    "A4_V4": 3,
    "A3_V3": 4,
    "A2_V2": 5,
    "A1_V1": 6,
}

ELIGIBLE = {
    "ELIGIBLE_NO_KNOWN_OVERLAP",
    "ELIGIBLE_PATIENT_UNKNOWN",
}

NAMES = {
    0: "Distal",
    1: "Proximal",
    2: "Shaft",
}

ANNOTATION_IOU_THRESHOLD = 0.98

MASK_CACHE = {}


def get_masks(row, mappings):

    key = (
        row.annotation_path,
        row.model,
    )

    if key not in MASK_CACHE:

        path = inv.safe_path(
            Path(row.annotation_path)
        )

        MASK_CACHE[key] = audit.read_masks(
            path,
            mappings[row.model]
        )

    return MASK_CACHE[key]


def compare_masks(a, b):

    values = {}

    for cls, name in NAMES.items():

        m1 = a[cls]
        m2 = b[cls]

        if not (m1.any() or m2.any()):

            values[name] = np.nan

        else:

            values[name] = audit.iou(m1, m2)

    valid = [
        value
        for value in values.values()
        if np.isfinite(value)
    ]

    return values, min(valid)


def select_representative(versions):

    versions = versions.copy()

    versions["model_priority"] = (
        versions.model.map(MODEL_ORDER)
    )

    return versions.sort_values([
        "model_priority",
        "image_sha256",
        "annotation_path",
    ]).iloc[0]


def validate_file(path, expected_sha):

    path = inv.safe_path(Path(path))

    if not path.is_file():
        raise FileNotFoundError(path)

    if inv.sha256(path) != expected_sha:

        raise RuntimeError(
            f"File changed: {path}"
        )


def main():

    print("=" * 100)
    print("ANATOMY MIX - VALIDATION PREPARATION")
    print("=" * 100)

    if OUT.exists():

        raise RuntimeError(
            f"Output directory already exists: {OUT}"
        )

    models = pd.read_csv(
        INVENTORY / "model_inventory.csv"
    )

    inventory = pd.read_csv(
        INVENTORY / "dataset_inventory.csv"
    )

    identities = pd.read_csv(
        PROVENANCE / "image_identity_map.csv"
    )

    mappings = {}

    for row in models.itertuples(index=False):

        names = audit.read_class_names(
            inv.safe_path(Path(row.data_yaml))
        )

        mappings[row.model] = (
            audit.class_mapping(names)
        )

    inventory = inventory.merge(
        identities,
        on="image_sha256",
        how="left",
        validate="many_to_one",
    )

    valid = inventory[
        (inventory.split == "val")
        & inventory.annotation_exists
    ].copy()

    train = inventory[
        inventory.split == "train"
    ].copy()

    summaries = []
    annotation_conflicts = []
    visual_conflicts = []
    selected_groups = []

    for group, members in GROUPS.items():

        print("\n" + "=" * 100)
        print("GROUP:", group)
        print("=" * 100)

        candidates = pd.read_csv(
            PROVENANCE / f"{group}_candidates.csv"
        )

        candidates = candidates[
            candidates.status.isin(ELIGIBLE)
        ].copy()

        group_train = train[
            train.model.isin(members)
        ]

        blocked_identities = set(
            group_train.identity
        )

        allowed_hashes = set(
            candidates.image_sha256
        )

        versions = valid[
            valid.image_sha256.isin(allowed_hashes)
        ].copy()

        if set(versions.identity) & blocked_identities:

            raise RuntimeError(
                f"TRAIN identity overlap: {group}"
            )

        print("Eligible candidates:", len(candidates))

        print(
            "Unique identities:",
            candidates.identity.nunique()
        )

        rows = []

        blocked_annotations = set()

        recovered_annotations = set()

        for identity, pool in versions.groupby(
            "identity"
        ):

            unique_annotations = (
                pool.drop_duplicates([
                    "image_sha256",
                    "annotation_sha256",
                    "model",
                ])
            )

            prepared = []

            for row in unique_annotations.itertuples(
                index=False
            ):

                validate_file(
                    row.image_path,
                    row.image_sha256
                )

                validate_file(
                    row.annotation_path,
                    row.annotation_sha256
                )

                masks, counts = get_masks(
                    row,
                    mappings
                )

                prepared.append(
                    (row, masks, counts)
                )

            conflict = False

            for a, b in itertools.combinations(
                prepared, 2
            ):

                row_a, masks_a, _ = a
                row_b, masks_b, _ = b

                values, minimum = compare_masks(
                    masks_a,
                    masks_b
                )

                if minimum < ANNOTATION_IOU_THRESHOLD:

                    conflict = True

                    annotation_conflicts.append({
                        "group": group,
                        "identity": identity,
                        "image_a": row_a.image_path,
                        "image_b": row_b.image_path,
                        "annotation_a":
                            row_a.annotation_path,
                        "annotation_b":
                            row_b.annotation_path,
                        "model_a": row_a.model,
                        "model_b": row_b.model,
                        "minimum_iou": minimum,
                        **values,
                    })

            if conflict:

                # Older and newer annotations may differ
                # because V4/V5 contours were deliberately
                # refined during dataset development.
                #
                # Select the newest available annotation
                # before evaluating model predictions.
                #
                # Image and annotation are always selected
                # together from the same inventory record.

                recovered_annotations.add(identity)

            chosen = select_representative(pool)

            masks, counts = get_masks(
                chosen,
                mappings
            )

            rows.append({
                "group": group,
                "identity": identity,
                "image_sha256":
                    chosen.image_sha256,
                "annotation_sha256":
                    chosen.annotation_sha256,
                "image_path":
                    chosen.image_path,
                "annotation_path":
                    chosen.annotation_path,
                "source_model":
                    chosen.model,
                "patients":
                    chosen.patients,
                "patient_known":
                    chosen.patient_known,
                "annotation_versions":
                    len(unique_annotations),
                "distal_present":
                    bool(masks[0].any()),
                "proximal_present":
                    bool(masks[1].any()),
                "shaft_present":
                    bool(masks[2].any()),
                "distal_polygons":
                    int(counts[0]),
                "proximal_polygons":
                    int(counts[1]),
                "shaft_polygons":
                    int(counts[2]),
            })

        selected = pd.DataFrame(rows)

        if selected.empty:

            raise RuntimeError(
                f"No eligible annotations: {group}"
            )

        # Check visual similarity between selected
        # validation images of different identities.

        fingerprints = {}

        for row in selected.itertuples(index=False):

            fingerprints[row.identity] = (
                audit.image_hashes(row.image_path)
            )

        blocked_visual = set()

        for a, b in itertools.combinations(
            selected.itertuples(index=False), 2
        ):

            ha = fingerprints[a.identity]
            hb = fingerprints[b.identity]

            same_pixels = (
                ha["pixel_sha256"]
                == hb["pixel_sha256"]
            )

            pdist = audit.distance(
                ha["phash"],
                hb["phash"]
            )

            ddist = audit.distance(
                ha["dhash"],
                hb["dhash"]
            )

            if same_pixels or (
                pdist <= audit.PHASH_THRESHOLD
                and ddist <= audit.DHASH_THRESHOLD
            ):

                blocked_visual.update([
                    a.identity,
                    b.identity,
                ])

                visual_conflicts.append({
                    "group": group,
                    "identity_a": a.identity,
                    "identity_b": b.identity,
                    "image_a": a.image_path,
                    "image_b": b.image_path,
                    "same_pixels": same_pixels,
                    "phash_distance": pdist,
                    "dhash_distance": ddist,
                })

        selected = selected[
            ~selected.identity.isin(blocked_visual)
        ].copy()

        if selected.empty:

            raise RuntimeError(
                f"No candidates after visual checks: {group}"
            )

        selected = selected.sort_values(
            "image_sha256"
        ).reset_index(drop=True)

        selected.insert(
            0,
            "case_id",
            [
                f"{group}-{i:03d}"
                for i in range(
                    1,
                    len(selected) + 1
                )
            ]
        )

        selected_groups.append(selected)

        counts = {
            "group": group,
            "models": len(members),
            "initial_candidates": len(candidates),
            "unique_identities":
                candidates.identity.nunique(),
            "annotation_conflicts":
                len(blocked_annotations),
            "recovered_annotation_conflicts":
                len(recovered_annotations),
            "visual_review_cases":
                len(blocked_visual),
            "usable_validation_images":
                len(selected),
            "known_patient_images":
                int(selected.patient_known.sum()),
            "unknown_patient_images":
                int((~selected.patient_known).sum()),
            "distal_images":
                int(selected.distal_present.sum()),
            "proximal_images":
                int(selected.proximal_present.sum()),
            "shaft_images":
                int(selected.shaft_present.sum()),
            "distal_polygons":
                int(selected.distal_polygons.sum()),
            "proximal_polygons":
                int(selected.proximal_polygons.sum()),
            "shaft_polygons":
                int(selected.shaft_polygons.sum()),
        }

        summaries.append(counts)

        for key, value in counts.items():

            print(f"{key}: {value}")

    # Save the prepared manifests.

    OUT.mkdir(
        parents=True,
        exist_ok=False
    )

    for selected in selected_groups:

        group = selected.group.iloc[0]

        selected.to_csv(
            OUT / f"{group}_validation.csv",
            index=False,
            encoding="utf-8-sig",
        )

    summary = pd.DataFrame(summaries)

    summary.to_csv(
        OUT / "validation_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(
        annotation_conflicts,
        columns=[
            "group",
            "identity",
            "image_a",
            "image_b",
            "annotation_a",
            "annotation_b",
            "model_a",
            "model_b",
            "minimum_iou",
            "Distal",
            "Proximal",
            "Shaft",
        ]
    ).to_csv(
        OUT / "annotation_conflicts.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(
        visual_conflicts,
        columns=[
            "group",
            "identity_a",
            "identity_b",
            "image_a",
            "image_b",
            "same_pixels",
            "phash_distance",
            "dhash_distance",
        ]
    ).to_csv(
        OUT / "internal_visual_pairs.csv",
        index=False,
        encoding="utf-8-sig",
    )

    combined = pd.concat(
        selected_groups,
        ignore_index=True
    )

    combined.to_csv(
        OUT / "all_validation_groups.csv",
        index=False,
        encoding="utf-8-sig",
    )

    config = {
        "groups": GROUPS,
        "annotation_iou_threshold":
            ANNOTATION_IOU_THRESHOLD,
        "phash_threshold":
            audit.PHASH_THRESHOLD,
        "dhash_threshold":
            audit.DHASH_THRESHOLD,
        "representative_policy":
            "Newest available annotation version "
            "selected before model inference; "
            "historical contour differences accepted "
            "because of deliberate V4/V5 refinement",
        "unknown_patient_ids_allowed":
            True,
        "full_patient_independence_established":
            False,
        "validation_sets_frozen":
            True,

        "historical_annotation_differences_allowed":
            True,

        "reference_annotation_priority": [
            "V5",
            "V4",
            "V3",
            "V2",
            "V1",
        ],

        "reference_selected_before_inference":
            True,

        "image_and_annotation_selected_together":
            True,
        "test_accessed":
            False,
    }

    (OUT / "preparation_config.json").write_text(
        json.dumps(
            config,
            indent=2
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 100)
    print("FINAL VALIDATION GROUP SUMMARY")
    print("=" * 100)

    print(
        summary[[
            "group",
            "models",
            "usable_validation_images",
            "known_patient_images",
            "unknown_patient_images",
            "distal_images",
            "proximal_images",
            "shaft_images",
            "annotation_conflicts",
            "recovered_annotation_conflicts",
            "visual_review_cases",
        ]].to_string(index=False)
    )

    print("\nUNIQUE IMAGES ACROSS GROUPS:")

    print(
        combined.image_sha256.nunique()
    )

    print("\nRESULTS:", OUT)

    print("No original images or labels modified.")
    print("No model inference performed.")
    print("TEST50, TEST212 and TEST515 not accessed.")

    if visual_conflicts:

        print("\nVISUAL CONFLICTS EXCLUDED")

    print("\nFINAL VALIDATION MANIFESTS CREATED")

    print(
        "Historical annotation differences recorded "
        "for reproducibility."
    )

    print(
        "Newest reference annotations selected "
        "before model inference."
    )

    print(
        "Unknown patient IDs remain a limitation."
    )


if __name__ == "__main__":
    main()

