import json
import hashlib
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import pandas as pd
import numpy as np

from PIL import Image

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/detector_mix_v1"
SRC = ROOT / "common_validation_candidates"
OUT = ROOT / "validation_final"

OUT.mkdir(parents=True, exist_ok=True)

groups = json.loads(
    (SRC / "detector_comparison_groups.json")
    .read_text(encoding="utf-8-sig")
)

membership = pd.read_csv(
    ROOT / "annotation_registry/detector_membership_with_reviewed_annotations.csv",
    dtype=str
).fillna("")

identities = pd.read_csv(
    ROOT / "duplicate_decisions_final/final_detector_identity_registry.csv",
    dtype=str
).fillna("")

protected = pd.read_csv(
    EXP / "results/classifier_mix_v1/optimization_validation/protected_test_identities.csv",
    dtype=str
).fillna("")

visual = pd.read_csv(
    ROOT / "visual_duplicate_audit/all_visual_duplicate_candidates.csv",
    dtype=str
).fillna("")

final_pairs = pd.read_csv(
    ROOT / "duplicate_decisions_final/final_protected_duplicate_decisions.csv",
    dtype=str
).fillna("")

id_map = identities.set_index(
    "sha256"
).to_dict("index")

assert len(groups) == 7
assert len(identities) == 6379

def tokens(value):
    return {
        x.strip()
        for x in str(value).split(";")
        if x.strip()
    }

def is_true(value):
    return str(value).lower() in {
        "true", "1", "yes"
    }

def pair_key(a, b):
    return tuple(sorted([a, b]))

def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()

print("=" * 80)
print("DETECTOR MIX - FINAL VALIDATION FREEZE")
print("=" * 80)

# ==================================================
# Identify unresolved visual pairs.
# ==================================================

resolved = {
    pair_key(r.sha256_a, r.sha256_b)
    for r in final_pairs.itertuples(index=False)
    if r.final_decision in [
        "DUPLICATE", "DIFFERENT"
    ]
}

manual = pd.read_csv(
    ROOT / "visual_duplicate_audit/manual_duplicate_decisions.csv",
    dtype=str
).fillna("")

for row in manual.itertuples(index=False):

    if row.decision in [
        "DUPLICATE", "DIFFERENT"
    ]:

        resolved.add(
            pair_key(row.sha256_a, row.sha256_b)
        )

unresolved = []

for row in visual.itertuples(index=False):

    key = pair_key(
        row.sha256_a,
        row.sha256_b
    )

    if key in resolved:
        continue

    if row.status in [
        "KNOWN_SAME_IDENTITY",
        "PREVIOUS_CONFIRMED_DUPLICATE",
        "PREVIOUS_CONFIRMED_DIFFERENT"
    ]:
        continue

    unresolved.append({
        "pair_id": row.pair_id,
        "sha256_a": row.sha256_a,
        "sha256_b": row.sha256_b
    })

print(
    "Remaining unresolved visual pairs:",
    len(unresolved)
)

# ==================================================
# Build identity-wide patient evidence.
# ==================================================

identity_patients = defaultdict(set)

for row in identities.itertuples(index=False):

    identity_patients[
        row.image_identity
    ].update(
        tokens(row.patients)
    )

protected_hashes = set(protected.sha256)

blocked = set(
    identities.loc[
        identities.blocked_from_optimization
        .str.lower().eq("true"),
        "sha256"
    ]
)

assert len(protected_hashes) == 1083

verified = {}
extra_exclusions = []
summary = []
frozen_files = {}

# ==================================================
# Validate and freeze each comparison group.
# ==================================================

for name, config in groups.items():

    print("\nGROUP:", name)

    candidates = pd.read_csv(
        SRC / f"{name}_candidates.csv",
        dtype=str
    ).fillna("")

    train = membership[
        (membership.split == "TRAIN")
        & membership.dataset_name.isin(
            config["datasets"]
        )
    ]

    train_hashes = set(train.sha256)

    train_identities = {
        id_map[x]["image_identity"]
        for x in train_hashes
    }

    train_patients = set()

    for identity in train_identities:

        train_patients.update(
            identity_patients[identity]
        )

    visual_blocked = set()

    for pair in unresolved:

        a = pair["sha256_a"]
        b = pair["sha256_b"]

        ia = id_map.get(a, {}).get(
            "image_identity", a
        )

        ib = id_map.get(b, {}).get(
            "image_identity", b
        )

        if ia in train_identities:
            visual_blocked.add(ib)

        if ib in train_identities:
            visual_blocked.add(ia)

    records = []

    for row in candidates.itertuples(index=False):

        digest = row.sha256
        identity = row.image_identity

        if identity in visual_blocked:

            extra_exclusions.append({
                "group": name,
                "sha256": digest,
                "reason":
                    "UNRESOLVED_TRAIN_VISUAL_SIMILARITY"
            })

            continue

        assert digest not in protected_hashes
        assert digest not in blocked

        assert digest not in train_hashes
        assert identity not in train_identities

        assert not (
            identity_patients[identity]
            & train_patients
        )

        image_path = Path(
            row.image_path
        ).resolve()

        label_path = Path(
            row.evaluation_label_path
        ).resolve()

        assert image_path.is_relative_to(
            MAIN.resolve()
        )

        assert label_path.is_relative_to(
            MAIN.resolve()
        )

        assert image_path.is_file()
        assert label_path.is_file()

        key = (
            digest,
            str(image_path),
            str(label_path),
            row.evaluation_label_sha256
        )

        if key not in verified:

            assert sha256_file(
                image_path
            ) == digest

            assert sha256_file(
                label_path
            ) == row.evaluation_label_sha256

            with Image.open(image_path) as im:

                width, height = im.size

                orientation = im.getexif().get(
                    274, 1
                )

            with Image.open(image_path) as check_im:
                check_im.verify()

            boxes = []

            for line in label_path.read_text(
                encoding="utf-8-sig"
            ).splitlines():

                if not line.strip():
                    continue

                values = list(
                    map(float, line.split())
                )

                assert len(values) == 5
                assert values[0] == 0
                assert np.isfinite(values).all()

                x, y, w, h = values[1:]

                assert w > 0 and h > 0

                assert x - w / 2 >= -1e-8
                assert y - h / 2 >= -1e-8

                assert x + w / 2 <= 1 + 1e-8
                assert y + h / 2 <= 1 + 1e-8

                boxes.append([x, y, w, h])

            verified[key] = {
                "width": width,
                "height": height,
                "exif_orientation": orientation,
                "boxes": boxes
            }

        info = verified[key]

        expected = np.asarray(
            json.loads(
                row.evaluation_boxes_json
            )
        ).reshape(-1, 4)

        actual = np.asarray(
            info["boxes"]
        ).reshape(-1, 4)

        assert expected.shape == actual.shape

        assert np.allclose(
            expected,
            actual,
            atol=1e-8,
            rtol=0
        )

        assert len(actual) == int(
            row.evaluation_bbox_count
        )

        assert int(row.class_id) == int(
            len(actual) > 0
        )

        item = row._asdict()

        item["width"] = info["width"]
        item["height"] = info["height"]

        item["exif_orientation"] = (
            info["exif_orientation"]
        )

        item["coordinate_frame"] = "RAW_IMAGE"

        records.append(item)

    final = pd.DataFrame(
        records,
        columns=list(candidates.columns) + [
            "width",
            "height",
            "exif_orientation",
            "coordinate_frame"
        ]
    )

    assert len(final) > 0
    assert final.sha256.is_unique
    assert final.image_identity.is_unique

    positive = int(
        final.class_id.eq("1").sum()
    )

    negative = int(
        final.class_id.eq("0").sum()
    )

    assert positive > 0
    assert negative > 0

    known = int(
        final.patient_known.map(
            is_true
        ).sum()
    )

    final_path = (
        OUT / f"{name}_validation.csv"
    )

    final.to_csv(
        final_path,
        index=False,
        encoding="utf-8-sig"
    )

    frozen_files[name] = {
        "path": str(final_path),
        "sha256": sha256_file(final_path),
        "images": len(final),
        "models": config["models"],
        "training_datasets":
            config["datasets"]
    }

    result = {
        "group": name,
        "models": len(config["models"]),

        "before": len(candidates),
        "excluded": (
            len(candidates) - len(final)
        ),

        "images": len(final),

        "positive": positive,
        "negative": negative,

        "known_patient_images": known,

        "unknown_patient_images":
            len(final) - known,

        "nonstandard_exif": int(
            final.exif_orientation.ne(1).sum()
        ),

        "exact_train_overlap": 0,
        "known_identity_train_overlap": 0,
        "known_patient_train_overlap": 0,
        "registered_protected_overlap": 0
    }

    summary.append(result)

    print(
        json.dumps(
            result,
            indent=2
        )
    )

# ==================================================
# Save final audit and frozen manifests.
# ==================================================

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "final_validation_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    extra_exclusions,
    columns=[
        "group", "sha256", "reason"
    ]
).to_csv(
    OUT / "additional_visual_exclusions.csv",
    index=False,
    encoding="utf-8-sig"
)

source_files = [
    SRC / "detector_comparison_groups.json",

    ROOT / "annotation_registry/detector_membership_with_reviewed_annotations.csv",

    ROOT / "duplicate_decisions_final/final_detector_identity_registry.csv",

    ROOT / "duplicate_decisions_final/final_protected_duplicate_decisions.csv",

    ROOT / "visual_duplicate_audit/all_visual_duplicate_candidates.csv",

    ROOT / "visual_duplicate_audit/manual_duplicate_decisions.csv",

    EXP / "results/classifier_mix_v1/optimization_validation/protected_test_identities.csv"
]

lock = {
    "status": "FROZEN",

    "created_at": datetime.now().isoformat(),

    "comparison_groups": frozen_files,

    "source_sha256": {
        str(path): sha256_file(path)
        for path in source_files
    },

    "selection_policy":
        "COMMON_VALID_NO_REGISTERED_TRAIN_OR_TEST_OVERLAP",

    "unknown_patient_images_allowed": True,

    "patient_independence_fully_verified": False,

    "historical_test_exposure_documented": True,

    "test_datasets_modified": False
}

lock_path = OUT / "_FROZEN.json"

lock_path.write_text(
    json.dumps(lock, indent=2),
    encoding="utf-8"
)

print("\nFINAL VALIDATION SUMMARY")

print(
    summary.to_string(index=False)
)

report = {
    "status": "DETECTOR_VALIDATION_FROZEN",

    "groups": len(groups),

    "detector_models": len({
        model
        for g in groups.values()
        for model in g["models"]
    }),

    "total_group_memberships": int(
        summary.images.sum()
    ),

    "verified_image_label_pairs":
        len(verified),

    "remaining_unresolved_visual_pairs":
        len(unresolved),

    "additional_visual_exclusions":
        len(extra_exclusions),

    "all_groups_have_both_classes": True,

    "exact_train_overlap": 0,

    "known_identity_train_overlap": 0,

    "known_patient_train_overlap": 0,

    "registered_protected_overlap": 0,

    "patient_independence_fully_verified": False,

    "validation_groups_frozen": True,

    "frozen_config_sha256":
        sha256_file(lock_path),

    "test_datasets_modified": False,

    "new_training_performed": False,

    "new_inference_performed": False
}

(OUT / "final_validation_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)


