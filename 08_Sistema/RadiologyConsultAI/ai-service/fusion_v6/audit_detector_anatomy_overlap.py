import json
import re
import hashlib
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

from PIL import Image, ImageOps
from scipy.fft import dctn

EXP = Path(__file__).resolve().parent

DET = EXP / "results/detector_mix_v1"
ANA = EXP / "results/anatomy_mix_v1"

OUT = DET / "anatomy_integration"
OUT.mkdir(parents=True, exist_ok=True)

GROUPS = [
    "MODERN_24",
    "V4_12",
    "V5_12"
]

DATASETS = {
    "A5": EXP / "data/anatomy_segmentation_v5_final",
    "A6": EXP / "data/anatomy_segmentation_v5_refined",
    "A7": EXP / "data/anatomy_segmentation_v5_refined_v2"
}

print("=" * 90)
print("DETECTOR + ANATOMY MIX - OVERLAP AUDIT")
print("=" * 90)


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(block)

    return h.hexdigest()


def read_csv(path):

    return pd.read_csv(
        path, dtype=str
    ).fillna("")


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def valid_sha(value):

    return bool(
        re.fullmatch(
            r"[0-9a-f]{64}",
            str(value).lower()
        )
    )


def patient_tokens(value):

    result = set()

    for token in re.split(
        r"[;|,]",
        str(value).strip().lower()
    ):

        token = token.strip()

        if not token:
            continue

        if token in {
            "nan", "none", "unknown",
            "false", "n/a", "null"
        }:

            continue

        if token.startswith("unknown"):
            continue

        if token.startswith("sha"):
            continue

        # Preserve numeric patient tokens for
        # conservative cross-dataset matching.

        match = re.search(
            r"patient[_-]?(\d+)",
            token
        )

        if match:

            result.add(
                "patient:" + str(
                    int(match.group(1))
                )
            )

        else:

            result.add(token)

    return result


# ==================================================
# Verify frozen manifests.
# ==================================================

det_lock_path = (
    DET / "validation_final/_FROZEN.json"
)

det_lock = read_json(det_lock_path)

assert det_lock["status"] == "FROZEN"

ana_component_path = (
    ANA / "final_component/anatomy_mix_config.json"
)

ana_component = read_json(
    ana_component_path
)

ana_lock_path = (
    ANA / "validation_final/_FROZEN.json"
)

ana_lock = read_json(
    ana_lock_path
)

assert ana_lock["status"] == "FROZEN"

assert sha256_file(ana_lock_path) == (
    ana_component["validation_lock_sha256"]
)

print("Frozen detector validation: PASS")
print("Frozen anatomy validation: PASS")

# ==================================================
# Protected image identities.
# Metadata only; no protected image pixels.
# ==================================================

protected = read_csv(
    EXP / "results/classifier_mix_v1"
    / "optimization_validation"
    / "protected_test_identities.csv"
)

protected_sha = set(
    protected.sha256.str.lower()
)

identity_registry = read_csv(
    DET / "duplicate_decisions_final"
    / "final_detector_identity_registry.csv"
)

blocked = set(
    identity_registry.loc[
        identity_registry
        .blocked_from_optimization
        .str.lower().eq("true"),
        "sha256"
    ]
)

identity_map = identity_registry.set_index(
    "sha256"
).image_identity.to_dict()

# ==================================================
# Anatomy training and validation manifests.
# ==================================================

anatomy_records = []
dataset_summary = []

for model, folder in DATASETS.items():

    manifest = read_csv(
        folder / "source_manifest.csv"
    )

    assert len(manifest) == 564

    protected_rows = manifest[
        manifest.split.str.lower().eq("protected_test")
    ].copy()

    assert len(protected_rows) == 14

    for column in ["original_sha256", "actual_sha256"]:

        for digest in protected_rows[column]:

            digest = digest.lower()

            assert valid_sha(digest)

            protected_sha.add(digest)

    print(
        f"{model}: protected TEST metadata registered: "
        f"{len(protected_rows)}"
    )

    manifest = manifest[
        manifest.split.str.lower().isin(
            ["train", "val", "valid"]
        )
    ].copy()

    assert len(manifest) == 550
    assert manifest.actual_sha256.is_unique
    assert manifest.original_sha256.is_unique

    for row in manifest.itertuples(index=False):

        split = row.split.upper()

        if split == "VAL":
            split = "VALID"

        assert split in {
            "TRAIN", "VALID"
        }

        original = row.original_sha256.lower()
        actual = row.actual_sha256.lower()

        assert valid_sha(original)
        assert valid_sha(actual)

        anatomy_records.append({
            "model_id": model,
            "split": split,
            "original_sha256": original,
            "actual_sha256": actual,
            "source": row.source,
            "patients": row.patient_group,
            "image_path": row.image_path
        })

    dataset_summary.append({
        "model_id": model,
        "train": int(
            manifest.split.str.lower()
            .eq("train").sum()
        ),
        "valid": int(
            manifest.split.str.lower()
            .isin(["val", "valid"]).sum()
        )
    })

anatomy = pd.DataFrame(
    anatomy_records
)

assert len(anatomy) == 1650

for model in DATASETS:

    subset = anatomy[
        anatomy.model_id == model
    ]

    assert len(
        subset[subset.split == "TRAIN"]
    ) == 484

    assert len(
        subset[subset.split == "VALID"]
    ) == 66

# Check whether the image memberships are
# actually identical across A5/A6/A7.

reference = set(
    anatomy.loc[
        anatomy.model_id == "A5",
        ["split", "actual_sha256"]
    ].itertuples(index=False, name=None)
)

for model in ["A6", "A7"]:

    current = set(
        anatomy.loc[
            anatomy.model_id == model,
            ["split", "actual_sha256"]
        ].itertuples(index=False, name=None)
    )

    assert current == reference

print("\nANATOMY MODEL MEMBERSHIPS")

print(
    pd.DataFrame(dataset_summary)
    .to_string(index=False)
)

print("Identical A5/A6/A7 image memberships: PASS")

# ==================================================
# Anatomy optimization manifests.
# ==================================================

anatomy_valid = read_csv(
    ANA / "validation_final"
    / "all_validation_groups.csv"
)

v5_valid = read_csv(
    ANA / "validation_final"
    / "V5_validation.csv"
)

assert len(v5_valid) == 85

optimization_records = []

for row in anatomy_valid.itertuples(index=False):

    optimization_records.append({
        "model_id": "ANATOMY_MIX",
        "split": "OPTIMIZATION",
        "original_sha256":
            row.image_sha256.lower(),
        "actual_sha256":
            row.image_sha256.lower(),
        "source": "",
        "patients": row.patients,
        "image_path": row.image_path,
        "anatomy_group": row.group
    })

optimization = pd.DataFrame(
    optimization_records
)

combined = pd.concat(
    [anatomy, optimization],
    ignore_index=True
).fillna("")

combined.to_csv(
    OUT / "anatomy_exposure_membership.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Build exact and patient exposure indices.
# ==================================================

sha_index = defaultdict(set)
identity_index = defaultdict(set)
patient_index = defaultdict(set)

for row in combined.itertuples(index=False):

    split = row.split

    for digest in {
        row.original_sha256,
        row.actual_sha256
    }:

        sha_index[digest].add(split)

        identity = identity_map.get(digest)

        if identity:

            identity_index[identity].add(split)

    for patient in patient_tokens(row.patients):

        patient_index[patient].add(split)

# ==================================================
# Load frozen detector VALID groups.
# ==================================================

group_frames = {}

for group in GROUPS:

    config = det_lock[
        "comparison_groups"
    ][group]

    path = Path(config["path"])

    assert sha256_file(path) == config["sha256"]

    frame = read_csv(path)

    assert not set(frame.sha256) & protected_sha
    assert not set(frame.sha256) & blocked

    group_frames[group] = frame

# ==================================================
# Exact, identity and patient audit.
# ==================================================

records = []

for group, frame in group_frames.items():

    for row in frame.itertuples(index=False):

        digest = row.sha256.lower()

        identity = row.image_identity

        exact = sha_index.get(
            digest, set()
        )

        known_identity = identity_index.get(
            identity, set()
        )

        patients = patient_tokens(
            row.patients
        )

        matched_patients = (
            patients & set(patient_index)
        )

        patient_splits = set()

        for patient in matched_patients:

            patient_splits.update(
                patient_index[patient]
            )

        related = (
            exact
            | known_identity
            | patient_splits
        )

        records.append({
            "group": group,
            "case_id": row.case_id,
            "sha256": digest,
            "image_identity": identity,
            "image_path": row.image_path,
            "source": row.source,
            "class_id": int(row.class_id),

            "patient_known":
                bool(patients),

            "exact_overlap":
                bool(exact),

            "identity_overlap":
                bool(known_identity),

            "patient_overlap":
                bool(matched_patients),

            "exact_splits":
                ";".join(sorted(exact)),

            "identity_splits":
                ";".join(sorted(known_identity)),

            "patient_splits":
                ";".join(sorted(patient_splits)),

            "matched_patients":
                ";".join(sorted(matched_patients)),

            "all_related_splits":
                ";".join(sorted(related)),

            "preliminary_exclude":
                bool(related)
        })

audit = pd.DataFrame(records)

audit.to_csv(
    OUT / "detector_anatomy_preliminary_overlap.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Visual fingerprint audit.
#
# Only eligible detector VALID images and anatomy
# images not registered as protected are opened.
# ==================================================

def fingerprint(path):

    with Image.open(path) as im:

        gray = ImageOps.exif_transpose(
            im
        ).convert("L")

        small = np.asarray(
            gray.resize(
                (32, 32),
                Image.Resampling.LANCZOS
            ),
            dtype=float
        )

        freq = dctn(
            small,
            type=2,
            norm="ortho"
        )[:8, :8]

        p = freq > np.median(freq)

        diff = np.asarray(
            gray.resize(
                (9, 8),
                Image.Resampling.LANCZOS
            ),
            dtype=float
        )

        d = diff[:, 1:] > diff[:, :-1]

    phash = int(
        "".join(
            str(int(x))
            for x in p.ravel()
        ), 2
    )

    dhash = int(
        "".join(
            str(int(x))
            for x in d.ravel()
        ), 2
    )

    return phash, dhash


protected_identity = set(
    protected.image_identity
)

ana_fingerprints = []

skipped_protected = set()
unresolved_anatomy = []

for digest, rows in combined.groupby(
    "actual_sha256"
):

    aliases = set(
        rows.original_sha256
    ) | {digest}

    if aliases & (
        protected_sha | blocked
    ):

        skipped_protected.add(digest)

        continue

    if any(
        identity_map.get(a)
        in protected_identity
        for a in aliases
    ):

        skipped_protected.add(digest)

        continue

    verified_path = None

    for value in rows.image_path:

        if not value:
            continue

        path = Path(value)

        if not path.is_absolute():
            path = EXP / path

        if not path.is_file():
            continue

        if sha256_file(path) == digest:

            verified_path = path

            break

    if verified_path is None:

        unresolved_anatomy.append(digest)

        continue

    phash, dhash = fingerprint(
        verified_path
    )

    ana_fingerprints.append({
        "sha256": digest,
        "image_path": str(verified_path),
        "phash": phash,
        "dhash": dhash,
        "splits": ";".join(
            sorted(set(rows.split))
        )
    })

candidates = audit[
    ~audit.preliminary_exclude
].drop_duplicates("sha256")

visual_pairs = []

for row in candidates.itertuples(index=False):

    path = Path(row.image_path)

    assert path.is_file()

    assert sha256_file(path) == row.sha256

    assert row.sha256 not in protected_sha
    assert row.sha256 not in blocked

    phash, dhash = fingerprint(path)

    for other in ana_fingerprints:

        pdist = (
            phash ^ other["phash"]
        ).bit_count()

        if pdist > 8:
            continue

        ddist = (
            dhash ^ other["dhash"]
        ).bit_count()

        if ddist > 8:
            continue

        visual_pairs.append({
            "detector_sha256": row.sha256,
            "anatomy_sha256":
                other["sha256"],

            "detector_image_path":
                str(path),

            "anatomy_image_path":
                other["image_path"],

            "phash_distance": pdist,
            "dhash_distance": ddist,

            "anatomy_splits":
                other["splits"],

            "decision": "UNRESOLVED"
        })

visual = pd.DataFrame(
    visual_pairs,
    columns=[
        "detector_sha256",
        "anatomy_sha256",
        "detector_image_path",
        "anatomy_image_path",
        "phash_distance",
        "dhash_distance",
        "anatomy_splits",
        "decision"
    ]
)

visual.to_csv(
    OUT / "detector_anatomy_visual_pairs.csv",
    index=False,
    encoding="utf-8-sig"
)

visual_sha = set(
    visual.detector_sha256
)

audit["visual_candidate_overlap"] = (
    audit.sha256.isin(visual_sha)
)

audit["exclude_conservative"] = (
    audit.preliminary_exclude
    | audit.visual_candidate_overlap
)

audit.to_csv(
    OUT / "detector_anatomy_overlap_audit.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Summaries
# ==================================================

summary = []

for group, frame in audit.groupby("group"):

    eligible = frame[
        ~frame.exclude_conservative
    ]

    summary.append({
        "group": group,

        "original_images": len(frame),

        "exact_overlap": int(
            frame.exact_overlap.sum()
        ),

        "identity_overlap": int(
            frame.identity_overlap.sum()
        ),

        "patient_overlap": int(
            frame.patient_overlap.sum()
        ),

        "visual_candidate_images": int(
            frame.visual_candidate_overlap.sum()
        ),

        "total_excluded": int(
            frame.exclude_conservative.sum()
        ),

        "eligible_images": len(eligible),

        "eligible_positive": int(
            eligible.class_id.eq(1).sum()
        ),

        "eligible_negative": int(
            eligible.class_id.eq(0).sum()
        ),

        "eligible_known_patient": int(
            eligible.patient_known.sum()
        ),

        "eligible_unknown_patient": int(
            (~eligible.patient_known).sum()
        )
    })

    original = group_frames[group]

    output = original[
        original.sha256.isin(
            eligible.sha256
        )
    ]

    output.to_csv(
        OUT / f"{group}_anatomy_eligible_candidates.csv",
        index=False,
        encoding="utf-8-sig"
    )

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "anatomy_overlap_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nOVERLAP AUDIT SUMMARY")

print(
    summary.to_string(index=False)
)

print("\nANATOMY VISUAL COVERAGE")

print(
    "Verified anatomy fingerprints:",
    len(ana_fingerprints)
)

print(
    "Protected anatomy images skipped:",
    len(skipped_protected)
)

print(
    "Unresolved anatomy image paths:",
    len(unresolved_anatomy)
)

print(
    "New suspicious visual pairs:",
    len(visual)
)

report = {
    "status": "ANATOMY_OVERLAP_AUDIT_COMPLETE",

    "anatomy_model_memberships":
        len(anatomy),

    "unique_anatomy_model_images":
        anatomy.actual_sha256.nunique(),

    "anatomy_mix_v5_optimization_images":
        len(v5_valid),

    "detector_groups": len(GROUPS),

    "anatomy_fingerprints":
        len(ana_fingerprints),

    "protected_anatomy_images_skipped":
        len(skipped_protected),

    "unresolved_anatomy_image_paths":
        unresolved_anatomy,

    "unresolved_visual_pairs":
        len(visual),

    "visual_candidates_conservatively_excluded":
        True,

    "patient_matching_conservative":
        True,

    "full_visual_independence_established":
        False,

    "full_patient_independence_established":
        False,

    "final_validation_frozen":
        False,

    "new_gpu_inference": False,

    "new_training": False,

    "protected_test_pixels_opened_intentionally":
        False
}

(OUT / "anatomy_overlap_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

