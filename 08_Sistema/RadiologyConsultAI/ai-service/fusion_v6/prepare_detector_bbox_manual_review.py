import json
import re
import hashlib
from pathlib import Path
from collections import defaultdict

import pandas as pd
import numpy as np
from scipy.optimize import linear_sum_assignment

EXP = Path(__file__).resolve().parent

ROOT = EXP / "results/detector_mix_v1"
MEM = ROOT / "dataset_membership"
OUT = ROOT / "bbox_manual_review"

CLS = EXP / "results/classifier_mix_v1"
PROTECTED = CLS / "optimization_validation"

OUT.mkdir(parents=True, exist_ok=True)

membership = pd.read_csv(
    MEM / "all_detector_dataset_membership.csv"
).fillna("")

conflicts = pd.read_csv(
    MEM / "cross_dataset_bbox_differences.csv"
)

protected = pd.read_csv(
    PROTECTED / "protected_test_identities.csv"
).fillna("")

identity_map = pd.read_csv(
    CLS / "validation_final/final_image_identity_map.csv"
).fillna("")

assert len(membership) == 18113
assert len(conflicts) == 35

assert set(protected.test_set.unique())

FIXED_SHA = (
    "9f2116244e9aea90e7e04faffb57c69fedc6bdb4b451a86547164e0eddd9ae74"
)

def sha256_file(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

def normalize_patient(value):

    value = str(value).strip().lower()

    if not value:
        return ""

    if value.startswith(
        ("unknown", "none", "nan", "null")
    ):
        return ""

    match = re.search(
        r"patient\d+", value
    )

    if match:
        return match.group(0)

    return value

def patient_tokens(value):

    result = set()

    for item in str(value).split(";"):

        patient = normalize_patient(item)

        if patient:
            result.add(patient)

    return result

def xywh_to_xyxy(box):

    x, y, w, h = map(float, box)

    return [
        x - w / 2,
        y - h / 2,
        x + w / 2,
        y + h / 2
    ]

def iou(a, b):

    intersection = max(
        0.0, min(a[2], b[2]) - max(a[0], b[0])
    ) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )

    area_a = (
        (a[2] - a[0]) * (a[3] - a[1])
    )

    area_b = (
        (b[2] - b[0]) * (b[3] - b[1])
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0

def compare(a, b):

    a = [xywh_to_xyxy(x) for x in a]
    b = [xywh_to_xyxy(x) for x in b]

    if not a and not b:
        return 1.0, 0

    if not a or not b:
        return 0.0, len(a) + len(b)

    matrix = np.array([
        [iou(x, y) for y in b]
        for x in a
    ])

    rows, cols = linear_sum_assignment(
        1.0 - matrix
    )

    return (
        float(matrix[rows, cols].min()),
        abs(len(a) - len(b))
    )

print("=" * 80)
print("DETECTOR MIX - BBOX REVIEW PREPARATION")
print("=" * 80)

# ==================================================
# Protected test identities.
# ==================================================

test_hashes = defaultdict(set)
test_identities = defaultdict(set)
test_patients = defaultdict(set)

for row in protected.itertuples(index=False):

    test_hashes[str(row.sha256)].add(
        row.test_set
    )

    identity = str(row.image_identity).strip()

    if identity:

        test_identities[identity].add(
            row.test_set
        )

    for patient in patient_tokens(row.patients):

        test_patients[patient].add(
            row.test_set
        )

print(
    "Protected TEST sets:",
    sorted(protected.test_set.unique())
)

print(
    "Unique protected SHA256:",
    len(test_hashes)
)

# ==================================================
# Previously audited image identities.
# ==================================================

known_identities = defaultdict(set)
known_patients = defaultdict(set)

for row in identity_map.itertuples(index=False):

    digest = str(row.sha256)

    identity = str(row.image_identity).strip()

    if identity:
        known_identities[digest].add(identity)

    known_patients[digest].update(
        patient_tokens(row.patients)
    )

# ==================================================
# Build a review queue without model predictions.
# ==================================================

records = []
variants = []

for digest in conflicts.sha256:

    frame = membership[
        (membership.sha256 == digest)
        & membership.annotation_status.str.startswith(
            "VALID_"
        )
    ].copy()

    unique = frame.drop_duplicates(
        "bbox_signature"
    )

    items = list(
        unique.itertuples(index=False)
    )

    assert len(items) >= 2

    values = []
    unmatched = []

    for i in range(len(items)):

        for j in range(i + 1, len(items)):

            minimum, count = compare(
                json.loads(items[i].boxes_json),
                json.loads(items[j].boxes_json)
            )

            values.append(minimum)
            unmatched.append(count)

    minimum = min(values)

    patients = set(
        known_patients[digest]
    )

    for value in frame.patient_id:

        patients.update(
            patient_tokens(value)
        )

    blocked = set()
    reasons = set()

    if digest in test_hashes:

        blocked.update(test_hashes[digest])
        reasons.add("EXACT_TEST_SHA256")

    for identity in known_identities[digest]:

        if identity in test_identities:

            blocked.update(
                test_identities[identity]
            )

            reasons.add(
                "KNOWN_TEST_IMAGE_IDENTITY"
            )

    for patient in patients:

        if patient in test_patients:

            blocked.update(
                test_patients[patient]
            )

            reasons.add(
                "KNOWN_TEST_PATIENT"
            )

    if max(unmatched) > 0:

        severity = "BOX_COUNT_CONFLICT"

    elif minimum >= 0.99:

        severity = "NEGLIGIBLE"

    elif minimum >= 0.90:

        severity = "MINOR"

    elif minimum >= 0.75:

        severity = "MODERATE"

    elif minimum >= 0.50:

        severity = "SIGNIFICANT"

    else:

        severity = "SEVERE"

    status = (
        "BLOCKED_PROTECTED_TEST"
        if blocked
        else "PROVISIONALLY_ELIGIBLE"
    )

    records.append({
        "sha256": digest,

        "minimum_pairwise_iou": minimum,

        "severity": severity,

        "annotation_variants": len(items),

        "appears_in_valid": bool(
            (frame.split == "VALID").any()
        ),

        "datasets": ";".join(
            sorted(set(frame.dataset_name))
        ),

        "patients": ";".join(
            sorted(patients)
        ),

        "patient_known": bool(patients),

        "protected_test_sets": ";".join(
            sorted(blocked)
        ),

        "exclusion_reasons": ";".join(
            sorted(reasons)
        ),

        "status": status,

        "decision": "PENDING",

        "corrected_historical_bbox":
            digest == FIXED_SHA
    })

    # Do not expose protected candidates in editor data.

    if blocked:
        continue

    for number, item in enumerate(items, 1):

        same = frame[
            frame.bbox_signature
            == item.bbox_signature
        ]

        variants.append({
            "sha256": digest,

            "variant": number,

            "image_path": item.image_path,

            "label_path": item.label_path,

            "boxes_json": item.boxes_json,

            "bbox_signature":
                item.bbox_signature,

            "datasets": ";".join(
                sorted(set(same.dataset_name))
            ),

            "splits": ";".join(
                sorted(set(same.split))
            )
        })

queue = pd.DataFrame(records)

queue = queue.sort_values(
    ["appears_in_valid", "minimum_pairwise_iou"],
    ascending=[False, True]
).reset_index(drop=True)

queue.insert(
    0,
    "review_id",
    [
        f"BBOX_{i:03d}"
        for i in range(1, len(queue) + 1)
    ]
)

eligible = queue[
    queue.status == "PROVISIONALLY_ELIGIBLE"
].copy()

blocked = queue[
    queue.status == "BLOCKED_PROTECTED_TEST"
].copy()

queue.to_csv(
    OUT / "bbox_review_full_audit.csv",
    index=False,
    encoding="utf-8-sig"
)

eligible.to_csv(
    OUT / "bbox_review_queue.csv",
    index=False,
    encoding="utf-8-sig"
)

blocked.to_csv(
    OUT / "bbox_review_protected_exclusions.csv",
    index=False,
    encoding="utf-8-sig"
)

variant_frame = pd.DataFrame(
    variants,
    columns=[
        "sha256", "variant", "image_path",
        "label_path", "boxes_json",
        "bbox_signature", "datasets", "splits"
    ]
)

variant_frame.to_csv(
    OUT / "bbox_review_variants.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nREVIEW ELIGIBILITY SUMMARY")

print(
    queue.groupby([
        "status",
        "severity",
        "appears_in_valid"
    ])
    .size().rename("images")
    .reset_index()
    .to_string(index=False)
)

print("\nCORRECTED HISTORICAL BBOX")

fixed = queue[
    queue.sha256 == FIXED_SHA
]

print(
    fixed[[
        "review_id",
        "minimum_pairwise_iou",
        "severity",
        "status"
    ]].to_string(index=False)
)

print("\nPROVISIONAL MANUAL REVIEW QUEUE")

print(
    eligible[[
        "review_id",
        "minimum_pairwise_iou",
        "severity",
        "appears_in_valid",
        "patient_known"
    ]].round(6).to_string(index=False)
)

print("\nPROTECTED TEST EXCLUSIONS")

if len(blocked):

    print(
        blocked[[
            "review_id",
            "protected_test_sets",
            "exclusion_reasons"
        ]].to_string(index=False)
    )

else:

    print("None")

report = {
    "status": "PROVISIONAL_REVIEW_QUEUE_PREPARED",

    "total_bbox_conflicts": len(queue),

    "provisionally_eligible_images":
        len(eligible),

    "protected_images_excluded":
        len(blocked),

    "eligible_images_in_any_valid": int(
        eligible.appears_in_valid.sum()
    ),

    "eligible_unknown_patient_images": int(
        (~eligible.patient_known).sum()
    ),

    "annotation_variants":
        len(variant_frame),

    "corrected_bbox_in_conflicts":
        not fixed.empty,

    "protected_registry_sha256":
        sha256_file(
            PROTECTED / "protected_test_identities.csv"
        ),

    "protected_exact_identity_checked": True,

    "known_patient_matches_checked": True,

    "protected_visual_duplicates_verified": False,

    "full_patient_independence_verified": False,

    "review_editor_ready": False,

    "protected_test_images_opened": False,

    "original_annotations_modified": False,

    "model_predictions_used": False
}

(OUT / "review_preparation_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

