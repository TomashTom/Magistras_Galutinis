import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps


# ============================================================
# CONFIGURATION
# ============================================================

P = Path(__file__).resolve().parent

F = P / "results/fusion_v6/final_test_evaluation"

T = F / "TEST_EXTENSION/TEST_EXTENSION289"

LIVE = T / "live_evaluation"

OUT = T / "gradcam_preparation"

OUT.mkdir(parents=True, exist_ok=True)

LOCK = (
    P / "results/fusion_v6/final_component/"
    "fusion_v6_FROZEN.json"
)

EXPECTED_LOCK = (
    "8f3071e3c20c5986842101ad81cd50c7d"
    "3102152d73abb6ad9c2adc6422937d1"
)

print("=" * 70)
print("TEST289 - GRADCAM EVALUATION PREPARATION")
print("=" * 70)


# ============================================================
# INTEGRITY FUNCTIONS
# ============================================================

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def as_bool(value):

    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    value = str(value).strip().lower()

    if value in ["true", "1", "1.0"]:
        return True

    if value in ["false", "0", "0.0"]:
        return False

    raise ValueError(
        f"Invalid boolean value: {value}"
    )


assert sha(LOCK) == EXPECTED_LOCK

print("Frozen Fusion V6 lock: PASS")


# ============================================================
# LOAD ORIGINAL INPUTS
# ============================================================

manifest_path = (
    F / "TEST_EXTENSION/"
    "TEST_EXTENSION289_preparation/"
    "TEST_EXTENSION289_preliminary_manifest.csv"
)

live_path = LIVE / "case_predictions.csv"

amendment_path = (
    T / "exif_orientation_amendment.json"
)

reference_path = (
    F / "TEST515/gradcam_preparation/"
    "test515_gradcam_evaluation_manifest.csv"
)

protected = {}

for path in [
    LOCK,
    manifest_path,
    live_path,
    amendment_path,
    reference_path
]:

    protected[str(path)] = sha(path)

manifest = pd.read_csv(manifest_path)

live = pd.read_csv(live_path)

reference = pd.read_csv(reference_path)

amendment = read_json(amendment_path)

assert len(manifest) == 289
assert len(live) == 289

assert manifest.sha256.is_unique
assert live.sha256.is_unique

assert set(manifest.sha256) == set(live.sha256)

assert manifest.label.sum() == 63
assert manifest.bbox_count.sum() == 66

live = live.set_index("sha256")

original_exif = amendment["original_image"]

canonical_exif = amendment["canonical_image"]

assert sha(
    original_exif["path"]
) == original_exif["sha256"]

assert sha(
    canonical_exif["path"]
) == canonical_exif["sha256"]

print("Original manifests: PASS")
print("EXIF amendment integrity: PASS")


# ============================================================
# PREPARE EACH IMAGE
# ============================================================

records = []
anatomy_records = []

canonical_count = 0

for number, row in enumerate(
    manifest.itertuples(index=False),
    1
):

    identity = row.sha256

    prediction = live.loc[identity]

    original_image = Path(row.image_path)

    assert sha(original_image) == identity

    protected[str(original_image)] = identity

    image_path = original_image

    if identity == original_exif["sha256"]:

        assert str(row.review_id) == str(
            amendment["affected_review_id"]
        )

        image_path = Path(
            canonical_exif["path"]
        )

        canonical_count += 1

    image_hash = sha(image_path)

    protected[str(image_path)] = image_hash

    with Image.open(image_path) as img:

        orientation = img.getexif().get(274, 1)

        assert orientation == 1, image_path

        width, height = ImageOps.exif_transpose(
            img
        ).size

    # --------------------------------------------------------
    # Full Fusion V6 prediction cache
    # --------------------------------------------------------

    prediction_path = (
        LIVE / "case_predictions"
        / f"{identity}.json"
    )

    cache = read_json(prediction_path)

    assert cache["sha256"] == identity

    cached_image_hash = sha(cache["image_path"])

    assert (
        cache["cache_identity"]["fusion_lock_sha256"]
        == EXPECTED_LOCK
    )

    if identity == original_exif["sha256"]:

        # Explicit exception for the documented EXIF amendment.
        assert cached_image_hash == original_exif["sha256"]

        assert image_hash == canonical_exif["sha256"]

        assert (
            cache["cache_identity"]["protocol_sha256"]
            == "52f440c51fb1b197efdad3487c67bebd3a4fd421f5e81b8e843651c2982d3a9d"
        )

        assert (
            cache["cache_identity"]["evaluation_script_sha256"]
            == "71457f2e40aaba0b755d7d36b5c8015d9c068fb3f2bf7c45f05a07ae23acc72b"
        )

        assert int(row.label) == 0
        assert int(row.bbox_count) == 0

        print(
            "EXIF amended cache metadata: PASS",
            flush=True
        )

    else:

        assert cached_image_hash == image_hash

    pred = cache["prediction"]

    assert abs(
        float(pred["classification_threshold"])
        - 0.56
    ) < 1e-10

    assert not as_bool(
        pred["classifier_hard_gate_applied"]
    )

    assert not as_bool(
        pred["automatic_diagnostic_override"]
    )

    prediction_hash = sha(prediction_path)

    protected[str(prediction_path)] = (
        prediction_hash
    )

    # --------------------------------------------------------
    # Anatomy arrays
    # --------------------------------------------------------

    anatomy_path = Path(
        cache["arrays_path"]
    )

    anatomy_hash = sha(anatomy_path)

    assert anatomy_hash == cache["arrays_sha256"]

    protected[str(anatomy_path)] = anatomy_hash

    with np.load(
        anatomy_path,
        allow_pickle=False
    ) as archive:

        masks = archive["anatomy_masks"]

        union = archive["anatomy_union"]

        assert masks.shape == (
            3, height, width
        ), (identity, masks.shape, width, height)

        assert union.shape == (
            height, width
        )

        assert masks.dtype == np.bool_
        assert union.dtype == np.bool_

        assert np.array_equal(
            np.any(masks, axis=0),
            union
        )

        pixels = masks.sum(
            axis=(1, 2)
        ).astype(int)

        union_pixels = int(union.sum())

    anatomy_available = as_bool(
        pred["anatomy_available"]
    )

    assert anatomy_available == as_bool(
        prediction.anatomy_available
    )

    # --------------------------------------------------------
    # Ground truth boxes
    # --------------------------------------------------------

    gt = json.loads(row.boxes_json)

    assert len(gt) == row.bbox_count

    boxes_xywh = []

    for box in gt:

        x1, y1, x2, y2 = map(
            float,
            box["xyxy"]
        )

        assert 0 <= x1 < x2 <= 1
        assert 0 <= y1 < y2 <= 1

        boxes_xywh.append([

            (x1 + x2) / 2,

            (y1 + y2) / 2,

            x2 - x1,

            y2 - y1
        ])

    assert bool(boxes_xywh) == bool(row.label)

    # --------------------------------------------------------
    # Original label file
    # --------------------------------------------------------

    label_path = None
    label_hash = None

    if pd.notna(row.label_path):

        candidate = Path(
            str(row.label_path)
        )

        if candidate.is_file():

            label_path = str(candidate)

            label_hash = sha(candidate)

            protected[label_path] = label_hash

    # --------------------------------------------------------
    # Classifier and detector evidence
    # --------------------------------------------------------

    classifier_prediction = int(
        as_bool(pred["fractureDetected"])
    )

    classifier_probability = float(
        pred["fracture_probability"]
    )

    assert classifier_prediction == int(
        as_bool(prediction.pred_fracture)
    )

    assert abs(

        classifier_probability

        - float(
            prediction.fracture_probability
        )

    ) < 1e-8

    assert int(row.label) == int(
        as_bool(prediction.gt_fracture)
    )

    classifier_fn = bool(

        row.label == 1

        and classifier_prediction == 0
    )

    detector_iou = (

        float(prediction.top1_iou)

        if row.label == 1

        else np.nan
    )

    detector_hit50 = (

        float(detector_iou >= 0.5)

        if row.label == 1

        else np.nan
    )

    # --------------------------------------------------------
    # Compatible 31-column manifest
    # --------------------------------------------------------

    anatomy_record = {

        "sha256": identity,

        "anatomy_available":
            anatomy_available,

        "distal_pixels":
            int(pixels[0]),

        "proximal_pixels":
            int(pixels[1]),

        "shaft_pixels":
            int(pixels[2]),

        "union_pixels":
            union_pixels,

        "union_fraction":
            union_pixels / (width * height)
    }

    anatomy_records.append(anatomy_record)

    records.append({

        "sha256": identity,

        "image_path": str(image_path),

        "image_file_sha256": image_hash,

        "original_image_sha256": identity,

        "exact_image_match":
            image_hash == identity,

        "label_path": label_path,

        "label_sha256": label_hash,

        "label": int(row.label),

        "source": row.source,

        "patient_group": row.patient_group,

        "width": width,

        "height": height,

        "bbox_count": len(boxes_xywh),

        "gt_boxes_xywh":
            json.dumps(boxes_xywh),

        "prediction_path":
            str(prediction_path),

        "prediction_sha256":
            prediction_hash,

        "anatomy_path":
            str(anatomy_path),

        "anatomy_sha256":
            anatomy_hash,

        **{
            k: v
            for k, v in anatomy_record.items()
            if k != "sha256"
        },

        "classifier_gt_label":
            int(row.label),

        "classifier_probability":
            classifier_probability,

        "classifier_prediction":
            classifier_prediction,

        "classifier_false_negative":
            classifier_fn,

        "detector_top1_iou":
            detector_iou,

        "detector_top1_hit50":
            detector_hit50,

        "detector_candidate_count":
            int(prediction.detector_candidate_count)
    })

    if number % 50 == 0 or number == 289:

        print(
            f"[{number}/289] Verified",
            flush=True
        )


# ============================================================
# FINAL VALIDATION
# ============================================================

result = pd.DataFrame(records)

anatomy_audit = pd.DataFrame(
    anatomy_records
)

assert len(result) == 289

assert result.sha256.is_unique

assert result.label.sum() == 63

assert result.bbox_count.sum() == 66

assert canonical_count == 1

assert (~result.exact_image_match).sum() == 1

assert set(result.columns) == set(
    reference.columns
)

result = result[reference.columns]

assert result.shape == (289, 31)

assert result.classifier_false_negative.sum() == 13

assert result.detector_top1_hit50.sum() == 34

assert result[
    "classifier_probability"
].between(0, 1).all()

print("\nManifest schema compatibility: PASS")

print("Classifier FN reproduction: PASS")

print("Detector Hit@50 reproduction: PASS")


# ============================================================
# VERIFY ORIGINAL INPUTS UNCHANGED
# ============================================================

for path, expected in protected.items():

    assert sha(path) == expected, path

assert sha(LOCK) == EXPECTED_LOCK

print("Original input integrity: PASS")


# ============================================================
# SAVE OUTPUTS
# ============================================================

output_manifest = (
    OUT / "test289_gradcam_evaluation_manifest.csv"
)

output_anatomy = (
    OUT / "anatomy_cache_audit.csv"
)

result.to_csv(
    output_manifest,
    index=False
)

anatomy_audit.to_csv(
    output_anatomy,
    index=False
)

report = {

    "status":
        "TEST289_GRADCAM_INPUTS_READY",

    "test289_images": len(result),

    "positive_images":
        int(result.label.sum()),

    "negative_images":
        int(result.label.eq(0).sum()),

    "ground_truth_boxes":
        int(result.bbox_count.sum()),

    "verified_anatomy_cache_files":
        len(anatomy_audit),

    "anatomy_available_images":
        int(result.anatomy_available.sum()),

    "classifier_false_negatives":
        int(result.classifier_false_negative.sum()),

    "detector_top1_hit50_count":
        int(result.detector_top1_hit50.sum()),

    "canonical_exif_images":
        canonical_count,

    "missing_label_files":
        int(result.label_path.isna().sum()),

    "manifest_columns":
        len(result.columns),

    "test515_schema_compatible":
        True,

    "ground_truth_source":
        "TEST_EXTENSION289_PRELIMINARY_MANIFEST",

    "prediction_source":
        "LIVE_FULL_FUSION_V6",

    "anatomy_source":
        "VERIFIED_FULL_FUSION_V6_NPZ",

    "manifest_sha256":
        sha(output_manifest),

    "anatomy_audit_sha256":
        sha(output_anatomy),

    "fusion_lock_sha256":
        sha(LOCK),

    "protected_input_files":
        len(protected),

    "original_inputs_unchanged":
        True,

    "new_neural_network_inference":
        False,

    "parameter_optimization":
        False,

    "test_based_model_selection":
        False
}

(
    OUT / "test289_gradcam_preparation_report.json"
).write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\n[FINAL REPORT]")

for key, value in report.items():

    print(key, ":", value)

print("\n[SOURCE DISTRIBUTION]")

print(
    result.groupby("source")
    .label.agg(["count", "sum"])
    .to_string()
)

print("\nOutput:", OUT)

print("\nTEST289 GRADCAM PREPARATION COMPLETE")
