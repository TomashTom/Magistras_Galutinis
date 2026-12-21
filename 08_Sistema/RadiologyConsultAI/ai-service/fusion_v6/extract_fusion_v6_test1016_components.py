from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd

ROOT = Path(
    "Magistras_Naujas_Nepriklausomas_Tyrimas/"
    "results/fusion_v6/final_test_evaluation"
)

OUT = ROOT / "TEST1016/component_analysis"

INPUT = ROOT / "TEST1016/fusion_v6_test1016_per_image.csv"

FOLDERS = {
    "TEST212": ROOT / "TEST212/live_evaluation/case_predictions",
    "TEST289": (
        ROOT / "TEST_EXTENSION/TEST_EXTENSION289/"
        "live_evaluation/case_predictions"
    ),
    "TEST515": ROOT / "TEST515/live_evaluation/case_predictions",
}

CLASSIFIERS = [
    "V4_ConvNeXtTiny",
    "V4_EfficientNetV2S",
    "V4_ResNet50",
    "V4_SwinTiny",
    "V5_ConvNeXtTiny",
    "V5_EfficientNetV2S",
    "V5_ResNet50",
    "V5_SwinTiny",
]

DETECTORS = [
    "YOLO11s_V5_C",
    "YOLO26s_V5_C",
    "YOLOv8s_V5_C",
    "FasterRCNN_V5_A",
]

def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

original_hash = file_hash(INPUT)

base = pd.read_csv(INPUT)

assert len(base) == 1016
assert base.sha256.is_unique

records = []
identities = []
array_examples = {}
missing_arrays = []
array_hash_mismatches = []

print("=" * 75)
print("FUSION V6 - COMPONENT DATA EXTRACTION")
print("=" * 75)

for dataset, folder in FOLDERS.items():

    files = sorted(folder.rglob("*.json"))

    expected = {
        "TEST212": 212,
        "TEST289": 289,
        "TEST515": 515,
    }[dataset]

    assert len(files) == expected, (
        dataset, len(files), expected
    )

    print(f"\n{dataset}: {len(files)} JSON files")

    for path in files:

        with open(path, encoding="utf-8-sig") as f:
            obj = json.load(f)

        p = obj["prediction"]
        identity = obj["cache_identity"]

        assert p["pipeline"] == "FUSION_V6_STANDARD"
        assert p["classifier_method"] == "MIX_B"
        assert abs(float(p["classification_threshold"]) - 0.56) < 1e-10
        assert not p["classifier_hard_gate_applied"]
        assert not p["automatic_diagnostic_override"]
        assert p["detector_method"] == "MIX_FULL_HYBRID"
        assert p["anatomy_method"] == "MIX_E"
        assert p["gradcam_method"] == "CAM_A"
        assert p["zone_method"] == "Z08_FULL_EQUAL"

        identities.append({
            "dataset": dataset,
            "fusion_lock_sha256": identity["fusion_lock_sha256"],
            "configuration_sha256": identity["configuration_sha256"],
            "runtime_sha256": identity["runtime_sha256"],
            "protocol_sha256": identity.get("protocol_sha256"),
            "protocol_hash_available": bool(identity.get("protocol_sha256")),
        })

        row = {
            "sha256": obj["sha256"],
            "json_dataset": dataset,
            "json_test_id": obj["test_id"],
            "json_path": str(path.resolve()),
            "json_fracture_probability": p["fracture_probability"],
            "json_pred_fracture": int(p["fractureDetected"]),
            "classifier_method": p["classifier_method"],
            "detector_method": p["detector_method"],
            "anatomy_method": p["anatomy_method"],
            "gradcam_method": p["gradcam_method"],
            "zone_method": p["zone_method"],
            "arrays_path": obj.get("arrays_path"),
        }

        # Individual classifier probabilities

        probabilities = p["individual_classifier_probabilities"]

        assert set(probabilities) == set(CLASSIFIERS)

        for model in CLASSIFIERS:
            row[f"prob_{model}"] = probabilities[model]

        values = np.array([
            probabilities[m] for m in CLASSIFIERS
        ])

        row["classifier_probability_mean"] = values.mean()
        row["classifier_probability_std"] = values.std()
        row["classifier_probability_min"] = values.min()
        row["classifier_probability_max"] = values.max()
        row["classifier_probability_range"] = np.ptp(values)

        row["classifier_v4_mean"] = values[:4].mean()
        row["classifier_v5_mean"] = values[4:].mean()

        # Diagnostic votes only, not optimized thresholds

        row["classifier_votes_positive_at_050"] = int(
            (values >= 0.50).sum()
        )

        row["classifier_votes_positive_at_056"] = int(
            (values >= 0.56).sum()
        )

        # Detector consensus

        dc = p.get("detector_consensus", {})

        for key in [
            "available",
            "support50_count",
            "support50_fraction",
            "mean_best_iou",
        ]:
            row[f"detector_consensus_{key}"] = dc.get(key)

        per_model = dc.get("per_model", {})

        for model in DETECTORS:
            row[f"detector_agreement_{model}"] = (
                per_model.get(model)
            )

        # Grad-CAM / detector agreement

        gc = p.get("gradcam_detector_agreement", {})

        for key in [
            "available",
            "top1_inside",
            "top3_support",
            "top5_support",
            "energy_inside_bbox",
        ]:
            row[f"cam_detector_{key}"] = gc.get(key)

        # Grad-CAM points

        points = p.get("gradcam_points") or []

        for i in range(5):

            point = points[i] if i < len(points) else {}

            for key in ["x", "y", "score"]:
                row[f"cam_top{i+1}_{key}"] = point.get(key)

        # Saved array integrity

        raw_array_path = obj.get("arrays_path")

        if raw_array_path:

            array_path = Path(raw_array_path)

            if array_path.is_file():

                actual_hash = file_hash(array_path)

                if actual_hash != obj.get("arrays_sha256"):
                    array_hash_mismatches.append(obj["sha256"])

                if dataset not in array_examples:
                    array_examples[dataset] = array_path

            else:
                missing_arrays.append(obj["sha256"])

        else:
            missing_arrays.append(obj["sha256"])

        records.append(row)

# ============================================================
# VERIFY CONFIGURATION
# ============================================================

identity_df = pd.DataFrame(identities)

for col in [
    "fusion_lock_sha256",
    "configuration_sha256",
    "runtime_sha256",
]:

    print(f"\n{col}:")
    print("Unique values:", identity_df[col].nunique())

    assert identity_df[col].nunique() == 1

# ============================================================
# MERGE
# ============================================================

components = pd.DataFrame(records)

assert len(components) == 1016
assert components.sha256.is_unique

assert set(base.sha256) == set(components.sha256)

data = base.merge(
    components,
    on="sha256",
    how="inner",
    validate="one_to_one"
)

assert len(data) == 1016

assert (
    data.evaluation_subset == data.json_dataset
).all()

assert (
    data.test_id.astype(str) == data.json_test_id.astype(str)
).all()

assert np.allclose(
    data.fracture_probability,
    data.json_fracture_probability,
    atol=1e-10,
    rtol=0
)

assert (
    data.pred_fracture == data.json_pred_fracture
).all()

prob_cols = [f"prob_{m}" for m in CLASSIFIERS]

assert data[prob_cols].notna().all().all()

assert (
    (data[prob_cols] >= 0)
    & (data[prob_cols] <= 1)
).all().all()

# ============================================================
# ASSIGN ERROR GROUPS
# ============================================================

data["outcome"] = np.select(
    [
        (data.gt_fracture == 1) & (data.pred_fracture == 1),
        (data.gt_fracture == 0) & (data.pred_fracture == 0),
        (data.gt_fracture == 0) & (data.pred_fracture == 1),
        (data.gt_fracture == 1) & (data.pred_fracture == 0),
    ],
    ["TP", "TN", "FP", "FN"],
    default="UNKNOWN"
)

assert "UNKNOWN" not in data.outcome.values

# ============================================================
# SAVE
# ============================================================

assert not missing_arrays, missing_arrays
assert not array_hash_mismatches, array_hash_mismatches

OUT.mkdir(parents=True, exist_ok=True)

data.to_csv(
    OUT / "fusion_v6_test1016_components.csv",
    index=False
)

identity_df.drop_duplicates().to_csv(
    OUT / "component_configuration_identity.csv",
    index=False
)

# ============================================================
# TERMINAL SUMMARY
# ============================================================

print("\n[1] COMPONENT DATA INTEGRITY")

print("Merged rows:", len(data))
print("Unique SHA256:", data.sha256.nunique())
print("Columns:", len(data.columns))
print("Individual classifiers:", len(CLASSIFIERS))
print("Individual detector agreement fields:", len(DETECTORS))
print("Missing classifier probabilities:",
      data[prob_cols].isna().sum().sum())

print("\n[2] OUTCOME DISTRIBUTION")

print(data.outcome.value_counts().to_string())

print("\n[3] CLASSIFIER PROBABILITY MEANS BY OUTCOME")

cols = [
    "fracture_probability",
    *prob_cols,
    "classifier_probability_std",
    "classifier_v4_mean",
    "classifier_v5_mean",
]

print(
    data.groupby("outcome")[cols]
    .mean().T.round(4).to_string()
)

print("\n[4] DETECTOR AND GRAD-CAM AGREEMENT")

cols = [
    "detection_confidence",
    "detector_consensus_support50_fraction",
    "detector_consensus_mean_best_iou",
    "cam_detector_top3_support",
    "cam_detector_top5_support",
    "cam_detector_energy_inside_bbox",
    "zone_confidence",
]

print(
    data.groupby("outcome")[cols]
    .mean().T.round(4).to_string()
)

print("\n[5] SAVED ARRAYS")

print("Missing arrays:", len(missing_arrays))
print("Array hash mismatches:", len(array_hash_mismatches))

for dataset, path in array_examples.items():

    print(f"\n{dataset}")
    print("File type:", path.suffix)

    if path.suffix.lower() == ".npz":

        with np.load(path, allow_pickle=False) as arrays:

            for key in arrays.files:

                try:
                    arr = arrays[key]

                    print(
                        f"{key}: shape={arr.shape}, "
                        f"dtype={arr.dtype}"
                    )

                except ValueError as exc:
                    print(f"{key}: unavailable ({exc})")

    elif path.suffix.lower() == ".npy":

        arr = np.load(
            path,
            allow_pickle=False,
            mmap_mode="r"
        )

        print("Shape:", arr.shape)
        print("Dtype:", arr.dtype)

print("\n[6] MISSING COMPONENT VALUES")

missing = data[[
    c for c in components.columns
    if c.startswith(("prob_", "detector_", "cam_"))
]].isna().sum()

missing = missing[missing > 0]

print(missing.to_string() if len(missing) else "None")

print("\n[7] FINAL INTEGRITY")

assert file_hash(INPUT) == original_hash

print("Original TEST1016 predictions unchanged: True")
print("Model inference repeated: False")
print("Threshold optimization performed: False")
print("Output:", OUT.resolve())

print("\nCOMPONENT EXTRACTION COMPLETE")
