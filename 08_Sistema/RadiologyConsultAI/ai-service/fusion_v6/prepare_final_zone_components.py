from pathlib import Path
import ast
import hashlib
import json

import numpy as np
import pandas as pd

from PIL import Image

P = Path("Magistras_Naujas_Nepriklausomas_Tyrimas")
R = P / "results/fusion_v6"
C = R / "final_test_evaluation/TEST1016/component_analysis"

OUT = C / "zone_final_comprehensive"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("FINAL ZONE - ORIGINAL FUNCTION PREPARATION")
print("=" * 65)

ZONES = ["Distal", "Proximal", "Shaft"]

config_path = R / "final_component/fusion_v6_config.json"
lock_path = R / "final_component/fusion_v6_FROZEN.json"

config = json.loads(
    config_path.read_text(encoding="utf-8-sig")
)

registry = json.loads(
    (
        R / "final_zone_evaluation/zone_method_registry.json"
    ).read_text(encoding="utf-8-sig")
)

methods = {
    key: registry["methods"][key]
    for key in [
        "Z01_CENTER",
        "Z02_OVERLAP",
        "Z03_DISTANCE",
        "Z04_CAM_A_TOP1",
        "Z07_OVERLAP_CAM_ENERGY",
        "Z08_FULL_EQUAL"
    ]
}

methods.update({
    "A01_OVERLAP_DISTANCE": [
        ["bbox_fraction", 0.5],
        ["distance_support", 0.5]
    ],
    "A02_OVERLAP_CAM": [
        ["bbox_fraction", 0.5],
        ["cam_a_top1_inside", 0.5]
    ],
    "A03_DISTANCE_CAM": [
        ["distance_support", 0.5],
        ["cam_a_top1_inside", 0.5]
    ]
})

assert methods["Z08_FULL_EQUAL"] == (
    config["zone_fusion"]["definition"]
)

namespace = {
    "np": np,
    "Image": Image,
    "ZONES": ZONES,
    "UNCERTAIN": "Uncertain",
    "CAM_METHODS": ["CAM_A"],
    "MAP_METHODS": ["CAM_A"],
    "METHODS": methods
}

required = {
    "build_final_zone_fusion_features.py": {
        "point_in_mask",
        "bbox_pixels",
        "geometry_features",
        "map_features",
        "zone_features"
    },
    "evaluate_final_fusion_v6_zones.py": {
        "normalize",
        "score_columns",
        "evidence_vector",
        "predict_zone"
    }
}

for filename, names in required.items():

    path = P / filename

    tree = ast.parse(
        path.read_text(encoding="utf-8-sig")
    )

    nodes = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in names
    ]

    assert {node.name for node in nodes} == names

    exec(
        compile(
            ast.Module(body=nodes, type_ignores=[]),
            str(path),
            "exec"
        ),
        namespace
    )

print("[1/5] Original functions loaded: PASS")

df = pd.read_csv(
    C / "fusion_v6_test1016_components.csv",
    low_memory=False
)

assert len(df) == 1016
assert df["sha256"].is_unique

m515 = pd.read_csv(
    R / "final_test_evaluation/TEST515/"
    "end_to_end_preparation/test515_end_to_end_manifest.csv"
)

test501 = df[
    ~df["sha256"].isin(m515["sha256"])
].copy()

positive = test501[
    test501["gt_zone"].isin(ZONES)
].copy()

assert len(test501) == 501
assert len(positive) == 169

print("[2/5] TEST501 identity: PASS")

print("\n[GT ZONE DISTRIBUTION]")
print(
    test501["gt_zone"].value_counts(
        dropna=False
    ).to_string()
)

print("\n[3/5] VALID prediction reproduction")

valid = pd.read_csv(
    R / "final_zone_features/predicted_bbox_zone_features.csv"
)

reference = pd.read_csv(
    R / "final_zone_evaluation/predicted_bbox_zone_predictions.csv"
)

reference = reference[
    reference["method"] == "Z08_FULL_EQUAL"
].copy()

assert valid["sha256"].is_unique
assert reference["sha256"].is_unique

check = valid.merge(
    reference[[
        "sha256",
        "predicted_zone",
        "zone_confidence",
        "zone_margin",
        "distal_score",
        "proximal_score",
        "shaft_score"
    ]],
    on="sha256",
    validate="one_to_one"
)

assert len(check) == 348

predict_zone = namespace["predict_zone"]

zone_mismatches = 0
score_errors = []

for _, row in check.iterrows():

    zone, confidence, margin, scores = predict_zone(
        row, "Z08_FULL_EQUAL"
    )

    zone_mismatches += int(
        zone != row["predicted_zone"]
    )

    expected = np.array([
        row["distal_score"],
        row["proximal_score"],
        row["shaft_score"]
    ], dtype=float)

    score_errors.append(
        float(np.max(np.abs(scores - expected)))
    )

print("VALID images:", len(check))
print("Zone mismatches:", zone_mismatches)
print("Maximum score difference:", max(score_errors))

assert zone_mismatches == 0
assert max(score_errors) < 1e-8

print("VALID reproduction: PASS")

print("\n[4/5] Runtime cache and feature construction")

def resolve(value):

    path = Path(str(value))

    if path.exists():
        return path

    path = P / path

    if path.exists():
        return path

    raise FileNotFoundError(value)

sample = positive.iloc[0]

with np.load(
    resolve(sample["arrays_path"]),
    allow_pickle=False
) as data:

    for key in data.files:
        print(
            key,
            "| shape:", data[key].shape,
            "| dtype:", data[key].dtype
        )

payload = json.loads(
    resolve(sample["json_path"])
    .read_text(encoding="utf-8-sig")
)

prediction = payload["prediction"]

print("BBox:", prediction.get("bbox"))
print("CAM point:", prediction.get("gradcam_points", [])[:1])
print("Zone scores:", prediction.get("zone_scores"))

print("\n[ORIGINAL RUNTIME FEATURE BLOCK]")

runtime = (
    P / "fusion_v6_final.py"
).read_text(
    encoding="utf-8-sig"
).splitlines()

for i in range(770, min(850, len(runtime))):

    if runtime[i].strip():
        print(f"{i+1}: {runtime[i]}")

print("\n[5/5] VALID statistical comparison")

stats = pd.read_csv(
    R / "final_zone_statistics/"
    "paired_grouped_bootstrap_differences.csv"
)

stats = stats[
    (stats["candidate"] == "Z08_FULL_EQUAL")
    & (stats["comparator"] == "Z07_OVERLAP_CAM_ENERGY")
]

print(
    stats[[
        "cohort",
        "metric",
        "difference",
        "ci95_low",
        "ci95_high"
    ]].round(5).to_string(index=False)
)

print("\nORIGINAL FUNCTION PREPARATION COMPLETE")
