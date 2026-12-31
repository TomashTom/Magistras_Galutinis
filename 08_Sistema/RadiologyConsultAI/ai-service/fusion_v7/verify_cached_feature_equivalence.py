import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

from decision import FrozenV7K5, sha256
from feature_builder import build_features, CLS

V7 = Path(sys.argv[1])
BASE = V7 / "results/test1016_inference"

engine = FrozenV7K5()

reference_path = V7 / "data/test1016_unified_features.csv"

assert sha256(reference_path) == (
    "15006a0e2f212857c1d0a594a5aa7142ae0a27d86029c0080f920ff9228632a5"
)

reference = pd.read_csv(reference_path).set_index("sha256")

registries = {}

for component in ("classifier", "detector", "anatomy", "gradcam"):
    frame = pd.read_csv(
        BASE / component / f"{component}_prediction_manifest.csv"
    )

    if component == "classifier":
        frame = frame[frame.method.eq("MIX_G")]

    frame = frame[frame.sha256.isin(reference.index)]

    assert frame.sha256.is_unique

    registries[component] = frame.set_index("sha256")

individual = pd.read_csv(
    BASE / "classifier/individual_classifier_predictions.csv"
)

individual = individual[
    individual.method.eq("MIX_G")
    & individual.model_id.isin(CLS)
]

probabilities = individual.pivot(
    index="sha256",
    columns="model_id",
    values="probability"
)

def verified(path, expected):
    path = Path(path)
    assert sha256(path) == expected, path
    return path

# Deterministic engineering sample covering the dataset,
# cohorts and availability conditions, without retuning.

selected = set(
    reference.index[
        np.linspace(0, len(reference) - 1, 32, dtype=int)
    ]
)

for _, group in reference.groupby(["source", "cohort"]):
    selected.add(group.index[0])

for name in ("loc_available", "anat_available", "cam_available"):
    for _, group in reference.groupby(name):
        selected.add(group.index[0])

max_error = 0.0
mismatches = 0
checked_values = 0

columns = list(engine.features) + ["cls_g_decision"]

for digest in sorted(selected):

    c1, c2 = [
        float(probabilities.loc[digest, model])
        for model in CLS
    ]

    cm = registries["classifier"].loc[digest]

    assert abs((c1 + c2) / 2 - cm.fracture_probability) < 1e-5

    dm = registries["detector"].loc[digest]
    am = registries["anatomy"].loc[digest]
    gm = registries["gradcam"].loc[digest]

    detector = json.loads(
        verified(dm.prediction_path, dm.prediction_sha256)
        .read_text(encoding="utf-8-sig")
    )

    points = json.loads(
        verified(gm.points_path, gm.points_sha256)
        .read_text(encoding="utf-8-sig")
    )

    assert detector["sha256"] == digest
    assert points["sha256"] == digest
    assert detector["anatomy_mask_sha256"] == am.mask_sha256
    assert points["anatomy_mask_sha256"] == am.mask_sha256

    with np.load(
        verified(am.mask_path, am.mask_sha256),
        allow_pickle=False
    ) as z:
        masks = z["masks"].astype(bool)
        union = z["union_mask"].astype(bool)

    with np.load(
        verified(gm.heatmap_path, gm.heatmap_sha256),
        allow_pickle=False
    ) as z:
        heat = z["CAM_A"].astype(float)

    calculated = build_features(
        c1,
        c2,
        detector,
        masks,
        union,
        points["methods"]["CAM_A"]["points"],
        heat
    )

    assert set(calculated) == set(columns)

    actual = np.asarray(
        [calculated[k] for k in columns],
        dtype=float
    )

    expected = reference.loc[digest, columns].to_numpy(dtype=float)

    errors = np.abs(actual - expected)

    max_error = max(max_error, float(errors.max()))
    mismatches += int((errors > 1e-10).sum())
    checked_values += len(columns)

    print(
        digest[:12],
        "| features:", len(columns),
        "| max error:", float(errors.max())
    )

report = {
    "stage": "V7.53.4",
    "images_checked": len(selected),
    "k5_features": len(engine.features),
    "control_feature": "cls_g_decision",
    "feature_values_checked": checked_values,
    "maximum_absolute_difference": max_error,
    "feature_mismatches": mismatches,
    "cached_feature_equivalence": mismatches == 0,
    "live_neural_pipeline_verified": False
}

out = Path(__file__).parent / "cached_feature_equivalence.json"

out.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n=== V7.53.4 RESULT ===")
print(json.dumps(report, indent=2))

assert mismatches == 0

print("V7 FEATURE CALCULATIONS: PASS")
