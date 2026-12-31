import sys
import json
from pathlib import Path

import pandas as pd
import numpy as np

from decision import FrozenV7K5

V7 = Path(sys.argv[1])

engine = FrozenV7K5()

features = pd.read_csv(
    V7 / "data/test1016_unified_features.csv"
)

frozen = pd.read_csv(
    V7 / "results/test1016_frozen_predictions/"
    "test1016_frozen_predictions.csv"
)

scores, decisions = engine.predict_frame(features)

keys = ["sha256", "source", "cohort"]

current = features[keys].copy()
current["live_decision_score"] = scores
current["live_decision_class"] = decisions

candidates = [
    value for value in frozen["candidate"].unique()
    if str(value) in {"K5", "V7_K5_ABCD_HGB"}
]

assert len(candidates) == 1, frozen["candidate"].unique()

reference = frozen[
    frozen["candidate"] == candidates[0]
].copy()

joined = current.merge(
    reference,
    on=keys,
    how="outer",
    validate="one_to_one",
    indicator=True
)

assert len(joined) == 1016
assert joined["_merge"].eq("both").all()

assert np.allclose(reference["threshold"], 0.30)

difference = np.abs(
    joined["live_decision_score"] - joined["fracture_score"]
)

mismatches = (
    joined["live_decision_class"] != joined["pred_fracture"]
)

report = {
    "stage": "V7.53.3",
    "candidate": str(candidates[0]),
    "matched_images": len(joined),
    "score_max_absolute_difference": float(difference.max()),
    "score_mean_absolute_difference": float(difference.mean()),
    "class_mismatches": int(mismatches.sum()),
    "positive_decisions": int(decisions.sum()),
    "frozen_prediction_equivalence": bool(
        difference.max() < 1e-8 and mismatches.sum() == 0
    ),
    "live_neural_pipeline_verified": False
}

out = Path(__file__).parent / "frozen_prediction_equivalence.json"

out.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print(json.dumps(report, indent=2))

assert report["frozen_prediction_equivalence"]

print("\nV7 FROZEN PREDICTION EQUIVALENCE: PASS")
