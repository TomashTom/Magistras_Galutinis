import sys
import json
from pathlib import Path

import pandas as pd
import sklearn
import numpy as np

from decision import FrozenV7K5, sha256

v7_root = Path(sys.argv[1])

engine = FrozenV7K5()

features_path = v7_root / "data/test1016_unified_features.csv"

predictions_path = v7_root / (
    "results/test1016_frozen_predictions/"
    "test1016_frozen_predictions.csv"
)

assert sha256(features_path) == (
    "15006a0e2f212857c1d0a594a5aa7142ae0a27d86029c0080f920ff9228632a5"
)

assert sha256(predictions_path) == (
    "bc5c2dd2b02b68e1dea8a29a8d5426ae160e19ce48ca3b08cf1df7a76dc14c3e"
)

frame = pd.read_csv(features_path)

scores, decisions = engine.predict_frame(frame)

assert len(scores) == 1016
assert np.isfinite(scores).all()

print("MODEL:", type(engine.model).__name__)
print("SKLEARN:", sklearn.__version__)
print("FEATURES:", len(engine.features))
print("THRESHOLD:", engine.threshold)
print("PREDICTIONS:", len(scores))
print("POSITIVE DECISIONS:", int(decisions.sum()))

extra = [
    col for col in frame.columns
    if col not in engine.features
]

print("FEATURE TABLE METADATA:", extra)

frozen = pd.read_csv(predictions_path)
print("FROZEN PREDICTION COLUMNS:", list(frozen.columns))

for label in ("label", "y_true", "ground_truth", "target"):
    if label not in frame.columns:
        continue

    values = frame[label].to_numpy()

    if not set(np.unique(values)).issubset({0, 1}):
        continue

    metrics = {
        "TP": int(((values == 1) & (decisions == 1)).sum()),
        "TN": int(((values == 0) & (decisions == 0)).sum()),
        "FP": int(((values == 0) & (decisions == 1)).sum()),
        "FN": int(((values == 1) & (decisions == 0)).sum())
    }

    print("CONFUSION MATRIX:", json.dumps(metrics))

    expected = engine.lock["diagnostic_metrics_TEST1016"]

    assert all(metrics[k] == expected[k] for k in metrics)

    print("FROZEN CONFUSION MATRIX: PASS")
    break

print("\nV7 DECISION MODULE LOADED AND EXECUTED")
