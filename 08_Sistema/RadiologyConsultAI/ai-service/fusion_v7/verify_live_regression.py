import sys
import json
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fusion_v7.live_pipeline import FusionV7Pipeline


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


v7 = Path(sys.argv[1]).resolve()

manifest_path = (
    v7 / "results/test1016_inference/inference_manifest_1016.csv"
)

feature_path = v7 / "data/test1016_unified_features.csv"

prediction_path = (
    v7 / "results/test1016_frozen_predictions/test1016_frozen_predictions.csv"
)

assert sha(manifest_path) == (
    "2105aca4710521ec018520005b4ef10cd72a0f9b3180ba739e2564b3e79482e2"
)

assert sha(feature_path) == (
    "15006a0e2f212857c1d0a594a5aa7142ae0a27d86029c0080f920ff9228632a5"
)

assert sha(prediction_path) == (
    "bc5c2dd2b02b68e1dea8a29a8d5426ae160e19ce48ca3b08cf1df7a76dc14c3e"
)

manifest = pd.read_csv(manifest_path)
features = pd.read_csv(feature_path).set_index("sha256")

predictions = pd.read_csv(prediction_path)

predictions = predictions[
    predictions.candidate.eq("V7_K5_ABCD_HGB")
]

data = manifest.merge(
    predictions,
    on=["sha256", "source", "cohort"],
    validate="one_to_one"
)

assert len(data) == 1016
assert data.sha256.is_unique

samples = (
    data.sort_values("sha256")
    .groupby(["cohort", "pred_fracture"], as_index=False)
    .head(1)
)

assert len(samples) == 6

FEATURE_ATOL = 1e-4
SCORE_ATOL = 1e-6

records = []

pipeline = FusionV7Pipeline()

try:

    for row in samples.itertuples(index=False):

        path = Path(row.image_path)

        assert path.is_file(), path
        assert sha(path) == row.sha256

        result = pipeline.analyze(
            path,
            return_arrays=False,
            return_features=True
        )

        actual = result["features"]
        expected = features.loc[row.sha256]

        differences = {
            key: abs(float(value) - float(expected[key]))
            for key, value in actual.items()
        }

        top = sorted(
            differences.items(),
            key=lambda item: item[1],
            reverse=True
        )[:5]

        score_error = abs(
            result["diagnostic_score"] - row.fracture_score
        )

        mismatch = (
            result["fractureDetected"] != bool(row.pred_fracture)
        )

        record = {
            "sha256": row.sha256,
            "cohort": row.cohort,
            "features_checked": len(differences),
            "max_feature_difference": max(differences.values()),
            "feature_mismatches": sum(
                d > FEATURE_ATOL for d in differences.values()
            ),
            "score_difference": score_error,
            "class_mismatch": mismatch,
            "expected_score": float(row.fracture_score),
            "actual_score": result["diagnostic_score"],
            "zone": result["detected_zone"],
            "top_differences": dict(top),
            "timing_ms": result["timing"]
        }

        records.append(record)

        print(
            row.cohort,
            row.sha256[:12],
            "| expected:", round(row.fracture_score, 6),
            "| live:", round(result["diagnostic_score"], 6),
            "| feature errors:", record["feature_mismatches"],
            "| class mismatch:", mismatch,
            "| seconds:", round(result["timing"]["total_ms"] / 1000, 2),
            flush=True
        )

finally:
    pipeline.close()


passed = all(
    r["feature_mismatches"] == 0
    and r["score_difference"] <= SCORE_ATOL
    and not r["class_mismatch"]
    for r in records
)

report = {
    "stage": "V7.53.5",
    "status": "PASS" if passed else "DRIFT_REVIEW_REQUIRED",
    "images_checked": len(records),
    "features_checked": sum(r["features_checked"] for r in records),
    "max_feature_difference": max(
        r["max_feature_difference"] for r in records
    ),
    "feature_mismatches": sum(r["feature_mismatches"] for r in records),
    "max_score_difference": max(r["score_difference"] for r in records),
    "class_mismatches": sum(r["class_mismatch"] for r in records),
    "feature_tolerance": FEATURE_ATOL,
    "score_tolerance": SCORE_ATOL,
    "live_sample_regression_passed": passed,
    "full_live_test1016_completed": False,
    "clinical_validation_completed": False,
    "v6_files_modified": 0,
    "details": records
}

out = Path(__file__).with_name("live_regression_report.json")
out.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("\n=== V7.53.5 RESULT ===")

print(json.dumps(
    {k: v for k, v in report.items() if k != "details"},
    indent=2
))

if not passed:
    for r in records:
        if r["feature_mismatches"] or r["class_mismatch"] or r["score_difference"] > SCORE_ATOL:
            print("\nDRIFT:", r["sha256"][:12])
            print(json.dumps(r["top_differences"], indent=2))

print("\nREPORT:", out)
