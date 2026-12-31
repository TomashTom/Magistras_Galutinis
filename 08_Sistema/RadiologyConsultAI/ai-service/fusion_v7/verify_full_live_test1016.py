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
    data.assign(
        threshold_distance=(data.fracture_score - 0.30).abs()
    )
    .sort_values(["threshold_distance", "sha256"])
)

assert len(samples) == 1016

FEATURE_ATOL = 1e-4
SCORE_ATOL = 1e-6


runtime_hash = hashlib.sha256()

for name in ["live_pipeline.py", "feature_builder.py", "decision.py"]:
    runtime_hash.update(
        Path(__file__).with_name(name).read_bytes()
    )

checkpoint = Path(__file__).with_name(
    "live_test1016_" + runtime_hash.hexdigest()[:12] + ".jsonl"
)

records = []

if checkpoint.exists():
    records = [
        json.loads(line)
        for line in checkpoint.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

completed = {r["sha256"] for r in records}

assert len(completed) == len(records)
assert completed <= set(samples.sha256)

print("Previously completed:", len(completed))


pipeline = FusionV7Pipeline()

try:

    for row in samples.itertuples(index=False):

        if row.sha256 in completed:
            continue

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

        with checkpoint.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\\n")

        n = len(records)

        if n <= 10 or n % 25 == 0 or n == 1016:

            print(
                f"IMAGE {n}/1016",
                "| feature mismatches:",
                sum(r["feature_mismatches"] for r in records),
                "| score mismatches:",
                sum(r["score_difference"] > SCORE_ATOL for r in records),
                "| class mismatches:",
                sum(r["class_mismatch"] for r in records),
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
    "stage": "V7.53.6",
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
    "full_live_regression_passed": passed and len(records) == 1016,
    "full_live_test1016_completed": len(records) == 1016,
    "clinical_validation_completed": False,
    "v6_files_modified": 0,
    "details": records
}

out = Path(__file__).with_name("full_live_test1016_report.json")
out.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("\n=== V7.53.6 RESULT ===")

print(json.dumps(
    {k: v for k, v in report.items() if k != "details"},
    indent=2
))


if not passed:

    drift = [
        r for r in records
        if r["feature_mismatches"]
        or r["class_mismatch"]
        or r["score_difference"] > SCORE_ATOL
    ]

    print("Images requiring drift review:", len(drift))

    for r in drift[:10]:
        print(
            r["sha256"][:12],
            "| feature errors:", r["feature_mismatches"],
            "| score difference:", r["score_difference"],
            "| class mismatch:", r["class_mismatch"]
        )

print("\nREPORT:", out)
