import json
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent

ROOT = (
    EXP / "results/detector_mix_v1"
    / "anatomy_integration"
)

STAT = ROOT / "statistical_analysis"

OUT = STAT / "implementation_verification"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("BOOTSTRAP IMPLEMENTATION VERIFICATION")
print("=" * 90)

source_path = (
    EXP / "run_detector_mix_patient_bootstrap.py"
)

source = source_path.read_text(
    encoding="utf-8-sig"
)

marker = "# Generate paired patient-group resamples"

assert marker in source

prefix = source.split(marker, 1)[0]

ns = {
    "__file__": str(source_path),
    "__name__": "bootstrap_verification"
}

exec(
    compile(
        prefix,
        str(source_path),
        "exec"
    ),
    ns
)

evaluate = ns["evaluate"]
evaluate_counts = ns["evaluate_counts"]

load_predictions = ns["load_predictions"]

caches = ns["caches"]

ground_truth = ns["ground_truth"]

labels = ns["labels"]
digests = ns["digests"]

metrics = ns["METRICS"]

resample_path = (
    STAT / "paired_bootstrap_resamples.npz"
)

with np.load(
    resample_path,
    allow_pickle=False
) as cached:

    all_counts = cached["all_counts"]

    known_counts = cached[
        "known_patient_counts"
    ]

    saved_digests = cached[
        "image_sha256"
    ].tolist()

assert saved_digests == digests

assert all_counts.shape == (5000, 154)
assert known_counts.shape == (5000, 154)

METHODS = [
    "A0_FULL_HYBRID",
    "A1_NO_ANATOMY",
    "A3_NO_POST_ANATOMY",
    "A6_NO_CONSENSUS",
    "A13_TWO_MODELS",
    "A18_INDIVIDUAL_YOLO11s_V5_C"
]

rng = np.random.default_rng(20261216)

indices = rng.choice(
    5000,
    size=30,
    replace=False
)

records = []

def evaluate_explicit(
    predictions,
    counts
):

    duplicated_predictions = {}
    duplicated_ground_truth = {}
    duplicated_labels = {}

    original_labels = dict(
        zip(digests, labels)
    )

    for digest, count in zip(
        digests,
        counts
    ):

        for copy_index in range(
            int(count)
        ):

            name = (
                f"{digest}__"
                f"{copy_index:05d}"
            )

            duplicated_predictions[name] = (
                predictions[digest]
            )

            duplicated_ground_truth[name] = (
                ground_truth[digest]
            )

            duplicated_labels[name] = int(
                original_labels[digest]
            )

    globals_dict = evaluate.__globals__

    old_gt = globals_dict["ground_truth"]
    old_labels = globals_dict["labels"]

    try:

        globals_dict["ground_truth"] = (
            duplicated_ground_truth
        )

        globals_dict["labels"] = (
            duplicated_labels
        )

        result = evaluate(
            duplicated_predictions
        )

    finally:

        globals_dict["ground_truth"] = old_gt
        globals_dict["labels"] = old_labels

    return np.asarray([
        result[metric]
        for metric in metrics
    ])

for method in METHODS:

    predictions = load_predictions(
        method
    )

    for population, counts in [
        ("ALL_IMAGES", all_counts),
        ("KNOWN_PATIENTS", known_counts)
    ]:

        for index in indices:

            weights = counts[index]

            direct = evaluate_explicit(
                predictions,
                weights
            )

            accelerated = evaluate_counts(
                caches[method],
                weights
            )

            difference = np.abs(
                direct - accelerated
            )

            records.append({
                "method": method,

                "population": population,

                "bootstrap_index": int(index),

                "images_with_multiplicity":
                    int(weights.sum()),

                "maximum_difference":
                    float(difference.max()),

                **{
                    f"delta_{metric}":
                        float(delta)

                    for metric, delta in zip(
                        metrics,
                        difference
                    )
                }
            })

    print(
        f"{method}: completed",
        flush=True
    )

results = pd.DataFrame(records)

assert len(results) == 360

results.to_csv(
    OUT / "explicit_bootstrap_verification.csv",
    index=False,
    encoding="utf-8-sig"
)

summary = (
    results.groupby(
        ["method", "population"]
    )
    .maximum_difference
    .agg(["count", "mean", "max"])
    .reset_index()
)

print("\nVERIFICATION SUMMARY")

print(
    summary.to_string(index=False)
)

max_diff = float(
    results.maximum_difference.max()
)

mismatch_count = int(
    results.maximum_difference.gt(
        1e-8
    ).sum()
)

report = {
    "status": (
        "PASS"
        if mismatch_count == 0
        else "REQUIRES_REVIEW"
    ),

    "methods": len(METHODS),

    "populations": 2,

    "resamples_per_method_population": 30,

    "total_explicit_comparisons":
        len(results),

    "maximum_metric_difference":
        max_diff,

    "mismatches_above_tolerance":
        mismatch_count,

    "tolerance": 1e-8,

    "test_images_used": False,

    "new_gpu_inference": False,

    "new_training": False
}

(OUT / "verification_report.json").write_text(
    json.dumps(
        report,
        indent=2
    ),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

