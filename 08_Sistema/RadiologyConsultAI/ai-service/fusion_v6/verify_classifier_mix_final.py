import json
from pathlib import Path

import numpy as np
import pandas as pd

from classifier_mix_models import sha256_file

from classifier_mix_final import (
    ClassifierMIX,
    aggregate_cached
)

EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/classifier_mix_v1"
FINAL = ROOT / "final_component"
OUT = ROOT / "final_live_verification"

OUT.mkdir(parents=True, exist_ok=True)

PROB_TOLERANCE = 0.002
LOGIT_TOLERANCE = 0.02

lock_path = FINAL / "_FROZEN.json"
config_path = FINAL / "classifier_mix_config.json"

lock = json.loads(
    lock_path.read_text(encoding="utf-8-sig")
)

assert lock["status"] == "FROZEN"

original_lock_hash = sha256_file(lock_path)
original_config_hash = sha256_file(config_path)

assert original_config_hash == lock["config_sha256"]

# ==================================================
# Select verified optimization VALID cases
# ==================================================

valid_path = ROOT / "optimization_validation/_FROZEN.json"

assert sha256_file(valid_path) == (
    lock["validation_manifest_lock_sha256"]
)

valid_lock = json.loads(
    valid_path.read_text(encoding="utf-8-sig")
)

entry = next(
    x for x in valid_lock["optimization_manifests"]
    if x["group"] == "MODERN20"
)

manifest = Path(entry["path"])

assert sha256_file(manifest) == entry["sha256"]

valid = pd.read_csv(manifest)

cases = pd.read_csv(
    ROOT / "benchmark_final/benchmark_validation_cases.csv"
)

assert set(cases.sha256).issubset(set(valid.sha256))

# Include the persistent MIX B false-negative case.

hard_case_sha = (
    "45dd24d6083d893efba0eb7ef8de27a96"
    "c76cbc27bb50f15c7f4aeb56aa0ad05"
)

hard_case = valid[valid.sha256 == hard_case_sha]

assert len(hard_case) == 1

positive = cases[
    (cases.label == 1)
    & (cases.sha256 != hard_case_sha)
].head(3)

negative = cases[cases.label == 0].head(2)

cases = pd.concat(
    [positive, negative, hard_case],
    ignore_index=True
).drop_duplicates("sha256")

assert len(cases) == 6

assert set(cases.sha256).issubset(set(valid.sha256))

cases.to_csv(
    OUT / "verification_cases.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Load verified cached predictions
# ==================================================

registry_path = (
    ROOT / "inference_corrected/all_classifier_predictions.csv"
)

assert sha256_file(registry_path) == (
    lock["prediction_registry_sha256"]
)

registry = pd.read_csv(
    registry_path
).set_index(["model_id", "sha256"])

assert registry.index.is_unique

print("=" * 80)
print("CLASSIFIER MIX - FINAL LIVE REPRODUCTION")
print("=" * 80)

print("Frozen configuration:", original_config_hash)
print("Validation images:", len(cases))
print("Persistent FN case included: YES")
print("Probability tolerance:", PROB_TOLERANCE)
print("Logit tolerance:", LOGIT_TOLERANCE)

mix = ClassifierMIX(
    method="MIX_B",
    device="cuda:0",
    verify_hashes=True
)

records = []

try:

    for method in mix.methods:

        mix.load_method(method)

        config = mix.methods[method]

        print(
            f"\n{method} | {len(config['models'])} models",
            flush=True
        )

        for row in cases.itertuples(index=False):

            path = Path(row.image_path).resolve()

            assert path.is_relative_to(
                EXP.parent.resolve()
            )

            assert path.is_file()

            assert sha256_file(path) == row.sha256

            names = config["models"]

            p = np.asarray([
                registry.loc[
                    (m, row.sha256),
                    "probability"
                ]
                for m in names
            ], dtype=float)

            z = np.asarray([
                registry.loc[
                    (m, row.sha256),
                    "logit"
                ]
                for m in names
            ], dtype=float)

            expected = aggregate_cached(
                p,
                z,
                config,
                mix.stackers.get(method)
            )

            actual = mix.predict(
                path,
                method=method
            )

            actual_p = np.asarray([
                actual["individual_probabilities"][m]
                for m in names
            ])

            actual_z = np.asarray([
                actual["individual_logits"][m]
                for m in names
            ])

            # Runtime reports clipped probabilities.
            p_reference = np.clip(
                p, 1e-6, 1.0 - 1e-6
            )

            individual_difference = float(
                np.max(
                    np.abs(actual_p - p_reference)
                )
            )

            logit_difference = float(
                np.max(
                    np.abs(actual_z - z)
                )
            )

            score_difference = abs(
                actual["fracture_probability"]
                - expected["fracture_probability"]
            )

            same_decision = (
                actual["fracture_detected"]
                == expected["fracture_detected"]
            )

            passed = (
                individual_difference <= PROB_TOLERANCE
                and logit_difference <= LOGIT_TOLERANCE
                and score_difference <= PROB_TOLERANCE
                and same_decision
            )

            records.append({
                "method": method,
                "sha256": row.sha256,
                "label": int(row.label),

                "persistent_fn_case":
                    row.sha256 == hard_case_sha,

                "threshold":
                    actual["threshold"],

                "cached_probability":
                    expected["fracture_probability"],

                "live_probability":
                    actual["fracture_probability"],

                "live_prediction":
                    int(actual["fracture_detected"]),

                "model_disagreement":
                    actual["model_disagreement"],

                "probability_std":
                    actual["probability_std"],

                "max_individual_probability_difference":
                    individual_difference,

                "max_individual_logit_difference":
                    logit_difference,

                "mix_probability_difference":
                    score_difference,

                "same_decision":
                    same_decision,

                "total_ms":
                    actual["total_ms"],

                "status":
                    "PASS" if passed else "REVIEW"
            })

            print(
                f"  {row.sha256[:10]} | "
                f"GT={row.label} | "
                f"Pred={int(actual['fracture_detected'])} | "
                f"Score={actual['fracture_probability']:.6f} | "
                f"Diff={score_difference:.8f} | "
                f"{'PASS' if passed else 'REVIEW'}",
                flush=True
            )

finally:

    mix.close()

# ==================================================
# Save verification results
# ==================================================

result = pd.DataFrame(records)

assert len(result) == len(cases) * len(lock["methods"])

result.to_csv(
    OUT / "live_reproduction.csv",
    index=False,
    encoding="utf-8-sig"
)

summary = (
    result.groupby("method")
    .agg(
        images=("sha256", "size"),

        max_individual_difference=(
            "max_individual_probability_difference",
            "max"
        ),

        max_logit_difference=(
            "max_individual_logit_difference",
            "max"
        ),

        max_mix_difference=(
            "mix_probability_difference",
            "max"
        ),

        identical_decisions=(
            "same_decision",
            "sum"
        ),

        mean_total_ms=(
            "total_ms",
            "mean"
        )
    )
    .reset_index()
)

summary.to_csv(
    OUT / "live_reproduction_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nLIVE REPRODUCTION SUMMARY")

print(
    summary.round(8).to_string(index=False)
)

print("\nPERSISTENT FALSE NEGATIVE CASE")

hard_results = result[
    result.persistent_fn_case
]

print(
    hard_results[[
        "method",
        "label",
        "live_probability",
        "threshold",
        "live_prediction",
        "model_disagreement"
    ]].round(6).to_string(index=False)
)

hard_results.to_csv(
    OUT / "persistent_false_negative_case.csv",
    index=False,
    encoding="utf-8-sig"
)

passed = int(
    (result.status == "PASS").sum()
)

failed = len(result) - passed

# Verify that frozen artifacts were not modified.

assert sha256_file(lock_path) == original_lock_hash
assert sha256_file(config_path) == original_config_hash

for filename, expected in lock["artifact_sha256"].items():

    assert sha256_file(FINAL / filename) == expected

for filename, expected in lock["source_sha256"].items():

    assert sha256_file(EXP / filename) == expected

report = {
    "status": (
        "PASS" if failed == 0
        else "REVIEW_REQUIRED"
    ),

    "default_method": "MIX_B",
    "methods_verified": int(result.method.nunique()),
    "validation_images": len(cases),
    "live_checks": len(result),
    "passed": passed,
    "review_required": failed,

    "different_decisions":
        int((~result.same_decision).sum()),

    "probability_tolerance": PROB_TOLERANCE,
    "logit_tolerance": LOGIT_TOLERANCE,

    "persistent_fn_case_verified": True,

    "frozen_config_sha256":
        original_config_hash,

    "frozen_lock_sha256":
        original_lock_hash,

    "all_frozen_artifact_hashes_verified": True,
    "frozen_parameters_changed": False,
    "test_datasets_accessed": False
}

(OUT / "live_verification_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

assert failed == 0, (
    "Live reproduction requires review. "
    "Frozen parameters were not changed."
)

