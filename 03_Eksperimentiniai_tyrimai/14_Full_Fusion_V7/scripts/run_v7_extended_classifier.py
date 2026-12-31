
# Portable experiment workspace paths
import os as _v7_os
from pathlib import Path as _V7Path

_v7_script = _V7Path(__file__).resolve()

_v7_default_root = (
    _v7_script.parents[4]
    if _v7_script.parents[1].name == "14_Full_Fusion_V7"
    else _v7_script.parents[3]
)

_V7_ROOT = _V7Path(
    _v7_os.environ.get(
        "MAGISTRAS_ROOT",
        str(_v7_default_root)
    )
).resolve()

_V7_HISTORY = _V7Path(
    _v7_os.environ.get(
        "MAGISTRAS_HISTORY",
        str(_V7_ROOT.parent / "Magistras_Galutinis")
    )
).resolve()


import sys
sys.path.insert(0, str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas'))
import gc
import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from classifier_mix_final import ClassifierMIX

EXP = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas'))
FUSION = EXP / "results/fusion_v6"

BASE = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas/Full_Fusion_V7_Experimental/results/final_zone_inference'))

OUT = BASE / "classifier"
PREDICTIONS = OUT / "predictions"

OUT.mkdir(parents=True, exist_ok=True)
PREDICTIONS.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

METHODS = ["MIX_B", "MIX_G"]

EXPECTED_THRESHOLDS = {
    "MIX_B": 0.56,
    "MIX_G": 0.68
}

print("=" * 90)
print("FUSION V6 - FINAL ZONE CLASSIFIER INFERENCE")
print("=" * 90)


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()


def entry(path):

    return {
        "path": str(Path(path).resolve()),
        "sha256": sha256_file(path)
    }


def verify(item):

    path = Path(item["path"])

    assert sha256_file(path) == item["sha256"], path

    return path


def json_safe(value):

    if isinstance(value, dict):

        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            json_safe(v)
            for v in value
        ]

    if isinstance(value, np.ndarray):

        return json_safe(value.tolist())

    if isinstance(value, np.generic):

        return json_safe(value.item())

    if isinstance(value, torch.Tensor):

        return json_safe(
            value.detach().cpu().numpy()
        )

    if isinstance(value, Path):

        return str(value)

    if isinstance(value, float):

        return value if np.isfinite(value) else None

    return value


def atomic_json(path, data):

    temp = path.with_suffix(".tmp")

    temp.write_text(

        json.dumps(

            json_safe(data),

            indent=2,

            allow_nan=False
        ),

        encoding="utf-8"
    )

    temp.replace(path)


# ==================================================
# Verify preparation and frozen components.
# ==================================================

preparation_path = (
    BASE / "inference_preparation_report.json"
)

preparation = read_json(preparation_path)

assert preparation["status"] == (
    "FINAL_ZONE_INFERENCE_PREPARED"
)

manifest = pd.read_csv(

    verify(preparation["inference_manifest"]),

    dtype={"sha256": str}
)

assert len(manifest) == 178
assert manifest.sha256.is_unique

assert "gt_zone" not in manifest.columns
assert "evaluation_boxes_json" not in manifest.columns
assert "label" not in manifest.columns

prep = read_json(
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")

protected = pd.read_csv(

    verify(prep["protected_test_registry"]),

    dtype={"sha256": str}
)

assert not (
    set(manifest.sha256)
    & set(protected.sha256)
)

print("Protected TEST separation: PASS")


# ==================================================
# Verify completed inference stages.
# ==================================================

for component, expected_status in [

    (
        "anatomy",
        "FINAL_ZONE_ANATOMY_INFERENCE_COMPLETE"
    ),

    (
        "detector",
        "FINAL_ZONE_DETECTOR_INFERENCE_COMPLETE"
    ),

    (
        "gradcam",
        "FINAL_ZONE_GRADCAM_INFERENCE_COMPLETE"
    )

]:

    report = read_json(

        BASE / component
        / f"{component}_inference_report.json"
    )

    assert report["status"] == expected_status

    assert report["completed_images"] == 178

    verify(report["prediction_manifest"])

    print(component.upper(), "INFERENCE: PASS")


# ==================================================
# Verify classifier runtime and configuration.
# ==================================================

config_path = verify(
    preparation["configurations"]["CLASSIFIER"]
)

config = read_json(config_path)

assert set(METHODS) <= set(config["methods"])

config_hash = sha256_file(config_path)

component_path = EXP / "classifier_mix_final.py"

component_hash = sha256_file(component_path)

assert torch.cuda.is_available()

print("\nGPU:", torch.cuda.get_device_name(0))
print("Images:", len(manifest))
print("Classifier methods:", METHODS)

print("\nFROZEN METHOD CONFIGURATIONS")

for method in METHODS:

    print(
        method,
        json.dumps(config["methods"][method])
    )


# ==================================================
# Validate classifier output contract.
# ==================================================

def validate_prediction(result, method):

    assert isinstance(result, dict)

    required = {

        "fracture_detected",
        "fracture_probability",
        "threshold",
        "individual_probabilities"
    }

    assert required <= set(result), (

        method,
        list(result.keys())
    )

    probability = float(
        result["fracture_probability"]
    )

    threshold = float(result["threshold"])

    assert np.isfinite(probability)

    assert 0 <= probability <= 1

    assert abs(

        threshold
        - EXPECTED_THRESHOLDS[method]

    ) < 1e-6

    assert bool(result["fracture_detected"]) == (

        probability >= threshold
    )

    individual = result[
        "individual_probabilities"
    ]

    assert isinstance(individual, dict)

    assert len(individual) > 0

    for value in individual.values():

        value = float(value)

        assert np.isfinite(value)

        assert 0 <= value <= 1

    return True


# ==================================================
# Resume verification.
# ==================================================

def prediction_path(digest, method):

    return PREDICTIONS / (
        f"{digest}__{method}.json"
    )


def check_existing(row, method):

    path = prediction_path(
        row.sha256, method
    )

    if not path.is_file():

        return None

    try:

        record = read_json(path)

        assert record["status"] == "COMPLETE"

        assert record["sha256"] == row.sha256

        assert record["method"] == method

        assert record["component_sha256"] == (
            component_hash
        )

        assert record["config_sha256"] == (
            config_hash
        )

        validate_prediction(
            record["prediction"],
            method
        )

        return record

    except Exception:

        return None


existing = {}

for method in METHODS:

    for row in manifest.itertuples(index=False):

        result = check_existing(row, method)

        if result is not None:

            existing[(row.sha256, method)] = result

print("\nRESUME STATUS")

print("Previously completed:", len(existing))

print(

    "Remaining:",

    len(manifest)*len(METHODS)-len(existing)
)


# ==================================================
# Run methods separately to limit GPU memory
# and avoid repeatedly loading model weights.
# ==================================================

errors = []

new_times = []

stop = False

for method in METHODS:

    print("\n" + "=" * 70)
    print("METHOD:", method)

    remaining = [

        row

        for row in manifest.itertuples(index=False)

        if (row.sha256, method) not in existing
    ]

    print("Remaining images:", len(remaining))

    if not remaining:

        continue

    model = ClassifierMIX(

        method=method,

        device="cuda:0",

        verify_hashes=True
    )

    first_new = True

    completed = len(manifest)-len(remaining)

    try:

        for row in remaining:

            path = Path(row.image_path)

            try:

                assert path.is_file(), path

                assert sha256_file(path) == row.sha256

                torch.cuda.synchronize()

                t0 = time.perf_counter()

                with torch.inference_mode():

                    result = model.predict(

                        str(path),

                        method=method
                    )

                torch.cuda.synchronize()

                elapsed_ms = (

                    time.perf_counter()-t0

                ) * 1000

                result = json_safe(result)

                validate_prediction(
                    result,
                    method
                )

                if first_new:

                    print("\nFIRST INFERENCE OUTPUT")

                    print(
                        "Result keys:",
                        list(result.keys())
                    )

                    print(
                        "Fracture probability:",
                        result["fracture_probability"]
                    )

                    print(
                        "Threshold:",
                        result["threshold"]
                    )

                    print(
                        "Individual models:",
                        list(
                            result[
                                "individual_probabilities"
                            ].keys()
                        )
                    )

                    print("Output contract: PASS")

                    first_new = False

                record = {

                    "status": "COMPLETE",

                    "sha256": row.sha256,

                    "source": row.source,

                    "cohort": row.cohort,

                    "method": method,

                    "prediction": result,

                    "wall_inference_ms": elapsed_ms,

                    "component_sha256":
                        component_hash,

                    "config_sha256":
                        config_hash
                }

                atomic_json(

                    prediction_path(
                        row.sha256,
                        method
                    ),

                    record
                )

                new_times.append(elapsed_ms)

                completed += 1

                if (

                    completed % 25 == 0

                    or completed == len(manifest)
                ):

                    print(

                        f"{method} | "

                        f"{completed}/{len(manifest)}"

                        f" | errors={len(errors)}",

                        flush=True
                    )

            except Exception as exc:

                errors.append({

                    "sha256": row.sha256,

                    "method": method,

                    "error": repr(exc)
                })

                print(

                    f"ERROR {method}"

                    f" | {row.sha256[:12]}"

                    f" | {exc}",

                    flush=True
                )

                if first_new or isinstance(

                    exc,
                    torch.cuda.OutOfMemoryError

                ):

                    stop = True
                    break

    finally:

        model.close()

        del model

        gc.collect()

        torch.cuda.empty_cache()

    if stop:

        break


# ==================================================
# Verify all classifier prediction artifacts.
# ==================================================

records = []

individual_records = []

for method in METHODS:

    for row in manifest.itertuples(index=False):

        record = check_existing(
            row,
            method
        )

        if record is None:

            continue

        result = record["prediction"]

        path = prediction_path(
            row.sha256,
            method
        )

        probability = float(

            result["fracture_probability"]
        )

        threshold = float(result["threshold"])

        records.append({

            "sha256": row.sha256,

            "source": row.source,

            "cohort": row.cohort,

            "method": method,

            "fracture_probability":
                probability,

            "threshold":
                threshold,

            "fracture_detected":
                bool(result["fracture_detected"]),

            "decision_margin":
                probability-threshold,

            "model_disagreement":

                result.get(
                    "model_disagreement"
                ),

            "positive_vote_fraction":

                result.get(
                    "positive_vote_fraction"
                ),

            "probability_std":

                result.get(
                    "probability_std"
                ),

            "model_count":

                len(
                    result[
                        "individual_probabilities"
                    ]
                ),

            "wall_inference_ms":

                record["wall_inference_ms"],

            "prediction_path":

                str(path.resolve()),

            "prediction_sha256":

                sha256_file(path)
        })

        individual = result[
            "individual_probabilities"
        ]

        logits = result.get(
            "individual_logits", {}
        )

        for model_id, value in individual.items():

            individual_records.append({

                "sha256": row.sha256,

                "cohort": row.cohort,

                "source": row.source,

                "method": method,

                "model_id": model_id,

                "probability": float(value),

                "logit": logits.get(model_id)
            })


registry = pd.DataFrame(records)

individual = pd.DataFrame(
    individual_records
)

registry_path = (
    OUT / "classifier_prediction_manifest.csv"
)

registry.to_csv(

    registry_path,

    index=False,

    encoding="utf-8-sig"
)

individual_path = (
    OUT / "individual_classifier_predictions.csv"
)

individual.to_csv(

    individual_path,

    index=False,

    encoding="utf-8-sig"
)

errors_path = OUT / "inference_errors.csv"

pd.DataFrame(

    errors,

    columns=[
        "sha256",
        "method",
        "error"
    ]

).to_csv(

    errors_path,

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# Summarize inference outputs.
# ==================================================

complete = (

    len(registry) == len(manifest)*len(METHODS)

    and len(errors) == 0
)

if len(registry):

    assert not registry.duplicated(

        ["sha256", "method"]

    ).any()

    print("\nCLASSIFIER METHOD SUMMARY")

    summary = registry.groupby("method").agg(

        images=("sha256", "size"),

        positive_decisions=(
            "fracture_detected", "sum"
        ),

        mean_probability=(
            "fracture_probability", "mean"
        ),

        mean_disagreement=(
            "model_disagreement", "mean"
        ),

        mean_inference_ms=(
            "wall_inference_ms", "mean"
        ),

        median_inference_ms=(
            "wall_inference_ms", "median"
        )
    )

    print(
        summary.round(5).to_string()
    )

    print("\nPOSITIVE DECISIONS BY COHORT")

    print(pd.crosstab(

        registry.cohort,

        registry.method,

        values=registry.fracture_detected,

        aggfunc="sum"

    ).to_string())

    print("\nINDIVIDUAL CLASSIFIER COVERAGE")

    print(

        individual.groupby(

            ["method", "model_id"]

        ).sha256.nunique().to_string()
    )


# ==================================================
# Compare B/G decision agreement.
# No selection or threshold optimization.
# ==================================================

agreement = {}

if complete:

    wide = registry.pivot(

        index="sha256",

        columns="method",

        values="fracture_detected"
    )

    b = wide.MIX_B.astype(bool)
    g = wide.MIX_G.astype(bool)

    agreement = {

        "both_positive":

            int((b & g).sum()),

        "both_negative":

            int((~b & ~g).sum()),

        "only_b_positive":

            int((b & ~g).sum()),

        "only_g_positive":

            int((~b & g).sum()),

        "decision_disagreement":

            int((b != g).sum())
    }

    print("\nB/G DECISION AGREEMENT")

    print(json.dumps(
        agreement,
        indent=2
    ))


# ==================================================
# Verify frozen integrity.
# ==================================================

assert sha256_file(component_path) == (
    component_hash
)

assert sha256_file(config_path) == (
    config_hash
)

for name, item in prep["frozen_components"].items():

    verify(item)

print("\nFrozen component integrity: PASS")


# ==================================================
# Final report.
# ==================================================

report = {

    "status": (

        "FINAL_ZONE_CLASSIFIER_INFERENCE_COMPLETE"

        if complete

        else "FINAL_ZONE_CLASSIFIER_INFERENCE_INCOMPLETE"
    ),

    "expected_images": len(manifest),

    "expected_prediction_records":

        len(manifest)*len(METHODS),

    "completed_prediction_records":

        len(registry),

    "remaining_prediction_records":

        len(manifest)*len(METHODS)-len(registry),

    "methods": METHODS,

    "thresholds": EXPECTED_THRESHOLDS,

    "individual_prediction_records":

        len(individual),

    "reused_prediction_records":

        len(existing),

    "new_prediction_records":

        len(new_times),

    "inference_errors": len(errors),

    "decision_agreement": agreement,

    "thresholds_optimized": False,

    "classifier_hard_gate_applied": False,

    "gt_zones_supplied_to_models": False,

    "gt_boxes_supplied_to_models": False,

    "gt_labels_supplied_to_models": False,

    "protected_test_images_used": False,

    "model_weights_modified": False,

    "frozen_component_modified": False,

    "prediction_manifest":

        entry(registry_path),

    "individual_predictions":

        entry(individual_path),

    "errors":

        entry(errors_path),

    "classifier_configuration":

        entry(config_path),

    "classifier_component":

        entry(component_path),

    "preparation_report":

        entry(preparation_path),

    "runtime_seconds":

        time.perf_counter()-START
}

atomic_json(

    OUT / "classifier_inference_report.json",

    report
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in report.items()

    if not isinstance(value, dict)

    or key in [

        "thresholds",

        "decision_agreement"
    ]

}, indent=2))

print("\nRESULTS:", OUT)

