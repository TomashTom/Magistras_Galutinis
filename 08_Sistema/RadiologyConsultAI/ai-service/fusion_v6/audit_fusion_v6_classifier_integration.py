import ast
import json
import hashlib
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"

CLS = RESULTS / "classifier_mix_v1"
FINAL = CLS / "final_component"
FUSION = RESULTS / "fusion_v6"

print("=" * 90)
print("FUSION V6 - CLASSIFIER INTEGRATION AUDIT")
print("=" * 90)


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def sha256_file(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def verify(item):
    path = Path(item["path"])
    assert sha256_file(path) == item["sha256"], path
    return path


# Verify all frozen components.

prep_path = (
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

prep = read_json(prep_path)

assert prep["status"] == "FUSION_V6_VALIDATION_PREPARED"
assert prep["test_images_used"] is False

for name, item in prep["frozen_components"].items():

    lock = read_json(verify(item))

    assert lock["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")


# Classifier configuration.

lock_path = FINAL / "_FROZEN.json"
config_path = FINAL / "classifier_mix_config.json"
runtime_path = EXP / "classifier_mix_final.py"

lock = read_json(lock_path)
config = read_json(config_path)

print("\nCLASSIFIER FROZEN LOCK")

print(json.dumps(lock, indent=2)[:5000])

print("\nCLASSIFIER CONFIGURATION KEYS")

print(list(config))

print("\nCLASSIFIER CONFIGURATION STRUCTURE")

for key, value in config.items():

    if isinstance(value, dict):

        print(
            key,
            "| keys:",
            list(value)[:25]
        )

    elif isinstance(value, list):

        print(
            key,
            "| items:",
            len(value)
        )

    else:

        print(
            key,
            "=",
            str(value)[:250]
        )


# Find MIX B and MIX G configuration.

def find_methods(value, prefix=""):

    if isinstance(value, dict):

        for key, item in value.items():

            location = prefix + "." + str(key)

            if str(key).upper() in [
                "MIX_B",
                "MIX_G"
            ]:

                print("\nMETHOD:", location)

                print(
                    json.dumps(
                        item,
                        indent=2
                    )[:10000]
                )

            elif isinstance(item, (dict, list)):

                find_methods(item, location)

    elif isinstance(value, list):

        for i, item in enumerate(value):

            find_methods(
                item,
                prefix + f"[{i}]"
            )


print("\nCLASSIFIER MIX B AND G DEFINITIONS")

find_methods(config)


# Existing cached aggregation implementation.

source = runtime_path.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

print("\nCLASSIFIER RUNTIME API")

for node in ast.walk(tree):

    if isinstance(node, ast.FunctionDef):

        if node.name in [
            "__init__",
            "aggregate_cached",
            "predict",
            "load_method"
        ]:

            print(
                node.name,
                "|",
                ast.unparse(node.args)
            )


print("\nCACHED AGGREGATION IMPLEMENTATION")

for node in ast.walk(tree):

    if isinstance(node, ast.FunctionDef):

        if node.name == "aggregate_cached":

            print(ast.get_source_segment(
                source,
                node
            ))


# Verify primary validation prediction coverage.

valid = pd.read_csv(
    verify(prep["validation_manifest"]),
    dtype={"sha256": str}
)

predictions = pd.read_csv(
    verify(prep["classifier_predictions"]),
    dtype={"sha256": str}
)

assert len(valid) == 154
assert valid.sha256.is_unique

assert len(predictions) == 1232

assert not predictions.duplicated([
    "sha256",
    "model_id"
]).any()

assert set(predictions.sha256) == set(valid.sha256)

assert predictions.groupby(
    "sha256"
).size().eq(8).all()

assert predictions.probability.between(
    0, 1
).all()

print("\nCACHED CLASSIFIER PREDICTIONS")

print("Columns:", list(predictions.columns))

summary = predictions.groupby(
    "model_id"
).agg(

    images=("sha256", "size"),

    probability_min=("probability", "min"),

    probability_mean=("probability", "mean"),

    probability_max=("probability", "max")

).reset_index()

print(
    summary.round(6).to_string(index=False)
)

print("\nCLASSIFIER ARTIFACTS")

for path in sorted(FINAL.iterdir()):

    print(
        "DIR " if path.is_dir() else "FILE",
        path.name
    )

print("\nFINAL SUMMARY")

print(json.dumps({

    "status":
        "FUSION_V6_CLASSIFIER_INTEGRATION_AUDIT_COMPLETE",

    "validation_images": len(valid),

    "positive_images":
        int(valid.label.eq(1).sum()),

    "negative_images":
        int(valid.label.eq(0).sum()),

    "classifier_prediction_records":
        len(predictions),

    "classifier_models":
        int(predictions.model_id.nunique()),

    "cached_prediction_coverage_complete": True,

    "new_gpu_inference": False,

    "model_weights_modified": False,

    "test_images_used": False,

    "fusion_algorithm_selected": False

}, indent=2))

