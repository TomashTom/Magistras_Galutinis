import gc
import ast
import json
import time
import shutil
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)

from classifier_mix_models import (
    load_model,
    read_image,
    build_model_transform,
    get_preprocessing_mode,
    predict_batch
)

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"

FUSION = RESULTS / "fusion_v6"
FINAL = FUSION / "final_component"

TEST = FUSION / "final_test_evaluation/TEST515"

MODERN = TEST / "classifier_evaluation"

OUT = TEST / "classifier_evaluation_complete"

CACHE = OUT / "historical_predictions"
CONFIGS = OUT / "historical_training_configurations"

for path in [OUT, CACHE, CONFIGS]:
    path.mkdir(parents=True, exist_ok=True)

CLS = RESULTS / "classifier_mix_v1"

DEVICE = "cuda:0"
START = time.perf_counter()

print("=" * 75)
print("TEST515 - HISTORICAL CLASSIFIER EVALUATION")
print("=" * 75)


def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def entry(path):
    path = Path(path).resolve()

    return {
        "path": str(path),
        "sha256": sha(path)
    }


def verify(item):

    path = Path(item["path"])

    assert path.is_file(), path
    assert sha(path) == item["sha256"], path

    return path


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def save_json(path, data):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8"
    )

    temporary.replace(path)


def save_csv(frame, path):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    frame.to_csv(
        temporary,
        index=False,
        encoding="utf-8-sig"
    )

    temporary.replace(path)

    return entry(path)


# ==================================================
# 1. Verify complete Fusion V6 freeze.
# ==================================================

lock_path = FINAL / "fusion_v6_FROZEN.json"
lock = read_json(lock_path)

assert lock["status"] == "FULL_FUSION_V6_FROZEN"

assert sha(lock_path) == (
    FINAL / "fusion_v6_FROZEN.sha256"
).read_text(encoding="utf-8-sig").split()[0]


def verify_frozen():

    verify(lock["configuration"])
    verify(lock["source_code"])

    for component in lock["frozen_components"].values():

        for item in component.values():
            verify(item)

    for item in lock["algorithm_dependencies"].values():
        verify(item)

    for item in lock["model_artifacts"].values():
        verify(item)


verify_frozen()

print("Full Fusion V6 FROZEN: PASS")


# ==================================================
# 2. Verify TEST515 and existing modern results.
# ==================================================

prep_path = TEST / "test515_preparation_report.json"
prep = read_json(prep_path)

manifest_path = verify(prep["test515_manifest"])
manifest = pd.read_csv(
    manifest_path,
    keep_default_na=False
)

assert len(manifest) == 515
assert manifest.sha256.is_unique

DUPLICATE_SHA = prep["known_duplicate_sha256"]

expected_ids = set(manifest.sha256)

protected = pd.read_csv(
    verify(lock["protected_test_registry"]),
    dtype=str
)

protected_ids = set(
    protected.loc[
        protected.test_set.eq("TEST515"),
        "sha256"
    ]
)

assert expected_ids == protected_ids

for row in manifest.itertuples(index=False):
    assert sha(row.image_path) == row.sha256

modern_report_path = (
    MODERN / "modern_classifier_evaluation_report.json"
)

modern_report = read_json(modern_report_path)

assert modern_report["status"] == (
    "TEST515_MODERN_CLASSIFIER_EVALUATION_COMPLETE"
)

assert modern_report["total_prediction_rows"] == 13905

for item in modern_report["outputs"].values():
    verify(item)

modern = pd.read_csv(
    verify(modern_report["outputs"]["all_predictions"]),
    keep_default_na=False
)

assert len(modern) == 13905
assert modern.model_id.nunique() == 27

print("TEST515 integrity: PASS")
print("Existing modern predictions: PASS")


# ==================================================
# 3. Historical model registry and preprocessing.
# ==================================================

inventory_path = (
    CLS / "inventory/classifier_model_inventory.csv"
)

inventory = pd.read_csv(
    inventory_path,
    keep_default_na=False
)

legacy = inventory[
    ~inventory.model_id.str.startswith(
        ("V4_", "V5_")
    )
].copy()

assert len(legacy) == 17
assert legacy.model_id.is_unique

reference_path = (
    CLS / "inference_corrected"
    / "all_classifier_predictions.csv"
)

reference = pd.read_csv(
    reference_path,
    usecols=[
        "model_id",
        "architecture",
        "image_size",
        "preprocessing",
        "precision"
    ]
)

settings = reference[
    reference.model_id.isin(legacy.model_id)
].drop_duplicates()

assert len(settings) == 17
assert settings.model_id.is_unique
assert settings.precision.eq("FP32").all()

settings = settings.set_index("model_id")

model_registry = []

for row in legacy.itertuples(index=False):

    model_id = row.model_id
    config_path = Path(row.config_path)
    weights_path = Path(row.weights)

    assert row.status == "VERIFIED"
    assert weights_path.is_file()
    assert config_path.is_file()

    assert sha(weights_path) == row.sha256

    setting = settings.loc[model_id]

    assert setting.architecture == row.architecture

    expected_mode = setting.preprocessing
    actual_mode = get_preprocessing_mode(model_id)

    assert actual_mode == expected_mode, (
        model_id, actual_mode, expected_mode
    )

    destination = CONFIGS / f"{model_id}.json"

    shutil.copy2(config_path, destination)

    assert sha(destination) == sha(config_path)

    model_registry.append({

        "model_id": model_id,

        "architecture": row.architecture,

        "weights": str(weights_path),

        "checkpoint_sha256": row.sha256,

        "state_dict_key": row.state_dict_key,

        "image_size": int(setting.image_size),

        "preprocessing": expected_mode,

        "precision": "FP32",

        "original_config": str(config_path),

        "config_sha256": sha(config_path)
    })

registry = pd.DataFrame(model_registry)

registry_path = OUT / "historical_model_registry.csv"

save_csv(registry, registry_path)

print("Historical models verified:", len(registry))
print("Historical training configurations saved:", 17)

print("\nHISTORICAL INFERENCE SETTINGS")

print(registry[[
    "model_id",
    "architecture",
    "image_size",
    "preprocessing",
    "precision"
]].to_string(index=False))


# ==================================================
# 4. GPU initialization.
# ==================================================

assert torch.cuda.is_available()

torch.cuda.init()
torch.cuda.set_device(0)

probe = torch.zeros(1, device=DEVICE)
torch.cuda.synchronize()

del probe
torch.cuda.empty_cache()

torch.cuda.reset_peak_memory_stats(
    torch.device(DEVICE)
)

print("\nGPU:", torch.cuda.get_device_name(0))

validation_prep = read_json(
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

valid = pd.read_csv(
    verify(validation_prep["validation_manifest"])
)

warmup_path = valid.iloc[0].image_path

assert sha(warmup_path) == valid.iloc[0].sha256

assert valid.iloc[0].sha256 not in set(
    protected.sha256
)

warmup_image = read_image(str(warmup_path))

runtime_path = EXP / "classifier_mix_models.py"

runtime_hash = sha(runtime_path)
script_hash = sha(Path(__file__))


# ==================================================
# 5. Validate cached historical predictions.
# ==================================================

def validate_cache(row):

    csv_path = CACHE / f"{row.model_id}.csv"
    meta_path = CACHE / f"{row.model_id}.json"

    if not csv_path.exists() or not meta_path.exists():
        return None

    try:

        meta = read_json(meta_path)

        assert meta["status"] == "COMPLETE"

        assert meta["checkpoint_sha256"] == (
            row.checkpoint_sha256
        )

        assert meta["manifest_sha256"] == sha(
            manifest_path
        )

        assert meta["config_sha256"] == row.config_sha256

        assert meta["runtime_sha256"] == runtime_hash

        assert meta["script_sha256"] == script_hash

        assert meta["image_size"] == row.image_size

        assert meta["preprocessing"] == row.preprocessing

        assert meta["precision"] == "FP32"

        assert meta["torch_version"] == torch.__version__

        assert meta["cuda_version"] == torch.version.cuda

        assert meta["gpu"] == torch.cuda.get_device_name(0)

        assert meta["prediction_sha256"] == sha(csv_path)

        frame = pd.read_csv(csv_path)

        assert len(frame) == 515
        assert frame.sha256.is_unique

        assert set(frame.sha256) == expected_ids

        assert frame.model_id.eq(row.model_id).all()

        labels = manifest.set_index("sha256").label

        assert frame.sha256.map(labels).eq(
            frame.label
        ).all()

        assert np.isfinite(frame.probability).all()
        assert np.isfinite(frame.logit).all()

        assert frame.probability.between(0, 1).all()

        return frame

    except Exception as exc:

        print(
            "Cache requires regeneration:",
            row.model_id,
            repr(exc)
        )

        return None


# ==================================================
# 6. Evaluate all 17 historical models.
# ==================================================

historical_frames = []

new_models = 0
cached_models = 0

for number, row in enumerate(
    registry.itertuples(index=False), 1
):

    existing = validate_cache(row)

    if existing is not None:

        historical_frames.append(existing)

        cached_models += 1

        print(
            f"MODEL {number:02d}/17"
            f" | {row.model_id}"
            f" | CACHE VERIFIED"
        )

        continue

    print("\n" + "-" * 70)

    print(
        f"MODEL {number:02d}/17"
        f" | {row.model_id}"
    )

    print(
        row.architecture,
        "| Size:", row.image_size,
        "| Preprocessing:", row.preprocessing
    )

    model = None

    try:

        model, state_hash = load_model(

            architecture=row.architecture,

            weights_path=Path(row.weights),

            device=DEVICE,

            state_dict_key=row.state_dict_key,

            expected_sha256=row.checkpoint_sha256
        )

        model.eval()

        transform = build_model_transform(
            row.model_id,
            row.image_size
        )

        x = transform(
            warmup_image
        ).unsqueeze(0)

        predict_batch(
            model,
            x,
            device=DEVICE,
            use_amp=False
        )

        torch.cuda.synchronize()

        del x

        records = []
        model_start = time.perf_counter()

        for index, image_row in enumerate(
            manifest.itertuples(index=False), 1
        ):

            start = time.perf_counter()

            image = read_image(
                str(image_row.image_path)
            )

            x = transform(image).unsqueeze(0)

            preprocess_ms = (
                time.perf_counter()-start
            )*1000

            torch.cuda.synchronize()

            t0 = time.perf_counter()

            z, p = predict_batch(

                model,

                x,

                device=DEVICE,

                use_amp=False
            )

            torch.cuda.synchronize()

            inference_ms = (
                time.perf_counter()-t0
            )*1000

            logit = float(z[0])
            probability = float(p[0])

            assert np.isfinite(logit)
            assert np.isfinite(probability)

            assert 0 <= probability <= 1

            records.append({

                "model_id": row.model_id,

                "sha256": image_row.sha256,

                "label": int(image_row.label),

                "source": image_row.source,

                "patient_group":
                    image_row.patient_group,

                "logit": logit,

                "probability": probability,

                "prediction":
                    int(probability >= 0.5),

                "threshold": 0.5,

                "preprocess_ms": preprocess_ms,

                "inference_ms": inference_ms,

                "architecture": row.architecture,

                "image_size": row.image_size,

                "preprocessing": row.preprocessing,

                "precision": "FP32",

                "method_type": "HISTORICAL_INDIVIDUAL"
            })

            del x

            if index % 100 == 0 or index == 515:

                print(
                    f"  IMAGE {index}/515",
                    flush=True
                )

        frame = pd.DataFrame(records)

        assert len(frame) == 515
        assert frame.sha256.is_unique

        output_path = CACHE / f"{row.model_id}.csv"

        save_csv(frame, output_path)

        save_json(
            CACHE / f"{row.model_id}.json",
            {

                "status": "COMPLETE",

                "model_id": row.model_id,

                "checkpoint_sha256":
                    row.checkpoint_sha256,

                "state_dict_sha256": state_hash,

                "config_sha256": row.config_sha256,

                "manifest_sha256": sha(manifest_path),

                "runtime_sha256": runtime_hash,

                "script_sha256": script_hash,

                "image_size": row.image_size,

                "preprocessing": row.preprocessing,

                "precision": "FP32",

                "torch_version": torch.__version__,

                "cuda_version": torch.version.cuda,

                "gpu": torch.cuda.get_device_name(0),

                "prediction_sha256": sha(output_path),

                "runtime_seconds":
                    time.perf_counter()-model_start
            }
        )

        historical_frames.append(frame)

        new_models += 1

        print(
            "Predictions saved:",
            len(frame),
            "| mean inference ms:",
            round(frame.inference_ms.mean(), 3)
        )

    finally:

        if model is not None:
            del model

        gc.collect()
        torch.cuda.empty_cache()


historical = pd.concat(
    historical_frames,
    ignore_index=True
)

assert len(historical) == 8755

historical["method_type"] = (
    "HISTORICAL_INDIVIDUAL"
)

print("\nHISTORICAL INFERENCE COMPLETE")

print("New models evaluated:", new_models)
print("Cached models reused:", cached_models)
print("Historical predictions:", len(historical))


# ==================================================
# 7. Combine all 44 classification methods.
# ==================================================

modern["method_type"] = modern.method_type.replace({

    "INDIVIDUAL": "MODERN_INDIVIDUAL"
})

all_predictions = pd.concat(
    [modern, historical],
    ignore_index=True
)

assert len(all_predictions) == 22660

assert all_predictions.model_id.nunique() == 44

assert not all_predictions.duplicated([
    "model_id", "sha256"
]).any()

assert all_predictions.groupby(
    "model_id"
).size().eq(515).all()

labels = manifest.set_index("sha256").label

assert all_predictions.sha256.map(labels).eq(
    all_predictions.label
).all()

all_predictions["correct"] = (
    all_predictions.label
    == all_predictions.prediction
).astype(int)

print("Combined 44-method predictions: PASS")


# ==================================================
# 8. Reuse exact original metric implementation.
# ==================================================

modern_script = (
    EXP / "evaluate_fusion_v6_test515_classifiers.py"
)

tree = ast.parse(
    modern_script.read_text(encoding="utf-8-sig")
)

required = {"safe_div", "metrics"}

functions = [

    node for node in tree.body

    if isinstance(node, ast.FunctionDef)

    and node.name in required
]

assert {node.name for node in functions} == required

namespace = dict(globals())

exec(

    compile(
        ast.Module(
            body=functions,
            type_ignores=[]
        ),
        str(modern_script),
        "exec"
    ),

    namespace
)

metrics = namespace["metrics"]

summary_records = []
source_records = []

for dataset, subset in [

    ("TEST515", all_predictions),

    (
        "TEST514",
        all_predictions[
            all_predictions.sha256.ne(
                DUPLICATE_SHA
            )
        ]
    )
]:

    for method, group in subset.groupby("model_id"):

        assert len(group) == (
            515 if dataset == "TEST515" else 514
        )

        summary_records.append({

            "dataset": dataset,

            "method": method,

            "method_type": group.method_type.iloc[0],

            "threshold": float(group.threshold.iloc[0]),

            **metrics(group)
        })

        for source, source_group in group.groupby(
            "source"
        ):

            source_records.append({

                "dataset": dataset,

                "method": method,

                "source": source,

                **metrics(source_group)
            })

summary = pd.DataFrame(summary_records)

source_summary = pd.DataFrame(source_records)

assert len(summary) == 88

print("\nTEST515 - HISTORICAL CLASSIFIERS")

display_columns = [

    "method",
    "accuracy",
    "sensitivity",
    "specificity",
    "f1",
    "roc_auc"
]

print(

    summary[
        summary.dataset.eq("TEST515")
        & summary.method_type.eq(
            "HISTORICAL_INDIVIDUAL"
        )
    ][display_columns]
    .sort_values("f1", ascending=False)
    .round(5)
    .to_string(index=False)
)

print("\nTEST515 - ALL 44 CLASSIFICATION METHODS")

print(

    summary[
        summary.dataset.eq("TEST515")
    ][display_columns]
    .sort_values("f1", ascending=False)
    .round(5)
    .to_string(index=False)
)


# ==================================================
# 9. TEST514 sensitivity analysis.
# ==================================================

full = summary[
    summary.dataset.eq("TEST515")
].set_index("method")

reduced = summary[
    summary.dataset.eq("TEST514")
].set_index("method")

comparison = pd.DataFrame({
    "method": full.index
})

for metric in [

    "accuracy",
    "sensitivity",
    "specificity",
    "f1",
    "mcc",
    "roc_auc",
    "average_precision",
    "brier_score"
]:

    comparison[f"TEST515_{metric}"] = (
        comparison.method.map(full[metric])
    )

    comparison[f"TEST514_{metric}"] = (
        comparison.method.map(reduced[metric])
    )

    comparison[f"delta_{metric}"] = (

        comparison[f"TEST514_{metric}"]

        - comparison[f"TEST515_{metric}"]
    )


# ==================================================
# 10. Classification error analysis.
# ==================================================

errors = all_predictions[
    all_predictions.correct.eq(0)
].copy()

errors["error_type"] = np.where(

    errors.label.eq(1),

    "FN",

    "FP"
)

correctness = all_predictions.pivot(

    index="sha256",

    columns="model_id",

    values="correct"
)

error_overlap = []

for method in correctness.columns:

    if method == "MIX_B":
        continue

    primary = correctness["MIX_B"]
    alternative = correctness[method]

    error_overlap.append({

        "primary": "MIX_B",

        "alternative": method,

        "both_correct":
            int(((primary==1)&(alternative==1)).sum()),

        "both_wrong":
            int(((primary==0)&(alternative==0)).sum()),

        "MIX_B_only_correct":
            int(((primary==1)&(alternative==0)).sum()),

        "alternative_only_correct":
            int(((primary==0)&(alternative==1)).sum())
    })

error_overlap = pd.DataFrame(error_overlap)


# ==================================================
# 11. Preserve historical exposure evidence.
# ==================================================

exposure_path = (

    CLS / "test_provenance"
    / "test515_model_overlap.csv"
)

exposure = pd.read_csv(exposure_path)

exposure_v4 = exposure[
    exposure.test_version.eq("V4")
].copy()

exposure_summary = exposure_v4.pivot_table(

    index=["model_id", "model_group"],

    columns="split",

    values="overlap",

    aggfunc="max"

).reset_index()

print("\nHISTORICAL DATA EXPOSURE - TEST515")

print(
    exposure_summary[
        exposure_summary.model_id.isin(
            registry.model_id
        )
    ].to_string(index=False)
)


# ==================================================
# 12. Save all measured classification results.
# ==================================================

outputs = {

    "historical_predictions": save_csv(

        historical,

        OUT / "historical_predictions.csv"
    ),

    "all_predictions": save_csv(

        all_predictions,

        OUT / "all_44_method_predictions.csv"
    ),

    "classification_summary": save_csv(

        summary,

        OUT / "classification_summary.csv"
    ),

    "source_summary": save_csv(

        source_summary,

        OUT / "source_specific_summary.csv"
    ),

    "test514_analysis": save_csv(

        comparison,

        OUT / "test514_sensitivity_analysis.csv"
    ),

    "classification_errors": save_csv(

        errors,

        OUT / "classification_errors.csv"
    ),

    "error_overlap": save_csv(

        error_overlap,

        OUT / "error_overlap.csv"
    ),

    "historical_model_registry": entry(registry_path),

    "exposure_audit": save_csv(

        exposure,

        OUT / "historical_exposure_audit.csv"
    ),

    "exposure_summary": save_csv(

        exposure_summary,

        OUT / "historical_exposure_summary.csv"
    )
}


# ==================================================
# 13. Final integrity checks.
# ==================================================

verify_frozen()

for row in registry.itertuples(index=False):

    assert sha(row.weights) == row.checkpoint_sha256

    assert sha(row.original_config) == row.config_sha256

    assert sha(

        CONFIGS / f"{row.model_id}.json"

    ) == row.config_sha256

for item in modern_report["outputs"].values():
    verify(item)

print("\nPOST-TEST FROZEN INTEGRITY: PASS")


# ==================================================
# 14. Final report.
# ==================================================

report = {

    "status":
        "TEST515_ALL_CLASSIFIERS_EVALUATION_COMPLETE",

    "test515_images": 515,

    "test514_images": 514,

    "historical_individual_models": 17,

    "modern_individual_models": 20,

    "total_individual_models": 37,

    "frozen_classification_methods": 7,

    "total_methods": 44,

    "historical_prediction_rows": 8755,

    "modern_prediction_rows": 13905,

    "total_prediction_rows": len(all_predictions),

    "metric_summary_rows": len(summary),

    "historical_training_configs_saved": 17,

    "new_historical_models_evaluated": new_models,

    "cached_historical_models": cached_models,

    "primary_method": "MIX_B",

    "individual_threshold": 0.50,

    "test514_reinference_performed": False,

    "historical_data_exposure_present": True,

    "patient_and_visual_exposure_limitations_remain": True,

    "historical_results_are_retrospective_comparisons": True,

    "new_model_training": False,

    "parameter_optimization": False,

    "test_based_model_selection": False,

    "frozen_integrity_verified": True,

    "modern_results_modified": False,

    "fusion_frozen_lock": entry(lock_path),

    "modern_evaluation_report": entry(modern_report_path),

    "evaluation_manifest": entry(manifest_path),

    "outputs": outputs,

    "runtime_seconds": time.perf_counter()-START
}

save_json(

    OUT / "complete_classifier_evaluation_report.json",

    report
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in report.items()

    if not isinstance(value, dict)

}, indent=2))

print("\nRESULTS:", OUT)

