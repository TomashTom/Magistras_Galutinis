import gc
import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)

import classifier_mix_final as runtime

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"
FUSION = RESULTS / "fusion_v6"
FINAL = FUSION / "final_component"

TEST = FUSION / "final_test_evaluation/TEST515"

OUT = TEST / "classifier_evaluation"
CACHE = OUT / "individual_predictions"
MIX_CACHE = OUT / "mix_predictions"

for path in [OUT, CACHE, MIX_CACHE]:
    path.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()
DEVICE = "cuda:0"

print("=" * 75)
print("FUSION V6 - TEST515 CLASSIFIER EVALUATION")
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
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ),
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
# 1. Verify frozen Fusion V6.
# ==================================================

lock_path = FINAL / "fusion_v6_FROZEN.json"
lock = read_json(lock_path)

assert lock["status"] == "FULL_FUSION_V6_FROZEN"

assert sha(lock_path) == (
    FINAL / "fusion_v6_FROZEN.sha256"
).read_text(encoding="utf-8-sig").split()[0]

verify(lock["configuration"])
verify(lock["source_code"])

for component in lock["frozen_components"].values():

    for item in component.values():
        verify(item)

for item in lock["algorithm_dependencies"].values():
    verify(item)

for item in lock["model_artifacts"].values():
    verify(item)

print("FULL FUSION V6 FROZEN: PASS")


# ==================================================
# 2. Verify TEST515 and TEST514.
# ==================================================

prep_path = TEST / "test515_preparation_report.json"
prep = read_json(prep_path)

assert prep["status"] == (
    "TEST515_EVALUATION_PREPARATION_COMPLETE"
)

manifest_path = verify(prep["test515_manifest"])
manifest514_path = verify(prep["test514_manifest"])

manifest = pd.read_csv(
    manifest_path,
    keep_default_na=False
)

manifest514 = pd.read_csv(
    manifest514_path,
    keep_default_na=False
)

manifest["label"] = manifest.label.astype(int)

assert len(manifest) == 515
assert len(manifest514) == 514

assert manifest.sha256.is_unique

assert manifest.label.sum() == 255
assert manifest.label.eq(0).sum() == 260

DUPLICATE_SHA = prep["known_duplicate_sha256"]

assert set(manifest514.sha256) == (
    set(manifest.sha256) - {DUPLICATE_SHA}
)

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

assert set(manifest.sha256) == protected_ids

for row in manifest.itertuples(index=False):

    assert sha(row.image_path) == row.sha256, row.image_path

print("TEST515 image integrity: PASS")
print("TEST514 sensitivity subset: PASS")


# ==================================================
# 3. Frozen classifier configuration.
# ==================================================

classifier = lock["frozen_components"]["CLASSIFIER"]

config_path = verify(
    classifier["configuration"]
)

classifier_lock_path = verify(
    classifier["lock"]
)

config = read_json(config_path)
classifier_lock = read_json(classifier_lock_path)

registry = config["model_registry"]
methods = config["methods"]

assert len(registry) == 20
assert len(methods) == 7

assert methods["MIX_B"]["threshold"] == 0.56
assert methods["MIX_G"]["threshold"] == 0.68

print("Frozen classifier models:", len(registry))
print("Frozen classifier methods:", len(methods))

# Verify required runtime interfaces.

for name in [
    "load_model",
    "build_model_transform",
    "predict_batch",
    "aggregate_cached",
    "ClassifierMIX"
]:
    assert hasattr(runtime, name), name

print("Original inference interfaces: PASS")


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
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)

print(
    "Free GPU GB:",
    round(
        torch.cuda.mem_get_info(0)[0]/1024**3,
        3
    )
)


# ==================================================
# 5. Cache validation.
# ==================================================

def validate_cache(model_id, row):

    csv_path = CACHE / f"{model_id}.csv"
    meta_path = CACHE / f"{model_id}.json"

    if not csv_path.exists() or not meta_path.exists():
        return None

    try:

        meta = read_json(meta_path)

        assert meta["status"] == "COMPLETE"

        assert meta["checkpoint_sha256"] == (
            row["checkpoint_sha256"]
        )

        assert meta["configuration_sha256"] == sha(
            config_path
        )

        assert meta["manifest_sha256"] == sha(
            manifest_path
        )

        assert meta["runtime_sha256"] == sha(
            classifier["source_code"]["path"]
        )

        assert meta["evaluation_script_sha256"] == sha(
            Path(__file__)
        )

        assert meta["torch_version"] == torch.__version__

        assert meta["cuda_version"] == torch.version.cuda

        assert meta["gpu"] == torch.cuda.get_device_name(0)

        assert meta["precision"] == "FP32"

        assert meta["prediction_sha256"] == sha(
            csv_path
        )

        frame = pd.read_csv(csv_path)

        assert len(frame) == 515
        assert frame.sha256.is_unique

        assert set(frame.sha256) == protected_ids

        assert frame.model_id.eq(model_id).all()

        labels = manifest.set_index("sha256").label

        assert frame.sha256.map(labels).eq(
            frame.label
        ).all()

        assert np.isfinite(frame.probability).all()
        assert np.isfinite(frame.logit).all()

        return frame

    except Exception as exc:

        print(
            "Cache requires regeneration:",
            model_id,
            repr(exc)
        )

        return None


# ==================================================
# 6. Individual model inference.
#
# Uses original transforms and FP32 predict_batch.
# One model is loaded at a time.
# ==================================================

individual_frames = []
new_models = 0
reused_models = 0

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

warmup_image = runtime.ClassifierMIX.prepare_input(
    str(warmup_path)
)

for number, (model_id,row) in enumerate(
    registry.items(), 1
):

    weights_path = EXP / row["relative_weights"]

    assert sha(weights_path) == (
        row["checkpoint_sha256"]
    ), model_id

    existing = validate_cache(
        model_id, row
    )

    if existing is not None:

        reused_models += 1
        individual_frames.append(existing)

        print(
            f"MODEL {number:02d}/20"
            f" | {model_id}"
            f" | CACHE VERIFIED"
        )

        continue

    print("\n" + "-" * 70)

    print(
        f"MODEL {number:02d}/20"
        f" | {model_id}"
    )

    print(
        "Architecture:", row["architecture"],
        "| Size:", row["image_size"],
        "| Preprocessing:", row["preprocessing"]
    )

    model = None

    try:

        model, state_hash = runtime.load_model(
            architecture=row["architecture"],
            weights_path=weights_path,
            device=DEVICE,
            state_dict_key=row["state_dict_key"],
            expected_sha256=row["checkpoint_sha256"]
        )

        assert state_hash == (
            row["state_dict_sha256"]
        )

        model.eval()

        transform = runtime.build_model_transform(
            model_id,
            row["image_size"]
        )

        # Warm-up with VALID image only.

        x = transform(
            warmup_image
        ).unsqueeze(0)

        runtime.predict_batch(
            model,
            x,
            device=DEVICE,
            use_amp=False
        )

        torch.cuda.synchronize()

        del x

        model_records = []
        model_start = time.perf_counter()

        for index, image_row in enumerate(
            manifest.itertuples(index=False), 1
        ):

            start = time.perf_counter()

            image = runtime.ClassifierMIX.prepare_input(
                str(image_row.image_path)
            )

            x = transform(image).unsqueeze(0)

            preprocess_ms = (
                time.perf_counter()-start
            )*1000

            torch.cuda.synchronize()

            t0 = time.perf_counter()

            z,p = runtime.predict_batch(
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

            model_records.append({

                "model_id": model_id,

                "sha256": image_row.sha256,

                "label": int(image_row.label),

                "source": image_row.source,

                "patient_group":
                    image_row.patient_group,

                "logit": logit,

                "probability": probability,

                "threshold": 0.50,

                "prediction":
                    int(probability >= 0.50),

                "preprocess_ms": preprocess_ms,

                "inference_ms": inference_ms,

                "architecture":
                    row["architecture"],

                "image_size":
                    row["image_size"],

                "preprocessing":
                    row["preprocessing"],

                "precision": "FP32"
            })

            del x

            if index % 100 == 0 or index == 515:

                print(
                    f"  IMAGE {index}/515",
                    flush=True
                )

        frame = pd.DataFrame(model_records)

        assert len(frame) == 515
        assert frame.sha256.is_unique

        output_path = CACHE / f"{model_id}.csv"

        save_csv(frame, output_path)

        metadata = {

            "status": "COMPLETE",

            "model_id": model_id,

            "images": 515,

            "checkpoint_sha256":
                row["checkpoint_sha256"],

            "state_dict_sha256": state_hash,

            "configuration_sha256":
                sha(config_path),

            "manifest_sha256":
                sha(manifest_path),

            "runtime_sha256":
                sha(classifier["source_code"]["path"]),

            "evaluation_script_sha256":
                sha(Path(__file__)),

            "torch_version": torch.__version__,

            "cuda_version": torch.version.cuda,

            "gpu": torch.cuda.get_device_name(0),

            "prediction_sha256":
                sha(output_path),

            "precision": "FP32",

            "runtime_seconds":
                time.perf_counter()-model_start
        }

        save_json(
            CACHE / f"{model_id}.json",
            metadata
        )

        individual_frames.append(frame)
        new_models += 1

        # Do not use TEST metrics for any selection.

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

individual = pd.concat(
    individual_frames,
    ignore_index=True
)

assert len(individual) == 20*515

assert not individual.duplicated([
    "model_id","sha256"
]).any()

print("\nINDIVIDUAL INFERENCE COMPLETE")

print("New models evaluated:", new_models)
print("Verified cached models:", reused_models)
print("Individual prediction rows:", len(individual))


# ==================================================
# 7. Load original frozen stackers.
# ==================================================

import joblib

stackers = {}

for method, method_config in methods.items():

    if method_config["kind"] != "GB_STACK":
        continue

    filename = method_config["stacker_file"]

    path = config_path.parent / filename

    expected_hash = classifier_lock[
        "artifact_sha256"
    ][filename]

    assert sha(path) == expected_hash

    stackers[method] = joblib.load(path)

    print(method, "frozen stacker: PASS")


# ==================================================
# 8. Calculate all frozen MIX methods.
# ==================================================

probabilities = individual.pivot(
    index="sha256",
    columns="model_id",
    values="probability"
)

logits = individual.pivot(
    index="sha256",
    columns="model_id",
    values="logit"
)

assert not probabilities.isna().any().any()
assert not logits.isna().any().any()

mix_frames = []

for method, method_config in methods.items():

    names = method_config["models"]

    records = []

    for row in manifest.itertuples(index=False):

        p = probabilities.loc[
            row.sha256,names
        ].to_numpy(dtype=np.float64)

        z = logits.loc[
            row.sha256,names
        ].to_numpy(dtype=np.float64)

        t0 = time.perf_counter()

        prediction = runtime.aggregate_cached(
            p,
            z,
            method_config,
            stackers.get(method)
        )

        fusion_ms = (
            time.perf_counter()-t0
        )*1000

        score = float(
            prediction["fracture_probability"]
        )

        detected = int(
            prediction["fracture_detected"]
        )

        threshold = float(
            method_config["threshold"]
        )

        assert detected == int(score >= threshold)

        records.append({

            "model_id": method,

            "sha256": row.sha256,

            "label": int(row.label),

            "source": row.source,

            "patient_group": row.patient_group,

            "probability": score,

            "prediction": detected,

            "threshold": threshold,

            "model_count": len(names),

            "calibration":
                method_config["calibration"],

            "aggregation":
                method_config["kind"],

            "model_disagreement":
                prediction["model_disagreement"],

            "positive_vote_fraction":
                prediction["positive_vote_fraction"],

            "probability_std":
                prediction["probability_std"],

            "fusion_ms": fusion_ms
        })

    frame = pd.DataFrame(records)

    assert len(frame) == 515

    save_csv(
        frame,
        MIX_CACHE / f"{method}.csv"
    )

    mix_frames.append(frame)

    print(
        method,
        "| predictions:",len(frame),
        "| threshold:",method_config["threshold"]
    )

mix = pd.concat(
    mix_frames,
    ignore_index=True
)

assert len(mix) == 515*7

individual["method_type"] = "INDIVIDUAL"
mix["method_type"] = "FROZEN_METHOD"

all_predictions = pd.concat(
    [individual,mix],
    ignore_index=True
)

assert len(all_predictions) == 515*27

assert not all_predictions.duplicated([
    "model_id","sha256"
]).any()

print("Total individual and MIX predictions:",
      len(all_predictions))


# ==================================================
# 9. Classification metrics.
# ==================================================

def safe_div(a,b):
    return float(a/b) if b else np.nan


def metrics(frame):

    y = frame.label.to_numpy(dtype=int)

    p = frame.prediction.to_numpy(dtype=int)

    score = frame.probability.to_numpy(dtype=float)

    tn,fp,fn,tp = confusion_matrix(
        y,p,labels=[0,1]
    ).ravel()

    has_both_classes = len(np.unique(y)) == 2

    return {

        "images": len(frame),

        "positive": int(y.sum()),

        "negative": int((y==0).sum()),

        "tp": int(tp),

        "tn": int(tn),

        "fp": int(fp),

        "fn": int(fn),

        "accuracy":
            accuracy_score(y,p),

        "sensitivity":
            safe_div(tp,tp+fn),

        "specificity":
            safe_div(tn,tn+fp),

        "precision":
            precision_score(
                y,p,zero_division=0
            ),

        "f1":
            f1_score(
                y,p,zero_division=0
            ),

        "macro_f1":
            f1_score(
                y,p,
                labels=[0,1],
                average="macro",
                zero_division=0
            ) if has_both_classes else np.nan,

        "balanced_accuracy":
            balanced_accuracy_score(y,p)
            if has_both_classes else np.nan,

        "mcc":
            matthews_corrcoef(y,p)
            if has_both_classes else np.nan,

        "roc_auc":
            roc_auc_score(y,score)
            if has_both_classes else np.nan,

        "average_precision":
            average_precision_score(y,score)
            if has_both_classes else np.nan,

        "brier_score":
            brier_score_loss(y,score)
    }


summary_records = []
source_records = []

for dataset, subset in [

    ("TEST515",all_predictions),

    (
        "TEST514",
        all_predictions[
            all_predictions.sha256.ne(
                DUPLICATE_SHA
            )
        ]
    )

]:

    expected_count = (
        515 if dataset == "TEST515"
        else 514
    )

    for method,group in subset.groupby("model_id"):

        assert len(group) == expected_count

        summary_records.append({

            "dataset":dataset,

            "method":method,

            "method_type":
                group.method_type.iloc[0],

            "threshold":
                float(group.threshold.iloc[0]),

            **metrics(group)
        })

        for source, source_group in group.groupby(
            "source"
        ):

            source_records.append({

                "dataset":dataset,

                "method":method,

                "source":source,

                **metrics(source_group)
            })

summary = pd.DataFrame(summary_records)
source_summary = pd.DataFrame(source_records)

assert len(summary) == 27*2

print("\nTEST515 - INDIVIDUAL CLASSIFIERS")

print(
    summary[
        summary.dataset.eq("TEST515")
        & summary.method_type.eq("INDIVIDUAL")
    ][[
        "method",
        "accuracy",
        "sensitivity",
        "specificity",
        "f1",
        "roc_auc"
    ]].sort_values(
        "f1",ascending=False
    ).round(5).to_string(index=False)
)

print("\nTEST515 - FROZEN CLASSIFIER METHODS")

print(
    summary[
        summary.dataset.eq("TEST515")
        & summary.method_type.eq("FROZEN_METHOD")
    ][[
        "method",
        "threshold",
        "accuracy",
        "sensitivity",
        "specificity",
        "f1",
        "roc_auc"
    ]].sort_values(
        "f1",ascending=False
    ).round(5).to_string(index=False)
)


# ==================================================
# 10. TEST514 sensitivity analysis.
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
    "average_precision"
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

print("\nTEST514 - DUPLICATE SENSITIVITY ANALYSIS")

print(
    comparison[
        comparison.method.isin([
            "MIX_B","MIX_G","MIX_C","MIX_D"
        ])
    ][[
        "method",
        "TEST515_accuracy",
        "TEST514_accuracy",
        "delta_accuracy",
        "delta_f1"
    ]].round(6).to_string(index=False)
)


# ==================================================
# 11. Individual classification errors.
# ==================================================

all_predictions["correct"] = (

    all_predictions.label

    == all_predictions.prediction

).astype(int)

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
# 12. Save all measured results.
# ==================================================

tables = {

    "individual_predictions": individual,

    "mix_predictions": mix,

    "all_predictions": all_predictions,

    "classification_summary": summary,

    "source_specific_summary": source_summary,

    "test514_sensitivity_analysis": comparison,

    "classification_errors": errors,

    "error_overlap": error_overlap
}

outputs = {}

for name, frame in tables.items():

    outputs[name] = save_csv(
        frame,
        OUT / f"{name}.csv"
    )

# Save existing exposure evidence alongside results.

exposure_source = (
    RESULTS / "classifier_mix_v1/test_provenance"
    / "test515_model_overlap.csv"
)

exposure = pd.read_csv(exposure_source)

outputs["historical_exposure_audit"] = save_csv(
    exposure,
    OUT / "historical_exposure_audit.csv"
)


# ==================================================
# 13. Verify frozen integrity after inference.
# ==================================================

assert sha(lock_path) == (
    FINAL / "fusion_v6_FROZEN.sha256"
).read_text(encoding="utf-8-sig").split()[0]

verify(lock["configuration"])
verify(lock["source_code"])

for component in lock["frozen_components"].values():

    for item in component.values():
        verify(item)

for item in lock["algorithm_dependencies"].values():
    verify(item)

for item in lock["model_artifacts"].values():
    verify(item)

print("\nPOST-TEST FROZEN INTEGRITY: PASS")


# ==================================================
# 14. Final report.
# ==================================================

report = {

    "status":
        "TEST515_MODERN_CLASSIFIER_EVALUATION_COMPLETE",

    "test515_images":515,

    "test514_images":514,

    "individual_models":20,

    "frozen_classification_methods":7,

    "total_methods":27,

    "individual_prediction_rows":len(individual),

    "mix_prediction_rows":len(mix),

    "total_prediction_rows":len(all_predictions),

    "new_models_evaluated":new_models,

    "verified_cached_models":reused_models,

    "test514_reinference_performed":False,

    "primary_method":"MIX_B",

    "comparison_method":"MIX_G",

    "precision":"FP32",

    "individual_threshold":0.50,

    "frozen_mix_thresholds":{
        key:float(value["threshold"])
        for key,value in methods.items()
    },

    "historical_17_models_evaluated":False,

    "patient_and_visual_exposure_limitations_remain":True,

    "new_model_training":False,

    "parameter_optimization":False,

    "test_based_model_selection":False,

    "frozen_integrity_verified":True,

    "peak_gpu_allocated_gb":
        torch.cuda.max_memory_allocated(0)/1024**3,

    "peak_gpu_reserved_gb":
        torch.cuda.max_memory_reserved(0)/1024**3,

    "fusion_frozen_lock":entry(lock_path),

    "evaluation_manifest":entry(manifest_path),

    "outputs":outputs,

    "runtime_seconds":
        time.perf_counter()-START
}

save_json(
    OUT / "modern_classifier_evaluation_report.json",
    report
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key:value

    for key,value in report.items()

    if not isinstance(value,dict)

},indent=2))

print("\nRESULTS:",OUT)

