import gc
import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import gradcam_mix_final as runtime

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"

FUSION = RESULTS / "fusion_v6"
FINAL = FUSION / "final_component"

TEST = FUSION / "final_test_evaluation/TEST_EXTENSION/TEST_EXTENSION289"

PREP = TEST / "gradcam_preparation"

OUT = TEST / "gradcam_evaluation"
CACHE = OUT / "case_predictions"
MAPS = OUT / "heatmap_cache"

for path in [OUT, CACHE, MAPS]:
    path.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda:0"
PRIMARY = "CAM_A"

START = time.perf_counter()

print("=" * 75)
print("TEST289 - GRAD-CAM AND GRAD-CAM MIX INFERENCE")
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


def json_safe(value):

    if isinstance(value, np.ndarray):

        return json_safe(value.tolist())

    if isinstance(value, np.generic):

        return json_safe(value.item())

    if isinstance(value, torch.Tensor):

        return json_safe(
            value.detach().cpu().numpy()
        )

    if isinstance(value, dict):

        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (tuple, list)):

        return [json_safe(v) for v in value]

    if isinstance(value, Path):

        return str(value)

    if isinstance(value, float):

        return value if np.isfinite(value) else None

    return value


def save_json(path, data):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(

        json.dumps(
            json_safe(data),
            indent=2,
            allow_nan=False
        ),

        encoding="utf-8"
    )

    temporary.replace(path)


def save_csv(frame, name):

    path = OUT / f"{name}.csv"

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


def verify_frozen():

    assert sha(lock_path) == (

        FINAL / "fusion_v6_FROZEN.sha256"

    ).read_text(
        encoding="utf-8-sig"
    ).split()[0]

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
# 2. Verify previously prepared TEST289 inputs.
# ==================================================

prep_path = PREP / "test289_gradcam_preparation_report.json"

prep = read_json(prep_path)

assert prep["status"] == "TEST289_GRADCAM_INPUTS_READY"

assert prep["original_inputs_unchanged"]

assert prep["test515_schema_compatible"]

manifest_path = PREP / "test289_gradcam_evaluation_manifest.csv"

anatomy_audit_path = PREP / "anatomy_cache_audit.csv"

preparation_inputs = {
    manifest_path: prep["manifest_sha256"],
    anatomy_audit_path: prep["anatomy_audit_sha256"]
}


def verify_preparation_inputs():

    for path, expected_hash in preparation_inputs.items():

        assert sha(path) == expected_hash, path


verify_preparation_inputs()

manifest = pd.read_csv(
    manifest_path,
    keep_default_na=False
)

assert len(manifest) == 289
assert manifest.sha256.is_unique

assert manifest.label.sum() == 63
assert manifest.bbox_count.sum() == 66

assert manifest.anatomy_available.sum() == 286
assert manifest.classifier_false_negative.sum() == 13

assert manifest.detector_top1_hit50.replace(
    "", 0
).astype(float).sum() == 34

assert prep["fusion_lock_sha256"] == sha(lock_path)

protected = pd.read_csv(
    verify(lock["protected_test_registry"]),
    dtype=str
)

original_manifest_path = (
    FUSION / "final_test_evaluation/TEST_EXTENSION"
    / "TEST_EXTENSION289_preparation"
    / "TEST_EXTENSION289_preliminary_manifest.csv"
)

original_manifest = pd.read_csv(
    original_manifest_path,
    keep_default_na=False
)

assert len(original_manifest) == 289
assert original_manifest.sha256.is_unique

assert set(manifest.sha256) == set(
    original_manifest.sha256
)

original_manifest = original_manifest.set_index("sha256")

amendment = read_json(
    TEST / "exif_orientation_amendment.json"
)

original_exif = amendment["original_image"]
canonical_exif = amendment["canonical_image"]

assert sha(original_exif["path"]) == original_exif["sha256"]
assert sha(canonical_exif["path"]) == canonical_exif["sha256"]

canonical_count = 0

verified_input_hashes = {}

for row in manifest.itertuples(index=False):

    original_row = original_manifest.loc[row.sha256]

    assert int(row.label) == int(original_row.label)

    assert int(row.bbox_count) == int(
        original_row.bbox_count
    )

    assert row.original_image_sha256 == row.sha256

    assert sha(original_row.image_path) == row.sha256

    verified_input_hashes[
        str(original_row.image_path)
    ] = row.sha256

    actual_image_hash = sha(row.image_path)

    assert actual_image_hash == row.image_file_sha256

    if row.sha256 == original_exif["sha256"]:

        assert actual_image_hash == canonical_exif["sha256"]

        assert Path(row.image_path).resolve() == Path(
            canonical_exif["path"]
        ).resolve()

        assert int(row.label) == 0
        assert int(row.bbox_count) == 0

        canonical_count += 1

    else:

        assert actual_image_hash == row.sha256

    for path, expected in [
        (row.image_path, row.image_file_sha256),
        (row.label_path, row.label_sha256),
        (row.anatomy_path, row.anatomy_sha256),
        (row.prediction_path, row.prediction_sha256)
    ]:

        assert sha(path) == expected, path

        verified_input_hashes[str(path)] = expected

assert canonical_count == 1

print("TEST289 and previously cached components: PASS")
print("Canonical EXIF image: PASS")
print("Verified input files:", len(verified_input_hashes))


# ==================================================
# 3. Verify original frozen Grad-CAM configuration.
# ==================================================

config_path = verify(

    lock["frozen_components"]["GRADCAM"]["configuration"]
)

runtime_path = verify(

    lock["frozen_components"]["GRADCAM"]["source_code"]
)

assert sha(Path(runtime.__file__)) == sha(runtime_path)

config = read_json(config_path)

assert config["status"] == "FROZEN"

MODEL_IDS = list(config["models"])
METHOD_IDS = list(config["methods"])

assert len(MODEL_IDS) == 10

assert set(METHOD_IDS) == {
    "CAM_A", "CAM_B", "CAM_C", "CAM_D",
    "CAM_E", "CAM_F", "CAM_G"
}

print("\nFROZEN GRAD-CAM MODELS:", len(MODEL_IDS))
print("FROZEN METHODS:", METHOD_IDS)

legacy_models = sorted({

    model_id

    for method in config["methods"].values()

    if method["family"] == "LEGACY_MAP"

    for model_id in method["required_models"]
})

assert len(legacy_models) == 1

print("Legacy model inference:", legacy_models)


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

print("GPU:", torch.cuda.get_device_name(0))

cam = runtime.GradCAMMIX(

    device=DEVICE,

    verify_hashes=True,

    config_path=config_path
)

cache_identity = {

    "fusion_lock_sha256": sha(lock_path),

    "manifest_sha256": sha(manifest_path),

    "configuration_sha256": sha(config_path),

    "runtime_sha256": sha(runtime_path),

    "script_sha256": sha(Path(__file__)),

    "torch_version": torch.__version__,

    "cuda_version": torch.version.cuda,

    "gpu": torch.cuda.get_device_name(0),

    "model_ids": MODEL_IDS,

    "method_ids": METHOD_IDS,

    "heatmap_precision": "FLOAT32"
}


# ==================================================
# 5. Warm-up using VALID only.
# ==================================================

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

assert valid.iloc[0].sha256 not in set(
    manifest.sha256
)

warmup_image = runtime.read_image(
    str(warmup_path)
)

width, height = warmup_image.size

warmup_anatomy = runtime.build_anatomy_features(

    None,

    width,

    height
)

with torch.enable_grad():

    warmup_individual = cam.predict_individual(

        warmup_image,

        MODEL_IDS
    )

    warmup_legacy = {

        model_id: cam.legacy_predict(

            warmup_image,

            model_id
        )

        for model_id in legacy_models
    }

warmup_cache = {}

for method in METHOD_IDS:

    result = cam.fuse_cached(

        individual=warmup_individual,

        anatomy=warmup_anatomy,

        method_name=method,

        image_shape=(height, width),

        legacy=warmup_legacy,

        candidate_cache=warmup_cache
    )

del warmup_individual
del warmup_legacy
del warmup_cache
del warmup_anatomy
del result
del warmup_image

gc.collect()

torch.cuda.synchronize()

torch.cuda.reset_peak_memory_stats(
    torch.device(DEVICE)
)

print("VALID-only Grad-CAM warm-up: PASS")


# ==================================================
# 6. Preserve complete array structures.
#
# Arrays are stored in NPZ without quantization.
# Non-array metadata are stored in JSON.
# ==================================================

def pack_arrays(value, prefix, arrays):

    if isinstance(value, torch.Tensor):

        value = value.detach().cpu().numpy()

    if isinstance(value, np.ndarray):

        assert value.dtype != object

        if np.issubdtype(value.dtype, np.number):

            assert np.isfinite(value).all(), prefix

        key = f"array_{len(arrays):05d}"

        arrays[key] = value

        return {
            "__npz_array__": key,
            "original_path": prefix
        }

    if isinstance(value, dict):

        return {

            str(k): pack_arrays(
                v,
                prefix + "/" + str(k),
                arrays
            )

            for k, v in value.items()
        }

    if isinstance(value, (tuple, list)):

        return [

            pack_arrays(
                item,
                prefix + "/" + str(i),
                arrays
            )

            for i, item in enumerate(value)
        ]

    return json_safe(value)


def validate_array_references(value, keys):

    if isinstance(value, dict):

        if "__npz_array__" in value:

            assert value["__npz_array__"] in keys

        else:

            for v in value.values():

                validate_array_references(v, keys)

    elif isinstance(value, list):

        for v in value:

            validate_array_references(v, keys)


# ==================================================
# 7. Resume-safe case cache.
# ==================================================

def load_cached(row):

    metadata_path = CACHE / f"{row.sha256}.json"

    array_path = MAPS / f"{row.sha256}.npz"

    if not metadata_path.exists() or not array_path.exists():

        return None

    try:

        data = read_json(metadata_path)

        assert data["cache_identity"] == cache_identity

        assert data["sha256"] == row.sha256

        assert data["label_sha256"] == row.label_sha256

        assert data["anatomy_sha256"] == row.anatomy_sha256

        assert data["array_sha256"] == sha(array_path)

        assert set(data["individual"]) == set(MODEL_IDS)

        assert set(data["methods"]) == set(METHOD_IDS)

        assert data["individual_heatmaps"] == 150

        with np.load(array_path, allow_pickle=False) as archive:

            keys = set(archive.files)

            validate_array_references(
                data["individual"], keys
            )

            validate_array_references(
                data["legacy"], keys
            )

            validate_array_references(
                data["methods"], keys
            )

        return data

    except Exception as exc:

        print(

            "Cache regeneration required:",

            row.sha256[:12],

            repr(exc)
        )

        return None


# ==================================================
# 8. Actual TEST289 Grad-CAM inference.
# ==================================================

new_cases = 0
cached_cases = 0

case_records = []
method_records = []

for number, row in enumerate(

    manifest.itertuples(index=False), 1
):

    data = load_cached(row)

    if data is not None:

        cached_cases += 1

    else:

        case_start = time.perf_counter()

        image = runtime.read_image(
            str(row.image_path)
        )

        width, height = image.size

        assert width == int(row.width)
        assert height == int(row.height)

        # Reuse already calculated Anatomy MIX_E masks.

        with np.load(

            row.anatomy_path,

            allow_pickle=False

        ) as stored:

            masks = stored["anatomy_masks"].astype(bool)

            union = stored["anatomy_union"].astype(bool)

        assert masks.shape == (3, height, width)

        assert np.array_equal(
            masks.any(axis=0),
            union
        )

        anatomy_start = time.perf_counter()

        anatomy = runtime.build_anatomy_features(

            {
                "masks": masks,
                "union_mask": union
            },

            width,

            height
        )

        anatomy_ms = (
            time.perf_counter() - anatomy_start
        ) * 1000

        anatomy_available = bool(
            anatomy["anatomy_available"]
        )

        # Original mask availability and resized mask
        # availability are preserved separately.

        torch.cuda.synchronize()

        inference_start = time.perf_counter()

        individual = {}
        individual_timings = {}

        for model_id in MODEL_IDS:

            torch.cuda.synchronize()

            t0 = time.perf_counter()

            with torch.enable_grad():

                output = cam.predict_individual(

                    image,

                    [model_id]
                )

            torch.cuda.synchronize()

            individual[model_id] = output[model_id]

            individual_timings[model_id] = (
                time.perf_counter() - t0
            ) * 1000

            del output

        assert set(individual) == set(MODEL_IDS)

        base_map_count = 0

        for model_id, result in individual.items():

            assert len(result["maps"]) == 15

            for name, heatmap in result["maps"].items():

                heatmap = np.asarray(heatmap)

                assert heatmap.shape == (256, 256)

                assert np.isfinite(heatmap).all()

                base_map_count += 1

        assert base_map_count == 150

        # Original historical Grad-CAM implementation.

        legacy_start = time.perf_counter()

        with torch.enable_grad():

            legacy = {

                model_id: cam.legacy_predict(

                    image,

                    model_id
                )

                for model_id in legacy_models
            }

        torch.cuda.synchronize()

        legacy_ms = (
            time.perf_counter() - legacy_start
        ) * 1000

        inference_ms = (
            time.perf_counter() - inference_start
        ) * 1000

        # Reuse cached individual maps in all seven methods.

        candidate_cache = {}

        methods = {}

        for method in METHOD_IDS:

            result = cam.fuse_cached(

                individual=individual,

                anatomy=anatomy,

                method_name=method,

                image_shape=(height, width),

                legacy=legacy,

                candidate_cache=candidate_cache
            )

            assert result["method"] == method

            assert result["coordinate_frame"] == (
                "ORIGINAL_IMAGE_NORMALIZED"
            )

            if result["heatmap"] is not None:

                heatmap = np.asarray(
                    result["heatmap"]
                )

                assert heatmap.shape == (256, 256)

                assert np.isfinite(heatmap).all()

            methods[method] = result

        assert len(methods) == 7

        # Preserve every base map, legacy array,
        # final heatmap, raw heatmap and candidate point.

        arrays = {}

        packed_individual = pack_arrays(

            individual,

            "individual",

            arrays
        )

        packed_legacy = pack_arrays(

            legacy,

            "legacy",

            arrays
        )

        packed_methods = pack_arrays(

            methods,

            "methods",

            arrays
        )

        packed_anatomy = pack_arrays(

            anatomy,

            "anatomy_features",

            arrays
        )

        array_path = MAPS / f"{row.sha256}.npz"

        temporary = MAPS / f"{row.sha256}.tmp.npz"

        np.savez_compressed(

            temporary,

            **arrays
        )

        temporary.replace(array_path)

        method_metadata = []

        for name, result in methods.items():

            method_metadata.append({

                "method": name,

                "family": result["family"],

                "output_type": result["output_type"],

                "candidate_count": result["candidate_count"],

                "heatmap_available":
                    result["heatmap"] is not None,

                "raw_heatmap_available":
                    result["raw_heatmap"] is not None,

                "anatomy_available":
                    result["anatomy_available"],

                "fusion_ms": result["fusion_ms"],

                "required_models":
                    result["required_models"],

                "estimated_base_inference_ms":

                    legacy_ms

                    if result["family"] == "LEGACY_MAP"

                    else sum(

                        individual_timings[m]

                        for m in result["required_models"]
                    )
            })

        data = {

            "cache_identity": cache_identity,

            "sha256": row.sha256,

            "label_sha256": row.label_sha256,

            "anatomy_sha256": row.anatomy_sha256,

            "array_sha256": sha(array_path),

            "image_shape": [height, width],

            "label": int(row.label),

            "source": row.source,

            "patient_group": row.patient_group,

            "classifier_prediction":
                int(row.classifier_prediction),

            "classifier_probability":
                float(row.classifier_probability),

            "classifier_false_negative":
                bool(row.classifier_false_negative),

            "original_anatomy_available":
                bool(union.any()),

            "resized_anatomy_available":
                anatomy_available,

            "individual_models": len(individual),

            "individual_heatmaps": base_map_count,

            "legacy_inferences": len(legacy),

            "individual": packed_individual,

            "legacy": packed_legacy,

            "methods": packed_methods,

            "anatomy_features": packed_anatomy,

            "method_metadata": method_metadata,

            "individual_inference_ms": individual_timings,

            "legacy_inference_ms": legacy_ms,

            "anatomy_feature_ms": anatomy_ms,

            "all_cam_inference_ms": inference_ms,

            "case_total_ms":
                (time.perf_counter()-case_start)*1000,

            "stored_arrays": len(arrays)
        }

        data = json_safe(data)

        save_json(

            CACHE / f"{row.sha256}.json",

            data
        )

        new_cases += 1

        del image
        del masks
        del union
        del anatomy
        del individual
        del legacy
        del methods
        del candidate_cache
        del arrays
        del result

        gc.collect()

    case_records.append({

        "sha256": data["sha256"],

        "label": data["label"],

        "source": data["source"],

        "patient_group": data["patient_group"],

        "original_anatomy_available":
            data["original_anatomy_available"],

        "resized_anatomy_available":
            data["resized_anatomy_available"],

        "individual_models":
            data["individual_models"],

        "individual_heatmaps":
            data["individual_heatmaps"],

        "legacy_inferences":
            data["legacy_inferences"],

        "stored_arrays":
            data["stored_arrays"],

        "all_cam_inference_ms":
            data["all_cam_inference_ms"],

        "legacy_inference_ms":
            data["legacy_inference_ms"],

        "anatomy_feature_ms":
            data["anatomy_feature_ms"],

        "case_total_ms":
            data["case_total_ms"]
    })

    for method in data["method_metadata"]:

        method_records.append({

            "sha256": data["sha256"],

            "label": data["label"],

            "source": data["source"],

            "patient_group": data["patient_group"],

            "classifier_false_negative":
                data["classifier_false_negative"],

            **method
        })

    if number % 10 == 0 or number == 289:

        print(

            f"IMAGE {number}/289"

            f" | new={new_cases}"

            f" | cached={cached_cases}"

            f" | base_maps={number*150}"

            f" | CAM_methods={number*7}",

            flush=True
        )


# ==================================================
# 9. Verify all inference outputs.
# ==================================================

cases = pd.DataFrame(case_records)

methods = pd.DataFrame(method_records)

assert len(cases) == 289

assert cases.sha256.is_unique

assert cases.individual_heatmaps.sum() == 43350

assert cases.individual_models.sum() == 2890

assert cases.legacy_inferences.sum() == 289

assert len(methods) == 2023

assert not methods.duplicated([

    "sha256", "method"

]).any()

assert methods.groupby("method").size().eq(289).all()

outputs = {

    "case_summary":

        save_csv(cases, "gradcam_case_summary"),

    "method_summary":

        save_csv(methods, "gradcam_method_inference_summary")
}


# ==================================================
# 10. Aggregate computational performance.
# ==================================================

performance = methods.groupby(

    ["method", "family", "output_type"]

).agg(

    images=("sha256", "count"),

    heatmaps_available=("heatmap_available", "sum"),

    raw_heatmaps_available=("raw_heatmap_available", "sum"),

    mean_candidates=("candidate_count", "mean"),

    mean_base_inference_ms=(
        "estimated_base_inference_ms", "mean"
    ),

    mean_fusion_ms=("fusion_ms", "mean")

).reset_index()

performance["estimated_total_cam_ms"] = (

    performance.mean_base_inference_ms

    + performance.mean_fusion_ms
)

outputs["performance_summary"] = save_csv(

    performance,

    "gradcam_performance_summary"
)

print("\nGRAD-CAM INFERENCE PERFORMANCE")

print(

    performance.round(4).to_string(index=False)
)


# ==================================================
# 11. Cache registry.
# ==================================================

cache_registry = []

for digest in manifest.sha256:

    metadata_path = CACHE / f"{digest}.json"

    array_path = MAPS / f"{digest}.npz"

    assert metadata_path.is_file()

    assert array_path.is_file()

    data = read_json(metadata_path)

    array_hash = sha(array_path)

    assert array_hash == data["array_sha256"]

    cache_registry.append({

        "sha256": digest,

        "metadata_path": str(metadata_path),

        "metadata_sha256": sha(metadata_path),

        "array_path": str(array_path),

        "array_sha256": array_hash,

        "array_size_bytes": array_path.stat().st_size
    })

cache_registry = pd.DataFrame(cache_registry)

outputs["cache_registry"] = save_csv(

    cache_registry,

    "gradcam_inference_cache_registry"
)


# ==================================================
# 12. Final frozen integrity verification.
# ==================================================

verify_frozen()

verify_preparation_inputs()

for path, expected_hash in verified_input_hashes.items():

    assert sha(path) == expected_hash, path

print("Original TEST289 inputs unchanged: PASS")

print("\nPOST-TEST FROZEN INTEGRITY: PASS")

report = {

    "status": "TEST289_GRADCAM_INFERENCE_COMPLETE",

    "test289_images": 289,

    "positive_images": 63,

    "negative_images": 226,

    "ground_truth_boxes": 66,

    "individual_models": 10,

    "individual_model_inferences": 2890,

    "individual_heatmaps": 43350,

    "legacy_model_inferences": 289,

    "frozen_cam_methods": 7,

    "frozen_method_results": 2023,

    "new_cases_evaluated": new_cases,

    "verified_cached_cases": cached_cases,

    "original_anatomy_available_images":

        int(cases.original_anatomy_available.sum()),

    "resized_anatomy_available_images":

        int(cases.resized_anatomy_available.sum()),

    "heatmap_cache_files": 289,

    "metadata_cache_files": 289,

    "cache_size_mb": round(

        cache_registry.array_size_bytes.sum()

        / 1024**2,

        2
    ),

    "primary_method": PRIMARY,

    "classifier_hard_gate_applied": False,

    "cached_anatomy_reused": True,

    "new_anatomy_inference": False,

    "new_detector_inference": False,

    "new_classifier_evaluation": False,

    "localization_metric_evaluation_completed": False,

    "model_training": False,

    "parameter_optimization": False,

    "test_based_model_selection": False,

    "frozen_integrity_verified": True,

    "peak_gpu_allocated_gb":

        torch.cuda.max_memory_allocated(0)/1024**3,

    "peak_gpu_reserved_gb":

        torch.cuda.max_memory_reserved(0)/1024**3,

    "fusion_frozen_lock": entry(lock_path),

    "gradcam_configuration": entry(config_path),

    "gradcam_runtime": entry(runtime_path),

    "evaluation_manifest": entry(manifest_path),

    "outputs": outputs,

    "runtime_seconds": time.perf_counter()-START
}

save_json(

    OUT / "gradcam_inference_report.json",

    report
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in report.items()

    if not isinstance(value, dict)

}, indent=2))

print("\nRESULTS:", OUT)

cam.close()

gc.collect()

torch.cuda.empty_cache()

