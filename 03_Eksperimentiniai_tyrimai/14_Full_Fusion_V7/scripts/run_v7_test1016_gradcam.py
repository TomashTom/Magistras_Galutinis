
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

from gradcam_mix_final import GradCAMMIX

EXP = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas'))
FUSION = EXP / "results/fusion_v6"

BASE = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas/Full_Fusion_V7_Experimental/results/test1016_inference'))

OUT = BASE / "gradcam"
HEATMAPS = OUT / "heatmaps"
POINTS = OUT / "ranked_points"

for folder in [OUT, HEATMAPS, POINTS]:
    folder.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

METHODS = [
    "CAM_A",
    "CAM_B",
    "CAM_C",
    "CAM_D",
    "CAM_E",
    "CAM_F",
    "CAM_G"
]

MAP_METHODS = [
    method for method in METHODS
    if method != "CAM_D"
]

ZONES = ["Distal", "Proximal", "Shaft"]

print("=" * 90)
print("FUSION V6 - FINAL ZONE GRADCAM INFERENCE")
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
# Verify frozen components and inference manifest.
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

assert len(manifest) == 1016
assert manifest.sha256.is_unique

assert "gt_zone" not in manifest.columns
assert "evaluation_boxes_json" not in manifest.columns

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

# V7 retrospective TEST evaluation guard.
import hashlib as _v7_hashlib


def _v7_oriented_input(path):
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        if image.getexif().get(274, 1) != 1:
            return ImageOps.exif_transpose(image).convert("RGB")

    return str(path)


_v7_root = BASE.parent.parent

_v7_freeze = (
    _v7_root / "results/frozen_candidates/freeze_manifest.json"
)

def _v7_sha(path):
    return _v7_hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

assert _v7_sha(_v7_freeze) == (
    "d3f0f6de6e08d77f04df68b3a489289c20d96d80bfa07515f4fc699f1bdb5f87"
)

_v7_frozen = read_json(_v7_freeze)

assert len(_v7_frozen["candidates"]) == 6

for _cfg in _v7_frozen["candidates"]:
    assert _v7_sha(
        _v7_freeze.parent / _cfg["config_file"]
    ) == _cfg["config_sha256"]

    if _cfg["type"] == "LEARNED":
        assert _v7_sha(
            _v7_freeze.parent / _cfg["model_file"]
        ) == _cfg["model_sha256"]

_v7_expected = pd.read_csv(
    FUSION / "final_test_evaluation"
    / "TEST1016/prediction_cache_integrity.csv",
    dtype={"sha256": str}
)

_v7_dev = pd.read_csv(
    _v7_root / "data/valid518_unified_features.csv",
    usecols=["sha256"],
    dtype={"sha256": str}
)

assert len(manifest) == 1016
assert manifest.sha256.is_unique

assert len(_v7_expected) == 1016
assert _v7_expected.sha256.is_unique

assert set(manifest.sha256) == set(_v7_expected.sha256)

# Final retrospective TEST1016 registry is authoritative.
assert _v7_sha(
    FUSION / "final_test_evaluation"
    / "TEST1016/prediction_cache_integrity.csv"
) == "ada28d5121a30683a19b388ce584a376d6b559fa1c6c66ef35bf9fcfaf8944ec"

assert _v7_sha(
    BASE / "inference_manifest_1016.csv"
) == "2105aca4710521ec018520005b4ef10cd72a0f9b3180ba739e2564b3e79482e2"

assert set(manifest.sha256) == set(_v7_expected.sha256)

print(
    "Legacy protected registry coverage:",
    len(set(manifest.sha256) & set(protected.sha256)),
    "/ 1016"
)

print("Final TEST1016 registry integrity: PASS")

assert not (
    set(manifest.sha256) & set(_v7_dev.sha256)
)

assert set(manifest.columns) == {
    "sha256", "source", "image_path",
    "width", "height", "cohort"
}

assert manifest.cohort.value_counts().to_dict() == {
    "TEST515": 515,
    "TEST289": 289,
    "TEST212": 212
}

print("Authorized TEST1016 membership: PASS")
print("VALID518 separation: PASS")
print("Frozen V7 candidates: PASS")
print("Label-free inference manifest: PASS")

print("Retrospective TEST inference authorized: PASS")


# ==================================================
# Verify Grad-CAM runtime and configuration.
# ==================================================

config_path = verify(
    preparation["configurations"]["GRADCAM"]
)

config = read_json(config_path)

assert set(config["methods"]) == set(METHODS)

config_hash = sha256_file(config_path)

component_path = EXP / "gradcam_mix_final.py"

component_hash = sha256_file(component_path)


# ==================================================
# Verify existing anatomy predictions.
# ==================================================

anatomy_report_path = (
    BASE / "anatomy/anatomy_inference_report.json"
)

anatomy_report = read_json(anatomy_report_path)

assert anatomy_report["status"] == (
    "FINAL_ZONE_ANATOMY_INFERENCE_COMPLETE"
)

assert anatomy_report["completed_images"] == 1016

assert anatomy_report["zone_order"] == ZONES

anatomy_registry = pd.read_csv(

    verify(anatomy_report["prediction_manifest"]),

    dtype={"sha256": str}
)

assert anatomy_registry.sha256.is_unique

assert set(anatomy_registry.sha256) == set(
    manifest.sha256
)

anatomy_lookup = anatomy_registry.set_index(
    "sha256"
)

print("Anatomy registry: PASS")

assert torch.cuda.is_available()

print("\nGPU:", torch.cuda.get_device_name(0))
print("Images:", len(manifest))
print("CAM methods:", METHODS)

print(
    "Free GPU memory GB:",
    round(
        torch.cuda.mem_get_info(0)[0]/1024**3,
        2
    )
)


# ==================================================
# Restore Anatomy MIX runtime result.
# ==================================================

def load_anatomy(digest):

    row = anatomy_lookup.loc[digest]

    mask_path = Path(row.mask_path)

    diag_path = Path(row.diagnostics_path)

    assert sha256_file(mask_path) == row.mask_sha256

    assert sha256_file(diag_path) == (
        row.diagnostics_sha256
    )

    diag = read_json(diag_path)

    with np.load(
        mask_path,
        allow_pickle=False
    ) as archive:

        masks = archive["masks"].copy()

        union = archive["union_mask"].copy()

        votes = archive["vote_maps"].copy()

    height = int(diag["height"])
    width = int(diag["width"])

    assert masks.shape == (3, height, width)

    assert np.array_equal(
        union,
        masks.any(axis=0)
    )

    return {

        "method": "MIX_E",

        "masks": masks,

        "union_mask": union,

        "vote_maps": votes,

        "zone_diagnostics":
            diag.get("zone_diagnostics", {}),

        "zone_overlap":
            diag.get("zone_overlap", {}),

        "anatomy_available":
            bool(union.any()),

        "image_shape":
            (height, width)
    }


# ==================================================
# Extract heatmap arrays.
# ==================================================

def to_array(value):

    if isinstance(value, torch.Tensor):

        value = value.detach().cpu().numpy()

    return np.asarray(
        value,
        dtype=np.float32
    )


def extract_map(payload, keys):

    for key in keys:

        if key not in payload:

            continue

        value = payload[key]

        if value is None:

            continue

        arr = to_array(value).squeeze()

        if arr.ndim != 2:

            continue

        assert np.isfinite(arr).all(), key

        assert arr.min() >= -1e-5, key

        assert arr.max() <= 1+1e-5, key

        return arr

    return None


def validate_points(points):

    assert isinstance(points, list)

    for point in points:

        assert isinstance(point, dict)

        assert "x" in point and "y" in point

        x = float(point["x"])
        y = float(point["y"])

        assert np.isfinite(x)
        assert np.isfinite(y)

        assert 0 <= x <= 1
        assert 0 <= y <= 1


# ==================================================
# Resume verification.
# ==================================================

def check_existing(row):

    map_path = HEATMAPS / f"{row.sha256}.npz"

    point_path = POINTS / f"{row.sha256}.json"

    if not map_path.is_file():

        return None

    if not point_path.is_file():

        return None

    try:

        record = read_json(point_path)

        assert record["status"] == "COMPLETE"

        assert record["sha256"] == row.sha256

        assert record["component_sha256"] == (
            component_hash
        )

        assert record["config_sha256"] == config_hash

        assert record["anatomy_mask_sha256"] == (

            anatomy_lookup.loc[
                row.sha256,
                "mask_sha256"
            ]
        )

        assert record["heatmap_sha256"] == (
            sha256_file(map_path)
        )

        assert set(record["methods"]) == set(METHODS)

        with np.load(
            map_path,
            allow_pickle=False
        ) as archive:

            assert set(MAP_METHODS) <= set(
                archive.files
            )

            for key in archive.files:

                arr = archive[key]

                assert arr.ndim == 2

                assert np.isfinite(arr).all()

        for result in record["methods"].values():

            validate_points(
                result["points"]
            )

        return record

    except Exception:

        return None


existing = {}

for row in manifest.itertuples(index=False):

    record = check_existing(row)

    if record is not None:

        existing[row.sha256] = record

print("\nRESUME STATUS")

print("Previously completed:", len(existing))

print("Remaining:", len(manifest)-len(existing))


# ==================================================
# Load frozen Grad-CAM MIX.
# ==================================================

model = None

if len(existing) < len(manifest):

    print("\nLoading Grad-CAM MIX...")

    model = GradCAMMIX(

        device="cuda:0",

        verify_hashes=True,

        config_path=config_path
    )

    print("Grad-CAM MIX loaded successfully")


# ==================================================
# Run inference.
#
# Grad-CAM requires enabled gradients.
# Do not wrap in torch.no_grad or inference_mode.
# ==================================================

records = []
errors = []
new_times = []

first_new = True

for i, row in enumerate(
    manifest.itertuples(index=False),
    1
):

    if row.sha256 in existing:

        records.append(
            existing[row.sha256]
        )

        continue

    path = Path(row.image_path)

    try:

        assert path.is_file(), path

        assert sha256_file(path) == row.sha256

        anatomy = load_anatomy(row.sha256)

        torch.cuda.synchronize()

        t0 = time.perf_counter()

        with torch.enable_grad():

            result = model.predict_all_methods(

                _v7_oriented_input(path),

                methods=METHODS,

                anatomy_result=anatomy,

                use_anatomy=True,

                return_individual=False
            )

        torch.cuda.synchronize()

        elapsed_ms = (

            time.perf_counter()-t0

        ) * 1000

        assert isinstance(result, dict)

        assert "methods" in result

        assert set(result["methods"]) == set(METHODS)

        if first_new:

            print("\nFIRST INFERENCE OUTPUT")

            print(
                "Result keys:",
                list(result.keys())
            )

            for method, payload in result["methods"].items():

                print(
                    method,
                    "| keys:",
                    list(payload.keys())
                )

        maps = {}
        method_records = {}

        for method in METHODS:

            payload = result["methods"][method]

            assert isinstance(payload, dict)

            points = json_safe(
                payload.get("points", [])
            )

            raw_points = json_safe(
                payload.get("raw_points", [])
            )

            validate_points(points)

            validate_points(raw_points)

            if method in MAP_METHODS:

                heatmap = extract_map(

                    payload,

                    [
                        "heatmap",
                        "final_heatmap",
                        "fused_heatmap",
                        "map",
                        "cam"
                    ]
                )

                assert heatmap is not None, (

                    method,
                    list(payload.keys())
                )

                maps[method] = heatmap

            raw_heatmap = extract_map(

                payload,

                [
                    "raw_heatmap",
                    "heatmap_raw",
                    "raw_map",
                    "raw_cam"
                ]
            )

            if raw_heatmap is not None:

                maps[f"{method}__RAW"] = (
                    raw_heatmap
                )

            method_records[method] = {

                "output_type":

                    payload.get(
                        "output_type", ""
                    ),

                "points": points,

                "raw_points": raw_points,

                "required_models":

                    json_safe(
                        payload.get(
                            "required_models", []
                        )
                    ),

                "heatmap_available":

                    method in maps,

                "point_count":

                    len(points)
            }

        assert set(MAP_METHODS) <= set(maps)

        if first_new:

            print("\nHEATMAP SHAPES")

            for key, value in maps.items():

                print(
                    key,
                    value.shape,
                    "max=", round(float(value.max()), 5)
                )

            print("\nRANKED POINT COUNTS")

            for method, payload in method_records.items():

                print(
                    method,
                    payload["point_count"]
                )

            print("Output contract: PASS")

            first_new = False

        map_path = HEATMAPS / f"{row.sha256}.npz"

        temp_map = HEATMAPS / (
            f"{row.sha256}.tmp.npz"
        )

        np.savez_compressed(
            temp_map,
            **maps
        )

        temp_map.replace(map_path)

        record = {

            "status": "COMPLETE",

            "sha256": row.sha256,

            "source": row.source,

            "cohort": row.cohort,

            "image_shape":

                list(anatomy["image_shape"]),

            "coordinate_frame":

                "ORIGINAL_IMAGE_NORMALIZED",

            "anatomy_available":

                anatomy["anatomy_available"],

            "anatomy_mask_sha256":

                anatomy_lookup.loc[
                    row.sha256,
                    "mask_sha256"
                ],

            "methods":

                method_records,

            "combined_pool":

                json_safe(
                    result.get("combined_pool", [])
                ),

            "individual_probabilities":

                json_safe(
                    result.get(
                        "individual_probabilities", {}
                    )
                ),

            "modern_model_inferences":

                result.get(
                    "modern_model_inferences"
                ),

            "legacy_model_inferences":

                result.get(
                    "legacy_model_inferences"
                ),

            "unique_base_models":

                result.get(
                    "unique_base_models"
                ),

            "timing":

                json_safe(
                    result.get("timing", {})
                ),

            "wall_inference_ms":

                elapsed_ms,

            "heatmap_path":

                str(map_path.resolve()),

            "heatmap_sha256":

                sha256_file(map_path),

            "component_sha256":

                component_hash,

            "config_sha256":

                config_hash
        }

        record = json_safe(record)

        atomic_json(

            POINTS / f"{row.sha256}.json",

            record
        )

        records.append(record)

        new_times.append(elapsed_ms)

        del result
        del maps
        del anatomy

    except Exception as exc:

        errors.append({

            "sha256": row.sha256,

            "image_path": str(path),

            "cohort": row.cohort,

            "error": repr(exc)
        })

        print(

            f"ERROR {i}/{len(manifest)}"
            f" | {row.sha256[:12]}"
            f" | {exc}",

            flush=True
        )

        if first_new or isinstance(

            exc,
            torch.cuda.OutOfMemoryError

        ):
            break

    if i % 20 == 0 or i == len(manifest):

        available = sum(

            record["methods"]["CAM_A"]["point_count"] > 0

            for record in records
        )

        allocated = (

            torch.cuda.memory_allocated(0)
            / 1024**3
        )

        print(

            f"IMAGE {i}/{len(manifest)}"

            f" | complete={len(records)}"

            f" | CAM_A_points={available}"

            f" | GPU={allocated:.2f}GB"

            f" | errors={len(errors)}",

            flush=True
        )


# ==================================================
# Release GPU memory.
# ==================================================

if model is not None:

    model.close()

    del model

gc.collect()

torch.cuda.empty_cache()


# ==================================================
# Verify final artifacts and create registry.
# ==================================================

registry_records = []

summary_records = []

for row in manifest.itertuples(index=False):

    record = check_existing(row)

    if record is None:

        continue

    map_path = HEATMAPS / f"{row.sha256}.npz"

    point_path = POINTS / f"{row.sha256}.json"

    registry_records.append({

        "sha256": row.sha256,

        "source": row.source,

        "cohort": row.cohort,

        "anatomy_available":

            record["anatomy_available"],

        "heatmap_path":

            str(map_path.resolve()),

        "heatmap_sha256":

            sha256_file(map_path),

        "points_path":

            str(point_path.resolve()),

        "points_sha256":

            sha256_file(point_path),

        "wall_inference_ms":

            record["wall_inference_ms"]
    })

    with np.load(

        map_path,

        allow_pickle=False

    ) as archive:

        for method in METHODS:

            payload = record["methods"][method]

            map_available = method in archive.files

            map_nonzero = (

                bool(np.any(archive[method] > 0))

                if map_available

                else False
            )

            summary_records.append({

                "sha256": row.sha256,

                "source": row.source,

                "cohort": row.cohort,

                "method": method,

                "point_count":

                    payload["point_count"],

                "points_available":

                    payload["point_count"] > 0,

                "heatmap_available":

                    map_available,

                "nonzero_heatmap":

                    map_nonzero
            })


registry = pd.DataFrame(registry_records)

summary = pd.DataFrame(summary_records)

registry_path = OUT / "gradcam_prediction_manifest.csv"

registry.to_csv(

    registry_path,

    index=False,

    encoding="utf-8-sig"
)

summary_path = OUT / "gradcam_prediction_summary.csv"

summary.to_csv(

    summary_path,

    index=False,

    encoding="utf-8-sig"
)

errors_path = OUT / "inference_errors.csv"

pd.DataFrame(

    errors,

    columns=[

        "sha256",

        "image_path",

        "cohort",

        "error"
    ]

).to_csv(

    errors_path,

    index=False,

    encoding="utf-8-sig"
)

complete = (

    len(registry) == len(manifest)

    and len(errors) == 0
)

if len(registry):

    assert registry.sha256.is_unique

    assert len(summary) == len(registry)*7

    print("\nGRADCAM METHOD SUMMARY")

    print(

        summary.groupby("method").agg(

            images=("sha256", "size"),

            images_with_points=(
                "points_available", "sum"
            ),

            total_points=(
                "point_count", "sum"
            ),

            heatmaps=(
                "heatmap_available", "sum"
            ),

            nonzero_heatmaps=(
                "nonzero_heatmap", "sum"
            )

        ).to_string()
    )

    print("\nCAM POINT AVAILABILITY BY COHORT")

    print(

        pd.crosstab(

            summary.cohort,

            summary.method,

            values=summary.points_available,

            aggfunc="sum"

        ).to_string()
    )

    print("\nGRADCAM INFERENCE TIME")

    print(

        registry.wall_inference_ms

        .describe()

        .round(3)

        .to_string()
    )


# ==================================================
# Verify frozen component integrity.
# ==================================================

assert sha256_file(component_path) == component_hash

assert sha256_file(config_path) == config_hash

for name, item in prep["frozen_components"].items():

    verify(item)

print("\nFrozen component integrity: PASS")


# ==================================================
# Final report.
# ==================================================

report = {

    "status": (

        "FINAL_ZONE_GRADCAM_INFERENCE_COMPLETE"

        if complete

        else "FINAL_ZONE_GRADCAM_INFERENCE_INCOMPLETE"
    ),

    "expected_images": len(manifest),

    "completed_images": len(registry),

    "remaining_images":

        len(manifest)-len(registry),

    "reused_images": len(existing),

    "new_inference_images": len(new_times),

    "methods": METHODS,

    "method_prediction_records":

        len(registry)*len(METHODS),

    "expected_heatmap_records":

        len(registry)*len(MAP_METHODS),

    "actual_heatmap_records":

        int(summary.heatmap_available.sum())

        if len(summary)

        else 0,

    "nonzero_heatmap_records":

        int(summary.nonzero_heatmap.sum())

        if len(summary)

        else 0,

    "inference_errors": len(errors),

    "mean_new_wall_ms":

        float(np.mean(new_times))

        if new_times

        else None,

    "median_new_wall_ms":

        float(np.median(new_times))

        if new_times

        else None,

    "anatomy_recomputed": False,

    "gt_zones_supplied_to_models": False,

    "gt_boxes_supplied_to_models": False,

    "classifier_hard_gate_applied": False,

    "protected_test_images_used": True,

    "model_weights_modified": False,

    "frozen_component_modified": False,

    "prediction_manifest":

        entry(registry_path),

    "prediction_summary":

        entry(summary_path),

    "errors":

        entry(errors_path),

    "preparation_report":

        entry(preparation_path),

    "anatomy_report":

        entry(anatomy_report_path),

    "gradcam_configuration":

        entry(config_path),

    "gradcam_component":

        entry(component_path),

    "runtime_seconds":

        time.perf_counter()-START
}

atomic_json(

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

