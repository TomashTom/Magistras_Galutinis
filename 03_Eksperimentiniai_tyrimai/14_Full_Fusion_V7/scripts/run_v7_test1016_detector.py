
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

from detector_mix_final import DetectorMIX

EXP = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas'))
FUSION = EXP / "results/fusion_v6"

BASE = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas/Full_Fusion_V7_Experimental/results/test1016_inference'))

OUT = BASE / "detector"
PREDICTIONS = OUT / "predictions"

OUT.mkdir(parents=True, exist_ok=True)
PREDICTIONS.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

MODELS = [
    "YOLO11s_V5_C",
    "YOLO26s_V5_C",
    "YOLOv8s_V5_C",
    "FasterRCNN_V5_A"
]

METHODS = [
    "MIX_FULL_HYBRID",
    "MIX_FULL_PRE",
    "MIX_FULL_RAW",
    "MIX_FULL_NO_ANATOMY",
    "MIX_FAST"
]

ZONES = ["Distal", "Proximal", "Shaft"]

print("=" * 90)
print("FUSION V6 - FINAL ZONE DETECTOR INFERENCE")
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
        return [json_safe(v) for v in value]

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
# Verify frozen components and manifests.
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

config_path = verify(
    preparation["configurations"]["DETECTOR"]
)

config = read_json(config_path)

assert set(config["models"]) == set(MODELS)
assert set(config["methods"]) == set(METHODS)

config_hash = sha256_file(config_path)

component_path = EXP / "detector_mix_final.py"
component_hash = sha256_file(component_path)


# ==================================================
# Verify anatomy inference.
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

print("Anatomy prediction registry: PASS")

assert torch.cuda.is_available()

print("\nGPU:", torch.cuda.get_device_name(0))
print("Images:", len(manifest))
print("Individual detectors:", len(MODELS))
print("Fusion methods:", len(METHODS))


# ==================================================
# Restore anatomy runtime result.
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
    assert union.shape == (height, width)
    assert votes.shape == masks.shape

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
# Normalize detection output.
# ==================================================

def extract_detections(payload):

    assert isinstance(payload, dict), type(payload)

    if "fused_predictions" in payload:

        payload = payload["fused_predictions"]

    assert isinstance(payload, dict), type(payload)

    assert "boxes" in payload, list(payload.keys())
    assert "scores" in payload, list(payload.keys())

    boxes = np.asarray(

        json_safe(payload["boxes"]),

        dtype=float
    ).reshape(-1, 4)

    scores = np.asarray(

        json_safe(payload["scores"]),

        dtype=float
    ).reshape(-1)

    assert len(boxes) == len(scores)

    assert np.isfinite(boxes).all()
    assert np.isfinite(scores).all()

    assert (boxes >= -1e-6).all()
    assert (boxes <= 1+1e-6).all()

    assert (scores >= -1e-6).all()
    assert (scores <= 1+1e-6).all()

    assert (boxes[:, 2] > boxes[:, 0]).all()
    assert (boxes[:, 3] > boxes[:, 1]).all()

    return {

        "boxes": boxes.tolist(),

        "scores": scores.tolist(),

        "detection_count": len(boxes),

        "coordinate_frame": "NORMALIZED_XYXY"
    }


# ==================================================
# Resume verification.
# ==================================================

def check_existing(row):

    path = PREDICTIONS / f"{row.sha256}.json"

    if not path.is_file():
        return None

    try:

        record = read_json(path)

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

        assert set(record["individual"]) == set(MODELS)

        assert set(record["fused"]) == set(METHODS)

        for result in record["individual"].values():

            extract_detections(result)

        for result in record["fused"].values():

            extract_detections(result)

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
# Load frozen detector ensemble.
# ==================================================

model = None

if len(existing) < len(manifest):

    print("\nLoading Detector MIX...")

    model = DetectorMIX(

        method="MIX_FULL_HYBRID",

        device="cuda:0",

        verify_hashes=True,

        config_path=config_path
    )

    print("Detector MIX loaded successfully")


# ==================================================
# Run inference.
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

        records.append(existing[row.sha256])
        continue

    path = Path(row.image_path)

    try:

        assert path.is_file(), path

        assert sha256_file(path) == row.sha256

        anatomy = load_anatomy(row.sha256)

        image_shape = anatomy["image_shape"]

        torch.cuda.synchronize()

        t0 = time.perf_counter()

        # Run individual detector models once.

        individual_raw = model.predict_individual(

            _v7_oriented_input(path)
        )

        torch.cuda.synchronize()

        individual_ms = (
            time.perf_counter()-t0
        ) * 1000

        if first_new:

            print("\nFIRST INFERENCE OUTPUT")

            print(
                "Individual output type:",
                type(individual_raw).__name__
            )

            if isinstance(individual_raw, dict):

                print(
                    "Individual output keys:",
                    list(individual_raw.keys())
                )

        # Support common frozen runtime containers.

        if isinstance(individual_raw, tuple):

            individual_raw = individual_raw[0]

        if isinstance(individual_raw, dict):

            if "individual_predictions" in individual_raw:

                individual_raw = individual_raw[
                    "individual_predictions"
                ]

            elif "predictions" in individual_raw:

                individual_raw = individual_raw[
                    "predictions"
                ]

        assert isinstance(individual_raw, dict)

        assert set(MODELS) <= set(individual_raw), (
            list(individual_raw.keys())
        )

        individual = {}

        for name in MODELS:

            individual[name] = extract_detections(
                individual_raw[name]
            )

        fused = {}
        fusion_times = {}

        # Reuse the same predictions for all
        # five frozen fusion methods.

        for method in METHODS:

            tf = time.perf_counter()

            result = model.fuse_cached(

                individual_raw,

                image_shape,

                method=method,

                anatomy_result=anatomy,

                return_individual=False,

                return_cluster_members=True
            )

            fusion_times[method] = (

                time.perf_counter()-tf

            ) * 1000

            if first_new:

                print(
                    method,
                    "| output keys:",
                    list(result.keys())
                )

            fused[method] = extract_detections(
                result
            )

            if "cluster_members" in result:

                fused[method]["cluster_members"] = (

                    json_safe(result["cluster_members"])
                )

        torch.cuda.synchronize()

        elapsed_ms = (

            time.perf_counter()-t0

        ) * 1000

        if first_new:

            print("\nINDIVIDUAL DETECTION COUNTS")

            for name, result in individual.items():

                print(
                    name,
                    result["detection_count"]
                )

            print("\nFUSED DETECTION COUNTS")

            for name, result in fused.items():

                print(
                    name,
                    result["detection_count"]
                )

            print("Output contract: PASS")

            first_new = False

        record = {

            "status": "COMPLETE",

            "sha256": row.sha256,

            "source": row.source,

            "cohort": row.cohort,

            "image_shape": list(image_shape),

            "anatomy_available":

                anatomy["anatomy_available"],

            "anatomy_mask_sha256":

                anatomy_lookup.loc[
                    row.sha256,
                    "mask_sha256"
                ],

            "individual": individual,

            "fused": fused,

            "individual_inference_ms":
                individual_ms,

            "fusion_times_ms":
                fusion_times,

            "wall_inference_ms":
                elapsed_ms,

            "component_sha256":
                component_hash,

            "config_sha256":
                config_hash
        }

        record = json_safe(record)

        atomic_json(

            PREDICTIONS / f"{row.sha256}.json",

            record
        )

        records.append(record)
        new_times.append(elapsed_ms)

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

    if i % 25 == 0 or i == len(manifest):

        available = sum(

            record["fused"]["MIX_FULL_HYBRID"][
                "detection_count"
            ] > 0

            for record in records
        )

        print(

            f"IMAGE {i}/{len(manifest)}"

            f" | complete={len(records)}"

            f" | hybrid_nonempty={available}"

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
# Final artifact verification.
# ==================================================

registry_records = []
summary_records = []

for row in manifest.itertuples(index=False):

    record = check_existing(row)

    if record is None:
        continue

    path = PREDICTIONS / f"{row.sha256}.json"

    registry_records.append({

        "sha256": row.sha256,

        "source": row.source,

        "cohort": row.cohort,

        "anatomy_available":
            record["anatomy_available"],

        "individual_inference_ms":
            record["individual_inference_ms"],

        "wall_inference_ms":
            record["wall_inference_ms"],

        "prediction_path":
            str(path.resolve()),

        "prediction_sha256":
            sha256_file(path)
    })

    for group in ["individual", "fused"]:

        for name, prediction in record[group].items():

            scores = prediction["scores"]

            summary_records.append({

                "sha256": row.sha256,

                "cohort": row.cohort,

                "source": row.source,

                "prediction_type": group.upper(),

                "model": name,

                "bbox_count": len(scores),

                "nonempty": len(scores) > 0,

                "maximum_score":

                    max(scores) if scores else 0.0
            })


registry = pd.DataFrame(registry_records)

summary = pd.DataFrame(summary_records)

registry_path = OUT / "detector_prediction_manifest.csv"

registry.to_csv(

    registry_path,

    index=False,

    encoding="utf-8-sig"
)

summary_path = OUT / "detector_prediction_summary.csv"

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

    assert len(summary) == len(registry)*9

    print("\nDETECTOR OUTPUT SUMMARY")

    print(

        summary.groupby([

            "prediction_type",

            "model"

        ]).agg(

            images=("sha256", "size"),

            nonempty_images=("nonempty", "sum"),

            total_boxes=("bbox_count", "sum"),

            mean_max_score=("maximum_score", "mean")

        ).round(5).to_string()
    )

    print("\nHYBRID AVAILABILITY BY COHORT")

    hybrid = summary[
        summary.model.eq("MIX_FULL_HYBRID")
    ]

    print(pd.crosstab(

        hybrid.cohort,

        hybrid.nonempty

    ).to_string())

    print("\nDETECTOR INFERENCE TIME")

    print(

        registry.individual_inference_ms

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

        "FINAL_ZONE_DETECTOR_INFERENCE_COMPLETE"

        if complete

        else "FINAL_ZONE_DETECTOR_INFERENCE_INCOMPLETE"
    ),

    "expected_images": len(manifest),

    "completed_images": len(registry),

    "remaining_images":

        len(manifest)-len(registry),

    "reused_images": len(existing),

    "new_inference_images": len(new_times),

    "individual_models": MODELS,

    "fusion_methods": METHODS,

    "individual_prediction_records":
        len(registry)*len(MODELS),

    "fused_prediction_records":
        len(registry)*len(METHODS),

    "anatomy_recomputed": False,

    "inference_errors": len(errors),

    "mean_new_wall_ms":

        float(np.mean(new_times))

        if new_times else None,

    "median_new_wall_ms":

        float(np.median(new_times))

        if new_times else None,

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

    "detector_configuration":
        entry(config_path),

    "detector_component":
        entry(component_path),

    "runtime_seconds":
        time.perf_counter()-START
}

atomic_json(

    OUT / "detector_inference_report.json",

    report
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in report.items()

    if not isinstance(value, dict)

}, indent=2))

print("\nRESULTS:", OUT)

