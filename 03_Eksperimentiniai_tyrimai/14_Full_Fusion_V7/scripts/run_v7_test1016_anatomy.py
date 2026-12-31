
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

from PIL import Image

from anatomy_mix_final import AnatomyMIX

EXP = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas'))
FUSION = EXP / "results/fusion_v6"

BASE = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas/Full_Fusion_V7_Experimental/results/test1016_inference'))

OUT = BASE / "anatomy"

MASKS = OUT / "masks"
DIAGNOSTICS = OUT / "diagnostics"

for folder in [OUT, MASKS, DIAGNOSTICS]:
    folder.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

METHOD = "MIX_E"

ZONES = ["Distal", "Proximal", "Shaft"]

print("=" * 90)
print("FUSION V6 - FINAL ZONE ANATOMY INFERENCE")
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

assert preparation["protected_test_images_used"] is False

manifest_path = verify(
    preparation["inference_manifest"]
)

manifest = pd.read_csv(
    manifest_path,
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

anatomy_config_path = verify(
    preparation["configurations"]["ANATOMY"]
)

anatomy_config_hash = sha256_file(
    anatomy_config_path
)

component_path = EXP / "anatomy_mix_final.py"

component_hash = sha256_file(
    component_path
)

protected = pd.read_csv(
    verify(prep["protected_test_registry"]),
    dtype={"sha256": str}
)

# V7 retrospective TEST evaluation guard.
import hashlib as _v7_hashlib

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

print("Inference manifest: PASS")
print("Retrospective TEST inference authorized: PASS")

assert torch.cuda.is_available()

print("\nGPU:", torch.cuda.get_device_name(0))
print("Anatomy method:", METHOD)
print("Images:", len(manifest))


# ==================================================
# Resume verification.
# ==================================================

def check_existing(row):

    mask_path = MASKS / f"{row.sha256}.npz"

    diag_path = DIAGNOSTICS / f"{row.sha256}.json"

    if not mask_path.exists():
        return None

    if not diag_path.exists():
        return None

    try:

        diag = read_json(diag_path)

        assert diag["status"] == "COMPLETE"

        assert diag["sha256"] == row.sha256

        assert diag["method"] == METHOD

        assert diag["component_sha256"] == (
            component_hash
        )

        assert diag["config_sha256"] == (
            anatomy_config_hash
        )

        assert diag["mask_file_sha256"] == (
            sha256_file(mask_path)
        )

        with np.load(
            mask_path,
            allow_pickle=False
        ) as archive:

            masks = archive["masks"]

            union = archive["union_mask"]

            votes = archive["vote_maps"]

        assert masks.ndim == 3
        assert masks.shape[0] == 3

        assert union.shape == masks.shape[1:]
        assert votes.shape == masks.shape

        assert masks.dtype == bool

        assert np.isfinite(votes).all()

        assert np.array_equal(
            union,
            masks.any(axis=0)
        )

        return diag

    except Exception:

        return None


existing = {}

for row in manifest.itertuples(index=False):

    result = check_existing(row)

    if result is not None:

        existing[row.sha256] = result

print("\nRESUME STATUS")

print("Previously completed:", len(existing))

print("Remaining:", len(manifest)-len(existing))


# ==================================================
# Load frozen Anatomy MIX.
# ==================================================

model = None

if len(existing) < len(manifest):

    print("\nLoading Anatomy MIX E...")

    model = AnatomyMIX(

        config_path=anatomy_config_path,

        device=0,

        verify_hashes=True
    )

    print("Anatomy MIX E loaded successfully")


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

        diag = existing[row.sha256]

        records.append(diag)

        continue

    path = Path(row.image_path)

    try:

        assert path.is_file(), path

        assert sha256_file(path) == row.sha256

        from PIL import ImageOps

        with Image.open(path) as image:

            width, height = ImageOps.exif_transpose(image).size

        torch.cuda.synchronize()

        t0 = time.perf_counter()

        result = model.predict(

            str(path),

            method=METHOD,

            return_individual=False
        )

        torch.cuda.synchronize()

        elapsed_ms = (

            time.perf_counter()-t0

        ) * 1000

        if first_new:

            print("\nFIRST INFERENCE OUTPUT")

            print("Result keys:", list(result.keys()))

            print("Original image shape:", (height, width))

        masks = np.asarray(

            result["masks"],

            dtype=bool
        )

        union_mask = np.asarray(

            result["union_mask"],

            dtype=bool
        )

        vote_maps = np.asarray(

            result["vote_maps"],

            dtype=np.float32
        )

        assert masks.shape == (
            3, height, width
        ), masks.shape

        assert union_mask.shape == (
            height, width
        )

        assert vote_maps.shape == masks.shape

        assert np.isfinite(vote_maps).all()

        assert np.array_equal(

            union_mask,

            masks.any(axis=0)
        )

        zone_areas = {

            zone: int(masks[j].sum())

            for j, zone in enumerate(ZONES)
        }

        zones_present = [

            zone

            for zone in ZONES

            if zone_areas[zone] > 0
        ]

        anatomy_available = bool(
            union_mask.any()
        )

        assert bool(
            result["anatomy_available"]
        ) == anatomy_available

        if first_new:

            print("Mask shape:", masks.shape)

            print("Vote maps shape:", vote_maps.shape)

            print("Zones present:", zones_present)

            print("Output contract: PASS")

            first_new = False

        mask_path = MASKS / f"{row.sha256}.npz"

        temp_path = MASKS / f"{row.sha256}.tmp.npz"

        np.savez_compressed(

            temp_path,

            masks=masks,

            union_mask=union_mask,

            vote_maps=vote_maps
        )

        temp_path.replace(mask_path)

        diag = {

            "status": "COMPLETE",

            "sha256": row.sha256,

            "source": row.source,

            "cohort": row.cohort,

            "method": METHOD,

            "width": width,

            "height": height,

            "coordinate_frame": "RAW_IMAGE_PIXELS",

            "zone_order": ZONES,

            "anatomy_available": anatomy_available,

            "union_area_pixels":
                int(union_mask.sum()),

            "union_area_fraction":
                float(union_mask.mean()),

            "zone_areas_pixels": zone_areas,

            "zones_present": zones_present,

            "zone_diagnostics":

                result.get(
                    "zone_diagnostics", {}
                ),

            "zone_overlap":

                result.get(
                    "zone_overlap", {}
                ),

            "timings":

                result.get(
                    "timings", {}
                ),

            "wall_inference_ms": elapsed_ms,

            "component_sha256":
                component_hash,

            "config_sha256":
                anatomy_config_hash,

            "mask_path":
                str(mask_path.resolve()),

            "mask_file_sha256":
                sha256_file(mask_path)
        }

        diag = json_safe(diag)

        diag_path = (
            DIAGNOSTICS / f"{row.sha256}.json"
        )

        atomic_json(diag_path, diag)

        records.append(diag)

        new_times.append(elapsed_ms)

    except Exception as exc:

        errors.append({

            "sha256": row.sha256,

            "image_path": str(path),

            "cohort": row.cohort,

            "error": repr(exc)
        })

        print(

            f"ERROR {i}/{len(manifest)} "
            f"| {row.sha256[:12]} | {exc}",

            flush=True
        )

        # Stop on the first new output-contract
        # failure or a GPU out-of-memory error.

        if first_new or isinstance(
            exc, torch.cuda.OutOfMemoryError
        ):
            break

    if i % 25 == 0 or i == len(manifest):

        available_count = sum(

            record["anatomy_available"]

            for record in records
        )

        print(

            f"IMAGE {i}/{len(manifest)}"

            f" | complete={len(records)}"

            f" | anatomy={available_count}"

            f" | errors={len(errors)}",

            flush=True
        )


# ==================================================
# Release GPU memory.
# ==================================================

if model is not None:

    del model

gc.collect()

torch.cuda.empty_cache()


# ==================================================
# Verify final artifacts and create registry.
# ==================================================

registry_records = []

for row in manifest.itertuples(index=False):

    diag = check_existing(row)

    if diag is None:
        continue

    mask_path = MASKS / f"{row.sha256}.npz"

    diag_path = DIAGNOSTICS / f"{row.sha256}.json"

    registry_records.append({

        "sha256": row.sha256,

        "source": row.source,

        "cohort": row.cohort,

        "method": METHOD,

        "width": diag["width"],

        "height": diag["height"],

        "anatomy_available":

            diag["anatomy_available"],

        "union_area_fraction":

            diag["union_area_fraction"],

        "distal_present":

            "Distal" in diag["zones_present"],

        "proximal_present":

            "Proximal" in diag["zones_present"],

        "shaft_present":

            "Shaft" in diag["zones_present"],

        "wall_inference_ms":

            diag["wall_inference_ms"],

        "mask_path":
            str(mask_path.resolve()),

        "mask_sha256":
            sha256_file(mask_path),

        "diagnostics_path":
            str(diag_path.resolve()),

        "diagnostics_sha256":
            sha256_file(diag_path)
    })

registry = pd.DataFrame(registry_records)

registry_path = OUT / "anatomy_prediction_manifest.csv"

registry.to_csv(

    registry_path,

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

    print("\nANATOMY AVAILABILITY BY COHORT")

    print(pd.crosstab(

        registry.cohort,

        registry.anatomy_available

    ).to_string())

    print("\nANATOMICAL ZONE AVAILABILITY")

    print(

        registry.groupby("cohort")[[

            "distal_present",

            "proximal_present",

            "shaft_present"

        ]].sum().to_string()
    )

    print("\nINFERENCE TIME")

    print(

        registry.wall_inference_ms

        .describe()

        .round(3)

        .to_string()
    )


# ==================================================
# Verify component files were not changed.
# ==================================================

assert sha256_file(component_path) == (
    component_hash
)

assert sha256_file(anatomy_config_path) == (
    anatomy_config_hash
)

for name, item in prep["frozen_components"].items():

    verify(item)

print("\nFrozen component integrity: PASS")


# ==================================================
# Final report.
# ==================================================

report = {

    "status": (

        "FINAL_ZONE_ANATOMY_INFERENCE_COMPLETE"

        if complete

        else "FINAL_ZONE_ANATOMY_INFERENCE_INCOMPLETE"
    ),

    "method": METHOD,

    "expected_images": len(manifest),

    "completed_images": len(registry),

    "reused_images": len(existing),

    "new_inference_images": len(new_times),

    "remaining_images":

        len(manifest)-len(registry),

    "anatomy_available_images":

        int(registry.anatomy_available.sum())

        if len(registry) else 0,

    "anatomy_unavailable_images":

        int((~registry.anatomy_available).sum())

        if len(registry) else 0,

    "inference_errors": len(errors),

    "mean_new_inference_ms":

        float(np.mean(new_times))

        if new_times else None,

    "median_new_inference_ms":

        float(np.median(new_times))

        if new_times else None,

    "zone_order": ZONES,

    "gt_zones_supplied_to_models": False,

    "gt_boxes_supplied_to_models": False,

    "protected_test_images_used": True,

    "model_weights_modified": False,

    "frozen_component_modified": False,

    "prediction_manifest":

        entry(registry_path),

    "errors":

        entry(errors_path),

    "preparation_report":

        entry(preparation_path),

    "anatomy_configuration":

        entry(anatomy_config_path),

    "anatomy_component":

        entry(component_path),

    "runtime_seconds":

        time.perf_counter()-START
}

atomic_json(

    OUT / "anatomy_inference_report.json",

    report
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in report.items()

    if not isinstance(value, dict)

}, indent=2))

print("\nRESULTS:", OUT)

