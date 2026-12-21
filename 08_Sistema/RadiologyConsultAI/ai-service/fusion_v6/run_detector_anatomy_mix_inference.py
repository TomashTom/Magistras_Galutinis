import json
import time
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image

from anatomy_mix_final import AnatomyMIX

EXP = Path(__file__).resolve().parent

DET = EXP / "results/detector_mix_v1"
ANA = EXP / "results/anatomy_mix_v1"

VALID = DET / "anatomy_integration/validation_final"

OUT = DET / "anatomy_integration/inference"

MASKS = OUT / "masks"
DIAGNOSTICS = OUT / "diagnostics"

for folder in [OUT, MASKS, DIAGNOSTICS]:
    folder.mkdir(parents=True, exist_ok=True)

started = time.perf_counter()

print("=" * 90)
print("DETECTOR + ANATOMY MIX E - GPU INFERENCE")
print("=" * 90)


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(block)

    return h.hexdigest()


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def json_safe(value):

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()

    if isinstance(value, dict):

        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple, set)):

        return [
            json_safe(v)
            for v in value
        ]

    return value


# ==================================================
# Verify frozen validation and anatomy component.
# ==================================================

lock_path = VALID / "_FROZEN.json"

lock = read_json(lock_path)

assert lock["status"] == "FROZEN"

validation_hash = sha256_file(lock_path)

assert validation_hash == (
    "be5c4d396780235cc8f78892f96a375ba88"
    "e907afd2bc828e5df884a94b908d1"
)

component_path = (
    ANA / "final_component/anatomy_mix_config.json"
)

component_lock_path = (
    ANA / "final_component/_FROZEN.json"
)

component = read_json(component_path)

component_hash = sha256_file(component_path)

component_lock_hash = sha256_file(
    component_lock_path
)

assert component_lock_hash == (
    lock["anatomy_component_lock_sha256"]
)

assert component["primary_method"] == "MIX_E"

assert torch.cuda.is_available(), (
    "CUDA GPU is not available"
)

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)

print("Frozen validation integrity: PASS")
print("Frozen anatomy component integrity: PASS")


# ==================================================
# Build unique inference jobs.
# ==================================================

frames = []

for group, config in lock["groups"].items():

    path = Path(config["path"])

    assert sha256_file(path) == config["sha256"]

    df = pd.read_csv(
        path, dtype=str
    ).fillna("")

    assert len(df) == config["images"]
    assert df.sha256.is_unique

    df["integration_group"] = group

    frames.append(df)

memberships = pd.concat(
    frames,
    ignore_index=True
)

assert len(memberships) == 1224

jobs = []

for digest, g in memberships.groupby("sha256"):

    assert g.class_id.nunique() == 1

    assert g.width.nunique() == 1
    assert g.height.nunique() == 1

    valid_path = None

    for value in g.image_path.unique():

        path = Path(value)

        if (
            path.is_file()
            and sha256_file(path) == digest
        ):

            valid_path = path

            break

    assert valid_path is not None, digest

    jobs.append({
        "sha256": digest,

        "image_path": str(valid_path),

        "width": int(g.width.iloc[0]),
        "height": int(g.height.iloc[0]),

        "class_id": int(g.class_id.iloc[0]),

        "groups": ";".join(
            sorted(g.integration_group.unique())
        ),

        "group_count": g.integration_group.nunique(),

        "primary_group": (
            lock["primary_group"]
            in set(g.integration_group)
        )
    })

jobs = pd.DataFrame(jobs)

# Process the main VALID_154 group first.

jobs = jobs.sort_values(
    ["primary_group", "sha256"],
    ascending=[False, True]
).reset_index(drop=True)

assert jobs.sha256.is_unique

jobs.to_csv(
    OUT / "anatomy_inference_jobs.csv",
    index=False,
    encoding="utf-8-sig"
)

memberships[[
    "integration_group",
    "case_id",
    "sha256"
]].to_csv(
    OUT / "group_inference_memberships.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nINFERENCE PLAN")

print("Original memberships:", len(memberships))
print("Unique inference jobs:", len(jobs))

print(
    "Redundant jobs removed:",
    len(memberships) - len(jobs)
)

print(
    "Primary group images:",
    int(jobs.primary_group.sum())
)


# ==================================================
# Load frozen Anatomy MIX E.
# ==================================================

mix = AnatomyMIX(
    device=0,
    verify_hashes=True
)

print("\nAnatomy MIX E loaded successfully")


# ==================================================
# Cache verification.
# ==================================================

def validate_cache(row):

    mask_path = MASKS / f"{row.sha256}.npz"

    diag_path = (
        DIAGNOSTICS / f"{row.sha256}.json"
    )

    if not mask_path.is_file():
        return None

    if not diag_path.is_file():
        return None

    try:

        diagnostic = read_json(diag_path)

        assert diagnostic["status"] == "COMPLETE"

        assert diagnostic["sha256"] == row.sha256

        assert diagnostic["component_sha256"] == (
            component_hash
        )

        assert diagnostic["validation_lock_sha256"] == (
            validation_hash
        )

        assert diagnostic["mask_file_sha256"] == (
            sha256_file(mask_path)
        )

        with np.load(
            mask_path,
            allow_pickle=False
        ) as cached:

            masks = cached["masks"]

            union = cached["union_mask"]

            votes = cached["vote_maps"]

            assert masks.shape == (
                3, row.height, row.width
            )

            assert union.shape == (
                row.height, row.width
            )

            assert votes.shape == masks.shape

            assert np.array_equal(
                union,
                masks.astype(bool).any(axis=0)
            )

        return diagnostic

    except Exception:

        return None


# ==================================================
# Run inference and preserve native coordinates.
# ==================================================

records = []

new_predictions = 0
resumed_predictions = 0

torch.cuda.reset_peak_memory_stats()

for index, row in enumerate(
    jobs.itertuples(index=False), 1
):

    diagnostic = validate_cache(row)

    if diagnostic is not None:

        records.append(diagnostic)

        resumed_predictions += 1

        continue

    path = Path(row.image_path)

    assert sha256_file(path) == row.sha256

    with Image.open(path) as im:

        assert im.size == (
            row.width, row.height
        )

        assert int(
            im.getexif().get(274, 1)
        ) == 1

    torch.cuda.synchronize()

    t0 = time.perf_counter()

    result = mix.predict(
        str(path),
        method="MIX_E",
        return_individual=False
    )

    torch.cuda.synchronize()

    elapsed_ms = (
        time.perf_counter() - t0
    ) * 1000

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
        3, row.height, row.width
    )

    assert union_mask.shape == (
        row.height, row.width
    )

    assert vote_maps.shape == masks.shape

    assert np.isfinite(vote_maps).all()

    assert np.array_equal(
        union_mask,
        masks.any(axis=0)
    )

    assert vote_maps.min() >= -1e-6
    assert vote_maps.max() <= 1 + 1e-6

    zone_names = [
        "Distal",
        "Proximal",
        "Shaft"
    ]

    zone_areas = {
        zone: int(masks[i].sum())
        for i, zone in enumerate(zone_names)
    }

    available = bool(
        result["anatomy_available"]
    )

    assert available == bool(
        union_mask.any()
    )

    mask_path = MASKS / f"{row.sha256}.npz"

    temporary_mask_path = MASKS / (
        f"{row.sha256}.tmp.npz"
    )

    # Store lossless boolean masks and float32
    # vote maps in the original image resolution.

    np.savez_compressed(
        temporary_mask_path,

        masks=masks,

        union_mask=union_mask,

        vote_maps=vote_maps
    )

    temporary_mask_path.replace(mask_path)

    diagnostic = {
        "status": "COMPLETE",

        "sha256": row.sha256,

        "image_path": str(path),

        "width": row.width,
        "height": row.height,

        "groups": row.groups,

        "class_id": row.class_id,

        "method": "MIX_E",

        "coordinate_frame": "RAW_IMAGE_PIXELS",

        "zone_order": zone_names,

        "anatomy_available": available,

        "union_area_pixels": int(
            union_mask.sum()
        ),

        "union_area_fraction": float(
            union_mask.mean()
        ),

        "zone_areas_pixels": zone_areas,

        "zones_present": int(
            sum(v > 0 for v in zone_areas.values())
        ),

        "zone_diagnostics": json_safe(
            result["zone_diagnostics"]
        ),

        "zone_overlap": json_safe(
            result.get("zone_overlap")
        ),

        "inference_ms": json_safe(
            result.get("inference_ms")
        ),

        "fusion_ms": json_safe(
            result.get("fusion_ms")
        ),

        "component_total_ms": json_safe(
            result.get("total_ms")
        ),

        "wall_inference_ms": elapsed_ms,

        "component_sha256": component_hash,

        "component_lock_sha256":
            component_lock_hash,

        "validation_lock_sha256":
            validation_hash,

        "mask_path": str(mask_path),

        "mask_file_sha256":
            sha256_file(mask_path)
    }

    diag_path = (
        DIAGNOSTICS / f"{row.sha256}.json"
    )

    temporary_diag_path = (
        DIAGNOSTICS / f"{row.sha256}.tmp.json"
    )

    temporary_diag_path.write_text(
        json.dumps(
            diagnostic,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary_diag_path.replace(diag_path)

    records.append(diagnostic)

    new_predictions += 1

    if (
        index == 1
        or index % 25 == 0
        or index == len(jobs)
    ):

        print(
            f"Completed: {index}/{len(jobs)}"
            f" | New: {new_predictions}"
            f" | Cached: {resumed_predictions}",
            flush=True
        )


# ==================================================
# Summarize inference coverage.
# ==================================================

assert len(records) == len(jobs)

assert len({
    r["sha256"] for r in records
}) == len(jobs)

summary_records = []

for r in records:

    summary_records.append({
        "sha256": r["sha256"],

        "class_id": r["class_id"],

        "anatomy_available":
            r["anatomy_available"],

        "zones_present": r["zones_present"],

        "union_area_pixels":
            r["union_area_pixels"],

        "union_area_fraction":
            r["union_area_fraction"],

        "distal_pixels":
            r["zone_areas_pixels"]["Distal"],

        "proximal_pixels":
            r["zone_areas_pixels"]["Proximal"],

        "shaft_pixels":
            r["zone_areas_pixels"]["Shaft"],

        "wall_inference_ms":
            r["wall_inference_ms"],

        "mask_path": r["mask_path"],

        "mask_file_sha256":
            r["mask_file_sha256"]
    })

summary = pd.DataFrame(
    summary_records
)

summary.to_csv(
    OUT / "all_anatomy_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

group_records = []

for group, config in lock["groups"].items():

    group_sha = set(
        memberships.loc[
            memberships.integration_group == group,
            "sha256"
        ]
    )

    g = summary[
        summary.sha256.isin(group_sha)
    ].copy()

    assert len(g) == config["images"]

    positive = g[g.class_id == 1]

    negative = g[g.class_id == 0]

    group_records.append({
        "group": group,

        "images": len(g),

        "positive": len(positive),

        "negative": len(negative),

        "anatomy_available": int(
            g.anatomy_available.sum()
        ),

        "anatomy_available_positive": int(
            positive.anatomy_available.sum()
        ),

        "anatomy_available_negative": int(
            negative.anatomy_available.sum()
        ),

        "empty_anatomy": int(
            (~g.anatomy_available).sum()
        ),

        "all_three_zones": int(
            g.zones_present.eq(3).sum()
        ),

        "mean_union_area_fraction": float(
            g.union_area_fraction.mean()
        ),

        "mean_inference_ms": float(
            g.wall_inference_ms.mean()
        )
    })

group_summary = pd.DataFrame(
    group_records
)

group_summary.to_csv(
    OUT / "group_anatomy_inference_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nANATOMY INFERENCE COVERAGE")

print(
    group_summary.round(4)
    .to_string(index=False)
)

peak_memory = (
    torch.cuda.max_memory_allocated()
    / 1024**2
)

cache_size_mb = sum(
    p.stat().st_size
    for p in MASKS.glob("*.npz")
) / 1024**2

primary = group_summary[
    group_summary.group == lock["primary_group"]
].iloc[0]

report = {
    "status": "ANATOMY_MIX_INFERENCE_COMPLETE",

    "method": "MIX_E",

    "original_memberships":
        len(memberships),

    "unique_images":
        len(jobs),

    "redundant_jobs_removed":
        len(memberships) - len(jobs),

    "new_predictions":
        new_predictions,

    "resumed_predictions":
        resumed_predictions,

    "primary_group":
        lock["primary_group"],

    "primary_images":
        int(primary.images),

    "primary_anatomy_available":
        int(primary.anatomy_available),

    "primary_empty_anatomy":
        int(primary.empty_anatomy),

    "primary_all_three_zones":
        int(primary.all_three_zones),

    "primary_mean_inference_ms":
        float(primary.mean_inference_ms),

    "peak_gpu_memory_mib":
        peak_memory,

    "mask_cache_size_mib":
        cache_size_mb,

    "native_image_resolution":
        True,

    "lossless_boolean_masks":
        True,

    "float32_vote_maps":
        True,

    "vote_maps_are_probabilities":
        False,

    "anatomy_component_modified":
        False,

    "new_neural_network_training":
        False,

    "test_images_used":
        False,

    "validation_lock_sha256":
        validation_hash,

    "anatomy_component_sha256":
        component_hash,

    "runtime_seconds":
        time.perf_counter() - started
}

(OUT / "anatomy_inference_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

