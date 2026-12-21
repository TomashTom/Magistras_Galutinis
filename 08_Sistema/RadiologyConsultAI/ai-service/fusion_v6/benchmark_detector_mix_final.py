import gc
import json
import time
import hashlib
import platform

from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torchvision
import ultralytics

from PIL import Image

from detector_mix_final import (
    DetectorMIX,
    CONFIG_PATH
)

EXP = Path(__file__).resolve().parent

DET = EXP / "results/detector_mix_v1"
ANA = DET / "anatomy_integration"
FINAL = DET / "final_component"

OUT = FINAL / "gpu_benchmark"
OUT.mkdir(parents=True, exist_ok=True)

WARMUP = 10
REPEATS = 3

started = time.perf_counter()

print("=" * 90)
print("DETECTOR MIX - STANDARDIZED GPU BENCHMARK")
print("=" * 90)


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()


def synchronize():

    torch.cuda.synchronize()


def clean_gpu():

    gc.collect()

    torch.cuda.empty_cache()

    synchronize()


config = read_json(CONFIG_PATH)

runtime_path = (
    EXP / "detector_mix_final.py"
)

gpu_report_path = (

    FINAL / "full_valid_gpu_verification"
    / "full_valid_gpu_report.json"
)

gpu_report = read_json(
    gpu_report_path
)

algorithm = read_json(

    FINAL / "algorithm_verification"
    / "algorithm_verification_report.json"
)

assert gpu_report["status"] == (
    "FULL_VALID_GPU_COMPARISON_COMPLETE"
)

assert algorithm[
    "oof_prediction_checks_passed"
] == 770

assert gpu_report["anatomy_exact_images"] == 154

assert sha256_file(runtime_path) == (
    gpu_report["runtime_sha256"]
)

assert sha256_file(CONFIG_PATH) == (
    gpu_report["configuration_sha256"]
)

assert not (
    FINAL / "_FROZEN.json"
).exists()

changes = pd.read_csv(

    FINAL / "full_valid_gpu_verification"
    / "localization_threshold_changes.csv"
)

assert changes.changed.sum() == 0

assert changes.regressed.sum() == 0

assert torch.cuda.is_available()

print("Algorithm verification: PASS")
print("Full VALID GPU comparison: PASS")
print("Localization regressions: 0")


# ==================================================
# Frozen validation
# ==================================================

lock_path = (

    ANA / "validation_final"
    / "_FROZEN.json"
)

lock = read_json(lock_path)

lock_hash = sha256_file(lock_path)

assert lock_hash == (
    config["validation_lock_sha256"]
)

entry = lock["groups"][
    lock["primary_group"]
]

valid_path = Path(entry["path"])

assert sha256_file(valid_path) == (
    entry["sha256"]
)

valid = pd.read_csv(
    valid_path,
    dtype={"sha256": str}
).sort_values(
    "sha256"
).reset_index(drop=True)

assert len(valid) == 154
assert valid.sha256.is_unique

assert valid.label.astype(int).sum() == 46

print("Frozen validation: PASS")


# ==================================================
# Environment
# ==================================================

environment = {

    "gpu":
        torch.cuda.get_device_name(0),

    "gpu_total_mib":

        torch.cuda.get_device_properties(0)
        .total_memory / 1024**2,

    "torch":
        torch.__version__,

    "torchvision":
        torchvision.__version__,

    "ultralytics":
        ultralytics.__version__,

    "cuda":
        torch.version.cuda,

    "cudnn":
        torch.backends.cudnn.version(),

    "platform":
        platform.platform(),

    "precision":
        "FP32",

    "batch_size":
        1,

    "cudnn_benchmark":
        torch.backends.cudnn.benchmark,

    "cudnn_deterministic":
        torch.backends.cudnn.deterministic,

    "cudnn_allow_tf32":
        torch.backends.cudnn.allow_tf32,

    "matmul_allow_tf32":
        torch.backends.cuda.matmul.allow_tf32
}

print("\nENVIRONMENT")

print(
    json.dumps(
        environment,
        indent=2
    )
)


# ==================================================
# Preload images and cached anatomy masks.
#
# Disk access is excluded from timed inference.
# ==================================================

images = {}
anatomy_cache = {}

for row in valid.itertuples(index=False):

    path = Path(row.image_path)

    assert path.is_file()

    assert sha256_file(path) == row.sha256

    with Image.open(path) as image:

        assert image.getexif().get(
            274, 1
        ) == 1

        pixels = image.convert("RGB")

    assert pixels.size == (

        int(row.width),

        int(row.height)
    )

    images[row.sha256] = pixels

    mask_path = (

        ANA / "inference"
        / "masks"
        / f"{row.sha256}.npz"
    )

    diag = read_json(

        ANA / "inference"
        / "diagnostics"
        / f"{row.sha256}.json"
    )

    assert diag["sha256"] == row.sha256

    assert sha256_file(mask_path) == (
        diag["mask_file_sha256"]
    )

    with np.load(
        mask_path,
        allow_pickle=False
    ) as cached:

        union = cached[
            "union_mask"
        ].astype(bool)

    assert union.shape == (

        int(row.height),

        int(row.width)
    )

    anatomy_cache[row.sha256] = {

        "union_mask": union,

        "anatomy_available":
            bool(union.any()),

        "zone_diagnostics":
            diag.get("zone_diagnostics"),

        "zone_overlap":
            diag.get("zone_overlap")
    }

print("\nPreloaded VALID images:", len(images))
print("Preloaded anatomy masks:", len(anatomy_cache))


# ==================================================
# Benchmark scenarios
# ==================================================

scenarios = []

for method, cfg in config["methods"].items():

    scenarios.append({

        "scenario":
            f"{method}__CACHED_ANATOMY"

            if (
                cfg["pre_anatomy"]
                or cfg["post_anatomy"]
            )

            else f"{method}__DETECTOR_ONLY",

        "method": method,

        "mode": "CACHED"
    })

    if (
        cfg["pre_anatomy"]
        or cfg["post_anatomy"]
    ):

        scenarios.append({

            "scenario":
                f"{method}__LIVE_ANATOMY",

            "method": method,

            "mode": "LIVE"
        })

assert len(scenarios) == 9

digests = valid.sha256.tolist()

rng = np.random.default_rng(
    20261216
)

orders = [

    rng.permutation(
        digests
    ).tolist()

    for _ in range(REPEATS)
]

warmup_digests = orders[0][
    :WARMUP
]

records = []
scenario_records = []


# ==================================================
# Execute benchmark
# ==================================================

for index, scenario in enumerate(
    scenarios,
    1
):

    name = scenario["scenario"]
    method = scenario["method"]
    mode = scenario["mode"]

    print("\n" + "=" * 90)

    print(
        f"SCENARIO {index}/{len(scenarios)}: {name}"
    )

    print("=" * 90)

    clean_gpu()

    torch.cuda.reset_peak_memory_stats()

    load_start = time.perf_counter()

    runtime = DetectorMIX(

        method=method,

        device="cuda:0",

        verify_hashes=True
    )

    synchronize()

    load_ms = (

        time.perf_counter()
        - load_start

    ) * 1000

    cfg = config["methods"][method]

    needs_anatomy = (

        cfg["pre_anatomy"]

        or cfg["post_anatomy"]
    )

    def run_image(digest):

        image = images[digest]

        supplied_anatomy = None

        if (
            mode == "CACHED"
            and needs_anatomy
        ):

            supplied_anatomy = (
                anatomy_cache[digest]
            )

        return runtime.predict(

            image,

            method=method,

            anatomy_result=supplied_anatomy,

            return_individual=True,

            return_cluster_members=True
        )

    try:

        # Warmup includes initialization of YOLO
        # predictors and, when needed, Anatomy MIX.

        for digest in warmup_digests:

            result = run_image(digest)

            del result

        synchronize()

        resident_allocated = (

            torch.cuda.memory_allocated()
            / 1024**2
        )

        resident_reserved = (

            torch.cuda.memory_reserved()
            / 1024**2
        )

        torch.cuda.reset_peak_memory_stats()

        for repeat, order in enumerate(
            orders,
            1
        ):

            for digest in order:

                synchronize()

                t0 = time.perf_counter()

                result = run_image(digest)

                synchronize()

                wall_ms = (

                    time.perf_counter()
                    - t0

                ) * 1000

                timing = result["timing"]

                records.append({

                    "scenario": name,

                    "method": method,

                    "mode": mode,

                    "repeat": repeat,

                    "sha256": digest,

                    "wall_ms": wall_ms,

                    "detector_inference_ms":

                        float(
                            timing[
                                "detector_inference_ms"
                            ]
                        ),

                    "anatomy_ms":

                        float(
                            timing["anatomy_ms"]
                        ),

                    "fusion_ms":

                        float(
                            timing["fusion_ms"]
                        ),

                    "fused_candidates":

                        int(
                            result["detection_count"]
                        )
                })

                del result

            print(

                f"Repeat {repeat}/{REPEATS}: "
                f"{len(order)} images completed",

                flush=True
            )

        peak_allocated = (

            torch.cuda.max_memory_allocated()
            / 1024**2
        )

        peak_reserved = (

            torch.cuda.max_memory_reserved()
            / 1024**2
        )

        scenario_records.append({

            "scenario": name,

            "method": method,

            "mode": mode,

            "model_count":
                len(cfg["members"]),

            "initial_model_load_ms":
                load_ms,

            "warmup_iterations":
                WARMUP,

            "resident_allocated_mib":
                resident_allocated,

            "resident_reserved_mib":
                resident_reserved,

            "peak_allocated_mib":
                peak_allocated,

            "peak_reserved_mib":
                peak_reserved
        })

        print(

            f"Peak allocated VRAM: "
            f"{peak_allocated:.2f} MiB"
        )

    finally:

        runtime.close()

        del runtime

        clean_gpu()


# ==================================================
# Benchmark summary
# ==================================================

results = pd.DataFrame(records)

memory = pd.DataFrame(
    scenario_records
)

expected = (

    len(scenarios)

    * len(valid)

    * REPEATS
)

assert len(results) == expected

assert results.wall_ms.gt(0).all()

assert (

    results.groupby(
        ["scenario", "repeat"]
    ).sha256.nunique() == len(valid)

).all()

summary_records = []

for name, frame in results.groupby(
    "scenario",
    sort=False
):

    wall = frame.wall_ms.to_numpy()

    row = {

        "scenario": name,

        "measurements": len(wall),

        "mean_ms":
            float(wall.mean()),

        "median_ms":
            float(np.median(wall)),

        "std_ms":
            float(wall.std(ddof=1)),

        "p95_ms":
            float(np.percentile(wall, 95)),

        "p99_ms":
            float(np.percentile(wall, 99)),

        "min_ms":
            float(wall.min()),

        "max_ms":
            float(wall.max()),

        "fps":
            float(1000 / wall.mean()),

        "mean_detector_ms":

            float(
                frame.detector_inference_ms.mean()
            ),

        "mean_anatomy_ms":

            float(
                frame.anatomy_ms.mean()
            ),

        "mean_fusion_ms":

            float(
                frame.fusion_ms.mean()
            )
    }

    summary_records.append(row)

summary = pd.DataFrame(
    summary_records
).merge(

    memory,

    on="scenario",

    validate="one_to_one"
)

results.to_csv(

    OUT / "all_benchmark_measurements.csv",

    index=False,

    encoding="utf-8-sig"
)

summary.to_csv(

    OUT / "gpu_benchmark_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

memory.to_csv(

    OUT / "gpu_memory_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nGPU BENCHMARK SUMMARY")

print(

    summary[[

        "scenario",

        "measurements",

        "mean_ms",

        "median_ms",

        "p95_ms",

        "p99_ms",

        "fps",

        "peak_allocated_mib",

        "peak_reserved_mib"

    ]].round(3).to_string(index=False)
)

print("\nCOMPONENT TIMING SUMMARY")

print(

    summary[[

        "scenario",

        "mean_detector_ms",

        "mean_anatomy_ms",

        "mean_fusion_ms"

    ]].round(3).to_string(index=False)
)


# ==================================================
# FULL vs FAST comparison
# ==================================================

indexed = summary.set_index(
    "scenario"
)

speed_records = []

for mode in [
    "CACHED_ANATOMY",
    "LIVE_ANATOMY"
]:

    full = indexed.loc[
        f"MIX_FULL_HYBRID__{mode}"
    ]

    fast = indexed.loc[
        f"MIX_FAST__{mode}"
    ]

    speed_records.append({

        "mode": mode,

        "full_mean_ms":
            float(full.mean_ms),

        "fast_mean_ms":
            float(fast.mean_ms),

        "speedup":
            float(
                full.mean_ms
                / fast.mean_ms
            ),

        "latency_reduction_pct":

            float(

                100 * (

                    1 - fast.mean_ms
                    / full.mean_ms
                )
            ),

        "full_peak_mib":

            float(full.peak_allocated_mib),

        "fast_peak_mib":

            float(fast.peak_allocated_mib)
    })

speed = pd.DataFrame(
    speed_records
)

speed.to_csv(

    OUT / "full_vs_fast_comparison.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nFULL HYBRID VS FAST MIX")

print(
    speed.round(3).to_string(index=False)
)


# ==================================================
# Thesis-ready figures.
# ==================================================

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

plot = summary.copy()

plot["short_name"] = (

    plot.scenario

    .str.replace("MIX_", "", regex=False)

    .str.replace(
        "__CACHED_ANATOMY",
        " | Cached",
        regex=False
    )

    .str.replace(
        "__LIVE_ANATOMY",
        " | Live",
        regex=False
    )

    .str.replace(
        "__DETECTOR_ONLY",
        " | No anatomy",
        regex=False
    )
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

y = np.arange(len(plot))

ax.barh(
    y,
    plot.mean_ms
)

ax.scatter(

    plot.p95_ms,

    y,

    marker="|",

    s=130,

    color="black",

    label="P95 latency"
)

ax.set_yticks(y)

ax.set_yticklabels(
    plot.short_name
)

ax.invert_yaxis()

ax.set_xlabel(
    "Inference latency (ms)"
)

ax.set_title(
    "Detector MIX inference latency"
)

ax.legend()

ax.grid(
    axis="x",
    alpha=0.25
)

fig.tight_layout()

for extension in ["png", "svg"]:

    fig.savefig(

        OUT / (
            f"detector_mix_latency.{extension}"
        ),

        dpi=600,

        bbox_inches="tight"
    )

plt.close(fig)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.barh(

    y,

    plot.peak_allocated_mib,

    label="Peak allocated"
)

ax.scatter(

    plot.peak_reserved_mib,

    y,

    marker="|",

    s=130,

    color="black",

    label="Peak reserved"
)

ax.set_yticks(y)

ax.set_yticklabels(
    plot.short_name
)

ax.invert_yaxis()

ax.set_xlabel(
    "PyTorch GPU memory (MiB)"
)

ax.set_title(
    "Detector MIX GPU memory consumption"
)

ax.legend()

ax.grid(
    axis="x",
    alpha=0.25
)

fig.tight_layout()

for extension in ["png", "svg"]:

    fig.savefig(

        OUT / (
            f"detector_mix_vram.{extension}"
        ),

        dpi=600,

        bbox_inches="tight"
    )

plt.close(fig)


# ==================================================
# Final benchmark report.
# ==================================================

report = {

    "status":
        "DETECTOR_GPU_BENCHMARK_COMPLETE",

    "images": len(valid),

    "scenarios": len(scenarios),

    "warmup_per_scenario":
        WARMUP,

    "repeats":
        REPEATS,

    "measurements":
        len(results),

    "batch_size": 1,

    "precision": "FP32",

    "environment":
        environment,

    "full_vs_fast":

        speed.to_dict(
            orient="records"
        ),

    "disk_io_included": False,

    "warmup_included_in_latency": False,

    "initial_model_loading_included": False,

    "cluster_diagnostics_enabled": True,

    "individual_predictions_enabled": True,

    "algorithm_verification_pass": True,

    "full_valid_gpu_comparison_complete": True,

    "localization_threshold_regressions": 0,

    "gpu_benchmark_completed": True,

    "runtime_modified": False,

    "test_images_used": False,

    "final_component_frozen": False,

    "runtime_sha256":
        sha256_file(runtime_path),

    "configuration_sha256":
        sha256_file(CONFIG_PATH),

    "calibrator_sha256":
        config["calibrator_sha256"],

    "validation_lock_sha256":
        lock_hash,

    "runtime_seconds":
        time.perf_counter() - started
}

(OUT / "gpu_benchmark_report.json").write_text(

    json.dumps(
        report,
        indent=2,
        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(
    json.dumps(
        report,
        indent=2
    )
)

print("\nRESULTS:", OUT)

