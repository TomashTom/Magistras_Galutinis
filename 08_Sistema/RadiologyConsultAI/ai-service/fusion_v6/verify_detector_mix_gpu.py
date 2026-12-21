import gc
import json
import time
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torchvision

from detector_mix_final import (
    DetectorMIX,
    CONFIG_PATH,
    iou_matrix
)

from anatomy_mix_final import AnatomyMIX

EXP = Path(__file__).resolve().parent

DET = EXP / "results/detector_mix_v1"
ANA = DET / "anatomy_integration"

FINAL = DET / "final_component"

OUT = FINAL / "gpu_verification"
OUT.mkdir(parents=True, exist_ok=True)

started = time.perf_counter()

print("=" * 90)
print("DETECTOR MIX - LIVE GPU VERIFICATION")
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


# ==================================================
# Verify provenance
# ==================================================

config = read_json(CONFIG_PATH)

algorithm_report_path = (
    FINAL
    / "algorithm_verification"
    / "algorithm_verification_report.json"
)

algorithm = read_json(
    algorithm_report_path
)

assert algorithm["status"] == (
    "DETECTOR_RUNTIME_ALGORITHM_VERIFIED"
)

assert algorithm[
    "oof_prediction_checks_passed"
] == 770

runtime_path = (
    EXP / "detector_mix_final.py"
)

assert sha256_file(runtime_path) == (
    algorithm["runtime_sha256"]
)

assert sha256_file(CONFIG_PATH) == (
    algorithm["configuration_sha256"]
)

assert not (
    FINAL / "_FROZEN.json"
).exists()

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
)

assert len(valid) == 154

assert valid.label.astype(int).sum() == 46

assert torch.cuda.is_available()

print("Runtime provenance: PASS")
print("Frozen validation: PASS")

print("\nGPU ENVIRONMENT")

print(
    "GPU:",
    torch.cuda.get_device_name(0)
)

print("Torch:", torch.__version__)

print(
    "Torchvision:",
    torchvision.__version__
)

print("CUDA:", torch.version.cuda)

MEMBERS = list(config["models"])
METHODS = list(config["methods"])


# ==================================================
# Select 12 frozen VALID cases
# ==================================================

HARD_CASE = (
    "45dd24d6083d893efba0eb7ef8de27a96"
    "c76cbc27bb50f15c7f4aeb56aa0ad05"
)

positive = valid[
    valid.label.astype(int).eq(1)
].copy()

negative = valid[
    valid.label.astype(int).eq(0)
].copy()

selection = []

for source in [
    "BoneFract",
    "MURA",
    "PediaSHF"
]:

    frame = positive[
        positive.source.eq(source)
    ].sort_values("sha256")

    if source == "BoneFract":

        hard = frame[
            frame.sha256.eq(HARD_CASE)
        ]

        assert len(hard) == 1

        selection.append(hard)

        others = frame[
            frame.sha256.ne(HARD_CASE)
        ]

        selection.append(
            others.head(2)
        )

    else:

        selection.append(
            frame.head(3)
        )

selection.append(

    negative[
        negative.source.eq("BoneFract")
    ].sort_values("sha256").head(2)
)

selection.append(

    negative[
        negative.source.eq("MURA")
    ].sort_values("sha256").head(1)
)

selected = pd.concat(
    selection,
    ignore_index=True
)

assert len(selected) == 12

assert selected.sha256.is_unique

assert selected.label.astype(int).sum() == 9

eligible = set(selected.sha256)

selected.to_csv(
    OUT / "gpu_verification_cases.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSELECTED VALID CASES")

print(
    selected.groupby(
        ["source", "label"]
    ).size().to_string()
)


# ==================================================
# Load individual prediction cache
# ==================================================

cached_individual = {}

metadata = selected.set_index(
    "sha256"
).to_dict("index")

for model_id in MEMBERS:

    path = (
        DET / "inference"
        / "model_predictions"
        / f"{model_id}.jsonl"
    )

    records = {}

    with path.open(
        encoding="utf-8-sig"
    ) as f:

        for line in f:

            row = json.loads(line)

            digest = row["sha256"]

            if digest not in eligible:
                continue

            assert digest not in records

            assert row["coordinate_frame"] == (
                "RAW_IMAGE_XYXY_PIXELS"
            )

            width = int(row["width"])
            height = int(row["height"])

            assert width == int(
                metadata[digest]["width"]
            )

            assert height == int(
                metadata[digest]["height"]
            )

            boxes = np.asarray(
                row["boxes"],
                dtype=np.float64
            ).reshape(-1, 4)

            scores = np.asarray(
                row["scores"],
                dtype=np.float64
            )

            if len(boxes):

                boxes[:, [0, 2]] /= width
                boxes[:, [1, 3]] /= height

            records[digest] = {

                "model_id": model_id,

                "boxes": boxes,

                "scores": scores,

                "coordinate_frame":
                    "NORMALIZED_XYXY",

                "image_shape":
                    (height, width),

                "inference_ms":
                    float(row["inference_ms"])
            }

    assert set(records) == eligible

    cached_individual[model_id] = (
        records
    )


# ==================================================
# Load cached full-refit fused predictions
# ==================================================

reference = {}

for method in METHODS:

    path = (

        FINAL
        / "algorithm_verification"
        / "refit_predictions"
        / f"{method}.jsonl"
    )

    records = {}

    with path.open(
        encoding="utf-8-sig"
    ) as f:

        for line in f:

            row = json.loads(line)

            digest = row["sha256"]

            if digest not in eligible:
                continue

            records[digest] = (

                np.asarray(
                    row["boxes"],
                    dtype=np.float64
                ).reshape(-1, 4),

                np.asarray(
                    row["scores"],
                    dtype=np.float64
                )
            )

    assert set(records) == eligible

    reference[method] = records


# ==================================================
# Compare prediction arrays
# ==================================================

BOX_TOLERANCE = 1e-4

SCORE_TOLERANCE = 1e-4


def compare_predictions(
    boxes,
    scores,
    ref_boxes,
    ref_scores
):

    same_shape = (

        boxes.shape == ref_boxes.shape

        and scores.shape == ref_scores.shape
    )

    if same_shape and len(boxes):

        box_delta = float(
            np.abs(
                boxes - ref_boxes
            ).max()
        )

        score_delta = float(
            np.abs(
                scores - ref_scores
            ).max()
        )

        paired_iou = float(
            np.diag(
                iou_matrix(
                    boxes,
                    ref_boxes
                )
            ).mean()
        )

    elif same_shape:

        box_delta = 0.0
        score_delta = 0.0
        paired_iou = 1.0

    else:

        box_delta = None
        score_delta = None
        paired_iou = None

    passed = (

        same_shape

        and box_delta <= BOX_TOLERANCE

        and score_delta <= SCORE_TOLERANCE
    )

    return {

        "actual_boxes": len(boxes),

        "reference_boxes": len(ref_boxes),

        "same_shape": same_shape,

        "max_box_difference": box_delta,

        "max_score_difference":
            score_delta,

        "mean_paired_iou":
            paired_iou,

        "passed": bool(passed)
    }


# ==================================================
# Initialize frozen Anatomy MIX and detector runtime
# ==================================================

gc.collect()

torch.cuda.empty_cache()

torch.cuda.reset_peak_memory_stats()

detector = DetectorMIX(
    method="MIX_FULL_HYBRID",
    device="cuda:0",
    verify_hashes=True
)

anatomy = AnatomyMIX(
    device=0,
    verify_hashes=True
)

print("\nModel loading: PASS")

individual_checks = []

anatomy_checks = []

fused_checks = []

pool_checks = []

timing_records = []


# ==================================================
# Execute GPU verification
# ==================================================

try:

    for index, row in enumerate(
        selected.itertuples(index=False),
        1
    ):

        digest = row.sha256

        path = Path(row.image_path)

        assert path.is_file()

        assert sha256_file(path) == digest

        shape = (
            int(row.height),
            int(row.width)
        )

        # ------------------------------------------
        # Live Anatomy MIX
        # ------------------------------------------

        torch.cuda.synchronize()

        t0 = time.perf_counter()

        live_anatomy = anatomy.predict(
            path,
            method="MIX_E",
            return_individual=False
        )

        torch.cuda.synchronize()

        anatomy_ms = (
            time.perf_counter() - t0
        ) * 1000

        anatomy_mask_path = (

            ANA / "inference"
            / "masks"
            / f"{digest}.npz"
        )

        anatomy_diagnostic_path = (

            ANA / "inference"
            / "diagnostics"
            / f"{digest}.json"
        )

        diagnostic = read_json(
            anatomy_diagnostic_path
        )

        assert sha256_file(
            anatomy_mask_path
        ) == diagnostic[
            "mask_file_sha256"
        ]

        with np.load(
            anatomy_mask_path,
            allow_pickle=False
        ) as cached:

            reference_masks = cached[
                "masks"
            ].astype(bool)

            reference_union = cached[
                "union_mask"
            ].astype(bool)

        live_masks = np.asarray(
            live_anatomy["masks"],
            dtype=bool
        )

        live_union = np.asarray(
            live_anatomy["union_mask"],
            dtype=bool
        )

        assert live_masks.shape == (
            reference_masks.shape
        )

        assert live_union.shape == shape

        zone_diff = int(
            np.count_nonzero(
                live_masks != reference_masks
            )
        )

        union_diff = int(
            np.count_nonzero(
                live_union != reference_union
            )
        )

        mask_intersection = np.logical_and(
            live_union,
            reference_union
        ).sum()

        mask_union = np.logical_or(
            live_union,
            reference_union
        ).sum()

        mask_iou = (

            float(
                mask_intersection / mask_union
            )

            if mask_union

            else 1.0
        )

        anatomy_checks.append({

            "sha256": digest,

            "source": row.source,

            "zone_different_pixels":
                zone_diff,

            "union_different_pixels":
                union_diff,

            "union_iou":
                mask_iou,

            "passed":

                zone_diff == 0

                and union_diff == 0
        })

        # ------------------------------------------
        # Live inference, all four detectors
        # ------------------------------------------

        torch.cuda.synchronize()

        t0 = time.perf_counter()

        live_individual = (
            detector.predict_individual(
                path,
                members=MEMBERS
            )
        )

        torch.cuda.synchronize()

        detector_wall_ms = (

            time.perf_counter() - t0

        ) * 1000

        for model_id in MEMBERS:

            actual = live_individual[
                model_id
            ]

            expected = cached_individual[
                model_id
            ][digest]

            check = compare_predictions(

                actual["boxes"],

                actual["scores"],

                expected["boxes"],

                expected["scores"]
            )

            individual_checks.append({

                "sha256": digest,

                "model_id": model_id,

                **check
            })

        # ------------------------------------------
        # Evaluate all five final fusion modes
        # ------------------------------------------

        fusion_total = 0.0

        for method in METHODS:

            result = detector.fuse_cached(

                live_individual,

                shape,

                method=method,

                anatomy_result=live_anatomy,

                return_individual=True,

                return_cluster_members=True
            )

            fused = result[
                "fused_predictions"
            ]

            ref_boxes, ref_scores = (

                reference[method][digest]
            )

            check = compare_predictions(

                fused["boxes"],

                fused["scores"],

                ref_boxes,

                ref_scores
            )

            fused_checks.append({

                "sha256": digest,

                "method": method,

                **check
            })

            pool = detector.build_candidate_pool(
                result,
                fused_top_k=10,
                individual_top_k=5
            )

            maximum = (

                10

                + 5 * len(
                    config["methods"][
                        method
                    ]["members"]
                )
            )

            assert len(pool) <= maximum

            pool_checks.append({

                "sha256": digest,

                "method": method,

                "candidates": len(pool),

                "maximum": maximum,

                "passed": True
            })

            fusion_total += (
                result["fusion_ms"]
            )

        timing_records.append({

            "sha256": digest,

            "anatomy_ms": anatomy_ms,

            "detector_wall_ms":
                detector_wall_ms,

            "all_five_fusion_ms":
                fusion_total,

            **{

                model_id + "_ms":

                    live_individual[
                        model_id
                    ]["inference_ms"]

                for model_id in MEMBERS
            }
        })

        print(

            f"Case {index:02d}/12"
            f" | {row.source}"
            f" | label={row.label}"
            f" | anatomy IoU={mask_iou:.6f}"
            f" | detector={detector_wall_ms:.1f} ms",

            flush=True
        )

finally:

    peak_allocated_mib = (

        torch.cuda.max_memory_allocated()

        / 1024**2
    )

    peak_reserved_mib = (

        torch.cuda.max_memory_reserved()

        / 1024**2
    )

    detector.close()

    del anatomy

    gc.collect()

    torch.cuda.empty_cache()


# ==================================================
# Save verification results
# ==================================================

individual_checks = pd.DataFrame(
    individual_checks
)

anatomy_checks = pd.DataFrame(
    anatomy_checks
)

fused_checks = pd.DataFrame(
    fused_checks
)

pool_checks = pd.DataFrame(
    pool_checks
)

timing = pd.DataFrame(
    timing_records
)

assert len(individual_checks) == 48

assert len(anatomy_checks) == 12

assert len(fused_checks) == 60

assert len(pool_checks) == 60

for name, frame in {

    "individual_gpu_checks":
        individual_checks,

    "anatomy_gpu_checks":
        anatomy_checks,

    "fused_gpu_checks":
        fused_checks,

    "candidate_pool_gpu_checks":
        pool_checks,

    "verification_timing":
        timing

}.items():

    frame.to_csv(

        OUT / f"{name}.csv",

        index=False,

        encoding="utf-8-sig"
    )


# ==================================================
# Compact terminal summaries
# ==================================================

def summarize_checks(
    frame,
    group
):

    return (

        frame.groupby(group)

        .agg(

            checks=("passed", "size"),

            passed=("passed", "sum"),

            max_box_difference=(

                "max_box_difference",
                "max"
            ),

            max_score_difference=(

                "max_score_difference",
                "max"
            ),

            min_paired_iou=(

                "mean_paired_iou",
                "min"
            )
        )

        .reset_index()
    )


print("\nINDIVIDUAL GPU VERIFICATION")

print(

    summarize_checks(

        individual_checks,

        "model_id"

    ).to_string(index=False)
)

print("\nANATOMY GPU VERIFICATION")

print(

    anatomy_checks[[

        "source",

        "zone_different_pixels",

        "union_different_pixels",

        "union_iou",

        "passed"

    ]].to_string(index=False)
)

print("\nFUSED GPU VERIFICATION")

print(

    summarize_checks(

        fused_checks,

        "method"

    ).to_string(index=False)
)

print("\nPRELIMINARY GPU TIMING")

print(

    timing.drop(
        columns=["sha256"]
    ).agg([

        "mean",
        "median",
        "max"

    ]).round(3).to_string()
)

print(

    "\nPeak allocated VRAM (MiB):",

    round(peak_allocated_mib, 3)
)

print(

    "Peak reserved VRAM (MiB):",

    round(peak_reserved_mib, 3)
)

individual_pass = bool(
    individual_checks.passed.all()
)

anatomy_pass = bool(
    anatomy_checks.passed.all()
)

fused_pass = bool(
    fused_checks.passed.all()
)

pool_pass = bool(
    pool_checks.passed.all()
)

overall_pass = (

    individual_pass

    and anatomy_pass

    and fused_pass

    and pool_pass
)

report = {

    "status":

        "DETECTOR_GPU_VERIFICATION_PASS"

        if overall_pass

        else "DETECTOR_GPU_REQUIRES_REVIEW",

    "images": len(selected),

    "positive_images":
        int(selected.label.sum()),

    "individual_checks":
        len(individual_checks),

    "individual_passed":
        int(individual_checks.passed.sum()),

    "anatomy_checks":
        len(anatomy_checks),

    "anatomy_passed":
        int(anatomy_checks.passed.sum()),

    "fused_checks":
        len(fused_checks),

    "fused_passed":
        int(fused_checks.passed.sum()),

    "candidate_pool_checks":
        len(pool_checks),

    "candidate_pool_passed":
        int(pool_checks.passed.sum()),

    "box_tolerance":
        BOX_TOLERANCE,

    "score_tolerance":
        SCORE_TOLERANCE,

    "peak_allocated_vram_mib":
        peak_allocated_mib,

    "peak_reserved_vram_mib":
        peak_reserved_mib,

    "runtime_gpu_verified":
        overall_pass,

    "gpu_benchmark_completed":
        False,

    "final_component_frozen":
        False,

    "test_images_used":
        False,

    "runtime_sha256":
        sha256_file(runtime_path),

    "configuration_sha256":
        sha256_file(CONFIG_PATH),

    "validation_lock_sha256":
        lock_hash,

    "runtime_seconds":
        time.perf_counter() - started
}

(OUT / "gpu_verification_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(
    json.dumps(report, indent=2)
)

print("\nRESULTS:", OUT)

if not overall_pass:

    raise RuntimeError(

        "GPU reproduction requires review. "
        "Do not freeze the component."
    )

