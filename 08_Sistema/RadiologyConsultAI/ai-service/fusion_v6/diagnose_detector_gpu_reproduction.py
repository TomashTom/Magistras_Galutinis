import gc
import json
import time
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

import torch

from scipy.optimize import linear_sum_assignment

from detector_mix_final import (
    DetectorMIX,
    CONFIG_PATH,
    iou_matrix
)

EXP = Path(__file__).resolve().parent

DET = EXP / "results/detector_mix_v1"
FINAL = DET / "final_component"

GPU = FINAL / "gpu_verification"

OUT = FINAL / "gpu_reproduction_diagnostics"
OUT.mkdir(parents=True, exist_ok=True)

started = time.perf_counter()

print("=" * 90)
print("DETECTOR GPU REPRODUCTION DIAGNOSTICS")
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


config = read_json(CONFIG_PATH)

previous = read_json(
    GPU / "gpu_verification_report.json"
)

assert sha256_file(CONFIG_PATH) == (
    previous["configuration_sha256"]
)

assert sha256_file(
    EXP / "detector_mix_final.py"
) == previous["runtime_sha256"]

assert not (FINAL / "_FROZEN.json").exists()

selected = pd.read_csv(
    GPU / "gpu_verification_cases.csv",
    dtype={"sha256": str}
)

assert len(selected) == 12
assert selected.sha256.is_unique

MEMBERS = list(config["models"])

eligible = set(selected.sha256)

metadata = selected.set_index(
    "sha256"
).to_dict("index")


# ==================================================
# CUDA environment
# ==================================================

environment = {

    "gpu": torch.cuda.get_device_name(0),

    "torch": torch.__version__,

    "cuda": torch.version.cuda,

    "cudnn_version": torch.backends.cudnn.version(),

    "cudnn_benchmark":
        torch.backends.cudnn.benchmark,

    "cudnn_deterministic":
        torch.backends.cudnn.deterministic,

    "cuda_matmul_allow_tf32":
        torch.backends.cuda.matmul.allow_tf32,

    "cudnn_allow_tf32":
        torch.backends.cudnn.allow_tf32,

    "float32_matmul_precision":
        torch.get_float32_matmul_precision(),

    "deterministic_algorithms":
        torch.are_deterministic_algorithms_enabled()
}

print("\nCUDA ENVIRONMENT")

print(
    json.dumps(environment, indent=2)
)


# ==================================================
# Original prediction cache
# ==================================================

cache = {}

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

            assert row["model_id"] == model_id

            assert row["coordinate_frame"] == (
                "RAW_IMAGE_XYXY_PIXELS"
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

                boxes[:, [0, 2]] /= row["width"]

                boxes[:, [1, 3]] /= row["height"]

            records[digest] = {

                "boxes": boxes,

                "scores": scores
            }

    assert set(records) == eligible

    cache[model_id] = records


# ==================================================
# Compare predictions independently of ranking.
# ==================================================

def compare(actual, reference):

    a = np.asarray(
        actual["boxes"]
    ).reshape(-1, 4)

    b = np.asarray(
        reference["boxes"]
    ).reshape(-1, 4)

    sa = np.asarray(actual["scores"])
    sb = np.asarray(reference["scores"])

    n = len(a)
    m = len(b)

    result = {

        "actual_count": n,

        "reference_count": m,

        "count_difference": n - m,

        "top1_iou": None,

        "top1_score_difference": None,

        "mean_matched_iou": None,

        "min_matched_iou": None,

        "max_matched_score_difference": None,

        "max_matched_coordinate_difference": None,

        "matched_iou_ge_099": 0,

        "matched_iou_ge_095": 0,

        "matched_iou_ge_090": 0,

        "unmatched_at_iou_090": n + m,

        "reordered_matches": 0
    }

    if n == 0 and m == 0:

        result.update({

            "top1_iou": 1.0,

            "mean_matched_iou": 1.0,

            "min_matched_iou": 1.0,

            "max_matched_score_difference": 0.0,

            "max_matched_coordinate_difference": 0.0
        })

        return result

    if n == 0 or m == 0:

        return result

    overlaps = iou_matrix(a, b)

    # Optimal one-to-one geometric assignment.

    ia, ib = linear_sum_assignment(
        1.0 - overlaps
    )

    matched = overlaps[ia, ib]

    score_delta = np.abs(
        sa[ia] - sb[ib]
    )

    coordinate_delta = np.abs(
        a[ia] - b[ib]
    )

    good = matched >= 0.90

    result.update({

        "top1_iou":
            float(overlaps[0, 0]),

        "top1_score_difference":
            float(abs(sa[0] - sb[0])),

        "mean_matched_iou":
            float(matched.mean()),

        "min_matched_iou":
            float(matched.min()),

        "max_matched_score_difference":
            float(score_delta.max()),

        "max_matched_coordinate_difference":
            float(coordinate_delta.max()),

        "matched_iou_ge_099":
            int((matched >= 0.99).sum()),

        "matched_iou_ge_095":
            int((matched >= 0.95).sum()),

        "matched_iou_ge_090":
            int(good.sum()),

        "unmatched_at_iou_090":
            int(n + m - 2 * good.sum()),

        "reordered_matches":
            int(((ia != ib) & good).sum())
    })

    return result


# ==================================================
# Keep only selected Top-K predictions
# ==================================================

def subset(item, k=None, floor=None):

    boxes = np.asarray(
        item["boxes"]
    ).reshape(-1, 4)

    scores = np.asarray(item["scores"])

    order = np.argsort(
        -scores,
        kind="stable"
    )

    if floor is not None:

        order = order[
            scores[order] >= floor
        ]

    if k is not None:

        order = order[:k]

    return {

        "boxes": boxes[order].copy(),

        "scores": scores[order].copy()
    }


records = []

live_records = {}


def run_comparison(
    model_id,
    digest,
    scenario,
    actual,
    reference
):

    for name, k, floor in [

        ("ALL", None, None),

        ("TOP1", 1, None),

        ("TOP3", 3, None),

        ("TOP5", 5, None),

        ("WBF_ADMITTED", 10, 0.01)
    ]:

        a = subset(
            actual,
            k,
            floor
        )

        b = subset(
            reference,
            k,
            floor
        )

        records.append({

            "model_id": model_id,

            "sha256": digest,

            "source":
                metadata[digest]["source"],

            "label":
                int(metadata[digest]["label"]),

            "scenario": scenario,

            "candidate_scope": name,

            **compare(a, b)
        })


# ==================================================
# A. All four models loaded simultaneously.
# ==================================================

print("\nALL MODELS LOADED")

detector = DetectorMIX(
    method="MIX_FULL_HYBRID",
    device="cuda:0",
    verify_hashes=True
)

try:

    for index, row in enumerate(
        selected.itertuples(index=False),
        1
    ):

        path = Path(row.image_path)

        assert sha256_file(path) == row.sha256

        first = detector.predict_individual(
            path,
            members=MEMBERS
        )

        second = detector.predict_individual(
            path,
            members=MEMBERS
        )

        for model_id in MEMBERS:

            a = first[model_id]
            b = second[model_id]

            live_records[
                (model_id, row.sha256)
            ] = {

                "boxes": a["boxes"].copy(),

                "scores": a["scores"].copy()
            }

            run_comparison(

                model_id,

                row.sha256,

                "ALL_MODELS_VS_CACHE",

                a,

                cache[model_id][row.sha256]
            )

            run_comparison(

                model_id,

                row.sha256,

                "LIVE_REPEAT",

                b,

                a
            )

        print(
            f"Case {index:02d}/12 completed",
            flush=True
        )

finally:

    detector.close()

    del detector

    gc.collect()

    torch.cuda.empty_cache()


# ==================================================
# B. Load only one detector at a time.
# ==================================================

print("\nSINGLE MODEL LOADING")

# Initialize the runtime without automatically
# loading all four models.

detector = DetectorMIX.__new__(
    DetectorMIX
)

detector.config_path = CONFIG_PATH

detector.config = config

detector.device = torch.device("cuda:0")

detector.verify_hashes = True

detector.methods = config["methods"]

detector.model_configs = config["models"]

detector.calibrators = read_json(
    config["calibrator_file"]
)

detector.models = {}

detector.faster_configs = {}

detector.anatomy_model = None

detector.method = config["default_method"]

assert detector.verify_integrity()

try:

    for model_id in MEMBERS:

        detector.load_models([model_id])

        assert set(detector.models) == {
            model_id
        }

        for row in selected.itertuples(
            index=False
        ):

            path = Path(row.image_path)

            assert sha256_file(path) == row.sha256

            actual = detector.predict_individual(

                path,

                members=[model_id]

            )[model_id]

            run_comparison(

                model_id,

                row.sha256,

                "SINGLE_MODEL_VS_CACHE",

                actual,

                cache[model_id][row.sha256]
            )

            run_comparison(

                model_id,

                row.sha256,

                "SINGLE_VS_ALL_MODELS",

                actual,

                live_records[
                    (model_id, row.sha256)
                ]
            )

        detector.close()

        print(
            f"{model_id}: completed",
            flush=True
        )

finally:

    detector.close()


# ==================================================
# Save diagnostics
# ==================================================

results = pd.DataFrame(records)

assert len(results) == 960

results.to_csv(

    OUT / "all_gpu_reproduction_diagnostics.csv",

    index=False,

    encoding="utf-8-sig"
)

summary = (

    results.groupby([

        "scenario",

        "candidate_scope",

        "model_id"
    ])

    .agg(

        cases=("sha256", "size"),

        count_mismatches=(

            "count_difference",

            lambda x: int((x != 0).sum())
        ),

        min_top1_iou=(

            "top1_iou", "min"
        ),

        mean_matched_iou=(

            "mean_matched_iou", "mean"
        ),

        min_matched_iou=(

            "min_matched_iou", "min"
        ),

        max_score_delta=(

            "max_matched_score_difference",

            "max"
        ),

        total_reordered=(

            "reordered_matches",

            "sum"
        ),

        unmatched_at_iou_090=(

            "unmatched_at_iou_090",

            "sum"
        )
    )

    .reset_index()
)

summary.to_csv(

    OUT / "gpu_reproduction_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

columns = [

    "model_id",

    "count_mismatches",

    "min_top1_iou",

    "mean_matched_iou",

    "min_matched_iou",

    "max_score_delta",

    "total_reordered",

    "unmatched_at_iou_090"
]

print("\nALL MODELS VS CACHE - ALL BOXES")

print(

    summary.loc[

        summary.scenario.eq(
            "ALL_MODELS_VS_CACHE"
        )

        & summary.candidate_scope.eq("ALL"),

        columns

    ].round(6).to_string(index=False)
)

print("\nLIVE REPEAT - ALL BOXES")

print(

    summary.loc[

        summary.scenario.eq("LIVE_REPEAT")

        & summary.candidate_scope.eq("ALL"),

        columns

    ].round(6).to_string(index=False)
)

print("\nSINGLE MODEL VS CACHE - ALL BOXES")

print(

    summary.loc[

        summary.scenario.eq(
            "SINGLE_MODEL_VS_CACHE"
        )

        & summary.candidate_scope.eq("ALL"),

        columns

    ].round(6).to_string(index=False)
)

print("\nSINGLE VS ALL MODELS - ALL BOXES")

print(

    summary.loc[

        summary.scenario.eq(
            "SINGLE_VS_ALL_MODELS"
        )

        & summary.candidate_scope.eq("ALL"),

        columns

    ].round(6).to_string(index=False)
)

print("\nWBF ADMITTED CANDIDATES")

print(

    summary.loc[

        summary.candidate_scope.eq(
            "WBF_ADMITTED"
        ),

        ["scenario"] + columns

    ].round(6).to_string(index=False)
)

print("\nTOP1 AND TOP5 VS CACHE")

print(

    summary.loc[

        summary.scenario.eq(
            "ALL_MODELS_VS_CACHE"
        )

        & summary.candidate_scope.isin(
            ["TOP1", "TOP5"]
        ),

        ["candidate_scope"] + columns

    ].round(6).to_string(index=False)
)

report = {

    "status":
        "GPU_REPRODUCTION_DIAGNOSTICS_COMPLETE",

    "images": len(selected),

    "models": len(MEMBERS),

    "diagnostic_records": len(results),

    "environment": environment,

    "ranking_independent_matching": True,

    "live_repeat_tested": True,

    "single_model_loading_tested": True,

    "wbf_candidate_admission_tested": True,

    "runtime_modified": False,

    "thresholds_modified": False,

    "cuda_settings_modified": False,

    "model_weights_modified": False,

    "test_images_used": False,

    "final_component_frozen": False,

    "runtime_seconds":
        time.perf_counter() - started
}

(OUT / "diagnostic_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(
    json.dumps(report, indent=2)
)

print("\nRESULTS:", OUT)

