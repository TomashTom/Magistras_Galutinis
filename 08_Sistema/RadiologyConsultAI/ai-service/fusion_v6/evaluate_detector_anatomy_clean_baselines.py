import json
import time
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/detector_mix_v1"

VALID = ROOT / "anatomy_integration/validation_final"
OUT = ROOT / "anatomy_integration/baseline_evaluation"

OUT.mkdir(parents=True, exist_ok=True)

started = time.perf_counter()

print("=" * 90)
print("DETECTOR + ANATOMY - CLEAN BASELINE EVALUATION")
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


lock_path = VALID / "_FROZEN.json"

lock = read_json(lock_path)

assert lock["status"] == "FROZEN"

group = lock["primary_group"]

entry = lock["groups"][group]

clean_path = Path(entry["path"])

assert sha256_file(clean_path) == entry["sha256"]

clean = pd.read_csv(
    clean_path,
    dtype={"sha256": str}
)

assert len(clean) == 154
assert clean.label.astype(int).sum() == 46

eligible_sha = set(clean.sha256)

# ==================================================
# Reuse existing verified calibration and WBF code.
#
# Restrict validation and calibration data BEFORE
# fitting any fold-specific parameters.
# ==================================================

source_path = EXP / "run_detector_mix_reliability.py"

source = source_path.read_text(
    encoding="utf-8-sig"
)

marker = "# Exploratory OOF configuration search"

assert marker in source

prefix = source.split(marker, 1)[0]

old_valid = "assert len(valid) == 168"

new_valid = """
assert len(valid) == 168

valid = valid[
    valid.sha256.isin(ELIGIBLE_SHA)
].copy()

assert len(valid) == 154
assert valid.label.astype(int).sum() == 46
"""

assert prefix.count(old_valid) == 1

prefix = prefix.replace(
    old_valid,
    new_valid,
    1
)

old_data = "assert len(data) == 61702"

new_data = """
assert len(data) == 61702

data = data[
    data.sha256.isin(ELIGIBLE_SHA)
].copy()

assert set(data.sha256) <= ELIGIBLE_SHA
"""

assert prefix.count(old_data) == 1

prefix = prefix.replace(
    old_data,
    new_data,
    1
)

# Avoid overwriting the original reliability results.

old_output = 'OUT = ROOT / "reliability_fusion"'

new_output = (
    'OUT = ROOT / '
    '"anatomy_integration/baseline_evaluation"'
)

assert prefix.count(old_output) == 1

prefix = prefix.replace(
    old_output,
    new_output,
    1
)

namespace = {
    "__file__": str(source_path),
    "__name__": "clean_detector_baseline",
    "ELIGIBLE_SHA": eligible_sha
}

exec(
    compile(
        prefix,
        str(source_path),
        "exec"
    ),
    namespace
)

valid = namespace["valid"]
data = namespace["data"]
fold_data = namespace["fold_data"]
evaluate = namespace["evaluate"]
fuse_image = namespace["fuse_image"]

assert set(valid.sha256) == eligible_sha

assert set(data.sha256) <= eligible_sha

assert len(fold_data) == 5

fold_map = valid.set_index(
    "sha256"
).fold.to_dict()

# ==================================================
# Individual detector predictions.
# ==================================================

def individual_predictions(model):

    subset = data[
        data.model_id == model
    ]

    grouped = {
        digest: g.sort_values("rank")

        for digest, g in subset.groupby(
            "sha256"
        )
    }

    predictions = {}

    for digest in sorted(eligible_sha):

        g = grouped.get(digest)

        if g is None:

            predictions[digest] = (
                np.empty((0, 4)),
                np.empty(0)
            )

        else:

            predictions[digest] = (
                g[[
                    "x1", "y1", "x2", "y2"
                ]].to_numpy(dtype=float),

                g.raw_confidence.to_numpy(
                    dtype=float
                )
            )

    return predictions


# ==================================================
# Fixed WBF configurations.
# ==================================================

def fixed_fusion(
    members,
    score_mode,
    coordinate_mode,
    reliability_mode,
    architecture_balance,
    consensus_power,
    input_threshold,
    fusion_iou,
    topk
):

    predictions = {}

    for fold, info in fold_data.items():

        for digest in info["heldout"]:

            predictions[digest] = fuse_image(
                fold,
                digest,
                members,
                score_mode,
                coordinate_mode,
                reliability_mode,
                architecture_balance,
                consensus_power,
                input_threshold,
                fusion_iou,
                topk
            )

    assert set(predictions) == eligible_sha

    return predictions


baseline_report = read_json(
    ROOT / "baseline_fusion"
    / "baseline_fusion_report.json"
)

reliability_config = read_json(
    ROOT / "reliability_fusion"
    / "best_configuration.json"
)

geometry_config = read_json(
    ROOT / "robust_geometry_fusion"
    / "best_configuration.json"
)

baseline_config = baseline_report["best_mix"]

assert geometry_config["geometry_method"] == (
    "WEIGHTED_MEAN"
)

individual_models = sorted(
    data.model_id.unique()
)

all_predictions = {}
results = []

for model in individual_models:

    predictions = individual_predictions(model)

    all_predictions[model] = predictions

    results.append({
        "method": model,
        "method_type": "INDIVIDUAL",
        "model_count": 1,
        **evaluate(predictions)
    })

fusion_methods = {
    "BASELINE_WBF_H": {
        "members": baseline_config[
            "models"
        ].split(";"),

        "score_mode": "RAW",
        "coordinate_mode": "RAW",
        "reliability_mode": "UNIFORM",
        "architecture_balance": False,
        "consensus_power": 1.0,

        "input_threshold": baseline_config[
            "input_threshold"
        ],

        "fusion_iou": baseline_config[
            "fusion_iou"
        ],

        "topk": baseline_config[
            "topk_per_model"
        ]
    },

    "RELIABILITY_WBF_D": {
        "members": reliability_config[
            "models"
        ].split(";"),

        "score_mode": reliability_config[
            "score_mode"
        ],

        "coordinate_mode": reliability_config[
            "coordinate_mode"
        ],

        "reliability_mode": reliability_config[
            "reliability_mode"
        ],

        "architecture_balance": reliability_config[
            "architecture_balance"
        ],

        "consensus_power": reliability_config[
            "consensus_power"
        ],

        "input_threshold": reliability_config[
            "input_threshold"
        ],

        "fusion_iou": reliability_config[
            "fusion_iou"
        ],

        "topk": reliability_config[
            "topk_per_model"
        ]
    },

    "OPTIMIZED_GEOMETRY_WBF_D": {
        "members": geometry_config[
            "models"
        ].split(";"),

        "score_mode": geometry_config[
            "score_mode"
        ],

        "coordinate_mode": "EXPECTED",
        "reliability_mode": "TOP1",
        "architecture_balance": True,

        "consensus_power": geometry_config[
            "consensus_power"
        ],

        "input_threshold": geometry_config[
            "input_threshold"
        ],

        "fusion_iou": geometry_config[
            "fusion_iou"
        ],

        "topk": geometry_config[
            "topk_per_model"
        ]
    }
}

for method, config in fusion_methods.items():

    predictions = fixed_fusion(**config)

    all_predictions[method] = predictions

    results.append({
        "method": method,
        "method_type": "FUSION",

        "model_count": len(
            config["members"]
        ),

        **evaluate(predictions)
    })

    with (OUT / f"{method}_predictions.jsonl").open(
        "w", encoding="utf-8"
    ) as f:

        for digest, (boxes, scores) in (
            predictions.items()
        ):

            f.write(
                json.dumps({
                    "sha256": digest,

                    "fold": int(
                        fold_map[digest]
                    ),

                    "boxes": boxes.tolist(),
                    "scores": scores.tolist(),

                    "coordinate_frame":
                        "NORMALIZED_XYXY"
                }) + "\n"
            )

results = pd.DataFrame(results)

results.to_csv(
    OUT / "clean_baseline_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

individual = results[
    results.method_type == "INDIVIDUAL"
].sort_values(
    "mAP50_95",
    ascending=False
)

individual.to_csv(
    OUT / "individual_detector_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nTOP 5 INDIVIDUAL DETECTORS")

columns = [
    "method",
    "model_count",
    "mAP50",
    "mAP75",
    "mAP50_95",
    "mean_top1_iou"
]

print(
    individual[columns]
    .head(5)
    .round(4)
    .to_string(index=False)
)

print("\nFIXED BASELINE COMPARISON")

comparison = results[
    (results.method_type == "FUSION")
    | (results.method == "YOLO11s_V5_C")
]

print(
    comparison[columns]
    .round(4)
    .to_string(index=False)
)

previous = {
    "YOLO11s_V5_C":
        0.3938620826592952,

    "BASELINE_WBF_H":
        0.4089611957587792,

    "RELIABILITY_WBF_D":
        0.4162802636776334,

    "OPTIMIZED_GEOMETRY_WBF_D":
        0.42036714649014995
}

comparison = comparison.copy()

comparison["VALID_168_mAP50_95"] = (
    comparison.method.map(previous)
)

comparison = comparison.rename(columns={
    "mAP50_95": "VALID_154_mAP50_95"
})

comparison.to_csv(
    OUT / "validation168_vs154.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nVALID_168 VS VALID_154")

print(
    comparison[[
        "method",
        "VALID_168_mAP50_95",
        "VALID_154_mAP50_95"
    ]].round(5).to_string(index=False)
)

best_single = individual.iloc[0]

control = results[
    results.method == "OPTIMIZED_GEOMETRY_WBF_D"
].iloc[0]

report = {
    "status": "CLEAN_BASELINE_EVALUATION_COMPLETE",

    "group": group,

    "images": len(valid),
    "positive": int(
        valid.label.astype(int).sum()
    ),

    "individual_models": len(individual_models),
    "fusion_methods": len(fusion_methods),

    "calibration_boxes": len(data),

    "best_individual_model":
        str(best_single.method),

    "best_individual_mAP50_95":
        float(best_single.mAP50_95),

    "control_detector_mix": {
        "mAP50": float(control.mAP50),
        "mAP75": float(control.mAP75),
        "mAP50_95": float(control.mAP50_95),
        "mean_top1_iou":
            float(control.mean_top1_iou),
        "mean_oracle_iou":
            float(control.mean_oracle_iou)
    },

    "clean_fold_specific_calibration": True,

    "new_configuration_search": False,

    "historical_valid_selection_dependency": True,

    "anatomy_used_in_scoring": False,

    "new_gpu_inference": False,
    "new_neural_network_training": False,

    "test_images_used": False,

    "validation_lock_sha256":
        sha256_file(lock_path),

    "runtime_seconds":
        time.perf_counter() - started
}

(OUT / "clean_baseline_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

