import json
import time
import hashlib

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from scipy.special import expit, logit
from scipy.ndimage import distance_transform_edt

EXP = Path(__file__).resolve().parent

DET = EXP / "results/detector_mix_v1"
ANA = DET / "anatomy_integration"

VALID = ANA / "validation_final"
INF = ANA / "inference"
HYBRID = ANA / "hybrid_anatomy"

OUT = ANA / "ablation_analysis"
OUT.mkdir(parents=True, exist_ok=True)

EPS = 1e-6

started = time.perf_counter()

print("=" * 90)
print("DETECTOR MIX - COMPONENT ABLATION")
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
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(block)

    return h.hexdigest()


# ==================================================
# Verify frozen experiment inputs
# ==================================================

lock_path = VALID / "_FROZEN.json"
lock = read_json(lock_path)

assert lock["status"] == "FROZEN"

lock_hash = sha256_file(lock_path)

group = lock["primary_group"]
entry = lock["groups"][group]

valid_path = Path(entry["path"])

assert sha256_file(valid_path) == entry["sha256"]

valid = pd.read_csv(
    valid_path,
    dtype={"sha256": str}
)

assert len(valid) == 154
assert valid.label.astype(int).sum() == 46

assert (
    valid.groupby("patient_group")
    .fold.nunique().max() == 1
)

eligible = set(valid.sha256)

metadata = valid.set_index(
    "sha256"
).to_dict("index")

hybrid_report = read_json(
    HYBRID / "hybrid_anatomy_report.json"
)

assert hybrid_report["status"] == (
    "HYBRID_ANATOMY_COMPLETE"
)

assert hybrid_report[
    "validation_lock_sha256"
] == lock_hash

selected = hybrid_report[
    "selected_configurations"
]

expected = selected["BEST_OVERALL"]

assert expected["pre_method"] == "P1_RANKING"
assert expected["post_feature"] == "anatomy_iou"
assert expected["post_mode"] == "LOGIT"

print("Frozen validation: PASS")
print("Images:", len(valid))
print("Positive:", valid.label.astype(int).sum())


# ==================================================
# Reuse verified Pre-Fusion implementation
# ==================================================

source_path = (
    EXP / "run_detector_pre_fusion_anatomy.py"
)

source = source_path.read_text(
    encoding="utf-8-sig"
)

marker = "# Exact baseline reproduction."

assert marker in source

prefix = source.split(marker, 1)[0]

prefix = prefix.replace(
    'OUT = ANA / "pre_fusion_anatomy"',
    'OUT = ANA / "ablation_analysis"'
)

prefix = prefix.replace(
    '"anatomy_integration/pre_fusion_anatomy"',
    '"anatomy_integration/ablation_analysis"'
)

ns = {
    "__file__": str(source_path),
    "__name__": "ablation_base"
}

exec(
    compile(
        prefix,
        str(source_path),
        "exec"
    ),
    ns
)

MEMBERS = list(ns["MEMBERS"])

assert len(MEMBERS) == 4

candidate_cache = ns["candidate_cache"]

fold_data = ns["fold_data"]

evaluate = ns["evaluate"]

fuse_anatomy = ns["fuse_anatomy"]

architecture = ns["architecture"]

assert set(candidate_cache) == eligible

fold_map = valid.set_index(
    "sha256"
).fold.to_dict()

print("\nMODELS")

for model in MEMBERS:
    print(model)


# ==================================================
# Load anatomy cache for post-fusion rescoring
# ==================================================

inference_report = read_json(
    INF / "anatomy_inference_report.json"
)

assert (
    inference_report["validation_lock_sha256"]
    == lock_hash
)

anatomy_cache = {}


def integral_image(mask):

    output = np.zeros(
        (
            mask.shape[0] + 1,
            mask.shape[1] + 1
        ),
        dtype=np.int64
    )

    output[1:, 1:] = (
        mask.astype(np.int64)
        .cumsum(axis=0)
        .cumsum(axis=1)
    )

    return output


for digest in sorted(eligible):

    diagnostic = read_json(
        INF / "diagnostics"
        / f"{digest}.json"
    )

    path = (
        INF / "masks"
        / f"{digest}.npz"
    )

    assert diagnostic["status"] == "COMPLETE"

    assert diagnostic["sha256"] == digest

    assert diagnostic[
        "validation_lock_sha256"
    ] == lock_hash

    assert diagnostic[
        "component_sha256"
    ] == inference_report[
        "anatomy_component_sha256"
    ]

    assert sha256_file(path) == (
        diagnostic["mask_file_sha256"]
    )

    with np.load(
        path,
        allow_pickle=False
    ) as cached:

        union = cached[
            "union_mask"
        ].astype(bool)

    height = int(
        metadata[digest]["height"]
    )

    width = int(
        metadata[digest]["width"]
    )

    assert union.shape == (
        height, width
    )

    assert bool(union.any()) == bool(
        diagnostic["anatomy_available"]
    )

    anatomy_cache[digest] = {
        "available": bool(union.any()),
        "width": width,
        "height": height,
        "area": float(union.sum()),

        "integral":
            integral_image(union)
            if union.any()
            else None
    }


def anatomy_iou(box, anatomy):

    if not anatomy["available"]:
        return None

    w = anatomy["width"]
    h = anatomy["height"]

    x1 = int(np.clip(
        np.floor(box[0] * w),
        0, w - 1
    ))

    y1 = int(np.clip(
        np.floor(box[1] * h),
        0, h - 1
    ))

    x2 = int(np.clip(
        np.ceil(box[2] * w),
        x1 + 1, w
    ))

    y2 = int(np.clip(
        np.ceil(box[3] * h),
        y1 + 1, h
    ))

    ii = anatomy["integral"]

    intersection = float(
        ii[y2, x2]
        - ii[y1, x2]
        - ii[y2, x1]
        + ii[y1, x1]
    )

    area = float(
        (x2 - x1) * (y2 - y1)
    )

    return intersection / max(
        area + anatomy["area"]
        - intersection,
        EPS
    )


def post_rescore(digest, boxes, scores):

    anatomy = anatomy_cache[digest]

    if (
        not anatomy["available"]
        or len(scores) == 0
    ):

        return boxes.copy(), scores.copy()

    a = np.asarray([
        anatomy_iou(box, anatomy)
        for box in boxes
    ])

    adjusted = expit(
        logit(
            np.clip(
                scores,
                EPS,
                1 - EPS
            )
        )
        + float(expected["post_alpha"])
        * (2 * a - 1)
    )

    order = np.argsort(
        -adjusted,
        kind="stable"
    )

    return (
        boxes[order].copy(),
        adjusted[order].copy()
    )


# ==================================================
# Recover raw confidence for admitted candidates
# ==================================================

feature_data = ns["feature_data"]

individual = feature_data[
    (feature_data.method_type == "INDIVIDUAL")
    & feature_data.model_id.isin(MEMBERS)
].copy()

raw_lookup = {}

for (model, digest), frame in (
    individual.groupby([
        "model_id", "sha256"
    ])
):

    raw_lookup[(model, digest)] = {
        "boxes": frame[[
            "x1", "y1", "x2", "y2"
        ]].to_numpy(dtype=float),

        "scores": frame.confidence.to_numpy(
            dtype=float
        )
    }


def get_raw_score(digest, candidate):

    model = MEMBERS[
        candidate["model_index"]
    ]

    item = raw_lookup[(model, digest)]

    match = np.all(
        np.isclose(
            item["boxes"],
            candidate["box"],
            atol=1e-10,
            rtol=0
        ),
        axis=1
    )

    indices = np.flatnonzero(match)

    assert len(indices) > 0

    scores = item["scores"][indices]

    # Identical-coordinate proposals must have
    # identical confidence for unambiguous recovery.

    assert np.allclose(
        scores,
        scores[0],
        atol=1e-10,
        rtol=0
    )

    return float(scores[0])


# ==================================================
# Candidate preparation and ablation settings
# ==================================================

def prepare_candidates(
    digest,
    members,
    calibration=True,
    expected_iou=True,
    architecture_balance=True
):

    chosen = [
        c.copy()
        for c in candidate_cache[digest]

        if MEMBERS[
            c["model_index"]
        ] in members
    ]

    if not chosen:
        return chosen

    fold = fold_map[digest]

    info = fold_data[fold]

    model_weights = np.array([
        info["reliability"][m]["TOP1"]
        for m in members
    ], dtype=float)

    if architecture_balance:

        families = [
            architecture[m]
            for m in members
        ]

        for family in set(families):

            indices = np.array([
                i

                for i, value in enumerate(
                    families
                )

                if value == family
            ])

            total = model_weights[
                indices
            ].sum()

            assert total > 0

            model_weights[
                indices
            ] /= total

    assert model_weights.sum() > 0

    model_weights /= model_weights.sum()

    weights = dict(
        zip(members, model_weights)
    )

    for c in chosen:

        model = MEMBERS[
            c["model_index"]
        ]

        c["model_weight"] = float(
            weights[model]
        )

        if not calibration:

            c["base_score"] = get_raw_score(
                digest,
                c
            )

        if not expected_iou:

            c["coordinate_score"] = (
                get_raw_score(
                    digest,
                    c
                )
            )

    return chosen


def run_configuration(config):

    predictions = {}

    original_consensus = ns["CONSENSUS"]

    ns["CONSENSUS"] = (
        1.5 if config["consensus"]
        else 0.0
    )

    try:

        for digest in sorted(eligible):

            candidates = prepare_candidates(
                digest,

                config["members"],

                calibration=config[
                    "calibration"
                ],

                expected_iou=config[
                    "expected_iou"
                ],

                architecture_balance=config[
                    "architecture_balance"
                ]
            )

            boxes, scores = fuse_anatomy(
                candidates,

                (
                    "P1_RANKING"
                    if config["pre_anatomy"]
                    else "P0_BASELINE"
                ),

                "ANATOMY_IOU_X2",

                (
                    float(expected["pre_alpha"])

                    if config["pre_anatomy"]
                    else 0.0
                ),

                "LOGIT",

                float(expected["fusion_iou"])
            )

            if config["post_anatomy"]:

                boxes, scores = post_rescore(
                    digest,
                    boxes,
                    scores
                )

            predictions[digest] = (
                boxes,
                scores
            )

    finally:

        ns["CONSENSUS"] = original_consensus

    return predictions


# ==================================================
# Define ablation configurations
# ==================================================

full = {
    "members": MEMBERS.copy(),
    "pre_anatomy": True,
    "post_anatomy": True,
    "calibration": True,
    "expected_iou": True,
    "consensus": True,
    "architecture_balance": True
}

configs = {
    "A0_FULL_HYBRID": full.copy(),

    "A1_NO_ANATOMY": {
        **full,
        "pre_anatomy": False,
        "post_anatomy": False
    },

    "A2_NO_PRE_ANATOMY": {
        **full,
        "pre_anatomy": False
    },

    "A3_NO_POST_ANATOMY": {
        **full,
        "post_anatomy": False
    },

    "A4_NO_BETA_CALIBRATION": {
        **full,
        "calibration": False
    },

    "A5_NO_EXPECTED_IOU": {
        **full,
        "expected_iou": False
    },

    "A6_NO_CONSENSUS": {
        **full,
        "consensus": False
    },

    "A7_NO_ARCH_BALANCE": {
        **full,
        "architecture_balance": False
    }
}

for idx, model in enumerate(
    MEMBERS, 8
):

    configs[
        f"A{idx}_WITHOUT_{model}"
    ] = {
        **full,

        "members": [
            m for m in MEMBERS
            if m != model
        ]
    }

for idx, pair in enumerate(
    combinations(MEMBERS, 2), 12
):

    configs[
        f"A{idx}_TWO_MODELS"
    ] = {
        **full,
        "members": list(pair)
    }


# ==================================================
# Evaluate ablation configurations
# ==================================================

results = []

prediction_cache = {}

print("\nABLATION EVALUATION")

for name, config in configs.items():

    predictions = run_configuration(
        config
    )

    assert set(predictions) == eligible

    metrics = evaluate(predictions)

    prediction_cache[name] = predictions

    results.append({
        "method": name,

        "method_type": (
            "COMPONENT_ABLATION"
            if len(config["members"]) == 4

            else "LEAVE_ONE_OUT"
            if len(config["members"]) == 3

            else "TWO_MODEL_MIX"
        ),

        **config,

        "model_count": len(
            config["members"]
        ),

        "models": ";".join(
            config["members"]
        ),

        **metrics
    })

    print(
        f"{name}: "
        f"mAP50-95={metrics['mAP50_95']:.6f}"
        f" | Top1={metrics['mean_top1_iou']:.6f}",
        flush=True
    )


# ==================================================
# Verify exact control reproduction
# ==================================================

baseline = results[0]

assert abs(
    baseline["mAP50_95"]
    - expected["mAP50_95"]
) <= 1e-6

assert abs(
    baseline["mean_top1_iou"]
    - expected["mean_top1_iou"]
) <= 1e-6

assert abs(
    baseline["mean_oracle_iou"]
    - expected["mean_oracle_iou"]
) <= 1e-6

reference_path = (
    HYBRID / "BEST_OVERALL_predictions.jsonl"
)

seen = set()

with reference_path.open(
    encoding="utf-8"
) as f:

    for line in f:

        row = json.loads(line)

        digest = row["sha256"]

        assert digest not in seen

        seen.add(digest)

        boxes, scores = prediction_cache[
            "A0_FULL_HYBRID"
        ][digest]

        assert np.allclose(
            boxes,
            np.asarray(
                row["boxes"],
                dtype=float
            ).reshape(-1, 4),
            atol=1e-8,
            rtol=0
        )

        assert np.allclose(
            scores,
            np.asarray(
                row["scores"],
                dtype=float
            ),
            atol=1e-8,
            rtol=0
        )

assert seen == eligible

print("\nCONTROL REPRODUCTION")
print("Expected:", expected["mAP50_95"])
print("Actual:", baseline["mAP50_95"])
print("All prediction arrays: PASS")


# ==================================================
# Individual detector controls
#
# Original raw scores and all cached boxes.
# These are not anatomy-adjusted single-model WBF.
# ==================================================

for idx, model in enumerate(
    MEMBERS, 18
):

    predictions = {}

    for digest in sorted(eligible):

        item = raw_lookup.get(
            (model, digest)
        )

        if item is None:

            predictions[digest] = (
                np.empty((0, 4)),
                np.empty(0)
            )

        else:

            order = np.argsort(
                -item["scores"],
                kind="stable"
            )

            predictions[digest] = (
                item["boxes"][order].copy(),
                item["scores"][order].copy()
            )

    name = f"A{idx}_INDIVIDUAL_{model}"

    metrics = evaluate(predictions)

    prediction_cache[name] = predictions

    results.append({
        "method": name,
        "method_type": "INDIVIDUAL_CONTROL",
        "model_count": 1,
        "models": model,
        **metrics
    })


# ==================================================
# Calculate component contributions
# ==================================================

results = pd.DataFrame(results)

assert len(results) == 22

for metric in [
    "mAP50",
    "mAP75",
    "mAP50_95",
    "mean_top1_iou",
    "mean_oracle_iou"
]:

    results[f"delta_{metric}_pp"] = (
        results[metric]
        - baseline[metric]
    ) * 100

results.to_csv(
    OUT / "all_ablation_results.csv",
    index=False,
    encoding="utf-8-sig"
)

component_results = results[
    results.method_type.eq(
        "COMPONENT_ABLATION"
    )
].copy()

leave_one_out = results[
    results.method_type.eq(
        "LEAVE_ONE_OUT"
    )
].copy()

two_model = results[
    results.method_type.eq(
        "TWO_MODEL_MIX"
    )
].sort_values(
    "mAP50_95",
    ascending=False
)

individual_results = results[
    results.method_type.eq(
        "INDIVIDUAL_CONTROL"
    )
].sort_values(
    "mAP50_95",
    ascending=False
)

columns = [
    "method",
    "model_count",
    "mAP50",
    "mAP75",
    "mAP50_95",
    "mean_top1_iou",
    "delta_mAP50_95_pp"
]

print("\nCOMPONENT ABLATION")

print(
    component_results[columns]
    .round(5)
    .to_string(index=False)
)

print("\nLEAVE ONE MODEL OUT")

print(
    leave_one_out[columns]
    .sort_values(
        "mAP50_95",
        ascending=False
    )
    .round(5)
    .to_string(index=False)
)

print("\nTWO MODEL COMBINATIONS")

print(
    two_model[
        [
            "method",
            "models",
            "mAP50_95",
            "mean_top1_iou",
            "delta_mAP50_95_pp"
        ]
    ]
    .round(5)
    .to_string(index=False)
)

print("\nINDIVIDUAL DETECTOR CONTROLS")

print(
    individual_results[columns]
    .round(5)
    .to_string(index=False)
)


# ==================================================
# Save predictions for paired bootstrap analysis
# ==================================================

PRED = OUT / "predictions"
PRED.mkdir(exist_ok=True)

for name, predictions in (
    prediction_cache.items()
):

    path = PRED / f"{name}.jsonl"

    with path.open(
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

(OUT / "ablation_configurations.json").write_text(
    json.dumps(
        configs,
        indent=2
    ),
    encoding="utf-8"
)


# ==================================================
# Per-image localization errors
# ==================================================

ground_truth = ns[
    "reliability_namespace"
]["ground_truth"]

iou_matrix = ns["iou_matrix"]

case_records = []

for name, predictions in (
    prediction_cache.items()
):

    for digest, (boxes, scores) in (
        predictions.items()
    ):

        gt = ground_truth[digest]

        if len(boxes) and len(gt):

            ious = iou_matrix(
                boxes,
                gt
            )

            top1 = float(
                ious[0].max()
            )

            oracle = float(
                ious.max()
            )

        else:

            top1 = 0.0
            oracle = 0.0

        case_records.append({
            "method": name,

            "sha256": digest,

            "patient_group":
                metadata[digest]["patient_group"],

            "fold": int(
                fold_map[digest]
            ),

            "label": int(
                metadata[digest]["label"]
            ),

            "top1_iou": top1,

            "oracle_iou": oracle,

            "max_confidence": (
                float(scores.max())
                if len(scores)
                else 0.0
            ),

            "output_boxes": len(boxes)
        })

cases = pd.DataFrame(
    case_records
)

assert len(cases) == (
    22 * 154
)

cases.to_csv(
    OUT / "all_ablation_case_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Final summary
# ==================================================

best_three = leave_one_out.sort_values(
    "mAP50_95",
    ascending=False
).iloc[0]

best_two = two_model.iloc[0]

best_single = individual_results.iloc[0]

report = {
    "status": "DETECTOR_MIX_ABLATION_COMPLETE",

    "group": group,

    "images": len(valid),

    "positive_images":
        int(valid.label.astype(int).sum()),

    "total_configurations": len(results),

    "component_configurations":
        len(component_results),

    "leave_one_model_out_configurations":
        len(leave_one_out),

    "two_model_configurations":
        len(two_model),

    "individual_controls":
        len(individual_results),

    "baseline_mAP50_95":
        float(baseline["mAP50_95"]),

    "baseline_top1_iou":
        float(baseline["mean_top1_iou"]),

    "best_three_model_mix": {
        "method": str(best_three.method),
        "models": str(best_three.models),

        "mAP50_95":
            float(best_three.mAP50_95),

        "delta_pp":
            float(
                best_three.delta_mAP50_95_pp
            )
    },

    "best_two_model_mix": {
        "method": str(best_two.method),
        "models": str(best_two.models),

        "mAP50_95":
            float(best_two.mAP50_95),

        "delta_pp":
            float(
                best_two.delta_mAP50_95_pp
            )
    },

    "best_individual_control": {
        "model": str(best_single.models),

        "mAP50_95":
            float(best_single.mAP50_95)
    },

    "component_deltas_pp": {
        str(row.method):
            float(row.delta_mAP50_95_pp)

        for row in component_results.itertuples(
            index=False
        )
    },

    "control_reproduction_pass": True,

    "prediction_array_reproduction_pass":
        True,

    "candidate_parameters_retuned": False,

    "model_weights_renormalized": True,

    "individual_controls_use_all_cached_boxes":
        True,

    "configuration_selection_on_valid": True,

    "test_images_used": False,

    "new_gpu_inference": False,

    "new_neural_network_training": False,

    "final_component_frozen": False,

    "validation_lock_sha256": lock_hash,

    "runtime_seconds":
        time.perf_counter() - started
}

(OUT / "ablation_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

