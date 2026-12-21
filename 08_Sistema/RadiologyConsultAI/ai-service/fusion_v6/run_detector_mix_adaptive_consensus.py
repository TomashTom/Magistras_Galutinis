import ast
import json
import time
import hashlib

from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from scipy.special import expit, logit

EXP = Path(__file__).resolve().parent

DET = EXP / "results/detector_mix_v1"
ANA = DET / "anatomy_integration"

OUT = ANA / "adaptive_consensus"
OUT.mkdir(parents=True, exist_ok=True)

EPS = 1e-6

started = time.perf_counter()

print("=" * 90)
print("DETECTOR MIX - ADAPTIVE CONSENSUS AND BBOX UNCERTAINTY")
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
# Reuse verified scoring implementation.
# ==================================================

source_path = (
    EXP / "run_detector_mix_dual_scoring.py"
)

source = source_path.read_text(
    encoding="utf-8-sig"
)

marker = "# Fixed score formulas."

assert marker in source

prefix = source.split(marker, 1)[0]

prefix = prefix.replace(
    'OUT = ANA / "dual_scoring"',
    'OUT = ANA / "adaptive_consensus"'
)

prefix = prefix.replace(
    '"anatomy_integration/dual_scoring"',
    '"anatomy_integration/adaptive_consensus"'
)

ns = {
    "__file__": str(source_path),
    "__name__": "adaptive_consensus_base"
}

exec(
    compile(
        prefix,
        str(source_path),
        "exec"
    ),
    ns
)

valid = ns["valid"]

eligible = ns["eligible"]

folds = ns["folds"]

fold_sha = ns["fold_sha"]

MEMBERS = ns["MEMBERS"]

fit_all_calibrators = ns[
    "fit_all_calibrators"
]

calibrated_candidates = ns[
    "calibrated_candidates"
]

predict_platt75 = ns[
    "predict_platt75"
]

iou_matrix = ns["iou_matrix"]

evaluate = ns["evaluate"]

anatomy_iou = ns["anatomy_iou"]

anatomy_cache = ns["anatomy_cache"]

verify_split = ns["verify_split"]

lock_hash = ns["lock_hash"]

assert len(valid) == 154

assert valid.label.astype(int).sum() == 46

assert len(MEMBERS) == 4

reference = read_json(
    ANA / "hybrid_anatomy"
    / "hybrid_anatomy_report.json"
)["selected_configurations"]["BEST_OVERALL"]

dual_report = read_json(
    ANA / "dual_scoring"
    / "dual_scoring_report.json"
)

assert dual_report["status"] == (
    "DUAL_SCORING_COMPLETE"
)

assert dual_report[
    "validation_lock_sha256"
] == lock_hash

assert dual_report[
    "dual_detection_method"
] == "S0_BASELINE"

print("\nFrozen inputs: PASS")


# ==================================================
# Recover original WBF cluster membership.
#
# The original clustering function is reused with
# an added diagnostic return field.
# ==================================================

tree = ast.parse(source)

function = next(
    node

    for node in tree.body

    if isinstance(node, ast.FunctionDef)

    and node.name == "fuse_with_diagnostics"
)


class AddClusterMembers(ast.NodeTransformer):

    def visit_Dict(self, node):

        node = self.generic_visit(node)

        keys = {
            k.value

            for k in node.keys

            if isinstance(k, ast.Constant)
        }

        if {
            "cluster_id",
            "actual_iou",
            "baseline"
        } <= keys:

            node.keys.append(
                ast.Constant(
                    value="cluster_members"
                )
            )

            node.values.append(
                ast.Name(
                    id="items",
                    ctx=ast.Load()
                )
            )

        return node


function = AddClusterMembers().visit(
    function
)

module = ast.Module(
    body=[function],
    type_ignores=[]
)

ast.fix_missing_locations(module)

exec(
    compile(
        module,
        str(source_path),
        "exec"
    ),
    ns
)

fuse_with_members = ns[
    "fuse_with_diagnostics"
]


# ==================================================
# Generate OOF clusters with member diagnostics.
# ==================================================

outer_records = {}

print("\nOUTER CLUSTER GENERATION")

for outer in folds:

    heldout_sha = fold_sha[outer]

    train_sha = eligible - heldout_sha

    verify_split(
        train_sha,
        heldout_sha
    )

    fitted = fit_all_calibrators(
        train_sha
    )

    for digest in sorted(heldout_sha):

        assert digest not in outer_records

        outer_records[digest] = (
            fuse_with_members(
                digest,
                fitted
            )
        )

    print(
        f"Outer {outer}: "
        f"{len(heldout_sha)} images",
        flush=True
    )

assert set(outer_records) == eligible

total_clusters = sum(
    len(rows)

    for rows in outer_records.values()
)

assert total_clusters == 1360

for rows in outer_records.values():

    for row in rows:

        assert len(
            row["cluster_members"]
        ) == row["model_count"]

print("Fused clusters:", total_clusters)

print(
    "Individual cluster members:",
    sum(
        len(row["cluster_members"])

        for rows in outer_records.values()

        for row in rows
    )
)


# ==================================================
# Baseline prediction reconstruction.
# ==================================================

def baseline_predictions():

    output = {}

    for digest, rows in (
        outer_records.items()
    ):

        if not rows:

            output[digest] = (
                np.empty((0, 4)),
                np.empty(0)
            )

            continue

        boxes = np.asarray([
            r["box"]
            for r in rows
        ])

        scores = np.asarray([
            r["baseline"]
            for r in rows
        ])

        order = np.argsort(
            -scores,
            kind="stable"
        )

        output[digest] = (
            boxes[order].copy(),
            scores[order].copy()
        )

    return output


control_predictions = (
    baseline_predictions()
)

baseline = evaluate(
    control_predictions
)

assert abs(
    baseline["mAP50_95"]
    - reference["mAP50_95"]
) <= 1e-6

assert abs(
    baseline["mean_top1_iou"]
    - reference["mean_top1_iou"]
) <= 1e-6

assert abs(
    baseline["mean_oracle_iou"]
    - reference["mean_oracle_iou"]
) <= 1e-6

seen = set()

reference_path = (
    ANA / "hybrid_anatomy"
    / "BEST_OVERALL_predictions.jsonl"
)

with reference_path.open(
    encoding="utf-8"
) as f:

    for line in f:

        row = json.loads(line)

        digest = row["sha256"]

        seen.add(digest)

        boxes, scores = (
            control_predictions[digest]
        )

        assert np.allclose(
            boxes,
            np.asarray(
                row["boxes"]
            ).reshape(-1, 4),
            atol=1e-8,
            rtol=0
        )

        assert np.allclose(
            scores,
            np.asarray(
                row["scores"]
            ),
            atol=1e-8,
            rtol=0
        )

assert seen == eligible

print("\nCONTROL REPRODUCTION")
print("mAP50-95:", baseline["mAP50_95"])
print("Top1 IoU:", baseline["mean_top1_iou"])
print("Oracle IoU:", baseline["mean_oracle_iou"])
print("All prediction arrays: PASS")


# ==================================================
# Uncertainty features.
#
# Singleton agreement is treated as neutral
# rather than evidence of geometric disagreement.
# ==================================================

def geometry_features(row):

    n = row["model_count"]

    if n == 1:

        geometry = 0.5
        center = 0.5
        size = 0.5
        confidence = 0.5

    else:

        geometry = float(
            row["pairwise_agreement"]
        )

        center = float(
            np.exp(
                -row["center_dispersion"]
                / 0.05
            )
        )

        size = float(
            np.exp(
                -0.5 * (
                    row["width_dispersion"]
                    + row["height_dispersion"]
                )
            )
        )

        confidence = float(
            np.exp(
                -row["raw_std"]
                / 0.20
            )
        )

    quality = float(
        row["expected_mean"]
    )

    anatomy = (
        min(
            2 * row["anatomy_iou"],
            1.0
        )

        if row["anatomy_available"]

        else 0.5
    )

    return {

        "GEOMETRY": geometry,

        "CENTER": center,

        "SIZE": size,

        "CONFIDENCE": confidence,

        "QUALITY": quality,

        "ANATOMY": anatomy,

        "GEOMETRY_CENTER":
            0.5 * geometry
            + 0.5 * center,

        "GEOMETRY_QUALITY":
            0.5 * geometry
            + 0.5 * quality,

        "COMBINED":
            (
                geometry
                + center
                + size
                + confidence
            ) / 4
    }


for rows in outer_records.values():

    for row in rows:

        row["uncertainty_features"] = (
            geometry_features(row)
        )


# ==================================================
# Geometry reweighting.
#
# Cluster membership remains fixed.
# No new clusters are created or removed.
# ==================================================

def reweight_geometry(row, mode, strength):

    original = row["box"]

    items = row["cluster_members"]

    if (
        mode == "NONE"
        or strength == 0
        or len(items) == 1
    ):

        return original.copy()

    boxes = np.asarray([
        c["box"]
        for c in items
    ])

    weights = np.asarray([
        c["coordinate_weight"]
        for c in items
    ], dtype=float)

    expected = np.asarray([
        c["expected"]
        for c in items
    ], dtype=float)

    if mode == "FUSED_AGREEMENT":

        quality = iou_matrix(
            boxes,
            original.reshape(1, 4)
        )[:, 0]

    elif mode == "PAIRWISE_AGREEMENT":

        overlaps = iou_matrix(
            boxes,
            boxes
        )

        n = len(boxes)

        quality = (
            overlaps.sum(axis=1) - 1
        ) / (n - 1)

    elif mode == "CENTER_AGREEMENT":

        centers = (
            boxes[:, :2]
            + boxes[:, 2:]
        ) / 2

        fused_center = (
            original[:2]
            + original[2:]
        ) / 2

        dimensions = np.maximum(
            original[2:]
            - original[:2],
            EPS
        )

        distance = np.linalg.norm(
            (
                centers - fused_center
            ) / dimensions,
            axis=1
        )

        quality = np.exp(
            -distance
        )

    elif mode == "GEOMETRY_EXPECTED":

        agreement = iou_matrix(
            boxes,
            original.reshape(1, 4)
        )[:, 0]

        quality = (
            0.5 * agreement
            + 0.5 * expected
        )

    elif mode == "ANATOMY_GEOMETRY":

        agreement = iou_matrix(
            boxes,
            original.reshape(1, 4)
        )[:, 0]

        anatomy = np.asarray([
            c["ANATOMY_IOU_X2"]

            if c["anatomy_available"]

            else 0.5

            for c in items
        ])

        quality = (
            0.5 * agreement
            + 0.5 * anatomy
        )

    else:

        raise ValueError(mode)

    quality = np.clip(
        quality, 0, 1
    )

    weights *= (
        1.0 - strength
        + strength * quality
    )

    weights = np.maximum(
        weights,
        EPS
    )

    box = np.average(
        boxes,
        weights=weights,
        axis=0
    )

    box = np.clip(
        box, 0, 1
    )

    assert box[2] > box[0]
    assert box[3] > box[1]

    return box


# ==================================================
# Adaptive confidence and consensus.
# ==================================================

def compute_score(
    row,
    box,
    mode,
    feature,
    strength
):

    support = float(
        row["support"]
    )

    base = float(
        row["base_mean"]
    )

    quality = (
        row["uncertainty_features"]
        .get(feature, 0.5)
    )

    if mode == "FIXED":

        score = (
            base * support**1.5
        )

    elif mode == "SOFT_PENALTY":

        score = (
            base
            * support**1.5
            * (
                1.0 - strength
                + strength * quality
            )
        )

    elif mode == "ADAPTIVE_EXPONENT":

        gamma = np.clip(
            1.5
            + strength * (
                0.5 - quality
            ),
            0.25,
            3.0
        )

        score = (
            base * support**gamma
        )

    elif mode == "QUALITY_LOGIT":

        original = (
            base * support**1.5
        )

        score = float(
            expit(
                logit(
                    np.clip(
                        original,
                        EPS,
                        1 - EPS
                    )
                )
                + strength * (
                    2 * quality - 1
                )
            )
        )

    else:

        raise ValueError(mode)

    # Recalculate post-fusion anatomy feature
    # after any coordinate changes.

    anatomy = anatomy_cache[
        row["sha256"]
    ]

    a = anatomy_iou(
        box,
        anatomy
    )

    if a is not None:

        score = float(
            expit(
                logit(
                    np.clip(
                        score,
                        EPS,
                        1 - EPS
                    )
                )
                + 0.20 * (
                    2 * a - 1
                )
            )
        )

    return float(
        np.clip(score, 0, 1)
    )


def generate(config):

    predictions = {}

    for digest, rows in (
        outer_records.items()
    ):

        if not rows:

            predictions[digest] = (
                np.empty((0, 4)),
                np.empty(0)
            )

            continue

        boxes = []
        scores = []

        for row in rows:

            box = reweight_geometry(
                row,

                config["geometry_mode"],

                config["geometry_strength"]
            )

            score = compute_score(
                row,

                box,

                config["score_mode"],

                config["score_feature"],

                config["score_strength"]
            )

            boxes.append(box)
            scores.append(score)

        boxes = np.asarray(
            boxes,
            dtype=float
        )

        scores = np.asarray(
            scores,
            dtype=float
        )

        order = np.argsort(
            -scores,
            kind="stable"
        )

        predictions[digest] = (
            boxes[order].copy(),

            scores[order].copy()
        )

    return predictions


# ==================================================
# Limited, hypothesis-driven configurations.
# ==================================================

BASE_CONFIG = {

    "score_mode": "FIXED",

    "score_feature": "NONE",

    "score_strength": 0.0,

    "geometry_mode": "NONE",

    "geometry_strength": 0.0
}

configs = [{

    "method": "C0_BASELINE",

    "family": "BASELINE",

    **BASE_CONFIG
}]

score_specs = [

    (
        "SOFT_PENALTY",

        [
            "GEOMETRY",
            "CENTER",
            "SIZE",
            "CONFIDENCE",
            "COMBINED"
        ],

        [0.10, 0.30]
    ),

    (
        "ADAPTIVE_EXPONENT",

        [
            "GEOMETRY",
            "GEOMETRY_CENTER",
            "QUALITY",
            "GEOMETRY_QUALITY",
            "ANATOMY",
            "COMBINED"
        ],

        [0.25, 0.75, 1.50]
    ),

    (
        "QUALITY_LOGIT",

        [
            "GEOMETRY",
            "QUALITY",
            "COMBINED"
        ],

        [0.10, 0.30]
    )
]

for mode, features, strengths in score_specs:

    for feature, strength in product(
        features,
        strengths
    ):

        configs.append({

            **BASE_CONFIG,

            "method":
                f"S_{mode}_{feature}_{strength}",

            "family": "SCORE_ONLY",

            "score_mode": mode,

            "score_feature": feature,

            "score_strength": strength
        })


for mode, strength in product(

    [
        "FUSED_AGREEMENT",
        "PAIRWISE_AGREEMENT",
        "CENTER_AGREEMENT",
        "GEOMETRY_EXPECTED",
        "ANATOMY_GEOMETRY"
    ],

    [0.25, 0.50, 0.75]
):

    configs.append({

        **BASE_CONFIG,

        "method":
            f"G_{mode}_{strength}",

        "family": "GEOMETRY_ONLY",

        "geometry_mode": mode,

        "geometry_strength": strength
    })


# ==================================================
# Baseline check of new adaptive implementation.
# ==================================================

reproduced = generate(
    BASE_CONFIG
)

for digest in eligible:

    expected_boxes, expected_scores = (
        control_predictions[digest]
    )

    boxes, scores = reproduced[digest]

    assert np.allclose(
        boxes,
        expected_boxes,
        atol=1e-8,
        rtol=0
    )

    assert np.allclose(
        scores,
        expected_scores,
        atol=1e-8,
        rtol=0
    )

print("Adaptive control reproduction: PASS")


# ==================================================
# Evaluate individual hypotheses.
# ==================================================

results = []

prediction_cache = {}


def run(config):

    predictions = generate(config)

    metrics = evaluate(predictions)

    assert metrics["output_boxes"] == (
        baseline["output_boxes"]
    )

    if config["geometry_mode"] == "NONE":

        assert abs(
            metrics["mean_oracle_iou"]

            - baseline["mean_oracle_iou"]

        ) <= 1e-8

    row = {
        **config,
        **metrics
    }

    results.append(row)

    prediction_cache[
        config["method"]
    ] = predictions

    return row


print("\nADAPTIVE CONSENSUS SEARCH")

print(
    "Initial configurations:",
    len(configs)
)

for i, config in enumerate(
    configs, 1
):

    run(config)

    if (
        i % 10 == 0
        or i == len(configs)
    ):

        print(
            f"Completed {i}/{len(configs)}",
            flush=True
        )


# ==================================================
# Small combined experiment.
#
# Combine only the best two scoring and best two
# geometry candidates by the primary metric.
# ==================================================

initial = pd.DataFrame(results)

best_score = initial[
    initial.family.eq(
        "SCORE_ONLY"
    )
].sort_values(
    "mAP50_95",
    ascending=False
).head(2)

best_geometry = initial[
    initial.family.eq(
        "GEOMETRY_ONLY"
    )
].sort_values(
    "mAP50_95",
    ascending=False
).head(2)

print("\nCOMBINED SCORE AND GEOMETRY")

for i, s in enumerate(
    best_score.itertuples(index=False),
    1
):

    for j, g in enumerate(
        best_geometry.itertuples(index=False),
        1
    ):

        config = {

            "method":
                f"COMBINED_S{i}_G{j}",

            "family": "COMBINED",

            "score_mode":
                s.score_mode,

            "score_feature":
                s.score_feature,

            "score_strength":
                float(s.score_strength),

            "geometry_mode":
                g.geometry_mode,

            "geometry_strength":
                float(g.geometry_strength)
        }

        row = run(config)

        print(
            f"{config['method']}: "
            f"mAP50-95={row['mAP50_95']:.6f}"
            f" | Top1={row['mean_top1_iou']:.6f}"
        )


# ==================================================
# Final results.
# ==================================================

results = pd.DataFrame(results)

results["delta_mAP50_95_pp"] = (
    results.mAP50_95
    - baseline["mAP50_95"]
) * 100

results["delta_top1_iou_pp"] = (
    results.mean_top1_iou
    - baseline["mean_top1_iou"]
) * 100

results["delta_oracle_iou_pp"] = (
    results.mean_oracle_iou
    - baseline["mean_oracle_iou"]
) * 100

results["oracle_gap_pp"] = (
    results.mean_oracle_iou
    - results.mean_top1_iou
) * 100

results.to_csv(
    OUT / "all_adaptive_consensus_results.csv",
    index=False,
    encoding="utf-8-sig"
)

best_by_family = (
    results.sort_values(
        "mAP50_95",
        ascending=False
    )
    .groupby(
        "family",
        sort=False
    )
    .head(1)
)

best_by_family.to_csv(
    OUT / "best_by_family.csv",
    index=False,
    encoding="utf-8-sig"
)

selected = {

    "BASELINE":

        results.loc[
            results.method.eq(
                "C0_BASELINE"
            )
        ].iloc[0],

    "BEST_DETECTION":

        results.loc[
            results.mAP50_95.idxmax()
        ],

    "BEST_LOCALIZATION":

        results.loc[
            results.mean_top1_iou.idxmax()
        ],

    "BEST_ORACLE":

        results.loc[
            results.mean_oracle_iou.idxmax()
        ],

    "BEST_SCORE_ONLY":

        results[
            results.family.eq("SCORE_ONLY")
        ].sort_values(
            "mAP50_95",
            ascending=False
        ).iloc[0],

    "BEST_GEOMETRY_ONLY":

        results[
            results.family.eq("GEOMETRY_ONLY")
        ].sort_values(
            "mAP50_95",
            ascending=False
        ).iloc[0],

    "BEST_COMBINED":

        results[
            results.family.eq("COMBINED")
        ].sort_values(
            "mAP50_95",
            ascending=False
        ).iloc[0]
}


# ==================================================
# Save selected candidates for paired analysis.
# ==================================================

PRED = OUT / "predictions"
PRED.mkdir(exist_ok=True)

selected_configs = {}

for category, row in selected.items():

    selected_configs[category] = (
        json.loads(row.to_json())
    )

    predictions = prediction_cache[
        row.method
    ]

    with (
        PRED / f"{category}.jsonl"
    ).open(
        "w",
        encoding="utf-8"
    ) as f:

        for digest, (boxes, scores) in (
            predictions.items()
        ):

            f.write(
                json.dumps({

                    "sha256": digest,

                    "boxes": boxes.tolist(),

                    "scores": scores.tolist(),

                    "coordinate_frame":
                        "NORMALIZED_XYXY"

                }) + "\n"
            )


# ==================================================
# Save uncertainty features and cluster membership.
# ==================================================

with (
    OUT / "cluster_uncertainty_features.jsonl"
).open(
    "w",
    encoding="utf-8"
) as f:

    for digest, rows in (
        outer_records.items()
    ):

        for row in rows:

            record = {

                "sha256": digest,

                "cluster_id":
                    row["cluster_id"],

                "box":
                    row["box"].tolist(),

                "baseline":
                    row["baseline"],

                "model_count":
                    row["model_count"],

                "support":
                    row["support"],

                "actual_iou":
                    row["actual_iou"],

                **row[
                    "uncertainty_features"
                ],

                "members": [

                    {
                        "model":

                            MEMBERS[
                                c["model_index"]
                            ],

                        "box":
                            c["box"].tolist(),

                        "raw":
                            c["raw"],

                        "expected":
                            c["expected"],

                        "coordinate_weight":
                            c["coordinate_weight"]
                    }

                    for c in row[
                        "cluster_members"
                    ]
                ]
            }

            f.write(
                json.dumps(record)
                + "\n"
            )


# ==================================================
# Terminal summary.
# ==================================================

columns = [

    "method",

    "mAP50",

    "mAP75",

    "mAP50_95",

    "mean_top1_iou",

    "mean_oracle_iou",

    "delta_mAP50_95_pp"
]

print("\nBEST BY FAMILY")

print(
    best_by_family[columns]
    .round(5)
    .to_string(index=False)
)

print("\nTOP 10 DETECTION")

print(
    results.sort_values(
        "mAP50_95",
        ascending=False
    )[columns]
    .head(10)
    .round(5)
    .to_string(index=False)
)

print("\nTOP 10 LOCALIZATION")

print(
    results.sort_values(
        "mean_top1_iou",
        ascending=False
    )[columns]
    .head(10)
    .round(5)
    .to_string(index=False)
)

comparison = pd.DataFrame([

    {
        "category": category,

        **json.loads(row.to_json())
    }

    for category, row in selected.items()
])

comparison.to_csv(
    OUT / "selected_candidate_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSELECTED CANDIDATES")

print(
    comparison[[
        "category",

        "method",

        "mAP50_95",

        "mean_top1_iou",

        "mean_oracle_iou",

        "oracle_gap_pp"

    ]].round(5).to_string(index=False)
)


# ==================================================
# Final report.
# ==================================================

report = {

    "status":
        "ADAPTIVE_CONSENSUS_COMPLETE",

    "images": len(valid),

    "positive_images":
        int(valid.label.astype(int).sum()),

    "clusters":
        total_clusters,

    "total_configurations":
        len(results),

    "configuration_counts": {

        str(k): int(v)

        for k, v in (
            results.family.value_counts()
            .items()
        )
    },

    "baseline_mAP50_95":
        baseline["mAP50_95"],

    "baseline_top1_iou":
        baseline["mean_top1_iou"],

    "baseline_oracle_iou":
        baseline["mean_oracle_iou"],

    "selected_configurations":
        selected_configs,

    "control_reproduction_pass":
        True,

    "cluster_membership_preserved":
        True,

    "score_only_oracle_preserved":
        True,

    "geometry_reweighting_tested":
        True,

    "post_anatomy_features_recalculated":
        True,

    "hard_filtering_used":
        False,

    "learned_uncertainty_model":
        False,

    "selection_on_outer_oof":
        True,

    "fully_nested_method_selection":
        False,

    "test_images_used":
        False,

    "new_gpu_inference":
        False,

    "new_neural_network_training":
        False,

    "final_component_frozen":
        False,

    "validation_lock_sha256":
        lock_hash,

    "runtime_seconds":
        time.perf_counter() - started
}

(OUT / "adaptive_consensus_report.json").write_text(

    json.dumps(
        report,
        indent=2
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    "status": report["status"],

    "total_configurations":
        len(results),

    "configuration_counts":
        report["configuration_counts"],

    "best_detection_method":

        str(
            selected[
                "BEST_DETECTION"
            ].method
        ),

    "best_detection_mAP50_95":

        float(
            selected[
                "BEST_DETECTION"
            ].mAP50_95
        ),

    "best_localization_method":

        str(
            selected[
                "BEST_LOCALIZATION"
            ].method
        ),

    "best_localization_top1_iou":

        float(
            selected[
                "BEST_LOCALIZATION"
            ].mean_top1_iou
        ),

    "best_oracle_iou":

        float(
            selected[
                "BEST_ORACLE"
            ].mean_oracle_iou
        ),

    "baseline_mAP50_95":
        baseline["mAP50_95"],

    "baseline_top1_iou":
        baseline["mean_top1_iou"],

    "baseline_oracle_iou":
        baseline["mean_oracle_iou"],

    "control_pass": True,

    "runtime_seconds":
        report["runtime_seconds"]

}, indent=2))

print("\nRESULTS:", OUT)

