import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"

OUT = FUSION / "localization_transfer" / "full348_candidates"
OUT.mkdir(parents=True, exist_ok=True)

INDIVIDUAL = [
    "YOLO11s_V5_C",
    "YOLO26s_V5_C",
    "YOLOv8s_V5_C",
    "FasterRCNN_V5_A"
]

HYBRID = "MIX_FULL_HYBRID"

OTHER_MIX = [
    "MIX_FULL_PRE",
    "MIX_FULL_RAW",
    "MIX_FULL_NO_ANATOMY",
    "MIX_FAST"
]

print("=" * 90)
print("FUSION V6 - FULL348 LOCALIZATION CANDIDATE POOLS")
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


# ==================================================
# Verify frozen components.
# ==================================================

prep = read_json(
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")


# ==================================================
# Verify previous algorithm transfer.
# ==================================================

transfer_path = (
    FUSION / "localization_transfer"
    / "localization_transfer_report.json"
)

transfer = read_json(transfer_path)

assert transfer["status"] == (
    "FUSION_V6_LOCALIZATION_TRANSFER_PREPARED"
)

for item in transfer["source_registry"].values():
    verify(item)

verify(transfer["configuration_registry"])
verify(transfer["calibration_registry"])

print("Previous research integrity: PASS")


# ==================================================
# Verify detector inference.
# ==================================================

detector_report_path = (
    FUSION / "final_zone_inference"
    / "detector/detector_inference_report.json"
)

detector_report = read_json(detector_report_path)

assert detector_report["status"] == (
    "FINAL_ZONE_DETECTOR_INFERENCE_COMPLETE"
)

detector_registry = pd.read_csv(
    verify(detector_report["prediction_manifest"]),
    keep_default_na=False
)

assert len(detector_registry) == 348
assert detector_registry.sha256.is_unique


# ==================================================
# Verify cohorts and evaluation targets.
# ==================================================

feature_report_path = (
    FUSION / "final_zone_features"
    / "final_zone_features_report.json"
)

feature_report = read_json(feature_report_path)

images = pd.read_csv(
    verify(
        feature_report["files"]["image_level_features"]
    ),
    keep_default_na=False
)

cohort_report = read_json(
    verify(feature_report["cohort_report"])
)

lesions = pd.read_csv(
    verify(
        cohort_report["datasets"][
            "ALL_FRACTURE_ANNOTATIONS"
        ]
    )
)

assert len(images) == 348
assert len(lesions) == 351

assert images.sha256.is_unique

assert set(images.sha256) == set(detector_registry.sha256)

protected = pd.read_csv(
    verify(prep["protected_test_registry"]),
    dtype=str
)

assert not (
    set(images.sha256)
    & set(protected.sha256)
)

print("FULL348 inference registry: PASS")
print("Protected TEST separation: PASS")


# ==================================================
# IoU function for evaluation only.
# ==================================================

def max_iou(box, targets):

    a = np.asarray(box, dtype=float)

    b = np.asarray(
        targets,
        dtype=float
    ).reshape(-1,4)

    if not len(b):
        return 0.0

    left = np.maximum(a[:2], b[:, :2])
    right = np.minimum(a[2:], b[:, 2:])

    inter = np.maximum(
        right-left,
        0
    ).prod(axis=1)

    area_a = np.prod(
        a[2:]-a[:2]
    )

    area_b = (
        b[:, 2:]-b[:, :2]
    ).prod(axis=1)

    union = area_a+area_b-inter

    result = np.divide(
        inter,
        union,
        out=np.zeros_like(inter),
        where=union > 0
    )

    return float(result.max())


gt_lookup = {

    digest:

        group[["x1","y1","x2","y2"]]
        .to_numpy(dtype=float)

    for digest, group in lesions.groupby("sha256")
}


# ==================================================
# Restore historical candidate pool specifications.
#
# These specifications follow the previously
# established pool naming and membership policy.
# ==================================================

def specification(hybrid_k=0, individual_k=0, other=None):

    spec = {}

    if hybrid_k:
        spec[HYBRID] = hybrid_k

    if individual_k:

        for name in INDIVIDUAL:
            spec[name] = individual_k

    if other:

        spec.update(other)

    return spec


POOLS = {

    "P01_HYBRID_TOP1":
        specification(hybrid_k=1),

    "P02_HYBRID_TOP3":
        specification(hybrid_k=3),

    "P03_HYBRID_TOP5":
        specification(hybrid_k=5),

    "P04_HYBRID_TOP10":
        specification(hybrid_k=10),

    "P05_INDIVIDUAL_TOP1":
        specification(individual_k=1),

    "P06_INDIVIDUAL_TOP3":
        specification(individual_k=3),

    "P07_INDIVIDUAL_TOP5":
        specification(individual_k=5),

    "P08_HYBRID5_IND3":
        specification(
            hybrid_k=5,
            individual_k=3
        ),

    "P09_HYBRID10_IND5":
        specification(
            hybrid_k=10,
            individual_k=5
        ),

    "P10_HYBRID10_IND10":
        specification(
            hybrid_k=10,
            individual_k=10
        ),

    "P11_HYBRID10_PRE5":
        specification(
            hybrid_k=10,
            other={"MIX_FULL_PRE":5}
        ),

    "P12_HYBRID10_OTHER_MIX5":
        specification(
            hybrid_k=10,
            other={
                name:5
                for name in OTHER_MIX
            }
        ),

    "P13_ALL_INDIVIDUAL_HYBRID":
        specification(
            hybrid_k=-1,
            individual_k=-1
        )
}

assert len(POOLS) == 13


# ==================================================
# Build complete candidate registry.
#
# No GT boxes are used to select pool members.
# ==================================================

candidate_records = []
membership_records = []
target_records = []

for i,row in enumerate(
    detector_registry.itertuples(index=False),
    1
):

    path = Path(row.prediction_path)

    assert sha256_file(path) == row.prediction_sha256

    record = read_json(path)

    digest = row.sha256

    assert record["sha256"] == digest
    assert record["status"] == "COMPLETE"

    by_model = {}

    for group in ["individual","fused"]:

        for model, payload in record[group].items():

            assert payload["coordinate_frame"] == (
                "NORMALIZED_XYXY"
            )

            boxes = np.asarray(
                payload["boxes"],
                dtype=float
            ).reshape(-1,4)

            scores = np.asarray(
                payload["scores"],
                dtype=float
            ).reshape(-1)

            assert len(boxes) == len(scores)

            assert np.isfinite(boxes).all()
            assert np.isfinite(scores).all()

            assert (boxes >= -1e-6).all()
            assert (boxes <= 1+1e-6).all()

            assert (boxes[:,2] > boxes[:,0]).all()
            assert (boxes[:,3] > boxes[:,1]).all()

            order = np.argsort(
                -scores,
                kind="stable"
            )

            ids = []

            for rank,original_index in enumerate(
                order,
                1
            ):

                box = boxes[original_index]

                x1,y1,x2,y2 = map(float,box)

                candidate_id = (
                    f"{digest}|||{model}|||{rank}"
                )

                ids.append(candidate_id)

                candidate_records.append({

                    "candidate_id":
                        candidate_id,

                    "sha256":
                        digest,

                    "source_model":
                        model,

                    "prediction_type":
                        group.upper(),

                    "source_rank":
                        rank,

                    "original_index":
                        int(original_index),

                    "detector_score":
                        float(scores[original_index]),

                    "x1":x1,
                    "y1":y1,
                    "x2":x2,
                    "y2":y2,

                    "box_area":
                        (x2-x1)*(y2-y1)
                })

                # Evaluation targets are stored separately.

                overlap = max_iou(
                    box,
                    gt_lookup[digest]
                )

                target_records.append({

                    "candidate_id":
                        candidate_id,

                    "sha256":
                        digest,

                    "label":1,

                    "max_gt_iou":
                        overlap,

                    "target_iou50":
                        int(overlap >= 0.50),

                    "target_iou75":
                        int(overlap >= 0.75)
                })

            by_model[model] = ids

    assert set(by_model) == set(
        INDIVIDUAL + [HYBRID] + OTHER_MIX
    )

    for pool_name,spec in POOLS.items():

        position = 0

        for model,k in spec.items():

            ids = by_model[model]

            selected = (
                ids if k == -1 else ids[:k]
            )

            for candidate_id in selected:

                position += 1

                membership_records.append({

                    "sha256":
                        digest,

                    "pool":
                        pool_name,

                    "pool_position":
                        position,

                    "candidate_id":
                        candidate_id
                })

    if i % 50 == 0 or i == len(detector_registry):

        print(
            f"IMAGE {i}/348"
            f" | candidates={len(candidate_records)}"
            f" | memberships={len(membership_records)}",
            flush=True
        )


candidates = pd.DataFrame(candidate_records)
membership = pd.DataFrame(membership_records)
targets = pd.DataFrame(target_records)

assert candidates.candidate_id.is_unique
assert targets.candidate_id.is_unique

assert not membership.duplicated([
    "pool","candidate_id"
]).any()

assert set(candidates.candidate_id) == set(
    targets.candidate_id
)

assert set(membership.candidate_id) <= set(
    candidates.candidate_id
)

assert set(candidates.sha256) == set(images.sha256)

assert not any(
    column in candidates.columns
    for column in [
        "gt_zone",
        "max_gt_iou",
        "target_iou50",
        "target_iou75"
    ]
)

print("\nCandidate integrity: PASS")


# ==================================================
# Oracle coverage evaluation.
# ==================================================

merged = membership.merge(

    targets[[
        "candidate_id",
        "max_gt_iou"
    ]],

    on="candidate_id",

    validate="many_to_one"
)

best = merged.groupby([

    "sha256",
    "pool"

]).agg(

    candidate_count=(
        "candidate_id","size"
    ),

    oracle_iou=(
        "max_gt_iou","max"
    )

).reset_index()

# Preserve zero-candidate images in denominators.

grid = pd.MultiIndex.from_product(

    [
        images.sha256,
        list(POOLS)
    ],

    names=["sha256","pool"]

).to_frame(index=False)

best = grid.merge(

    best,

    on=["sha256","pool"],

    how="left",

    validate="one_to_one"
)

best["candidate_count"] = (
    best.candidate_count.fillna(0).astype(int)
)

best["oracle_iou"] = (
    best.oracle_iou.fillna(0.0)
)

best["oracle_hit50"] = (
    best.oracle_iou >= 0.50
).astype(int)

best["oracle_hit75"] = (
    best.oracle_iou >= 0.75
).astype(int)

best = best.merge(

    images[[

        "sha256",
        "cohort",
        "source",
        "gt_zone",
        "evaluation_group",
        "selected_balanced"

    ]],

    on="sha256",

    validate="many_to_one"
)

assert len(best) == 348*13


# ==================================================
# Cohort summaries.
# ==================================================

def summarize(frame, name):

    result = frame.groupby("pool").agg(

        images=("sha256","size"),

        mean_candidates=("candidate_count","mean"),

        total_candidates=("candidate_count","sum"),

        oracle_mean_iou=("oracle_iou","mean"),

        oracle_hit50=("oracle_hit50","mean"),

        oracle_hit75=("oracle_hit75","mean")

    ).reset_index()

    result.insert(0,"cohort",name)

    return result


summaries = []

subsets = {

    "FULL348":best,

    "BALANCED228":best[
        best.selected_balanced.astype(str)
        .str.lower().isin(["true","1"])
    ],

    "PRIMARY46":best[
        best.cohort.eq("PRIMARY")
    ],

    "EXTENDED186":best[
        best.cohort.eq("EXTENDED")
    ],

    "NEW_UNUSED116":best[
        best.cohort.eq("NEW_UNUSED")
    ],

    "NEW_SHAFT56":best[
        best.cohort.eq("NEW_UNUSED")
        & best.gt_zone.eq("Shaft")
    ],

    "NEW_PROXIMAL59":best[
        best.cohort.eq("NEW_UNUSED")
        & best.gt_zone.eq("Proximal")
    ]
}

for name, subset in subsets.items():

    summaries.append(
        summarize(subset,name)
    )

summary = pd.concat(
    summaries,
    ignore_index=True
)

DISPLAY = [
    "P01_HYBRID_TOP1",
    "P02_HYBRID_TOP3",
    "P08_HYBRID5_IND3",
    "P09_HYBRID10_IND5",
    "P10_HYBRID10_IND10",
    "P13_ALL_INDIVIDUAL_HYBRID"
]

for name in [

    "FULL348",
    "NEW_UNUSED116",
    "NEW_SHAFT56",
    "NEW_PROXIMAL59"

]:

    print("\nCANDIDATE COVERAGE -", name)

    print(

        summary[

            summary.cohort.eq(name)
            & summary.pool.isin(DISPLAY)

        ][[

            "pool",
            "images",
            "mean_candidates",
            "oracle_mean_iou",
            "oracle_hit50",
            "oracle_hit75"

        ]].round(5).to_string(index=False)
    )


# ==================================================
# Reproduce known Hybrid Top-1 control.
# ==================================================

control = best[
    best.pool.eq("P01_HYBRID_TOP1")
]

comparison = control.merge(

    images[[
        "sha256",
        "hybrid_top1_iou"
    ]],

    on="sha256",

    validate="one_to_one"
)

difference = np.abs(

    comparison.oracle_iou

    - comparison.hybrid_top1_iou
)

assert difference.max() < 1e-8, difference.max()

print("\nHybrid Top-1 control: PASS")
print("Maximum difference:", difference.max())


# ==================================================
# Save artifacts.
# ==================================================

tables = {

    "all_bbox_candidates":
        candidates,

    "pool_membership":
        membership,

    "bbox_evaluation_targets":
        targets,

    "image_pool_oracle_coverage":
        best,

    "candidate_pool_summary":
        summary
}

outputs = {}

for name,table in tables.items():

    path = OUT / f"{name}.csv"

    table.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    outputs[name] = entry(path)

registry_path = OUT / "pool_specifications.json"

registry_path.write_text(

    json.dumps(
        POOLS,
        indent=2
    ),

    encoding="utf-8"
)

report = {

    "status":
        "FULL348_LOCALIZATION_CANDIDATES_PREPARED",

    "images":
        len(images),

    "fracture_annotations":
        len(lesions),

    "candidate_pools":
        len(POOLS),

    "bbox_candidates":
        len(candidates),

    "pool_membership_rows":
        len(membership),

    "evaluation_target_rows":
        len(targets),

    "image_pool_rows":
        len(best),

    "hybrid_top1_control_passed":
        True,

    "maximum_control_difference":
        float(difference.max()),

    "candidate_boxes_modified":
        False,

    "gt_used_to_select_candidates":
        False,

    "evaluation_targets_stored_separately":
        True,

    "new_model_inference":
        False,

    "new_configuration_search":
        False,

    "model_weights_modified":
        False,

    "protected_test_images_used":
        False,

    "historical_pool_membership_exactly_reproduced":
        False,

    "pool_specifications":
        entry(registry_path),

    "transfer_report":
        entry(transfer_path),

    "detector_report":
        entry(detector_report_path),

    "feature_report":
        entry(feature_report_path),

    "outputs":
        outputs
}

(OUT / "full348_candidate_report.json").write_text(

    json.dumps(
        report,
        indent=2,
        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key:value

    for key,value in report.items()

    if not isinstance(value,dict)

},indent=2))

print("\nRESULTS:",OUT)

