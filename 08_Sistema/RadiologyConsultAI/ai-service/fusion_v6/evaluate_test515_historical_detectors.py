import gc
import json
import hashlib
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import detector_mix_final as runtime

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"

FUSION = RESULTS / "fusion_v6"
FINAL = FUSION / "final_component"

TEST = FUSION / "final_test_evaluation/TEST515"

PREP = TEST / "detector_preparation"
MODERN = TEST / "detector_evaluation"

OUT = TEST / "detector_evaluation_complete"

CACHE = OUT / "individual_predictions"
CONFIGS = OUT / "training_configurations"

for path in [OUT, CACHE, CONFIGS]:
    path.mkdir(parents=True, exist_ok=True)

DET = RESULTS / "detector_mix_v1"

DEVICE = "cuda:0"
START = time.perf_counter()

print("=" * 75)
print("TEST515 - ALL HISTORICAL DETECTOR EVALUATION")
print("=" * 75)


def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def entry(path):

    path = Path(path).resolve()

    return {
        "path": str(path),
        "sha256": sha(path)
    }


def verify(item):

    path = Path(item["path"])

    assert path.is_file(), path
    assert sha(path) == item["sha256"], path

    return path


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def save_json(path, data):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary.replace(path)


def save_csv(frame, path):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    frame.to_csv(
        temporary,
        index=False,
        encoding="utf-8-sig"
    )

    temporary.replace(path)

    return entry(path)


# ==================================================
# 1. Verify complete Fusion V6 freeze.
# ==================================================

lock_path = FINAL / "fusion_v6_FROZEN.json"
lock = read_json(lock_path)

assert lock["status"] == "FULL_FUSION_V6_FROZEN"

assert sha(lock_path) == (
    FINAL / "fusion_v6_FROZEN.sha256"
).read_text(encoding="utf-8-sig").split()[0]


def verify_frozen():

    verify(lock["configuration"])
    verify(lock["source_code"])

    for component in lock["frozen_components"].values():

        for item in component.values():
            verify(item)

    for item in lock["algorithm_dependencies"].values():
        verify(item)

    for item in lock["model_artifacts"].values():
        verify(item)


verify_frozen()

print("Full Fusion V6 FROZEN: PASS")


# ==================================================
# 2. Verify TEST515 and existing modern predictions.
# ==================================================

prep_path = PREP / "test515_detector_preparation_report.json"
prep = read_json(prep_path)

assert prep["status"] == "TEST515_DETECTOR_INPUTS_READY"

manifest_path = verify(prep["v5_manifest"])

manifest = pd.read_csv(
    manifest_path,
    keep_default_na=False
)

assert len(manifest) == 515
assert manifest.sha256.is_unique

assert manifest.label.sum() == 255
assert manifest.bbox_count.sum() == 260

DUPLICATE_SHA = prep["known_duplicate_sha256"]

expected_ids = set(manifest.sha256)

protected = pd.read_csv(
    verify(lock["protected_test_registry"]),
    dtype=str
)

protected_ids = set(

    protected.loc[
        protected.test_set.eq("TEST515"),
        "sha256"
    ]
)

assert expected_ids == protected_ids

for row in manifest.itertuples(index=False):

    assert sha(row.image_path) == row.sha256
    assert sha(row.label_path) == row.label_sha256

modern_report_path = (
    MODERN / "frozen_detector_inference_report.json"
)

modern_report = read_json(modern_report_path)

assert modern_report["status"] == (
    "TEST515_FROZEN_DETECTOR_INFERENCE_COMPLETE"
)

for item in modern_report["outputs"].values():
    verify(item)

modern_cases = pd.read_csv(
    verify(
        modern_report["outputs"]["case_predictions"]
    )
)

modern_candidates = pd.read_csv(
    verify(
        modern_report["outputs"]["candidate_predictions"]
    )
)

ground_truth = pd.read_csv(
    verify(
        modern_report["outputs"]["ground_truth"]
    )
)

assert len(modern_cases) == 4635
assert len(modern_candidates) == 44081
assert len(ground_truth) == 260

assert modern_cases.method.nunique() == 9

print("TEST515 image and annotation integrity: PASS")
print("Existing nine-method predictions: PASS")


# ==================================================
# 3. Load original 47-model detector registry.
# ==================================================

registry_path = (
    DET / "registry/detector_model_registry.csv"
)

registry = pd.read_csv(
    registry_path,
    keep_default_na=False
)

assert len(registry) == 47
assert registry.model_id.is_unique

execution_path = (
    DET / "inference/inference_execution_summary.csv"
)

execution = pd.read_csv(execution_path)

assert set(execution.model_id) == set(registry.model_id)
assert execution.status.eq("COMPLETE").all()

detector_config_path = verify(
    lock["frozen_components"]["DETECTOR"]["configuration"]
)

detector_config = read_json(detector_config_path)

frozen_models = set(detector_config["models"])

assert len(frozen_models) == 4
assert frozen_models.issubset(set(registry.model_id))

historical = registry[
    ~registry.model_id.isin(frozen_models)
].copy()

assert len(historical) == 43

for row in registry.itertuples(index=False):

    path = Path(row.weights_path)

    assert path.is_file(), path

    assert sha(path) == row.checkpoint_sha256, row.model_id

for model_id in frozen_models:

    row = registry.set_index("model_id").loc[model_id]
    cfg = detector_config["models"][model_id]

    assert row.checkpoint_sha256 == cfg["checkpoint_sha256"]

print("\nDETECTOR REGISTRY")

print("Verified individual models:", len(registry))
print("Existing frozen individual models:", len(frozen_models))
print("Remaining individual models:", len(historical))

print("\nMODELS BY ARCHITECTURE")

print(
    registry.architecture_family
    .value_counts().to_string()
)


# ==================================================
# 4. Preserve historical training configurations.
# ==================================================

config_records = []

for row in registry.itertuples(index=False):

    model_folder = CONFIGS / row.model_id
    model_folder.mkdir(exist_ok=True)

    for field in [

        "args_path",
        "run_config_path",
        "local_data_yaml",
        "results_csv"

    ]:

        value = getattr(row, field, "")

        if not value:
            continue

        source = Path(value)

        if not source.is_file():
            continue

        destination = model_folder / source.name

        shutil.copy2(source, destination)

        assert sha(source) == sha(destination)

        config_records.append({

            "model_id": row.model_id,

            "configuration_type": field,

            "source_path": str(source),

            "archive_path": str(destination),

            "sha256": sha(source)
        })

config_registry = pd.DataFrame(config_records)

config_registry_path = OUT / "training_configuration_registry.csv"

save_csv(
    config_registry,
    config_registry_path
)

print("Training configuration files:", len(config_registry))


# ==================================================
# 5. Original frozen inference parameters.
# ==================================================

print("\nORIGINAL INFERENCE SETTINGS")

for name in [

    "CONF_FLOOR",
    "YOLO_NMS_IOU",
    "YOLO_MAX_DET",
    "DEVICE"

]:

    print(name, "=", getattr(runtime, name, None))

assert str(runtime.DEVICE) == DEVICE

runtime_path = verify(
    lock["frozen_components"]["DETECTOR"]["source_code"]
)

runtime_hash = sha(runtime_path)
script_hash = sha(Path(__file__))

assert torch.cuda.is_available()

torch.cuda.init()
torch.cuda.set_device(0)

probe = torch.zeros(1, device=DEVICE)
torch.cuda.synchronize()

del probe
torch.cuda.empty_cache()

torch.cuda.reset_peak_memory_stats(
    torch.device(DEVICE)
)

print("GPU:", torch.cuda.get_device_name(0))

validation_prep = read_json(

    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

valid = pd.read_csv(

    verify(validation_prep["validation_manifest"])
)

warmup_path = valid.iloc[0].image_path

assert sha(warmup_path) == valid.iloc[0].sha256

assert valid.iloc[0].sha256 not in set(
    protected.sha256
)

warmup_image = runtime.read_runtime_image(
    str(warmup_path)
)


# ==================================================
# 6. Ground truth and original normalized geometry.
# ==================================================

gt_by_image = {

    identity:

        group[["x1","y1","x2","y2"]]
        .to_numpy(dtype=float)

    for identity,group in ground_truth.groupby("sha256")
}

primary = (

    modern_cases[
        modern_cases.method.eq("MIX_FULL_HYBRID")
    ].set_index("sha256")
)

assert len(primary) == 515

assert primary.index.is_unique

assert set(primary.index) == expected_ids

assert primary.classifier_prediction.isin([0,1]).all()


def case_and_candidate_rows(
    model_id,
    image_row,
    boxes,
    scores,
    elapsed
):

    boxes = np.asarray(
        boxes,dtype=float
    ).reshape(-1,4)

    scores = np.asarray(
        scores,dtype=float
    ).reshape(-1)

    assert len(boxes) == len(scores)

    assert np.isfinite(boxes).all()
    assert np.isfinite(scores).all()

    assert ((scores>=0)&(scores<=1)).all()

    if len(boxes):

        assert ((boxes>=0)&(boxes<=1)).all()
        assert (boxes[:,2:] > boxes[:,:2]).all()

        assert np.all(
            scores[:-1] >= scores[1:]
        )

    gt = gt_by_image.get(

        image_row.sha256,

        np.empty((0,4))
    )

    assert len(gt) == image_row.bbox_count

    overlaps = runtime.iou_matrix(
        boxes,gt
    ) if len(boxes) and len(gt) else np.zeros(
        (len(boxes),len(gt))
    )

    positive = bool(image_row.label)

    def top_k_iou(k):

        if not positive:
            return np.nan

        if not overlaps.size:
            return 0.0

        return float(
            overlaps[:k].max()
        )

    top1 = top_k_iou(1)
    top3 = top_k_iou(3)
    top5 = top_k_iou(5)
    oracle = top_k_iou(len(boxes))

    classifier = primary.loc[image_row.sha256]

    case = {

        "sha256":image_row.sha256,

        "method":model_id,

        "method_type":"ADDITIONAL_INDIVIDUAL",

        "label":int(image_row.label),

        "source":image_row.source,

        "patient_group":image_row.patient_group,

        "gt_bbox_count":len(gt),

        "candidate_count":len(boxes),

        "maximum_score":
            float(scores.max()) if len(scores) else 0.0,

        "top1_iou":top1,

        "top3_oracle_iou":top3,

        "top5_oracle_iou":top5,

        "all_candidate_oracle_iou":oracle,

        "top1_hit50":
            int(top1>=0.5) if positive else np.nan,

        "top1_hit75":
            int(top1>=0.75) if positive else np.nan,

        "top3_hit50":
            int(top3>=0.5) if positive else np.nan,

        "top5_hit50":
            int(top5>=0.5) if positive else np.nan,

        "oracle_hit50":
            int(oracle>=0.5) if positive else np.nan,

        "classifier_prediction":
            int(classifier.classifier_prediction),

        "classifier_probability":
            float(classifier.classifier_probability),

        "anatomy_available":
            bool(classifier.anatomy_available),

        "inference_ms":float(elapsed),

        "fusion_ms":0.0,

        "anatomy_ms":0.0,

        "estimated_total_component_ms":float(elapsed)
    }

    candidates = []

    for rank,(box,score) in enumerate(
        zip(boxes,scores),1
    ):

        candidates.append({

            "sha256":image_row.sha256,

            "method":model_id,

            "rank":rank,

            "label":int(image_row.label),

            "source":image_row.source,

            "score":float(score),

            "x1":float(box[0]),

            "y1":float(box[1]),

            "x2":float(box[2]),

            "y2":float(box[3]),

            "max_gt_iou":

                float(overlaps[rank-1].max())

                if len(gt) else np.nan
        })

    return case,candidates


# ==================================================
# 7. Resume-safe model prediction cache.
# ==================================================

CANDIDATE_COLUMNS = list(modern_candidates.columns)

CASE_COLUMNS = list(modern_cases.columns)


def model_identity(row):

    return {

        "model_id":row.model_id,

        "checkpoint_sha256":row.checkpoint_sha256,

        "manifest_sha256":sha(manifest_path),

        "ground_truth_sha256":

            modern_report["outputs"]["ground_truth"]["sha256"],

        "modern_report_sha256":sha(modern_report_path),

        "runtime_sha256":runtime_hash,

        "evaluation_script_sha256":script_hash,

        "torch_version":torch.__version__,

        "cuda_version":torch.version.cuda,

        "gpu":torch.cuda.get_device_name(0),

        "architecture_family":row.architecture_family,

        "imgsz":str(row.imgsz),

        "precision":"FP32"
    }


def cache_paths(model_id):

    return (

        CACHE / f"{model_id}_cases.csv",

        CACHE / f"{model_id}_candidates.csv",

        CACHE / f"{model_id}_metadata.json"
    )


def load_cache(row):

    case_path,candidate_path,meta_path = cache_paths(
        row.model_id
    )

    if not all(
        p.exists()
        for p in [case_path,candidate_path,meta_path]
    ):
        return None

    try:

        meta = read_json(meta_path)

        assert meta["status"] == "COMPLETE"

        assert meta["identity"] == model_identity(row)

        assert meta["cases_sha256"] == sha(case_path)

        assert meta["candidates_sha256"] == sha(
            candidate_path
        )

        cases = pd.read_csv(case_path)
        candidates = pd.read_csv(candidate_path)

        assert len(cases) == 515
        assert cases.sha256.is_unique
        assert set(cases.sha256) == expected_ids
        assert cases.method.eq(row.model_id).all()

        assert len(candidates) == cases.candidate_count.sum()

        if len(candidates):

            assert candidates.method.eq(row.model_id).all()

            assert set(candidates.sha256).issubset(
                expected_ids
            )

        expected_counts = cases.set_index(
            "sha256"
        ).candidate_count

        actual_counts = candidates.groupby("sha256").size()

        assert expected_counts.eq(
            actual_counts.reindex(
                expected_counts.index,
                fill_value=0
            )
        ).all()

        return cases,candidates

    except Exception as exc:

        print(
            "Cache regeneration required:",
            row.model_id,
            repr(exc)
        )

        return None


# ==================================================
# 8. Historical detector inference.
# ==================================================

all_case_frames = [modern_cases]
all_candidate_frames = [modern_candidates]

new_models = 0
cached_models = 0

for number,row in enumerate(
    historical.itertuples(index=False),1
):

    existing = load_cache(row)

    if existing is not None:

        cases,candidates = existing

        all_case_frames.append(cases)
        all_candidate_frames.append(candidates)

        cached_models += 1

        print(
            f"MODEL {number:02d}/43"
            f" | {row.model_id}"
            f" | CACHE VERIFIED"
        )

        continue

    print("\n" + "-"*70)

    print(
        f"MODEL {number:02d}/43"
        f" | {row.model_id}"
        f" | {row.architecture_family}"
    )

    model = None

    model_start = time.perf_counter()

    case_records = []
    candidate_records = []

    try:

        if row.architecture_family == "FASTER_RCNN":

            model,faster_cfg = runtime.load_faster(row)

            print("Faster R-CNN:",faster_cfg)

            def predict(image):

                with torch.inference_mode():

                    return runtime.predict_faster(
                        model,image,faster_cfg
                    )

        else:

            imgsz = int(float(row.imgsz))

            assert imgsz > 0

            model = runtime.YOLO(
                row.weights_path
            )

            model.to(DEVICE)

            print("YOLO imgsz:",imgsz)

            def predict(image):

                with torch.inference_mode():

                    return runtime.predict_yolo(
                        model,image,imgsz
                    )

        # Warm-up only on previously verified VALID data.

        predict(warmup_image)

        torch.cuda.synchronize()

        for index,image_row in enumerate(
            manifest.itertuples(index=False),1
        ):

            image = runtime.read_runtime_image(
                str(image_row.image_path)
            )

            width,height = image.size

            assert width == int(image_row.width)
            assert height == int(image_row.height)

            boxes,scores,elapsed = predict(image)

            boxes,scores = runtime.normalize_predictions(

                boxes,

                scores,

                width,

                height
            )

            case, candidates = case_and_candidate_rows(

                row.model_id,

                image_row,

                boxes,

                scores,

                elapsed
            )

            case_records.append(case)
            candidate_records.extend(candidates)

            if index % 100 == 0 or index == 515:

                print(
                    f"  IMAGE {index}/515",
                    flush=True
                )

        cases = pd.DataFrame(

            case_records,

            columns=CASE_COLUMNS
        )

        candidates = pd.DataFrame(

            candidate_records,

            columns=CANDIDATE_COLUMNS
        )

        assert len(cases) == 515
        assert cases.sha256.is_unique

        assert len(candidates) == cases.candidate_count.sum()

        case_path,candidate_path,meta_path = cache_paths(
            row.model_id
        )

        save_csv(cases,case_path)
        save_csv(candidates,candidate_path)

        save_json(

            meta_path,

            {

                "status":"COMPLETE",

                "identity":model_identity(row),

                "images":len(cases),

                "candidates":len(candidates),

                "cases_sha256":sha(case_path),

                "candidates_sha256":sha(candidate_path),

                "mean_inference_ms":
                    float(cases.inference_ms.mean()),

                "runtime_seconds":
                    time.perf_counter()-model_start
            }
        )

        all_case_frames.append(cases)

        all_candidate_frames.append(candidates)

        new_models += 1

        print(

            "Predictions saved:",len(cases),

            "| candidates:",len(candidates),

            "| mean ms:",round(
                cases.inference_ms.mean(),3
            )
        )

    finally:

        if model is not None:
            del model

        if "predict" in locals():
            del predict

        gc.collect()
        torch.cuda.empty_cache()


# ==================================================
# 9. Combine all 52 detector methods.
# ==================================================

cases = pd.concat(
    all_case_frames,
    ignore_index=True
)

candidates = pd.concat(
    all_candidate_frames,
    ignore_index=True
)

assert len(cases) == 52*515

assert cases.method.nunique() == 52

assert not cases.duplicated([
    "sha256","method"
]).any()

assert cases.groupby("method").size().eq(515).all()

assert not candidates.duplicated([
    "sha256","method","rank"
]).any()

assert len(candidates) == cases.candidate_count.sum()

labels = manifest.set_index("sha256").label

assert cases.sha256.map(labels).eq(
    cases.label
).all()

assert set(cases.method) == (

    set(registry.model_id)

    | set(detector_config["methods"])
)

print("\nALL DETECTOR INFERENCE COMPLETE")

print("Individual detectors:",len(registry))
print("Frozen MIX methods:",len(detector_config["methods"]))
print("Case prediction rows:",len(cases))
print("Candidate prediction rows:",len(candidates))


# ==================================================
# 10. Localization summary for TEST515 and TEST514.
# ==================================================

summary_records = []
source_records = []


def summarize(group):

    positive = group[group.label.eq(1)]
    negative = group[group.label.eq(0)]

    return {

        "images":len(group),

        "positive_images":len(positive),

        "negative_images":len(negative),

        "gt_boxes":int(group.gt_bbox_count.sum()),

        "mean_top1_iou":positive.top1_iou.mean(),

        "top1_hit50":positive.top1_hit50.mean(),

        "top1_hit75":positive.top1_hit75.mean(),

        "top3_hit50":positive.top3_hit50.mean(),

        "top5_hit50":positive.top5_hit50.mean(),

        "oracle_hit50":positive.oracle_hit50.mean(),

        "mean_oracle_iou":
            positive.all_candidate_oracle_iou.mean(),

        "negative_candidate_presence":
            negative.candidate_count.gt(0).mean(),

        "mean_candidate_count":
            group.candidate_count.mean(),

        "mean_component_ms":
            group.estimated_total_component_ms.mean(),

        "median_component_ms":
            group.estimated_total_component_ms.median(),

        "p95_component_ms":
            group.estimated_total_component_ms.quantile(0.95)
    }


for dataset,subset in [

    ("TEST515",cases),

    (
        "TEST514",
        cases[cases.sha256.ne(DUPLICATE_SHA)]
    )

]:

    for method,group in subset.groupby("method"):

        assert len(group) == (
            515 if dataset == "TEST515" else 514
        )

        summary_records.append({

            "dataset":dataset,

            "method":method,

            **summarize(group)
        })

        for source,source_group in group.groupby("source"):

            source_records.append({

                "dataset":dataset,

                "method":method,

                "source":source,

                **summarize(source_group)
            })

summary = pd.DataFrame(summary_records)
source_summary = pd.DataFrame(source_records)

assert len(summary) == 104

print("\nTEST515 - ALL 52 LOCALIZATION METHODS")

print(

    summary[
        summary.dataset.eq("TEST515")
    ][[

        "method",

        "mean_top1_iou",

        "top1_hit50",

        "top1_hit75",

        "top5_hit50",

        "oracle_hit50"

    ]].sort_values(

        "mean_top1_iou",

        ascending=False

    ).round(5).to_string(index=False)
)


# ==================================================
# 11. Classifier false-negative complementarity.
# ==================================================

fn_cases = cases[

    cases.label.eq(1)

    & cases.classifier_prediction.eq(0)
]

assert len(fn_cases) == 52*20

fn_summary = fn_cases.groupby("method").agg(

    classifier_false_negatives=("sha256","count"),

    mean_top1_iou=("top1_iou","mean"),

    localized_top1_hit50=("top1_hit50","sum"),

    localized_top1_hit75=("top1_hit75","sum"),

    localized_top3_hit50=("top3_hit50","sum"),

    localized_top5_hit50=("top5_hit50","sum"),

    localized_oracle_hit50=("oracle_hit50","sum")

).reset_index()

print("\nMIX_B FN COMPLEMENTARITY - TOP RESULTS")

print(

    fn_summary.sort_values(

        ["localized_top1_hit50","mean_top1_iou"],

        ascending=False

    ).head(12).round(5).to_string(index=False)
)


# ==================================================
# 12. Preserve existing model exposure evidence.
# ==================================================

exposure_records = []

for folder in [

    DET / "image_identities",

    DET / "patient_conflict_audit",

    DET / "duplicate_decisions_final",

    DET / "protected_visual_audit_final",

    DET / "dataset_membership",

    DET / "dataset_links_final"

]:

    if not folder.exists():
        continue

    for path in folder.glob("*.csv"):

        exposure_records.append({

            "file":str(path.relative_to(DET)),

            "path":str(path.resolve()),

            "sha256":sha(path)
        })

exposure_index = pd.DataFrame(exposure_records)


# ==================================================
# 13. Save measured outputs.
# ==================================================

tables = {

    "all_case_predictions":cases,

    "all_candidate_predictions":candidates,

    "ground_truth_boxes":ground_truth,

    "localization_summary":summary,

    "source_specific_summary":source_summary,

    "classifier_fn_cases":fn_cases,

    "classifier_fn_complementarity":fn_summary,

    "complete_detector_registry":registry,

    "exposure_evidence_index":exposure_index
}

outputs = {}

for name,frame in tables.items():

    outputs[name] = save_csv(

        frame,

        OUT / f"{name}.csv"
    )

outputs["training_configuration_registry"] = entry(

    config_registry_path
)


# ==================================================
# 14. Final integrity checks.
# ==================================================

verify_frozen()

for row in registry.itertuples(index=False):

    assert sha(row.weights_path) == row.checkpoint_sha256

for item in modern_report["outputs"].values():
    verify(item)

print("\nPOST-TEST FROZEN INTEGRITY: PASS")


# ==================================================
# 15. Final report.
# ==================================================

report = {

    "status":"TEST515_ALL_DETECTOR_INFERENCE_COMPLETE",

    "test515_images":515,

    "test514_images":514,

    "positive_images":255,

    "negative_images":260,

    "ground_truth_boxes":260,

    "individual_detectors":47,

    "frozen_mix_methods":5,

    "total_methods":52,

    "new_models_evaluated":new_models,

    "verified_cached_models":cached_models,

    "reused_frozen_individual_models":4,

    "reused_frozen_mix_methods":5,

    "case_prediction_rows":len(cases),

    "candidate_prediction_rows":len(candidates),

    "localization_summary_rows":len(summary),

    "training_configuration_files":len(config_registry),

    "primary_method":"MIX_FULL_HYBRID",

    "classifier_false_negatives":20,

    "classifier_hard_gate_applied":False,

    "automatic_diagnostic_override":False,

    "full_ap_evaluation_completed":False,

    "test514_reinference_performed":False,

    "model_training":False,

    "parameter_optimization":False,

    "test_based_model_selection":False,

    "frozen_integrity_verified":True,

    "original_modern_results_modified":False,

    "historical_exposure_limitations_remain":True,

    "peak_gpu_allocated_gb":
        torch.cuda.max_memory_allocated(0)/1024**3,

    "peak_gpu_reserved_gb":
        torch.cuda.max_memory_reserved(0)/1024**3,

    "fusion_frozen_lock":entry(lock_path),

    "original_detector_registry":entry(registry_path),

    "modern_inference_report":entry(modern_report_path),

    "detection_manifest":entry(manifest_path),

    "outputs":outputs,

    "runtime_seconds":time.perf_counter()-START
}

save_json(

    OUT / "complete_detector_inference_report.json",

    report
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key:value

    for key,value in report.items()

    if not isinstance(value,dict)

},indent=2))

print("\nRESULTS:",OUT)

